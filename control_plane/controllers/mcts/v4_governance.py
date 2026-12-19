"""MCTS controller governance helpers (memory-free lineage, timeout voiding, depth/exploit)."""
from __future__ import annotations

from typing import Optional

from control_plane.contracts.candidate import CandidateOutput
from control_plane.contracts.evidence import (
    CORRECT_PERF_PARTIAL,
    INCORRECT,
    PARTIAL_STATUSES,
    SUCCESS,
)
from control_plane.controllers.mcts.pruning import refresh_exhaustion
from control_plane.controllers.mcts.tree import ROOT, SearchNode
from control_plane.controllers.mcts.widening import allows_expansion
from control_plane.persistence import events as event_kinds


class V4GovernanceMixin:
    """Mixin for MctsController isolating governance (memory-free lineage, timeout voiding, and depth/exploit) helpers."""

    def _effective_memory_policy(self, parent: SearchNode, plan) -> str:
        effective = str(getattr(plan, "memory_policy", "inherit") or "inherit")
        if (
            effective != "disabled"
            and getattr(self.config, "memory_free_branch_scope", "root_only") == "branch_lineage"
            and not parent.is_root
        ):
            root_branch_id = self.tree.initial_branch_id(parent)
            if root_branch_id and root_branch_id in self.tree:
                root_plan = self._plans.get(self.tree.get(root_branch_id).plan_id or "")
                if root_plan is not None and getattr(root_plan, "memory_policy", "inherit") == "disabled":
                    effective = "disabled"
        return effective

    def _record_parent_timeout_attempt(self, parent: SearchNode) -> dict[str, object]:
        """Count a timeout attempt against parent and apply max_timeouts_per_parent."""
        parent.timeout_attempts += 1
        max_per_parent = max(1, int(getattr(self.config, "max_timeouts_per_parent", 2)))
        if parent.timeout_attempts >= max_per_parent:
            if parent.is_root:
                parent.skipped_initial_slots += 1
                parent.timeout_attempts = 0
            else:
                parent.terminal = True
                parent.terminal_reason = "parent_timeout_limit"
            refresh_exhaustion(self.tree, parent.node_id, self.config)
        return {
            "parent_timeout_attempts": parent.timeout_attempts,
            "parent_skipped_initial_slots": parent.skipped_initial_slots,
            "parent_terminal": parent.terminal,
            "parent_terminal_reason": parent.terminal_reason,
        }

    def _handle_agent_session_timeout(
        self,
        parent: SearchNode,
        iteration: int,
        attempt: int,
        output: CandidateOutput,
    ) -> bool:
        """Candidate session timeout after active progress: void attempt, separate from infra (INV-03)."""
        self._agent_session_timeouts += 1
        parent_timeout_state = self._record_parent_timeout_attempt(parent)
        self._cursor_attempt = attempt + 1
        self._emit(
            event_kinds.AGENT_SESSION_TIMEOUT,
            iteration,
            node_id=parent.node_id,
            message=output.error or "agent session timed out after active progress",
            disposition="agent_timeout_void",
            failure_kind="agent_session_timeout",
            timeout_count=self._agent_session_timeouts,
            **parent_timeout_state,
            session_id=str(getattr(output, "session_id", "") or ""),
            generation_attempts=self._generation_attempts,
            next_attempt=self._cursor_attempt,
            programmer_state=self._programmer_state(),
        )
        return False

    def _apply_depth_limit(self, node: SearchNode) -> None:
        """Nodes past the depth cap are dead ends: no expansion below them."""
        limit = self.config.max_depth
        if limit <= 0 or node.terminal:
            return
        if self.config.epoch_depth_enabled:
            depth = node.depth - self._epoch_anchor_depth(node)
        else:
            depth = node.depth
        if depth >= limit:
            node.terminal = True
            node.terminal_reason = "depth_limit"

    def _epoch_anchor_depth(self, node: SearchNode) -> int:
        """Depth of the nearest ROOT/SUCCESS/CORRECT_PERF_PARTIAL ancestor."""
        parent_id = node.parent_id
        while parent_id is not None:
            ancestor = self.tree.get(parent_id)
            if ancestor.status == ROOT or ancestor.status == SUCCESS or ancestor.status in PARTIAL_STATUSES:
                return ancestor.depth
            parent_id = ancestor.parent_id
        return 0

    def _exploit_reservation(self, iteration: int) -> Optional[SearchNode]:
        """Reserve slots for the best SUCCESS, else the best known-correct partial."""
        best = self.tree.best_success()
        fraction = self.config.exploit_best_fraction if best else self.config.repair_best_fraction
        if fraction <= 0.0:
            return None
        period = max(round(1.0 / fraction), 1)
        if iteration % period != 0:
            return None
        if best is None:
            partial = [
                n for n in self.tree.nodes()
                if n.status == CORRECT_PERF_PARTIAL
                and not n.terminal and not n.exhausted
                and allows_expansion(n, self.config)
            ]
            if partial:
                best = max(partial, key=lambda n: (
                    n.correctness_passed_cases or 0,
                    -len(n.children_ids),
                    n.node_id,
                ))
            else:
                eligible = [
                    n for n in self.tree.nodes()
                    if n.status == INCORRECT
                    and n.correctness_total_cases and n.correctness_passed_cases
                    and not n.terminal and not n.exhausted and allows_expansion(n, self.config)
                ]
                best = max(
                    eligible,
                    key=lambda n: (n.correctness_passed_cases / n.correctness_total_cases, n.reward, -len(n.children_ids)),
                    default=None,
                )
        if best is None or best.terminal or best.exhausted:
            return None
        if not allows_expansion(best, self.config):
            return None
        return best
