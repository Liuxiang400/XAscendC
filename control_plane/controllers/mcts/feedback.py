"""Candidate feedback, plan-contract checks and memory excerpts for MCTS."""
from __future__ import annotations

import hashlib
import tarfile
from typing import Any, Dict, List, Mapping, Optional, Sequence

from cannbench_adapter.evaluator import PERF_EXTREMELY_SLOW
from cannbench_adapter.node_query import ancestor_node_ids
from cannbench_adapter.source_archive import archive_files

from control_plane.contracts.candidate import DEBUG, CandidateOutput
from control_plane.contracts.evidence import (
    CORRECT_PERF_PARTIAL,
    FAILED_STATUSES,
    SUCCESS,
)
from control_plane.contracts.planning import Plan, check_plan_alignment
from control_plane.controllers.mcts.tree import SearchNode, generation_mode_for
from control_plane.memory.query import RecallQuery


class CandidateFeedbackMixin:
    """Feedback and memory helpers mixed into :class:`MctsController`."""

    def _merged_deviations(self, parent: SearchNode, output: CandidateOutput) -> List[Dict[str, Any]]:
        """Inherited deviations plus this delivery's declared deviations.

        A child may add or revise a deviation but cannot drop an inherited one;
        the merge is advisory input to re-planning, not a delivery verdict.
        """
        merged: List[Dict[str, Any]] = []
        seen = set()
        for row in list(getattr(parent, "plan_deviations", []) or []) + list(
            (getattr(output, "change_intent", {}) or {}).get("deviations") or []
        ):
            if isinstance(row, Mapping):
                item = {
                    "step_id": str(row.get("step_id") or ""),
                    "reason": str(row.get("reason") or row.get("deviation") or "").strip(),
                }
            else:
                item = {"step_id": "", "reason": str(row).strip()}
            if not item["reason"]:
                continue
            key = (item["step_id"], item["reason"])
            if key in seen:
                continue
            seen.add(key)
            merged.append(item)
        return merged

    def _candidate_summaries(self, parent: SearchNode, limit: int) -> List[Dict[str, Any]]:
        family = parent.architecture_family
        rows: List[Dict[str, Any]] = []
        for node in self.tree.nodes():
            if node.is_root or node.node_id == parent.node_id:
                continue
            if family and node.architecture_family != family:
                continue
            rows.append(self._node_summary(node))
        return rows[-limit:]

    def _other_branch_best(self, parent: SearchNode, limit: int) -> List[Dict[str, Any]]:
        family = parent.architecture_family
        candidates = [
            node
            for node in self.tree.nodes()
            if node.status == SUCCESS
            and node.speedup is not None
            and (not family or node.architecture_family != family)
        ]
        candidates.sort(key=lambda node: (-(node.speedup or 0.0), node.node_id))
        return [self._node_summary(node) for node in candidates[:limit]]

    @staticmethod
    def _node_summary(node: SearchNode) -> Dict[str, Any]:
        alignment = node.plan_alignment or {}
        return {
            "node_id": node.node_id,
            "parent_id": node.parent_id,
            "status": node.status,
            "speedup": node.speedup,
            "plan_id": node.plan_id,
            "architecture_family": node.architecture_family,
            "summary": (node.strategy_summary or "")[:300],
            "terminal_reason": node.terminal_reason,
            "performance_status": getattr(node, "performance_status", ""),
            "observed_cases": list(getattr(node, "observed_cases", []) or [])[:8],
            "plan_deviations": list(getattr(node, "plan_deviations", []) or [])[:8],
            # Advisory omission hints: a planned location the child source did
            # not touch.  Never a correctness or performance verdict.
            "planned_untouched": list(alignment.get("planned_untouched") or [])[:10],
            "changed_paths": list(alignment.get("changed_paths") or [])[:10],
        }

    def _history_refs(self, parent: SearchNode, tree_nodes: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        family = parent.architecture_family
        allowed_ids = ancestor_node_ids(parent.node_id, tree_nodes)
        related = [
            {
                "node_id": node["node_id"],
                "status": node.get("status"),
                "speedup": node.get("speedup"),
                "plan_id": node.get("plan_id", ""),
                "planned_untouched": list(
                    (node.get("plan_alignment") or {}).get("planned_untouched") or []
                )[:5],
            }
            for node in tree_nodes
            if node.get("node_id") in allowed_ids
            and (not family or node.get("architecture_family") == family)
        ]
        return related[-5:]

    def _feedback_for(self, parent: SearchNode, mode: str) -> str:
        """Controller-curated failure text; plans are passed separately."""
        parts = []
        if mode == DEBUG:
            feedback = parent.evaluation_message
            compile_tail = self._compile_logs.get(parent.node_id)
            if compile_tail:
                feedback += (
                    "\n\nCompiler diagnostics from build/_compile.log:\n"
                    + compile_tail
                )
            parts.append(feedback)
        if parent.status == CORRECT_PERF_PARTIAL:
            parts.append(self._partial_performance_feedback(parent))
        deviations = parent.plan_deviations or []
        if deviations:
            parts.append(
                "## Inherited deviations (must be preserved or explicitly revised)\n"
                + "\n".join(
                    f"- {row.get('step_id') or '?'}: {row.get('reason') or row}"
                    for row in deviations[:8]
                )
            )
        return "\n\n".join(part for part in parts if part)

    def _partial_performance_feedback(self, parent: SearchNode) -> str:
        total = parent.correctness_total_cases or "?"
        passed = parent.correctness_passed_cases or "?"
        status = parent.performance_status or "performance_early_stop"
        observed = []
        for row in list(parent.observed_cases or [])[:6]:
            if not isinstance(row, Mapping):
                continue
            case = row.get("case_number", row.get("case_id", "?"))
            elapsed = row.get("elapsed_us")
            observed.append(
                f"case {case}: "
                + (f"{elapsed} us" if elapsed is not None else "no valid timing")
            )
        observed_text = "; ".join(observed)
        if status == "security_review_required":
            return (
                "## Parent security review pending\n"
                f"- correctness: {passed}/{total} official cases\n"
                f"- measured timing (diagnostic only): {observed_text or 'see raw report'}\n"
                "- memcpy counts alone do not establish CPU fallback. Preserve measured data; "
                "this candidate is not eligible as the best result. Repeating the identical "
                "measurement does not resolve the review. Candidate self-claims cannot clear it."
            )
        if status == PERF_EXTREMELY_SLOW:
            # A measured per-case timing over the absolute/baseline threshold is
            # the only evidence that justifies an algorithm-replacement ask.
            return (
                "## Parent performance evidence (formal correctness passed, "
                "measured extremely slow)\n"
                f"- correctness: {passed}/{total} official cases\n"
                f"- performance_status: {status}\n"
                f"- measured: {observed_text or 'a valid per-case timing over the gate threshold'}\n"
                "- This is not a tile-tuning problem: the measured latency says the "
                "assigned algorithm is too slow for the target shapes. Propose a "
                "different algorithm family (replan) with an explicit complexity bound, "
                "required steps and a bounded fallback scope."
            )
        return (
            "## Parent performance evidence (formal correctness passed, performance "
            "not measured)\n"
            f"- correctness: {passed}/{total} official cases\n"
            f"- performance_status: {status}\n"
            f"- observed: {observed_text or 'no valid per-case timing'}\n"
            "- This is NOT evidence that the algorithm is asymptotically too slow: "
            "the formal performance pass produced no valid measurement (sampling "
            "timeout / budget exhaustion / incomplete coverage). Do not infer a "
            "complexity problem from missing data. Preserve the correctness-verified "
            "structure; if you change code, make one concrete improvement and state "
            "the measurement that would prove it. The controller retries the "
            "measurement first."
        )

    def _planner_memory_recall(
        self, phase: str = "initial", parent: Optional[SearchNode] = None
    ) -> Dict[str, Any]:
        return self.memory_service.planner_recall(
            self._recall_query("planner", phase, parent)
        )

    def _planner_memory_excerpt(
        self, phase: str = "initial", parent: Optional[SearchNode] = None
    ) -> str:
        return str(self._planner_memory_recall(phase, parent).get("text") or "")

    def _recall_query(self, role: str, phase: str, parent: Optional[SearchNode]):
        failure_kind = ""
        if parent is not None and parent.status in FAILED_STATUSES:
            failure_kind = str(
                (getattr(parent, "evaluation_message", "") or "")[:120]
            )
        return RecallQuery(
            role=role,
            phase=phase,
            operator=self.operator,
            hardware=self.hardware,
            target_cases=self._observed_case_numbers(parent) if parent is not None else (),
            failure_kind=failure_kind,
            # This request only projects current-run SearchMemory. Shared
            # experience is queried actively inside the role's MCP session.
            budget_chars=0,
            top_k=0,
        )

    def _memory_recall(self, parent: SearchNode) -> Dict[str, Any]:
        return self.memory_service.programmer_recall(
            self._recall_query(
                "programmer", generation_mode_for(parent.status), parent
            ),
            self.tree,
            parent.node_id,
        )

    def _memory_excerpt(self, parent: SearchNode) -> str:
        return str(self._memory_recall(parent).get("text") or "")

    def _plan_alignment(self, parent: SearchNode, child_source: bytes, plan: Plan) -> Dict[str, Any]:
        try:
            child_files = archive_files(child_source, hashlib.sha256(child_source).hexdigest())
        except (ValueError, OSError, tarfile.TarError):
            return {}
        parent_source = self._source_for(parent.source_sha256)
        parent_files: Dict[str, bytes] = {}
        if parent_source:
            try:
                parent_files = archive_files(
                    parent_source,
                    hashlib.sha256(parent_source).hexdigest(),
                )
            except (ValueError, OSError, tarfile.TarError):
                parent_files = {}
        return check_plan_alignment(plan, parent_files, child_files)

    def _record_memory(
        self,
        iteration: int,
        node_snapshot: Mapping[str, Any],
        plan: Optional[Mapping[str, Any]],
    ) -> None:
        self.memory_service.record_proposal(iteration, node_snapshot, plan)

