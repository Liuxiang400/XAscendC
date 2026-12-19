"""Checkpoint write and resume/replay for the MCTS controller.

The checkpoint is authoritative for the unified-planner search state: the
resume cursor, counters, tree, initial architecture plans, the assigned plan
registry and every optimization planning batch (including the collected
profile status and reporter).  Completed planning or collection therefore
resumes without spending another planner call, while an interrupted planner
invocation stays charged through the persisted planner call counter.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Mapping

from control_plane.persistence import events as event_kinds
from control_plane.persistence.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    apply_root_state,
    node_from_dict,
    node_to_dict,
)
from control_plane.persistence.run_store import (
    STATUS_ABORTED,
    STATUS_COMPLETED,
)
from control_plane.memory.search_memory import SearchMemory
from control_plane.contracts.planning import INITIAL, Plan

# Search-shape knobs that must not silently change while resuming one run.
RESUME_FIXED_CONFIG = (
    "run_budget_seconds",
    "evaluation_timeout_seconds",
    "virtual_child_policy",
    "reward_mode",
    "min_family_candidates",
    "planner_max_families",
    "memory_free_root_branches",
    "memory_free_branch_scope",
)


class ControllerResumeMixin:
    """Crash-safe checkpointing and event replay.

    Kept next to :mod:`control_plane.persistence` so the search loop in
    ``controller.MctsController`` stays focused on selection/expansion.
    """

    def _checkpoint_now(self, sequence: int) -> None:
        if self.store is None:
            return
        self.store.write_checkpoint(
            {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "event_sequence": sequence,
                "iteration": self._cursor_iteration,
                "next_attempt": self._cursor_attempt,
                "current_parent_id": self._cursor_parent_id,
                "iterations_run": self._iterations_run,
                "current_batch_size": self._current_batch_size,
                "generation_attempts": self._generation_attempts,
                "infrastructure_failures": self._infra_failures,
                "agent_session_timeouts": self._agent_session_timeouts,
                "timeout_salvaged_candidates": self._timeout_salvaged_candidates,
                "elapsed_seconds": self.clock() - self._clock_start,
                "budget_checkpoint_epoch": time.time(),
                "nodes": [node_to_dict(node) for node in self.tree.nodes()],
                "component_state": {
                    "programmer": self._programmer_state(),
                    "planner": self._planner_state(),
                },
                "memory": self.search_memory.to_list()
                if self.search_memory is not None
                else [],
                "compile_logs": self._compile_logs,
                "initial_plans": [plan.to_dict() for plan in self._initial_plans],
                "initial_plan_error": self._initial_plan_error,
                "plan_sequence": self._plan_sequence,
                "plans": {
                    plan_id: plan.to_dict() for plan_id, plan in self._plans.items()
                },
                "plan_batches": self._plan_batches,
                # Measurement-unknown same-source retry state: replayed before
                # selection on resume and cleared only by its final outcome.
                "pending_evaluation": self._pending_evaluation,
                "run_budget": self.budget.to_dict() if self.budget is not None else None,
            }
        )

    def _restore(self) -> None:
        if self.store is None:
            return
        meta = self.store.load_run_meta()
        checkpoint = self.store.load_checkpoint()
        if meta is not None:
            saved = meta.get("config") or {}
            defaults = {
                "run_budget_seconds": 0.0,
                "evaluation_timeout_seconds": 1800.0,
                "virtual_child_policy": "mean",
                "reward_mode": "bounded",
                "min_family_candidates": 3,
                "planner_max_families": 3,
                "memory_free_root_branches": 0,
                "memory_free_branch_scope": "root_only",
            }
            for name in RESUME_FIXED_CONFIG:
                if saved.get(name, defaults[name]) != getattr(self.config, name):
                    raise ValueError(
                        f"cannot change {name} while resuming an existing search; "
                        "use a new run directory"
                    )

        if checkpoint is not None:
            self._rebuild_from_checkpoint(checkpoint)
            last_sequence = checkpoint["event_sequence"]
        else:
            last_sequence = 0
            self.store.ensure_run_meta(dataclasses.asdict(self.config))

        events = self.store.load_events()
        for raw in events:
            if raw["sequence"] <= last_sequence:
                continue
            self._replay_event(raw)
        if events and events[-1]["kind"] in (
            event_kinds.SEARCH_COMPLETE,
            event_kinds.SEARCH_ABORTED,
        ):
            self._replayed_stop_reason = events[-1]["payload"]["stop_reason"]
            self._cursor_iteration = self.config.max_search_steps + 1

        # best_subtree_reward is a derived quantity: rebuild it from the
        # stored rewards so older checkpoints and replay converge to the
        # same values an uninterrupted run would hold.
        self.tree.recompute_best_subtree()

        restore_state = getattr(self.programmer, "restore_state", None)
        programmer_state = self._replayed_programmer_state
        if programmer_state is None and checkpoint is not None:
            programmer_state = (checkpoint.get("component_state") or {}).get(
                "programmer"
            )
        if callable(restore_state) and programmer_state is not None:
            restore_state(programmer_state)

        # The planner call counter resumes the same way: without it a resumed
        # run would under-count already charged planner sessions.
        restore_planner = getattr(self.planner, "restore_state", None)
        planner_state = self._replayed_planner_state
        if planner_state is None and checkpoint is not None:
            planner_state = (checkpoint.get("component_state") or {}).get("planner")
        if callable(restore_planner) and planner_state is not None:
            restore_planner(planner_state)
        self._suppress_iteration_start = self._cursor_parent_id is not None

        if meta is not None and meta.get("status") in (
            STATUS_COMPLETED,
            STATUS_ABORTED,
        ):
            self._finished_meta = meta

    def _rebuild_from_checkpoint(self, checkpoint: Mapping[str, Any]) -> None:
        schema = int(checkpoint.get("schema_version") or 0)
        if schema != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(
                "checkpoint schema predates the unified planner contract "
                f"(found {schema}, expected {CHECKPOINT_SCHEMA_VERSION}); "
                "start a new run directory"
            )
        self._cursor_iteration = checkpoint["iteration"]
        self._cursor_attempt = checkpoint["next_attempt"]
        self._cursor_parent_id = checkpoint.get("current_parent_id")
        self._current_batch_size = int(checkpoint.get("current_batch_size") or 1)
        self._iterations_run = checkpoint.get("iterations_run", 0)
        self._generation_attempts = checkpoint["generation_attempts"]
        self._infra_failures = checkpoint["infrastructure_failures"]
        self._agent_session_timeouts = int(checkpoint.get("agent_session_timeouts") or 0)
        self._timeout_salvaged_candidates = int(checkpoint.get("timeout_salvaged_candidates") or 0)
        # Wall time accumulates across resumes: re-anchor the clock so the
        # elapsed time already spent before the crash is preserved.
        self._clock_start = self.clock() - float(
            checkpoint.get("elapsed_seconds", 0.0)
        )
        saved_budget = checkpoint.get("run_budget")
        if not isinstance(saved_budget, Mapping) or self.budget is None:
            raise ValueError(
                "checkpoint has no unified run budget; start a new run directory"
            )
        if (
            saved_budget.get("run_id") != self.budget.run_id
            or float(saved_budget.get("started_at") or 0.0) != float(self.budget.started_at)
            or saved_budget.get("deadline") != (
                self.budget.deadline if self.budget.deadline is None else float(self.budget.deadline)
            )
        ):
            raise ValueError(
                "checkpoint run budget differs from the persisted deadline; "
                "start a new run directory"
            )
        from control_plane.controllers.mcts.tree import SearchTree

        self.tree = SearchTree()
        for payload in checkpoint["nodes"]:
            if payload.get("parent_id") is None:
                apply_root_state(self.tree.root, payload)
                continue
            self.tree.restore_node(node_from_dict(payload))
        self._compile_logs = dict(checkpoint.get("compile_logs") or {})
        self._initial_plans = [
            Plan.from_dict(payload)
            for payload in checkpoint.get("initial_plans") or []
            if isinstance(payload, Mapping)
        ]
        self._initial_plan_error = str(checkpoint.get("initial_plan_error") or "")
        self._plan_sequence = int(checkpoint.get("plan_sequence") or 0)
        self._plans = {
            plan_id: Plan.from_dict(payload)
            for plan_id, payload in (checkpoint.get("plans") or {}).items()
            if isinstance(payload, Mapping)
        }
        self._plan_batches = dict(checkpoint.get("plan_batches") or {})
        pending = checkpoint.get("pending_evaluation")
        self._pending_evaluation = (
            dict(pending) if isinstance(pending, Mapping) else None
        )
        # Keep the plan counter monotonic for checkpoints that predate a
        # persisted registry entry.
        for plan in self._plans.values():
            suffix = plan.plan_id.rsplit("-", 1)[-1]
            if suffix.isdigit():
                self._plan_sequence = max(self._plan_sequence, int(suffix))
        memory_payload = checkpoint.get("memory") or []
        if memory_payload:
            self.search_memory = SearchMemory()
            self.search_memory.extend_from_list(memory_payload)
            # Replay appends through the service; it must see the rebuilt store.
            if getattr(self, "memory_service", None) is not None:
                self.memory_service.search_memory = self.search_memory

    def _apply_parent_timeout_payload(
        self,
        node_id: str,
        payload: Mapping[str, Any],
        refresh_fn: Any,
    ) -> None:
        if node_id not in self.tree:
            return
        parent = self.tree.get(node_id)
        parent.timeout_attempts = int(payload.get("parent_timeout_attempts") or 0)
        parent.skipped_initial_slots = int(payload.get("parent_skipped_initial_slots") or 0)
        if payload.get("parent_terminal"):
            parent.terminal = True
            parent.terminal_reason = str(payload.get("parent_terminal_reason") or "parent_timeout_limit")
        refresh_fn(self.tree, parent.node_id, self.config)

    def _replay_event(self, raw: Mapping[str, Any]) -> None:
        """Apply one event newer than the checkpoint (assignment semantics)."""
        from control_plane.controllers.mcts.pruning import refresh_exhaustion

        kind = raw["kind"]
        payload = raw["payload"]
        iteration = raw["iteration"]

        if kind == event_kinds.ITERATION_START:
            parent = self.tree.get(raw["node_id"])
            parent.expansion_attempts = payload["expansion_attempts"]
            self._cursor_parent_id = raw["node_id"]
            self._cursor_attempt = 0
            batch_size = payload.get("batch_size")
            self._current_batch_size = int(batch_size) if batch_size else 1
            self._replayed_batch_size = int(batch_size) if batch_size else None
        elif kind == event_kinds.NODE_ATTACHED:
            node = node_from_dict(payload["node"])
            self.tree.restore_node(node)
            self.tree.get(node.parent_id).duplicate_attempts = payload["parent_duplicate_count"]
            self.tree.backpropagate(node.node_id, payload["reward"])
            refresh_exhaustion(self.tree, node.node_id, self.config)
            self._generation_attempts = payload["generation_attempts"]
            if "timeout_salvaged_candidates" in payload:
                self._timeout_salvaged_candidates = int(payload["timeout_salvaged_candidates"] or 0)
            elif payload.get("salvaged_from_timeout"):
                self._timeout_salvaged_candidates += 1
            # Any attach settles an outstanding measurement retry: the same
            # candidate can never be attached or rewarded twice.
            self._pending_evaluation = None
            self._cursor_parent_id = node.parent_id
            self._cursor_attempt = payload["next_attempt"]
            if payload.get("measurement_retry_resolved"):
                # The retry was resolved before selection at the start of this
                # iteration; resume must fall through to selection, not try to
                # continue the interrupted batch.
                self._cursor_parent_id = None
            if payload.get("programmer_state") is not None:
                self._replayed_programmer_state = payload["programmer_state"]
            if payload.get("planner_state") is not None:
                self._replayed_planner_state = payload["planner_state"]
            compile_excerpt = str(payload.get("compile_log_excerpt") or "")
            if compile_excerpt:
                self._compile_logs[node.node_id] = compile_excerpt
            self._record_memory(iteration, payload["node"], payload.get("plan"))
        elif kind == event_kinds.PLANNING_START:
            self._generation_attempts = payload["generation_attempts"]
            self._cursor_parent_id = raw["node_id"] or None
            self._cursor_attempt = payload["next_attempt"]
            self._replayed_planner_state = payload["planner_state"]
            self._replayed_programmer_state = payload["programmer_state"]
        elif kind == event_kinds.PLAN_BATCH_READY:
            self._generation_attempts = payload["generation_attempts"]
            self._cursor_attempt = payload["next_attempt"]
            if payload.get("planner_state") is not None:
                self._replayed_planner_state = payload["planner_state"]
            if payload.get("programmer_state") is not None:
                self._replayed_programmer_state = payload["programmer_state"]
            plans = [
                Plan.from_dict(item)
                for item in payload.get("plans") or []
                if isinstance(item, Mapping)
            ]
            if payload.get("phase") == INITIAL:
                self._initial_plans = plans
                self._initial_plan_error = str(payload.get("planner_error") or "")
                for plan in plans:
                    self._plans.setdefault(plan.plan_id, plan)
                    suffix = plan.plan_id.rsplit("-", 1)[-1]
                    if suffix.isdigit():
                        self._plan_sequence = max(self._plan_sequence, int(suffix))
                self.tree.root.initial_plan_count = len(plans)
                self._cursor_parent_id = None
            else:
                parent_id = str(
                    payload.get("parent_node_id") or raw.get("node_id") or ""
                )
                if parent_id:
                    self._plan_batches[parent_id] = {
                        "schema_version": 1,
                        "parent_node_id": parent_id,
                        "parent_source_sha256": payload.get(
                            "parent_source_sha256",
                            self.tree.get(parent_id).source_sha256
                            if parent_id in self.tree
                            else "",
                        ),
                        "family_id": payload.get("family_id", ""),
                        "created_iteration": iteration,
                        "available_plans": payload.get("available_plans", len(plans)),
                        "plans": [plan.to_dict() for plan in plans],
                        "profile": payload.get("profile"),
                        "planner_error": payload.get("planner_error") or "",
                        "fallback": payload.get("fallback", False),
                    }
                    self._cursor_parent_id = parent_id
                    for plan in plans:
                        self._plans.setdefault(plan.plan_id, plan)
                        suffix = plan.plan_id.rsplit("-", 1)[-1]
                        if suffix.isdigit():
                            self._plan_sequence = max(self._plan_sequence, int(suffix))
        elif kind == event_kinds.CANDIDATE_DUPLICATE:
            parent = self.tree.get(raw["node_id"])
            parent.duplicate_attempts = payload["duplicate_count"]
            self._generation_attempts = payload["generation_attempts"]
            self._cursor_parent_id = raw["node_id"]
            self._cursor_attempt = payload["next_attempt"]
            if payload.get("programmer_state") is not None:
                self._replayed_programmer_state = payload["programmer_state"]
        elif kind == event_kinds.INFRASTRUCTURE_ERROR:
            self._infra_failures = payload["failure_count"]
            self._generation_attempts = payload["generation_attempts"]
            self._pending_evaluation = None
            if payload.get("failure_kind") == "backend_unresponsive_timeout":
                self._apply_parent_timeout_payload(raw["node_id"], payload, refresh_exhaustion)
            self._cursor_parent_id = raw["node_id"]
            self._cursor_attempt = payload["next_attempt"]
            if payload.get("measurement_retry_exhausted"):
                # Exhausted measurement retries end with one infrastructure
                # disposition; selection resumes normally afterwards.
                self._cursor_parent_id = None
            if payload.get("programmer_state") is not None:
                self._replayed_programmer_state = payload["programmer_state"]
        elif kind == event_kinds.AGENT_SESSION_TIMEOUT:
            self._agent_session_timeouts = int(payload["timeout_count"])
            self._generation_attempts = payload["generation_attempts"]
            self._pending_evaluation = None
            self._apply_parent_timeout_payload(raw["node_id"], payload, refresh_exhaustion)
            self._cursor_parent_id = raw["node_id"]
            self._cursor_attempt = payload["next_attempt"]
            if payload.get("programmer_state") is not None:
                self._replayed_programmer_state = payload["programmer_state"]
        elif kind == event_kinds.EVALUATION_PENDING:
            pending = payload.get("pending")
            self._pending_evaluation = (
                dict(pending) if isinstance(pending, Mapping) else None
            )
            self._generation_attempts = payload.get(
                "generation_attempts", self._generation_attempts
            )
            self._cursor_parent_id = None
            self._cursor_attempt = int(payload.get("next_attempt") or 0)
            if payload.get("programmer_state") is not None:
                self._replayed_programmer_state = payload["programmer_state"]
            if payload.get("planner_state") is not None:
                self._replayed_planner_state = payload["planner_state"]
            # The retry is the first work item of the next iteration.
            self._cursor_iteration = iteration + 1
            return
        elif kind == event_kinds.PRUNING_UPDATED:
            for entry in payload.get("terminal", []):
                node = self.tree.get(entry["node_id"])
                node.terminal = True
                node.terminal_reason = entry["reason"]
            refresh_exhaustion(self.tree, raw["node_id"], self.config)
            self._cursor_parent_id = raw["node_id"]
            self._cursor_attempt = payload["next_attempt"]
        elif kind in (event_kinds.SEARCH_COMPLETE, event_kinds.SEARCH_ABORTED):
            self._replayed_stop_reason = payload["stop_reason"]
            self._cursor_iteration = self.config.max_search_steps + 1
            return
        else:
            raise ValueError(
                f"event kind {kind!r} does not belong to the unified planner "
                "search contract; start a new run directory"
            )
        self._cursor_iteration = iteration
