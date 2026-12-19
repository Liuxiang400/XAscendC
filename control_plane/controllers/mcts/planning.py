"""Plan resolution, planning batches and initial planning for MCTS."""
from __future__ import annotations

import dataclasses
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from cannbench_adapter.evaluator import PERF_EXTREMELY_SLOW
from cannbench_adapter.fsutil import atomic_write_json, read_json

from control_plane.adapters.cannbench_profile import ProfileCollection
from control_plane.contracts.candidate import DEBUG
from control_plane.contracts.evidence import CORRECT_PERF_PARTIAL
from control_plane.contracts.planning import (
    INITIAL,
    OPTIMIZE,
    Plan,
    PlanningRequest,
    fallback_initial_plans,
    fallback_optimization_plan,
    formal_case_report,
    format_plan_id,
)
from control_plane.controllers.mcts.tree import SearchNode
from control_plane.persistence import events as event_kinds

PLAN_BATCH_SCHEMA_VERSION = 1
INITIAL_PLAN_FILE = "initial_plans.json"


class PlanningMixin:
    """Planning state helpers mixed into :class:`MctsController`."""

    def _source_for(self, source_sha256: str) -> Optional[bytes]:
        if not source_sha256:
            return None
        if source_sha256 in self._sources:
            return self._sources[source_sha256]
        if self.store is not None:
            try:
                data = self.store.load_source(source_sha256)
            except (FileNotFoundError, OSError):
                return None
            self._sources[source_sha256] = data
            return data
        return None

    def _assign_plan_ids(self, plans: Sequence[Plan]) -> List[Plan]:
        assigned: List[Plan] = []
        for plan in plans:
            self._plan_sequence += 1
            plan = plan.with_plan_id(format_plan_id(self._plan_sequence))
            self._plans[plan.plan_id] = plan
            assigned.append(plan)
        return assigned

    def _plan_for(
        self,
        parent: SearchNode,
        mode: str,
        iteration: int,
        attempt: int,
        *,
        batch_size: Optional[int] = None,
    ) -> Plan:
        if mode == INITIAL:
            index = len(parent.children_ids) + int(getattr(parent, "skipped_initial_slots", 0))
            if index < len(self._initial_plans):
                return self._initial_plans[index]
            raise RuntimeError("all planned INITIAL slots are already occupied")
        if mode == DEBUG:
            plan = self._plans.get(parent.plan_id or "")
            if plan is not None:
                return plan
            return self._fallback_plan(parent)
        if mode == OPTIMIZE:
            size = batch_size if batch_size is not None else max(1, attempt + 1)
            available = max(1, size - attempt)
            batch = self._planning_batch_for(parent, available)
            plans = batch.get("plans") or []
            if attempt >= len(plans):
                raise RuntimeError("optimization batch has no plan for this slot")
            return Plan.from_dict(plans[attempt])
        raise ValueError(f"unsupported expansion mode {mode!r}")

    def _planning_batch_for(self, parent: SearchNode, available: int) -> Dict[str, Any]:
        batch = self._plan_batches.get(parent.node_id)
        if (
            batch is not None
            and batch.get("created_iteration") == self._cursor_iteration
            and batch.get("parent_source_sha256") == parent.source_sha256
            and len(batch.get("plans") or []) > self._cursor_attempt
        ):
            return batch
        collection = self._collect_profile(parent)
        plans, error = self._plan_optimization(parent, available, collection)
        profile_summary = self._profile_summary(collection)
        batch = {
            "schema_version": PLAN_BATCH_SCHEMA_VERSION,
            "parent_node_id": parent.node_id,
            "parent_source_sha256": parent.source_sha256,
            "family_id": parent.architecture_family,
            "created_iteration": self._cursor_iteration,
            "available_plans": available,
            "plans": [plan.to_dict() for plan in plans],
            "profile": profile_summary,
            "planner_error": error,
            "fallback": bool(error),
        }
        self._plan_batches[parent.node_id] = batch
        self._persist_plan_batch(parent, batch)
        self._emit(
            event_kinds.PLAN_BATCH_READY,
            self._cursor_iteration,
            node_id=parent.node_id,
            phase=OPTIMIZE,
            parent_node_id=parent.node_id,
            plans=batch["plans"],
            parent_source_sha256=batch["parent_source_sha256"],
            family_id=batch["family_id"],
            available_plans=batch["available_plans"],
            profile=batch["profile"],
            planner_error=error,
            fallback=batch["fallback"],
            planner_state=self._planner_state(),
            generation_attempts=self._generation_attempts,
            next_attempt=self._cursor_attempt,
            programmer_state=self._programmer_state(),
        )
        return batch

    def _collect_profile(self, parent: SearchNode):
        if not self.budget.can_start_work("profile"):
            return ProfileCollection(
                status="disabled",
                error="task budget expired before profile collection",
            )
        if (
            parent.status == CORRECT_PERF_PARTIAL
            and getattr(parent, "performance_status", "") == PERF_EXTREMELY_SLOW
        ):
            # Measured extremely slow: profiling would repeat a measured cost,
            # not change the algorithm-replacement conclusion.  This is an
            # evidence-based skip, not a blanket skip for every partial parent.
            return ProfileCollection(
                status="skipped_measured_slow",
                error=(
                    "parent performance is measured extremely slow; profiling "
                    "would repeat the measured slow pass instead of adding evidence"
                ),
            )
        if self.profile_collector is None:
            return ProfileCollection(
                status="disabled",
                error="no profile collector is configured for this controller",
            )
        source = self._source_for(parent.source_sha256)
        if source is None:
            return ProfileCollection(
                status="unavailable",
                error="parent source archive is unavailable for profile collection",
            )
        raw_loader = getattr(self.evaluator, "load_raw_result", None)
        raw = raw_loader(parent.source_sha256) if callable(raw_loader) else {}
        workspace = None
        if self.store is not None:
            workspace = self.store.run_dir / "diagnostics" / parent.source_sha256[:16]
        else:
            workspace = Path("diagnostics") / parent.source_sha256[:16]
        try:
            return self.profile_collector.collect(
                workspace=workspace,
                source=source,
                source_sha256=parent.source_sha256,
                formal_result=raw or {},
                # Retries/resume share this batch's cap, but a later planning
                # iteration may collect the same parent after an earlier failure.
                budget_key=f"iteration-{self._cursor_iteration:06d}-{parent.node_id}",
                deadline_monotonic=self._planner_deadline(),
            )
        except Exception as exc:
            return ProfileCollection(
                status="infrastructure_error",
                error=f"{type(exc).__name__}: {exc}",
            )

    @staticmethod
    def _profile_summary(collection) -> Optional[Dict[str, Any]]:
        """Persist the collection identity/status, not the whole profile payload."""
        if collection is None:
            return None
        return {
            "status": getattr(collection, "status", "unavailable"),
            "case_ids": list(getattr(collection, "case_ids", ()) or ()),
            "report_path": getattr(collection, "report_path", ""),
            "error": getattr(collection, "error", ""),
            "cached": bool(getattr(collection, "cached", False)),
        }

    def _plan_optimization(self, parent: SearchNode, available: int, collection):
        """One planning batch; every failure degrades to an inferred fallback plan."""
        error = ""
        if self.planner is not None and self._llm_budget_available():
            for _attempt in range(2):
                try:
                    request = self._planning_request(
                        OPTIMIZE, parent=parent, available=available, collection=collection
                    )
                    plans = self.planner.plan(request)
                    plans = self._assign_plan_ids(plans)[:available]
                    if plans:
                        if collection is None or not collection.available:
                            # Evidence identity check lives in the controller:
                            # without a collected profile, every bottleneck
                            # statement is an explicit inference.
                            plans = [
                                dataclasses.replace(
                                    plan, bottleneck_is_inference=True
                                )
                                for plan in plans
                            ]
                            for plan in plans:
                                self._plans[plan.plan_id] = plan
                        return plans, ""
                    error = "planner returned no usable plan"
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
        elif self.planner is None:
            error = "no planner configured"
        else:
            error = "task budget expired before optimization planning"
        target_cases = self._target_cases(parent, collection)
        profile = collection.report if collection is not None and collection.available else None
        plan = fallback_optimization_plan(
            family_id=parent.architecture_family or "family",
            target_cases=target_cases,
            profile=profile,
            recent_candidates=self._candidate_summaries(parent, limit=5),
        )
        return self._assign_plan_ids([plan]), f"planner fallback: {error}"

    def _fallback_plan(self, parent: SearchNode) -> Plan:
        plan = fallback_optimization_plan(
            family_id=parent.architecture_family or "family",
            target_cases=self._target_cases(parent, None),
        )
        return self._assign_plan_ids([plan])[0]

    def _target_cases(self, parent: SearchNode, collection) -> Tuple[int, ...]:
        if parent.status == CORRECT_PERF_PARTIAL:
            observed = self._observed_case_numbers(parent)
            if observed:
                return observed[:3]
        raw_loader = getattr(self.evaluator, "load_raw_result", None)
        raw = raw_loader(parent.source_sha256) if callable(raw_loader) else {}
        if collection is not None and getattr(collection, "case_ids", ()):
            return tuple(int(case) for case in collection.case_ids)
        if self.profile_collector is not None and hasattr(
            self.profile_collector, "representative_target_cases"
        ):
            try:
                cases = self.profile_collector.representative_target_cases(raw or {}, limit=3)
                if cases:
                    return tuple(cases)
            except (OSError, TypeError, ValueError, KeyError) as exc:
                logging.getLogger(__name__).debug("representative_target_cases fallback: %s", exc)
        return (1,)

    def _planning_request(self, phase: str, *, parent=None, available=1, collection=None):
        memory_recall = (
            self._planner_memory_recall("optimize", parent)
            if parent is not None
            else {}
        )
        return PlanningRequest(
            phase=phase,
            task_name=self.operator or "the operator",
            available_plans=available,
            task_material_dir=self.task_material_dir,
            family_id=getattr(parent, "architecture_family", "") if parent is not None else "",
            parent_node_id=getattr(parent, "node_id", "") if parent is not None else "",
            parent_status=getattr(parent, "status", "") if parent is not None else "",
            parent_source=self._source_for(parent.source_sha256) if parent is not None else None,
            parent_source_sha256=getattr(parent, "source_sha256", "") if parent is not None else "",
            parent_speedup=getattr(parent, "speedup", None) if parent is not None else None,
            feedback=(
                self._feedback_for(parent, OPTIMIZE)
                or json.dumps(self._node_summary(parent), ensure_ascii=False)
            )
            if parent is not None
            else "",
            formal_report=self._formal_report(parent) if parent is not None else {},
            profile=collection.report if collection is not None and collection.available else None,
            profile_status=getattr(collection, "status", "unavailable") if collection is not None else "unavailable",
            profile_error=getattr(collection, "error", "") if collection is not None else "",
            recent_candidates=tuple(self._candidate_summaries(parent, limit=5)) if parent is not None else (),
            other_best_candidates=tuple(self._other_branch_best(parent, limit=2)) if parent is not None else (),
            memory_excerpt=str(memory_recall.get("text") or ""),
            memory_recall=memory_recall,
            max_families=self.config.planner_max_families,
            deadline_monotonic=self._planner_deadline(),
            plan_kind=self._plan_kind_for(parent) if parent is not None else "",
            parent_performance_status=getattr(parent, "performance_status", "") if parent is not None else "",
            parent_observed_cases=tuple(
                dict(row) for row in (getattr(parent, "observed_cases", []) or [])
                if isinstance(row, Mapping)
            ) if parent is not None else (),
            parent_deviations=tuple(
                dict(row) for row in (getattr(parent, "plan_deviations", []) or [])
                if isinstance(row, Mapping)
            ) if parent is not None else (),
        )

    def _planner_deadline(self) -> Optional[float]:
        remaining = self.budget.remaining_seconds() if self.budget is not None else None
        if remaining is None:
            return None
        return time.monotonic() + max(0.0, remaining)

    def _formal_report(self, parent: SearchNode) -> Mapping[str, Any]:
        raw_loader = getattr(self.evaluator, "load_raw_result", None)
        raw = raw_loader(parent.source_sha256) if callable(raw_loader) and parent.source_sha256 else {}
        report = formal_case_report(raw or {}, getattr(parent, "status", ""))
        if parent.status == CORRECT_PERF_PARTIAL:
            report = self._augment_partial_formal_report(report, parent, raw or {})
        return report

    def _augment_partial_formal_report(self, report, parent: SearchNode, raw: Mapping[str, Any]):
        """Planner-facing report for a correct-but-unmeasured parent.

        The official correctness report is complete, but no final report exists.
        Keep the report's fixed shape and attach the observed per-case timings
        plus the reason the formal performance pass stopped -- never an
        aggregate speedup.
        """
        cases = [dict(case) for case in report.get("cases") or [] if isinstance(case, Mapping)]
        by_number = {}
        for case in cases:
            number = case.get("case_number")
            if number is None:
                number = self._case_number(case.get("case_id"))
            if number is not None:
                by_number[int(number)] = case
        for row in list(parent.observed_cases or []):
            if not isinstance(row, Mapping):
                continue
            number = row.get("case_number")
            if number is None:
                number = self._case_number(row.get("case_id"))
            if number is None:
                continue
            case = by_number.setdefault(int(number), {"case_number": int(number)})
            if row.get("elapsed_us") is not None:
                case["elapsed_us"] = row["elapsed_us"]
            if row.get("baseline_perf_us") is not None:
                case["baseline_perf_us"] = row["baseline_perf_us"]
            if row.get("reason"):
                case["performance_reason"] = row["reason"]
            if row.get("measurement"):
                case["measurement"] = row["measurement"]
            case.setdefault("status", row.get("status") or "passed")
        if not cases and parent.correctness_total_cases:
            cases = [
                {"case_number": number, "status": "passed"}
                for number in range(1, int(parent.correctness_total_cases) + 1)
            ]
        coverage = {
            "passed_cases": parent.correctness_passed_cases,
            "total_cases": parent.correctness_total_cases,
        }
        cause = str(parent.performance_status or "performance_early_stop")
        merged = dict(report)
        merged.update(
            report_status="available",
            report_error="",
            performance_status="partial",
            performance_error=cause,
            # Only a measured over-threshold timing is latency evidence; every
            # unknown-measurement cause is explicitly not a measured result.
            performance_measured=bool(cause in {PERF_EXTREMELY_SLOW, "security_review_required"}),
            status=parent.status,
            speedup=None,
            coverage=coverage,
            cases=cases,
        )
        return merged

    @staticmethod
    def _case_number(value: Any) -> Optional[int]:
        text = str(value or "")
        if not text:
            return None
        tail = text.rstrip("/").rsplit("_", 1)[-1]
        try:
            number = int(tail)
        except ValueError:
            return None
        return number if number > 0 else None

    def _observed_case_numbers(self, node: SearchNode) -> Tuple[int, ...]:
        numbers: List[int] = []
        for row in list(getattr(node, "observed_cases", []) or []):
            if not isinstance(row, Mapping):
                continue
            number = row.get("case_number")
            if number is None:
                number = self._case_number(row.get("case_id"))
            if number is None:
                continue
            number = int(number)
            if number not in numbers:
                numbers.append(number)
        return tuple(numbers)

    def _plan_kind_for(self, parent: SearchNode) -> str:
        """Replan vs tune hint passed to the planner (never a verdict)."""
        if (
            parent.status == CORRECT_PERF_PARTIAL
            and getattr(parent, "performance_status", "") == PERF_EXTREMELY_SLOW
        ):
            # Only a measured over-threshold timing justifies algorithm
            # replacement; an unmeasured partial is a measurement problem.
            return "replan"
        return ""

    def _ensure_initial_plans(self) -> List[Plan]:
        if self._initial_plans:
            self.tree.root.initial_plan_count = len(self._initial_plans)
            return self._initial_plans
        if self.store is not None:
            path = self.store.run_dir / INITIAL_PLAN_FILE
            if path.exists():
                saved = read_json(path)
                if not isinstance(saved, Mapping) or not isinstance(saved.get("plans"), list):
                    raise ValueError(f"persisted initial plans are unreadable: {path}")
                plans = [Plan.from_dict(item) for item in saved["plans"] if isinstance(item, Mapping)]
                if not plans:
                    raise ValueError("persisted initial plans contain no valid plan")
                self._initial_plans = plans
                self._initial_plan_error = str(saved.get("error") or "")
                for plan in plans:
                    self._plans.setdefault(plan.plan_id, plan)
                    suffix = plan.plan_id.rsplit("-", 1)[-1]
                    if suffix.isdigit():
                        self._plan_sequence = max(self._plan_sequence, int(suffix))
                self.tree.root.initial_plan_count = len(plans)
                return plans
        plans, error = self._plan_initial()
        self._initial_plans = plans
        self._initial_plan_error = error
        self.tree.root.initial_plan_count = len(plans)
        if self.store is not None:
            atomic_write_json(
                self.store.run_dir / INITIAL_PLAN_FILE,
                {
                    "schema_version": PLAN_BATCH_SCHEMA_VERSION,
                    "source": "fallback" if error else "planner",
                    "error": error,
                    "plans": [plan.to_dict() for plan in plans],
                },
            )
        self._emit(
            event_kinds.PLAN_BATCH_READY,
            self._cursor_iteration,
            phase=INITIAL,
            parent_node_id="",
            plans=[plan.to_dict() for plan in plans],
            planner_error=error,
            fallback=bool(error),
            planner_state=self._planner_state(),
            generation_attempts=self._generation_attempts,
            next_attempt=0,
            programmer_state=self._programmer_state(),
        )
        return plans

    def _plan_initial(self) -> Tuple[List[Plan], str]:
        max_families = self.config.planner_max_families
        free_branches = max(0, int(getattr(self.config, "memory_free_root_branches", 0) or 0))
        if free_branches >= max_families:
            free_branches = max(0, max_families - 1)

        def _tag_memory_policies(plans_list: List[Plan], mem_count: int) -> List[Plan]:
            if free_branches <= 0:
                return plans_list
            tagged: List[Plan] = []
            for idx, plan in enumerate(plans_list):
                policy = "inherit" if idx < mem_count else "disabled"
                tagged.append(dataclasses.replace(plan, memory_policy=policy))
            return tagged

        if self.planner is None:
            raw_fb = _tag_memory_policies(fallback_initial_plans(max_families), max_families - free_branches)
            return self._assign_plan_ids(raw_fb), "no planner configured"
        if not self._llm_budget_available():
            raw_fb = _tag_memory_policies(fallback_initial_plans(max_families), max_families - free_branches)
            return (
                self._assign_plan_ids(raw_fb),
                "task budget expired before initial planning",
            )

        def _invoke_group(count: int, *, memory_policy: str) -> Tuple[List[Plan], str]:
            if count <= 0:
                return [], ""
            mem_recall = {} if memory_policy == "disabled" else self._planner_memory_recall("initial")
            mem_excerpt = "" if memory_policy == "disabled" else str(mem_recall.get("text") or "")
            last_err = ""
            for _attempt in range(2):
                try:
                    plans = self.planner.plan(
                        PlanningRequest(
                            phase=INITIAL,
                            task_name=self.operator or "the operator",
                            available_plans=count,
                            task_material_dir=self.task_material_dir,
                            memory_excerpt=mem_excerpt,
                            memory_recall=mem_recall,
                            max_families=count,
                            deadline_monotonic=self._planner_deadline(),
                            memory_policy=memory_policy,
                        )
                    )
                    if plans:
                        return [
                            dataclasses.replace(p, memory_policy=memory_policy)
                            for p in plans[:count]
                        ], ""
                    last_err = "planner returned no usable initial plan"
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
            return [], last_err

        if free_branches > 0 and max_families > 1:
            mem_slots = max_families - free_branches
            mem_plans, mem_err = _invoke_group(mem_slots, memory_policy="inherit")
            free_plans, free_err = _invoke_group(free_branches, memory_policy="disabled")
            if not mem_plans:
                mem_plans = [
                    dataclasses.replace(p, memory_policy="inherit")
                    for p in fallback_initial_plans(mem_slots)
                ]
            if not free_plans:
                free_plans = [
                    dataclasses.replace(p, memory_policy="disabled")
                    for p in fallback_initial_plans(free_branches)
                ]
            combined: List[Plan] = []
            seen_families: set[str] = set()
            for plan in [*mem_plans, *free_plans]:
                fam = plan.family_id
                if fam in seen_families:
                    suffix_idx = 2
                    candidate_fam = f"{fam}-nofb" if plan.memory_policy == "disabled" else f"{fam}-{suffix_idx}"
                    while candidate_fam in seen_families:
                        suffix_idx += 1
                        candidate_fam = f"{fam}-{suffix_idx}"
                    plan = dataclasses.replace(plan, family_id=candidate_fam)
                seen_families.add(plan.family_id)
                combined.append(plan)
            err_parts = [e for e in (mem_err, free_err) if e]
            return self._assign_plan_ids(combined[:max_families]), ("; ".join(err_parts) if err_parts else "")

        plans, error = _invoke_group(max_families, memory_policy="inherit")
        if plans:
            return self._assign_plan_ids(plans)[:max_families], ""
        return self._assign_plan_ids(fallback_initial_plans(max_families)), f"planner fallback: {error}"

    def _persist_plan_batch(self, parent: SearchNode, batch: Mapping[str, Any]) -> None:
        if self.store is None:
            return
        try:
            atomic_write_json(
                self.store.run_dir / "planning" / f"{parent.node_id}.json", batch
            )
        except OSError:
            pass

