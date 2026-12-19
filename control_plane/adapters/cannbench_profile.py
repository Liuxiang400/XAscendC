"""Internal CANN Bench profile collection (no MCP service, no socket bridge).

The controller calls this before optimization planning:

* default: collect one representative correctness-passed case -- the case
  with the worst latency relative to the official baseline whose sampling
  estimate fits the diagnostic budget;
* the candidate report root is resolved from the raw formal result's
  ``evaluation_run_dir``: the MCTS workspace keeps the run-level
  ``<run>/evaluations`` root while each candidate's formal report lives under
  ``<run>/evaluations/reports/<source-prefix>/runs/<run_id>``;
* identical source / wheel / task / device / runtime identities reuse the
  adapter cache, and cache hits do not consume a collection slot;
* a run-level budget plus a per-planning budget are persisted by the
  adapter, so a restart cannot reset consumed collections;
* device mutex, bounded timeout cleanup and run isolation stay in
  :mod:`cannbench_adapter.profiler`, which remains the internal Python
  interface for collection, parsing and caching.

Every failure degrades to an explicit missing-profile status.  The planner
still runs from the parent source and formal per-case timings.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from cannbench_adapter.profiler import collect_cannbench_profile
from cannbench_adapter.profiler_limits import RUN_ID_RE
from cannbench_adapter.source_archive import unpack_source
from cannbench_adapter.profiler_parse import ranked_successful_cases, resolve_official_report
from cannbench_adapter.sampling import (
    PROFILE_ACTIVE,
    PROFILE_TIMEOUT,
    PROFILE_WARMUP,
    plan_sampling,
)

AVAILABLE_STATUSES = frozenset({"collected", "cached", "partial"})


@dataclass(frozen=True)
class ProfileCollection:
    """Outcome of one controller-side profile collection."""

    status: str
    case_ids: tuple[int, ...] = ()
    report: Optional[Mapping[str, Any]] = None
    report_path: str = ""
    error: str = ""
    cached: bool = False
    phase_timings: Mapping[str, Any] = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.status in AVAILABLE_STATUSES and self.report is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "case_ids": list(self.case_ids),
            "report": dict(self.report) if self.report is not None else None,
            "report_path": self.report_path,
            "error": self.error,
            "cached": self.cached,
            "phase_timings": dict(self.phase_timings),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProfileCollection":
        return cls(
            status=str(payload.get("status") or "unavailable"),
            case_ids=tuple(int(value) for value in payload.get("case_ids") or []),
            report=payload.get("report"),
            report_path=str(payload.get("report_path") or ""),
            error=str(payload.get("error") or ""),
            cached=bool(payload.get("cached")),
            phase_timings=payload.get("phase_timings") or {},
        )


def _report_path(report: Mapping[str, Any]) -> str:
    reports = report.get("reports") or {}
    for key in (
        "normalized_profile_summary_json",
        "profile_report_md",
        "profile_run_dir",
    ):
        value = reports.get(key)
        if value:
            return str(value)
    return ""


def resolve_candidate_report_root(
    evaluation_root: Path, formal_result: Mapping[str, Any] | None
) -> tuple[Optional[Path], str]:
    """Resolve the report root that owns one candidate's formal evaluation run.

    ``evaluation_root`` is the root the collector was constructed with (the
    run-level ``<run>/evaluations`` directory for MCTS).  The official
    evaluator writes ``<candidate report root>/runs/<run_id>`` for a specific
    candidate, and the raw formal result records that directory.  The resolved
    candidate root must stay inside the caller's evaluation root so a forged or
    stale result cannot redirect collection to unrelated formal reports.

    Returns ``(candidate_report_root, "")`` on success and ``(None, reason)``
    when the formal result cannot prove a usable candidate report root.
    """
    payload = formal_result or {}
    run_dir_text = str(payload.get("evaluation_run_dir") or "")
    run_id = str(payload.get("evaluation_run_id") or "")
    if not run_dir_text or not run_id:
        return None, "formal result carries no official evaluation run identity"
    if RUN_ID_RE.fullmatch(run_id) is None:
        return None, f"formal result carries an invalid official evaluation run id: {run_id!r}"
    run_dir = Path(run_dir_text)
    if run_dir.name != run_id:
        return None, (
            "formal result evaluation run directory does not match its run id: "
            f"{run_dir} does not end in {run_id!r}"
        )
    if run_dir.parent.name != "runs":
        return None, f"formal result evaluation run directory is not under runs/: {run_dir}"
    if not run_dir.is_dir():
        return None, f"official evaluation run directory is unavailable: {run_dir}"
    candidate_root = run_dir.parent.parent
    try:
        allowed = Path(evaluation_root).resolve()
        resolved = candidate_root.resolve()
    except OSError as exc:
        return None, f"candidate report root cannot be resolved: {type(exc).__name__}: {exc}"
    if resolved != allowed and not resolved.is_relative_to(allowed):
        return None, (
            "candidate report root is outside the run-level evaluation root: "
            f"{resolved} is not under {allowed}"
        )
    if not candidate_root.is_dir():
        return None, f"candidate report root is unavailable: {candidate_root}"
    return candidate_root, ""


def _representative_case(
    candidate_root: Path, task, evaluation_run_id: str
) -> tuple[Optional[dict], str, str]:
    """Worst relative-to-baseline completed case whose sampling estimate fits.

    Returns ``(row, "", "")`` on success, or ``(None, reason, status)`` where
    the status separates a missing/unusable official report (``unavailable``)
    from a report whose every correctness-passed case exceeds the diagnostic
    sampling budget (``sampling_budget_insufficient``).
    """
    resolved = resolve_official_report(candidate_root, evaluation_run_id, task)
    if resolved is None:
        return None, "the official evaluation report for this source is unavailable", "unavailable"
    payload = resolved[2]
    ranked = ranked_successful_cases(payload, task)
    if not ranked:
        return None, "no correctness-passed case with a formal latency is available", "unavailable"
    for row in ranked:
        sampling = plan_sampling(
            [row["elapsed_us"]],
            timeout=PROFILE_TIMEOUT,
            warmup=PROFILE_WARMUP,
            active=PROFILE_ACTIVE,
            passes=2,
            validation_calls=2,
            reserve_seconds=90,
        )
        if sampling.get("fits_estimate") is not False:
            return row, "", ""
    return (
        None,
        "the sampling estimate for every correctness-passed case exceeds the diagnostic budget",
        "sampling_budget_insufficient",
    )


def _safe_name(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value or "")).strip("-")
    return text[:80] or "batch"


def _materialise_submission(source: bytes, source_sha256: str, workspace: Path) -> None:
    submission = workspace / "submission"
    if submission.exists():
        shutil.rmtree(submission)
    submission.mkdir(parents=True)
    unpack_source(source, source_sha256, submission)


class CannBenchProfileCollector:
    """Controller-side collector for one representative diagnostic case."""

    def __init__(
        self,
        *,
        profile,
        task,
        condition: str,
        evaluation_root: Path,
        profile_root: Path,
        device: int | str,
        profiler_image: str,
        run_budget_path: Optional[Path] = None,
        max_collections: int = 0,
        planning_budget_root: Optional[Path] = None,
        max_collections_per_planning: int = 1,
        execute: bool = True,
    ) -> None:
        if type(max_collections) is not int or max_collections < 0:
            raise ValueError("max_collections must be a nonnegative integer")
        if type(max_collections_per_planning) is not int or max_collections_per_planning < 0:
            raise ValueError("max_collections_per_planning must be a nonnegative integer")
        self.profile = profile
        self.task = task
        self.condition = condition
        self.evaluation_root = Path(evaluation_root)
        self.profile_root = Path(profile_root)
        self.device = device
        self.profiler_image = profiler_image
        self.run_budget_path = Path(run_budget_path) if run_budget_path else None
        self.max_collections = max_collections
        self.planning_budget_root = (
            Path(planning_budget_root) if planning_budget_root else None
        )
        self.max_collections_per_planning = max_collections_per_planning
        self.execute = execute
        self.collections = 0

    def _budgets(self, budget_key: str) -> list[tuple[Path, int]]:
        budgets: list[tuple[Path, int]] = []
        if self.run_budget_path is not None:
            budgets.append((self.run_budget_path, self.max_collections))
        if self.planning_budget_root is not None and budget_key:
            budgets.append(
                (
                    self.planning_budget_root / f"{_safe_name(budget_key)}.json",
                    self.max_collections_per_planning,
                )
            )
        return budgets

    def representative_target_cases(
        self, formal_result: Mapping[str, Any], limit: int = 3
    ) -> tuple[int, ...]:
        """Worst relative-to-baseline cases, for deterministic fallback plans."""
        candidate_root, _reason = resolve_candidate_report_root(
            self.evaluation_root, formal_result
        )
        if candidate_root is None:
            return ()
        evaluation_run_id = str((formal_result or {}).get("evaluation_run_id") or "")
        resolved = resolve_official_report(candidate_root, evaluation_run_id, self.task)
        if resolved is None:
            return ()
        ranked = ranked_successful_cases(resolved[2], self.task)
        return tuple(row["case_number"] for row in ranked[: max(1, int(limit))])

    def collect(
        self,
        *,
        workspace: Path,
        source: bytes,
        source_sha256: str,
        formal_result: Mapping[str, Any],
        budget_key: str = "",
        deadline_monotonic: float | None = None,
    ) -> ProfileCollection:
        if not self.execute:
            return ProfileCollection(
                status="disabled",
                error="profile collection is disabled for this condition",
            )
        if (
            deadline_monotonic is not None
            and time.monotonic() >= float(deadline_monotonic)
        ):
            return ProfileCollection(
                status="budget_exhausted",
                error="task budget expired before profile collection",
            )
        workspace = Path(workspace)
        try:
            _materialise_submission(source, source_sha256, workspace)
        except Exception as exc:  # malformed archive: missing profile, not a stop
            return ProfileCollection(
                status="infrastructure_error",
                error=f"parent source materialisation failed: {type(exc).__name__}: {exc}",
            )
        evaluation_run_id = str(formal_result.get("evaluation_run_id") or "")
        candidate_root, reason = resolve_candidate_report_root(
            self.evaluation_root, formal_result
        )
        if candidate_root is None:
            return ProfileCollection(status="unavailable", error=reason)
        row, reason, failure_status = _representative_case(
            candidate_root, self.task, evaluation_run_id
        )
        if row is None:
            return ProfileCollection(status=failure_status, error=reason)
        case_number = int(row["case_number"])
        try:
            value = collect_cannbench_profile(
                profile=self.profile,
                task=self.task,
                evaluation_root=candidate_root,
                profile_root=self.profile_root,
                workspace=workspace,
                condition=self.condition,
                source_run_id=evaluation_run_id,
                case_ids=[case_number],
                device=self.device,
                profiler_image=self.profiler_image,
                execute=True,
                collection_budgets=self._budgets(budget_key),
                deadline_monotonic=deadline_monotonic,
            )
        except Exception as exc:  # collector crash degrades to missing profile
            return ProfileCollection(
                status="infrastructure_error",
                case_ids=(case_number,),
                error=f"{type(exc).__name__}: {exc}",
            )
        status = str(value.get("status") or "failed")
        error = str(value.get("error") or "")
        if status != "already_collected":
            # Cache reuse does not consume a new collection slot; every other
            # adapter outcome represents one attempted collection.
            self.collections += 1
        if status in ("run_not_found", "source_artifact_missing"):
            # The official evidence disappeared after representative-case
            # selection: an infrastructure/availability condition, never a
            # sampling-budget verdict.  Keep the adapter's error text.
            return ProfileCollection(
                status="unavailable",
                case_ids=(case_number,),
                error=error or f"the official evaluation report is unavailable ({status})",
                phase_timings=value.get("phase_timings") or {},
            )
        if status == "already_collected":
            return ProfileCollection(
                status="cached",
                case_ids=(case_number,),
                report=value,
                report_path=_report_path(value),
                cached=True,
                phase_timings=value.get("phase_timings") or {},
            )
        if status == "ok":
            return ProfileCollection(
                status="collected",
                case_ids=(case_number,),
                report=value,
                report_path=_report_path(value),
                phase_timings=value.get("phase_timings") or {},
            )
        if status == "partial":
            return ProfileCollection(
                status="partial",
                case_ids=(case_number,),
                report=value,
                report_path=_report_path(value),
                error=error,
                phase_timings=value.get("phase_timings") or {},
            )
        return ProfileCollection(
            status=status or "failed",
            case_ids=(case_number,),
            error=error or "; ".join(value.get("partial_reasons") or []),
            phase_timings=value.get("phase_timings") or {},
        )


def collection_budget_used(path: Optional[Path]) -> int:
    """Read one persisted collection-budget record for reporting."""
    if path is None:
        return 0
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    used = payload.get("used")
    return int(used) if isinstance(used, int) and used >= 0 else 0


__all__ = [
    "AVAILABLE_STATUSES",
    "CannBenchProfileCollector",
    "ProfileCollection",
    "collection_budget_used",
    "resolve_candidate_report_root",
]
