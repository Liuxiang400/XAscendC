"""Formal evaluation service: immutable verdicts, comparisons and history.

The service owns the complete production evaluation path: unpack one
content-addressed submission archive, run the official evaluator, retain the
raw verdict beside the official reports, compare it with the parent when that
evidence is available, and append one history measurement.  The controller
only consumes the resulting :class:`EvaluationResult`; it never interprets
raw adapter output (INV-01/INV-02).
"""
from __future__ import annotations

from dataclasses import replace
import json
import re
import shutil
import tarfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from cannbench_adapter.candidate_comparison import (
    compare_correctness_reports,
    compare_reports,
)
from cannbench_adapter.correctness import verdict_report
from cannbench_adapter.evaluator import (
    CUMMIN_CORRECTNESS_CONTRACT,
    evaluate_submission_staged,
)
from cannbench_adapter.fsutil import atomic_write_json
from control_plane.adapters.cannbench_evidence import map_adapter_result
from control_plane.context.workspace import unpack_submission_tree
from control_plane.contracts.candidate import CandidateSubmission
from control_plane.contracts.evidence import COMPILE_ERROR, EvaluationResult


# Fallback defaults when a test or older profile omits layered timeout fields.
_DEFAULT_EVALUATION_TIMEOUT_SECONDS = 1800.0
_DEFAULT_TERMINATION_RESERVE_SECONDS = 15.0
_DEFAULT_CORRECTNESS_PROCESS_TIMEOUT_SECONDS = 300.0


def _profile_number(profile: Any, name: str, default: float) -> float:
    value = getattr(profile, name, None) if profile is not None else None
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class EvaluationService:
    """Run and record one formal evaluation for an immutable submission.

    Every invocation is one independent evaluation *attempt*: its raw adapter
    verdict is retained under ``report_dir/attempts/<utc>-<hex>/adapter_result.json``
    while ``report_dir/adapter_result.json`` points at the latest attempt (the
    canonical verdict for :meth:`load_raw_result`).  Old attempt verdicts are
    never overwritten.  The adapter owns its own per-phase run dirs, reuse
    state and measurement attempts inside ``report_dir``.
    """

    def __init__(
        self,
        operator,
        profile,
        catalog,
        device,
        report_root: Path,
        history_path: Optional[Path] = None,
    ) -> None:
        self.operator = operator
        self.profile = profile
        self.catalog = catalog
        self.device = device

        self.report_root = Path(report_root)
        self.report_root.mkdir(parents=True, exist_ok=True)
        self.history_path = Path(history_path) if history_path else None
        self.raw_results: Dict[str, Dict[str, Any]] = {}
        self.measurements = 0

    def report_dir(self, digest: str) -> Path:
        return self.report_root / "reports" / digest[:16]

    def _new_attempt_dir(self, report_dir: Path) -> Tuple[str, Path, int]:
        """Create one immutable invocation attempt dir; return its identity."""
        attempts = report_dir / "attempts"
        attempts.mkdir(parents=True, exist_ok=True)
        ordinal = sum(1 for path in attempts.iterdir() if path.is_dir()) + 1
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        for _ in range(16):
            attempt_id = f"{stamp}-{uuid.uuid4().hex[:8]}"
            attempt_dir = attempts / attempt_id
            try:
                attempt_dir.mkdir()
            except FileExistsError:
                continue
            return attempt_id, attempt_dir, ordinal
        raise OSError(f"could not allocate an attempt directory under {attempts}")

    def _effective_adapter_budget(
        self, budget_seconds: Optional[float]
    ) -> Optional[float]:
        """Whole-candidate deadline handed to the adapter, or ``None``.

        The controller passes its remaining search/closeout wall-clock budget
        (already capped by the per-candidate evaluation deadline and by the
        termination reserve).  The service applies the profile's own
        per-candidate cap and reserves the termination window the adapter
        needs to kill/drain the process group.  ``None`` keeps the adapter's
        legacy default and is the only path used by linear sessions.
        """
        if budget_seconds is None:
            return None
        cap = _profile_number(
            self.profile,
            "evaluation_timeout_seconds",
            _DEFAULT_EVALUATION_TIMEOUT_SECONDS,
        )
        reserve = _profile_number(
            self.profile,
            "termination_reserve_seconds",
            _DEFAULT_TERMINATION_RESERVE_SECONDS,
        )
        effective = max(0.0, float(budget_seconds) - max(0.0, reserve))
        if cap > 0:
            effective = min(effective, cap)
        return effective

    def _minimum_evaluation_budget(self) -> float:
        """Budget below which starting a measurement subprocess is pointless."""
        return _profile_number(
            self.profile,
            "correctness_process_timeout_seconds",
            _DEFAULT_CORRECTNESS_PROCESS_TIMEOUT_SECONDS,
        )

    def _budget_skipped_result(
        self, requested_budget: float, effective_budget: float
    ) -> EvaluationResult:
        """Infrastructure verdict for a candidate that was never measured.

        No adapter call, no attempt evidence and no speedup/partial verdict are
        fabricated: the candidate simply did not fit in the remaining wall
        clock.  The controller treats the ``evaluation_budget_exhausted``
        failure kind as a final measurement disposition (it never retries a
        shrinking wall budget and never spends another generation).
        """
        minimum = self._minimum_evaluation_budget()
        return EvaluationResult.infra_error(
            "insufficient remaining wall budget to start an evaluation: "
            f"{effective_budget:.1f}s after reserve is below the "
            f"{minimum:.1f}s minimum correctness phase",
            failure_kind="evaluation_budget_exhausted",
            retryable=True,
            measurement_retryable=True,
            budget_seconds=float(requested_budget),
            effective_budget_seconds=float(effective_budget),
            minimum_budget_seconds=float(minimum),
        )

    def _annotate_attempt(
        self,
        result: Dict[str, Any],
        attempt_id: str,
        attempt_dir: Path,
        ordinal: int,
        effective_budget: Optional[float],
    ) -> None:
        """Note invocation identity/evidence in the retained raw verdict."""
        result["evaluation_attempt"] = int(ordinal)
        result["evaluation_attempt_id"] = attempt_id
        result["evaluation_attempt_dir"] = str(attempt_dir)
        if effective_budget is not None:
            result["evaluation_effective_budget_seconds"] = float(effective_budget)
        if not result.get("evidence_ref"):
            evidence_ref = (
                result.get("evaluation_run_dir")
                or result.get("evaluation_manifest")
                or ""
            )
            if evidence_ref:
                result["evidence_ref"] = str(evidence_ref)

    def load_raw_result(self, digest: str) -> Optional[Dict[str, Any]]:
        """Raw verdict for one digest; survives process restarts."""
        result = self.raw_results.get(digest)
        path = self.report_dir(digest) / "adapter_result.json"
        if result is None and path.is_file():
            try:
                result = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        if (
            str(self.operator).lower() == "cummin"
            and result
            and result.get("correctness_passed") is True
            and result.get("correctness_contract") != CUMMIN_CORRECTNESS_CONTRACT
        ):
            return None
        if result and result.get("compile_success") is False and not result.get("diagnostic_tail"):
            excerpt = self._compile_log_excerpt(self.report_dir(digest), result)
            if excerpt:
                result = {**result, "diagnostic_tail": excerpt}
        return result

    def candidate_context(self, digest: str) -> dict:
        """Observed outcomes for same-run exploration; never agent claims."""
        raw = self.load_raw_result(digest) or {}
        result = {
            key: raw.get(key)
            for key in (
                "passed_cases",
                "total_cases",
                "performance_completed",
                "evaluation_run_id",
            )
        }
        try:
            comparison = json.loads(
                (self.report_dir(digest) / "parent_comparison.json").read_text()
            )
            performance = comparison.get("performance", comparison)
            cases = performance.get("cases") or []
            result["parent_latency_ratios"] = [
                {
                    key: row.get(key)
                    for key in ("case_id", "parent_us", "child_us", "latency_ratio")
                }
                for row in sorted(
                    cases, key=lambda row: row.get("latency_ratio", 0), reverse=True
                )[:5]
                if row.get("latency_ratio") is not None
            ]
        except (OSError, ValueError, TypeError):
            pass
        return result

    def _record_history(self, digest: str, evaluation: EvaluationResult) -> None:
        if self.history_path is None:
            return
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "source_sha256": digest,
            "status": evaluation.status,
            "speedup": evaluation.speedup,
            "message": evaluation.message,
        }
        with self.history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        if evaluation.speedup is not None and evaluation.speedup > 0:
            self.measurements += 1

    def evaluate(
        self,
        submission: CandidateSubmission,
        *,
        budget_seconds: Optional[float] = None,
    ) -> EvaluationResult:
        """Evaluate one submission as one independent, recorded attempt.

        ``budget_seconds`` is the controller-owned remaining experiment wall
        clock (or ``None`` for the legacy linear path).  When supplied it caps
        the adapter's whole-candidate deadline; a budget too small for one
        correctness phase is reported as an infrastructure/measurement verdict
        without starting a doomed measurement subprocess.
        """
        digest = submission.source_sha256
        requested_budget = (
            float(budget_seconds) if budget_seconds is not None else None
        )
        adapter_budget = self._effective_adapter_budget(requested_budget)
        if adapter_budget is not None and adapter_budget < self._minimum_evaluation_budget():
            return self._budget_skipped_result(requested_budget, adapter_budget)
        source_root = self.report_root / "staging" / digest[:16]
        report_dir = self.report_dir(digest)
        report_dir.mkdir(parents=True, exist_ok=True)
        if source_root.exists():
            shutil.rmtree(source_root)
        source_root.mkdir(parents=True)
        try:
            unpack_submission_tree(submission.source, source_root)
        except (ValueError, tarfile.TarError, OSError) as exc:
            return EvaluationResult.infra_error(f"submission archive invalid: {exc}")
        staged_kwargs: Dict[str, Any] = {}
        if adapter_budget is not None:
            staged_kwargs["timeout_seconds"] = adapter_budget
        try:
            result = evaluate_submission_staged(
                self.profile,
                self.catalog,
                self.operator,
                source_root,
                report_dir,
                execute=True,
                device=self.device,
                **staged_kwargs,
            )
        except Exception as exc:  # evaluator crash is infrastructure
            return EvaluationResult.infra_error(
                f"evaluator crashed: {exc}", failure_kind="evaluator_exception"
            )
        if not isinstance(result, dict):
            return EvaluationResult.infra_error("evaluator returned no verdict")
        attempt_id, attempt_dir, attempt_ordinal = self._new_attempt_dir(report_dir)
        self._annotate_attempt(
            result, attempt_id, attempt_dir, attempt_ordinal, adapter_budget
        )
        parent_digest = getattr(submission, "parent_source_sha256", "")
        parent = self.load_raw_result(parent_digest) if parent_digest else None
        parent_reports = (parent or {}).get("reports") or {}
        child_reports = result.get("reports") or {}
        comparison = None
        try:
            parent_path, child_path = verdict_report(parent_reports), verdict_report(child_reports)
            if parent_path and child_path:
                comparison = compare_correctness_reports(
                    json.loads(Path(parent_path).read_text()),
                    json.loads(Path(child_path).read_text()),
                )
                comparison.update(parent_report=parent_path, child_report=child_path)
            parent_perf, child_perf = (
                parent_reports.get("performance"),
                child_reports.get("performance"),
            )
            if parent_perf and child_perf:
                perf = compare_reports(
                    json.loads(Path(parent_perf).read_text()),
                    json.loads(Path(child_perf).read_text()),
                )
                perf.update(parent_report=parent_perf, child_report=child_perf)
                if comparison is None:
                    comparison = perf
                else:
                    comparison["performance"] = perf
        except (OSError, ValueError, TypeError) as exc:
            result["parent_comparison_error"] = f"{type(exc).__name__}: {exc}"
        if comparison is not None:
            comparison.update(
                parent_source_sha256=parent_digest, child_source_sha256=digest
            )
            atomic_write_json(report_dir / "parent_comparison.json", comparison)
            result["parent_comparison"] = str(report_dir / "parent_comparison.json")
            if comparison.get("evidence_kind") == "correctness":
                result["parent_correctness_summary"] = (
                    "Parent/child correctness: "
                    f"{comparison['parent_passed_cases']}/{comparison['parent_total_cases']} -> "
                    f"{comparison['child_passed_cases']}/{comparison['child_total_cases']}; "
                    f"fixed={comparison['fixed_cases']}; "
                    f"regressed={comparison['regressed_cases']}."
                )
        # Retain the immutable per-invocation attempt, then repoint the
        # canonical latest verdict at it.  Old attempts are never overwritten.
        atomic_write_json(attempt_dir / "adapter_result.json", result)
        atomic_write_json(report_dir / "adapter_result.json", result)
        self.raw_results[digest] = result
        evaluation = map_adapter_result(result)
        if evaluation.status == COMPILE_ERROR:
            compile_excerpt = self._compile_log_excerpt(report_dir, result)
            if compile_excerpt:
                evaluation = replace(
                    evaluation,
                    details={
                        **evaluation.details,
                        "compile_log_excerpt": compile_excerpt,
                    },
                )
        if result.get("parent_comparison"):
            evaluation = replace(
                evaluation,
                message=evaluation.message
                + "\n"
                + result.get("parent_correctness_summary", "")
                + "\nPer-case parent comparison: "
                + result["parent_comparison"],
                details={
                    **evaluation.details,
                    "parent_comparison": result["parent_comparison"],
                },
            )
        self._record_history(digest, evaluation)
        return evaluation

    def _compile_log_excerpt(
        self,
        report_dir: Path,
        result: Dict[str, Any],
        *,
        max_lines: int = 120,
        max_chars: int = 16_000,
    ) -> str:
        """Return compiler diagnostics, not merely the build wrapper tail."""
        run_id = str(result.get("evaluation_run_id") or "")
        log = report_dir / "runs" / run_id / "build" / "_compile.log"
        if not run_id or "/" in run_id or not log.is_file():
            logs = sorted(
                report_dir.glob("runs/*/build/_compile.log"),
                key=lambda path: (path.stat().st_mtime_ns, path.as_posix()),
            )
            if not logs:
                return ""
            log = logs[-1]
        try:
            text = log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        lines = text.splitlines()
        ansi = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
        markers = (
            "error:",
            "fatal error",
            "undefined reference",
            "static assertion failed",
            "undeclared identifier",
            "not declared",
            "no matching function",
            "no member named",
        )
        hits = [
            index
            for index, line in enumerate(lines)
            if any(marker in ansi.sub("", line).lower() for marker in markers)
        ]
        if not hits:
            return "\n".join(lines[-min(max_lines, len(lines)):])[-max_chars:]

        selected: set[int] = set()
        for index in hits:
            selected.update(range(max(0, index - 2), min(len(lines), index + 3)))
        diagnostic_lines = [lines[index] for index in sorted(selected)][:max_lines]
        wrapper_tail = lines[-12:]
        excerpt = "\n".join(
            [
                "Compiler diagnostic windows:",
                *diagnostic_lines,
                "",
                "Build wrapper tail:",
                *wrapper_tail,
            ]
        )
        return excerpt[:max_chars]


__all__ = ["EvaluationService"]
