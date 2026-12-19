"""Run reporting: generation of status reports and run.json summaries."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from cannbench_adapter.fsutil import atomic_write_json, read_json
from control_plane.contracts.evidence import EvaluationResult
from control_plane.contracts.run import RunResult


class RunReporter:
    """Generates authoritative run summaries from formal state without fabricating data."""

    @staticmethod
    def format_summary(result: RunResult) -> str:
        lines = [
            f"Run completed: success={result.success}, stop_reason={result.stop_reason!r}",
            f"Best candidate: {result.best_candidate_id or 'none'}, "
            f"speedup: {f'{result.best_speedup:.3f}x' if result.best_speedup else 'none'}",
            f"Iterations: {result.iterations}, candidates: {result.candidate_count}",
            f"Wall-clock: {result.wall_clock_seconds:.1f}s, exit_code: {result.exit_code}",
        ]
        return "\n".join(lines)

    @classmethod
    def write_summary_report(
        cls,
        run_dir: Path,
        result: RunResult,
        best_eval: Optional[EvaluationResult] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        target = run_dir / "run.json"

        payload: Dict[str, Any] = read_json(target) or {}
        payload.update(
            {
                "success": result.success,
                "best_candidate_id": result.best_candidate_id,
                "best_speedup": result.best_speedup,
                "iterations": result.iterations,
                "candidate_count": result.candidate_count,
                "wall_clock_seconds": result.wall_clock_seconds,
                "exit_code": result.exit_code,
                "infrastructure_failure": result.infrastructure_failure,
                "contract_stop_reason": result.stop_reason,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        # The controller owns lifecycle status and the search stop reason; the
        # reporter adds the contract summary without erasing that evidence.
        payload.setdefault("stop_reason", result.stop_reason)
        payload.setdefault(
            "status", "aborted" if result.infrastructure_failure else "completed"
        )
        if result.details:
            details = payload.get("details")
            if not isinstance(details, dict):
                details = {}
            details.update(result.details)
            payload["details"] = details
        if result.run_identity:
            payload["run_identity"] = result.run_identity.to_dict()
        if best_eval:
            payload["best_evaluation"] = {
                "status": best_eval.status,
                "speedup": best_eval.speedup,
                "message": best_eval.message,
                "details": dict(best_eval.details),
            }
        if extra:
            payload.update(extra)

        atomic_write_json(target, payload)
        return target
