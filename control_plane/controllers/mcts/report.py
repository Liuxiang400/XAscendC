"""Terminal search report and mapping onto the shared run contract."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

from control_plane.contracts.run import RunResult, StopReason

STOP_BUDGET = "run_budget"
STOP_ROOT_EXHAUSTED = "root_exhausted"
STOP_INFRA_LIMIT = "infrastructure_failure_limit"
STOP_AGENT_TIMEOUT_LIMIT = "agent_session_timeout_limit"


@dataclass(frozen=True)
class SearchReport:
    stop_reason: str
    iterations_run: int
    total_nodes: int
    status_counts: Mapping[str, int]
    generation_attempts: int
    duplicate_attempts: int
    infrastructure_failures: int
    agent_session_timeouts: int = 0
    timeout_salvaged_candidates: int = 0
    best_node_id: str = ""
    best_speedup: Optional[float] = None
    best_source_sha256: str = ""
    elapsed_seconds: float = 0.0
    run_budget_seconds: float = 0.0
    formal_drain_seconds: float = 0.0
    unstarted_candidates: int = 0
    unstarted_source_sha256: str = ""
    generated_candidates: int = 0
    llm_sessions_used: int = 0
    planner_calls: int = 0
    # Correct-but-perf-incomplete candidates: known-correct evidence that must
    # stay visible in the run report without being presented as a measured
    # success. Aggregate speedup stays absent for these nodes.
    correct_partial_nodes: int = 0
    best_partial_node_id: str = ""
    best_partial_source_sha256: str = ""
    best_score_node_id: str = ""
    best_score_source_sha256: str = ""
    best_overall_score: Optional[float] = None
    best_fallback_node_id: str = ""
    best_fallback_source_sha256: str = ""
    best_fallback_passed_cases: Optional[int] = None
    best_fallback_compile_success: Optional[bool] = None


def report_to_run_result(report: SearchReport) -> RunResult:
    """Map one terminal search report onto the shared run contract.

    Only the controller's own stop reasons are translated; unknown reasons are
    passed through so a new termination condition cannot silently become
    SUCCESS. Infrastructure failure wins over performance (INV-01/INV-03).
    """
    reason = report.stop_reason
    if reason == STOP_INFRA_LIMIT:
        contract_reason = StopReason.INFRASTRUCTURE_FAILURE
    elif reason == "target_reached":
        contract_reason = StopReason.TARGET_REACHED
    elif reason in (
        STOP_BUDGET,
        STOP_AGENT_TIMEOUT_LIMIT,
        "budget_exhausted",
        "wall_time_budget",
        "run_budget",
        # Historical reports keep their original stop label; mapping stays
        # budget-class so old evidence is not reclassified as a success.
        "iteration_budget",
        "candidate_budget",
        "llm_session_budget",
    ):
        contract_reason = StopReason.BUDGET_EXHAUSTED
    elif reason == STOP_ROOT_EXHAUSTED:
        contract_reason = StopReason.SEARCH_EXHAUSTED
    else:
        contract_reason = reason or StopReason.COMPLETED

    infrastructure = contract_reason == StopReason.INFRASTRUCTURE_FAILURE
    success = (
        not infrastructure
        and report.best_speedup is not None
        and report.best_speedup > 1.0
    )
    exit_code = 75 if infrastructure else (0 if success else 2)
    return RunResult(
        success=success,
        stop_reason=contract_reason,
        best_candidate_id=report.best_node_id,
        best_speedup=report.best_speedup,
        iterations=report.iterations_run,
        candidate_count=report.total_nodes,
        wall_clock_seconds=report.elapsed_seconds,
        exit_code=exit_code,
        infrastructure_failure=infrastructure,
        details={
            "status_counts": dict(report.status_counts),
            "generation_attempts": report.generation_attempts,
            "duplicate_attempts": report.duplicate_attempts,
            "infrastructure_failures": report.infrastructure_failures,
            "agent_session_timeouts": report.agent_session_timeouts,
            "timeout_salvaged_candidates": report.timeout_salvaged_candidates,
            "best_source_sha256": report.best_source_sha256,
            "llm_sessions_used": report.llm_sessions_used,
            "planner_calls": report.planner_calls,
            "correct_partial_nodes": report.correct_partial_nodes,
            "best_partial_node_id": report.best_partial_node_id,
            "best_partial_source_sha256": report.best_partial_source_sha256,
            "best_score_node_id": report.best_score_node_id,
            "best_score_source_sha256": report.best_score_source_sha256,
            "best_overall_score": report.best_overall_score,
            "best_fallback_node_id": report.best_fallback_node_id,
            "best_fallback_source_sha256": report.best_fallback_source_sha256,
            "best_fallback_passed_cases": report.best_fallback_passed_cases,
            "best_fallback_compile_success": report.best_fallback_compile_success,
            "run_budget_seconds": report.run_budget_seconds,
            "formal_drain_seconds": report.formal_drain_seconds,
            "unstarted_candidates": report.unstarted_candidates,
            "unstarted_source_sha256": report.unstarted_source_sha256,
        },
    )


__all__ = [
    "STOP_AGENT_TIMEOUT_LIMIT",
    "STOP_BUDGET",
    "STOP_INFRA_LIMIT",
    "STOP_ROOT_EXHAUSTED",
    "SearchReport",
    "report_to_run_result",
]
