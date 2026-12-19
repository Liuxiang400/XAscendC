"""Evaluation result schema.

The Evaluator is the single source of truth for compile/correctness/performance
outcomes.  Engineering statuses map onto the MCTS logical statuses:
everything except SUCCESS is logically FAILED.  INFRASTRUCTURE_ERROR never
becomes a search node and never contributes reward.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional


SUCCESS = "SUCCESS"
CORRECT_PERF_PARTIAL = "CORRECT_PERF_PARTIAL"
GENERATION_ERROR = "GENERATION_ERROR"
STATIC_INVALID = "STATIC_INVALID"
COMPILE_ERROR = "COMPILE_ERROR"
RUNTIME_ERROR = "RUNTIME_ERROR"
INCORRECT = "INCORRECT"
SKIPPED = "SKIPPED"
INFRASTRUCTURE_ERROR = "INFRASTRUCTURE_ERROR"

ENGINEERING_STATUSES = frozenset(
    {
        SUCCESS,
        CORRECT_PERF_PARTIAL,
        GENERATION_ERROR,
        STATIC_INVALID,
        COMPILE_ERROR,
        RUNTIME_ERROR,
        INCORRECT,
        SKIPPED,
    }
)

# Engineering statuses that are not SUCCESS yet are still known-correct: a
# partial candidate passed the official correctness gate but its formal
# performance evidence is incomplete (early stop / timeout).  It is not a
# FAILED status: it never enters the failed-repair path, but it is also never
# treated as a measured SUCCESS and never carries a speedup.
PARTIAL_STATUSES = frozenset({CORRECT_PERF_PARTIAL})

FAILED_STATUSES = frozenset(
    {
        GENERATION_ERROR,
        STATIC_INVALID,
        COMPILE_ERROR,
        RUNTIME_ERROR,
        INCORRECT,
    }
)


def is_failed(status: str) -> bool:
    """Whether an engineering status maps to the MCTS logical FAILED state."""
    return status in FAILED_STATUSES


@dataclass(frozen=True)
class EvaluationResult:
    """Deterministic evaluation outcome for one candidate submission."""

    status: str
    speedup: Optional[float] = None
    message: str = ""
    infrastructure: bool = False
    details: Mapping[str, Any] = field(default_factory=dict)
    # Partial-performance evidence (CORRECT_PERF_PARTIAL only): overall speedup
    # is deliberately absent; these fields carry the observed per-case rows and
    # the reason the run stopped, never a fabricated aggregate.
    performance_status: str = ""
    observed_cases: tuple = ()

    def __post_init__(self) -> None:
        if self.infrastructure:
            object.__setattr__(self, "status", INFRASTRUCTURE_ERROR)
        elif self.status not in ENGINEERING_STATUSES and self.status != INFRASTRUCTURE_ERROR:
            raise ValueError(f"unknown evaluation status: {self.status!r}")
        if self.status == SUCCESS and not (
            self.speedup is not None and self.speedup > 0
        ):
            raise ValueError("SUCCESS evaluation requires positive speedup")
        if self.status == CORRECT_PERF_PARTIAL and self.speedup is not None:
            raise ValueError("CORRECT_PERF_PARTIAL must not carry a speedup")

    @property
    def passed(self) -> bool:
        """Whether the candidate passed the formal correctness+performance gate."""
        return self.status == SUCCESS

    @staticmethod
    def infra_error(message: str, **details: Any) -> "EvaluationResult":
        return EvaluationResult(
            status=INFRASTRUCTURE_ERROR,
            infrastructure=True,
            message=message,
            details=details,
        )


AVAILABLE_PROFILE_STATUSES = frozenset({"collected", "cached", "partial"})


__all__ = [
    "AVAILABLE_PROFILE_STATUSES",
    "COMPILE_ERROR",
    "CORRECT_PERF_PARTIAL",
    "ENGINEERING_STATUSES",
    "EvaluationResult",
    "FAILED_STATUSES",
    "GENERATION_ERROR",
    "INCORRECT",
    "INFRASTRUCTURE_ERROR",
    "PARTIAL_STATUSES",
    "RUNTIME_ERROR",
    "SKIPPED",
    "STATIC_INVALID",
    "SUCCESS",
    "is_failed",
]
