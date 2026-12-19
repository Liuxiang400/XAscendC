"""Terminal conditions for the MCTS search.

The task-wide wall-clock deadline and formal-evaluation continuation are owned
by :class:`control_plane.run_budget.RunBudget`, not this policy.  This module
only evaluates completion and tree-exhaustion signals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


STOP_TARGET_REACHED = "target_reached"
STOP_WALL_TIME = "wall_time_budget"

BUDGET_STOP_REASONS = frozenset({STOP_WALL_TIME})


@dataclass(frozen=True)
class TerminationSnapshot:
    """Everything the policy may look at; no tree internals."""

    iteration: int
    elapsed_seconds: float
    generated_candidates: int
    best_speedup: Optional[float]
    llm_sessions_used: int = 0


@dataclass(frozen=True)
class TerminationPolicy:
    """Pure target check.  Wall time is checked by RunBudget."""

    target_speedup: float = 0.0

    def check(self, snapshot: TerminationSnapshot) -> Optional[str]:
        if (
            self.target_speedup > 0
            and snapshot.best_speedup is not None
            and snapshot.best_speedup >= self.target_speedup
        ):
            return STOP_TARGET_REACHED
        return None
