"""Run contracts: identity, result and termination reasons."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


class StopReason:
    """Standard stop reasons for linear and MCTS runs."""
    TARGET_REACHED = "target_reached"
    BUDGET_EXHAUSTED = "budget_exhausted"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"
    SEARCH_EXHAUSTED = "search_exhausted"
    USER_ABORT = "user_abort"
    MAX_ITERATIONS = "max_iterations"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass(frozen=True)
class RunIdentity:
    """Stable identity for an experiment run."""
    operator: str
    condition: str
    run_id: str
    run_dir: Path
    device: int = 0
    config_hash: str = ""
    task_sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operator": self.operator,
            "condition": self.condition,
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "device": self.device,
            "config_hash": self.config_hash,
            "task_sha256": self.task_sha256,
        }


@dataclass
class RunResult:
    """Final outcome of an experiment run."""
    run_identity: Optional[RunIdentity] = None
    success: bool = False
    stop_reason: str = ""
    best_candidate_id: str = ""
    best_speedup: Optional[float] = None
    iterations: int = 0
    candidate_count: int = 0
    wall_clock_seconds: float = 0.0
    exit_code: int = 0
    infrastructure_failure: bool = False
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_identity": self.run_identity.to_dict() if self.run_identity else None,
            "success": self.success,
            "stop_reason": self.stop_reason,
            "best_candidate_id": self.best_candidate_id,
            "best_speedup": self.best_speedup,
            "iterations": self.iterations,
            "candidate_count": self.candidate_count,
            "wall_clock_seconds": self.wall_clock_seconds,
            "exit_code": self.exit_code,
            "infrastructure_failure": self.infrastructure_failure,
            "details": dict(self.details),
        }
