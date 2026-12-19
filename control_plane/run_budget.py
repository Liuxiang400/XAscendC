"""Single task budget: start, deadline, phase and the in-flight formal evaluation.

Every training entry owns exactly one :class:`RunBudget`.  The budget starts
when the task actually begins executing, never on supervisor spawn or resume.
The deadline is absolute wall time, so downtime counts and a restart cannot
renew the six-hour window.

Only one exception may cross the deadline: a formal evaluation transaction
that had already started before it.  The transaction is recorded with the
immutable source identity and attempt number; measurement-unknown retries of
the same source stay inside that transaction.  A delivered source that never
started evaluation is not a transaction and gets no extension.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

STATE_FILENAME = "run_budget.json"
SCHEMA_VERSION = 1

PHASE_RUNNING = "running"
PHASE_FORMAL_EVALUATION = "formal_evaluation"
PHASE_STOPPING = "stopping"
PHASE_FINISHED = "finished"

STARTABLE_KINDS = frozenset(
    {
        "generation",
        "planning",
        "profile",
        "smoke",
        "probe",
        "research",
        "memory",
        "formal_evaluation",
    }
)


class BudgetExpired(RuntimeError):
    """Raised when work is requested after the task deadline."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _process_identity() -> dict[str, Any]:
    """Best-effort owner identity for crash diagnosis; never load-bearing."""
    identity: dict[str, Any] = {"pid": os.getpid()}
    try:
        fields = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()
        identity["birth"] = fields[19]
    except (OSError, ValueError, IndexError):
        pass
    return identity


@dataclass
class RunBudget:
    """One immutable deadline plus the only allowed post-deadline transaction."""

    run_id: str
    budget_seconds: float
    started_at: float
    deadline: Optional[float]
    phase: str = PHASE_RUNNING
    active_formal_transaction: Optional[dict[str, Any]] = None
    last_formal_transaction: Optional[dict[str, Any]] = None
    stop_reason: str = ""
    state_path: Optional[Path] = None
    clock: Callable[[], float] = field(default=time.time, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.phase not in (
            PHASE_RUNNING,
            PHASE_FORMAL_EVALUATION,
            PHASE_STOPPING,
            PHASE_FINISHED,
        ):
            raise ValueError(f"unsupported run-budget phase {self.phase!r}")

    @classmethod
    def load_or_create(
        cls,
        *,
        run_dir: Path,
        run_id: str,
        budget_seconds: float,
        clock: Callable[[], float] = time.time,
    ) -> "RunBudget":
        run_dir = Path(run_dir)
        state_path = run_dir / STATE_FILENAME
        if state_path.is_file():
            try:
                payload = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"run budget state is unreadable: {state_path}") from exc
            budget = cls.from_dict(payload, state_path=state_path, clock=clock)
            if budget.run_id != run_id:
                raise ValueError(
                    "run budget identity differs from the run directory; "
                    "use the original run directory"
                )
            if float(budget.budget_seconds) != float(budget_seconds):
                raise ValueError(
                    "cannot change run_budget_seconds while resuming an existing run"
                )
            return budget
        started = float(clock())
        deadline = started + float(budget_seconds) if float(budget_seconds) > 0 else None
        budget = cls(
            run_id=run_id,
            budget_seconds=float(budget_seconds),
            started_at=started,
            deadline=deadline,
            state_path=state_path,
            clock=clock,
        )
        budget.write()
        return budget

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        state_path: Optional[Path] = None,
        clock: Callable[[], float] = time.time,
    ) -> "RunBudget":
        if int(payload.get("schema_version") or 0) != SCHEMA_VERSION:
            raise ValueError(
                "run budget state predates the unified deadline contract; "
                "start a new run directory"
            )
        deadline = payload.get("deadline")
        return cls(
            run_id=str(payload.get("run_id") or ""),
            budget_seconds=float(payload.get("budget_seconds") or 0.0),
            started_at=float(payload.get("started_at") or 0.0),
            deadline=float(deadline) if deadline is not None else None,
            phase=str(payload.get("phase") or PHASE_RUNNING),
            active_formal_transaction=(
                dict(payload["active_formal_transaction"])
                if isinstance(payload.get("active_formal_transaction"), Mapping)
                else None
            ),
            last_formal_transaction=(
                dict(payload["last_formal_transaction"])
                if isinstance(payload.get("last_formal_transaction"), Mapping)
                else None
            ),
            stop_reason=str(payload.get("stop_reason") or ""),
            state_path=state_path,
            clock=clock,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "budget_seconds": float(self.budget_seconds),
            "started_at": float(self.started_at),
            "started_at_utc": _utc_from_epoch(self.started_at),
            "deadline": float(self.deadline) if self.deadline is not None else None,
            "deadline_utc": _utc_from_epoch(self.deadline),
            "phase": self.phase,
            "active_formal_transaction": (
                dict(self.active_formal_transaction)
                if self.active_formal_transaction is not None
                else None
            ),
            "last_formal_transaction": (
                dict(self.last_formal_transaction)
                if self.last_formal_transaction is not None
                else None
            ),
            "stop_reason": self.stop_reason,
            "updated_at": _utc_now(),
        }

    def write(self) -> None:
        if self.state_path is not None:
            _atomic_write_json(self.state_path, self.to_dict())

    def remaining_seconds(self) -> Optional[float]:
        if self.deadline is None:
            return None
        return max(0.0, float(self.deadline) - float(self.clock()))

    def expired(self) -> bool:
        return self.deadline is not None and float(self.clock()) >= float(self.deadline)

    def elapsed_seconds(self) -> float:
        return max(0.0, float(self.clock()) - float(self.started_at))

    def can_start_work(self, kind: str) -> bool:
        """Whether new work of ``kind`` may start now.

        The only post-deadline admission is continuing an already started
        formal evaluation transaction; new sources are rejected even for
        ``formal_evaluation``.
        """
        if kind not in STARTABLE_KINDS:
            raise ValueError(f"unsupported work kind {kind!r}")
        if self.stop_reason or self.phase in (PHASE_STOPPING, PHASE_FINISHED):
            return False
        if not self.expired():
            return True
        if kind == "formal_evaluation" and self._started_transaction() is not None:
            return True
        return False

    def require_start_work(self, kind: str) -> None:
        if not self.can_start_work(kind):
            raise BudgetExpired(
                f"task budget expired before starting {kind} "
                f"(deadline={_utc_from_epoch(self.deadline)})"
            )

    def _started_transaction(self) -> Optional[dict[str, Any]]:
        transaction = self.active_formal_transaction
        if isinstance(transaction, Mapping) and transaction.get("started") is True:
            return dict(transaction)
        return None

    def has_started_formal_transaction(self) -> bool:
        return self._started_transaction() is not None

    def begin_formal_transaction(
        self,
        *,
        source_sha256: str,
        attempt: int,
        result_path: str = "",
        timeout_seconds: float = 0.0,
    ) -> dict[str, Any]:
        """Register the evaluation request; ``started`` remains false until
        :meth:`mark_formal_transaction_started` records the service start."""
        if not source_sha256:
            raise ValueError("formal evaluation requires an immutable source identity")
        active = self.active_formal_transaction
        if isinstance(active, Mapping):
            if active.get("source_sha256") != source_sha256:
                raise ValueError(
                    "a formal evaluation transaction is already open for a different source"
                )
            updated = dict(active)
            requested_attempt = int(attempt)
            current_attempt = int(updated.get("attempt") or 0)
            updated["attempt"] = max(current_attempt, requested_attempt)
            if requested_attempt > current_attempt:
                # A genuinely new normal retry gets a fresh attempt deadline.
                # The transaction's first-start identity survives between
                # attempts; only the new attempt's execution clock is empty.
                updated["attempt_started_at"] = None
                updated["attempt_deadline"] = None
            if timeout_seconds > 0:
                updated["attempt_timeout_seconds"] = float(timeout_seconds)
            if result_path:
                updated["result_path"] = str(result_path)
            self.active_formal_transaction = updated
            self.phase = PHASE_FORMAL_EVALUATION
            self.write()
            return dict(updated)
        if not self.can_start_work("formal_evaluation"):
            raise BudgetExpired(
                "task budget expired before the formal evaluation transaction started"
            )
        transaction = {
            "source_sha256": str(source_sha256),
            "attempt": int(attempt),
            "requested_at": float(self.clock()),
            "started": False,
            "started_at": None,
            "attempt_started_at": None,
            "attempt_deadline": None,
            "attempt_timeout_seconds": float(timeout_seconds or 0.0),
            "result_path": str(result_path or ""),
            "status": "",
            "owner": _process_identity(),
        }
        self.active_formal_transaction = transaction
        self.phase = PHASE_FORMAL_EVALUATION
        self.write()
        return dict(transaction)

    def mark_formal_transaction_started(self) -> None:
        active = self.active_formal_transaction
        if not isinstance(active, Mapping):
            raise ValueError("no formal evaluation transaction is open")
        if active.get("attempt_started_at") is not None:
            # Resume of the same attempt: the original attempt deadline is
            # authoritative and is never renewed by a new process.
            return
        updated = dict(active)
        now = float(self.clock())
        timeout = float(updated.get("attempt_timeout_seconds") or 0.0)
        if not updated.get("started"):
            self.require_start_work("formal_evaluation")
            updated["started"] = True
            updated["started_at"] = now
        updated["attempt_started_at"] = now
        updated["attempt_deadline"] = now + timeout if timeout > 0 else None
        self.active_formal_transaction = updated
        self.phase = PHASE_FORMAL_EVALUATION
        self.write()

    def formal_attempt_remaining_seconds(self) -> Optional[float]:
        active = self._started_transaction()
        if active is None:
            return None
        deadline = active.get("attempt_deadline")
        if deadline is None:
            return None
        return max(0.0, float(deadline) - float(self.clock()))

    def formal_attempt_expired(self) -> bool:
        remaining = self.formal_attempt_remaining_seconds()
        return remaining is not None and remaining <= 0.0

    def finish_formal_transaction(
        self, status: str = "", result_path: str = ""
    ) -> None:
        active = self.active_formal_transaction
        if isinstance(active, Mapping):
            finished = dict(active)
            finished["status"] = str(status or "")
            if result_path:
                finished["result_path"] = str(result_path)
            finished["finished_at"] = float(self.clock())
            self.last_formal_transaction = finished
        self.active_formal_transaction = None
        self.phase = PHASE_STOPPING if self.expired() else PHASE_RUNNING
        self.write()

    def stop(self, reason: str, *, finished: bool = False) -> None:
        self.stop_reason = str(reason or "stopped")
        self.phase = PHASE_FINISHED if finished else PHASE_STOPPING
        self.write()


def formal_eval_envelope_seconds(
    config: Mapping[str, Any],
    *,
    default_timeout_seconds: float = 1800.0,
    default_measurement_retries: int = 2,
) -> float:
    """Worst-case finite wall time of one normal formal evaluation transaction.

    This is a supervisor scheduling envelope, not additional training time:
    the first attempt plus the configured bounded same-source retries.
    """
    runtime = (config.get("cannbench") or {}).get("runtime") or {}
    timeout = float(
        runtime.get("evaluation_timeout_seconds", default_timeout_seconds)
    )
    if timeout <= 0:
        timeout = float(default_timeout_seconds)
    retries = int(
        (config.get("mcts") or {}).get(
            "max_measurement_retries", default_measurement_retries
        )
    )
    return timeout * (1 + max(0, retries))


def _utc_from_epoch(value: Optional[float]) -> Optional[str]:
    if value is None:
        return None
    return datetime.fromtimestamp(float(value), timezone.utc).isoformat()


__all__ = [
    "BudgetExpired",
    "PHASE_FORMAL_EVALUATION",
    "PHASE_FINISHED",
    "PHASE_RUNNING",
    "PHASE_STOPPING",
    "RunBudget",
    "SCHEMA_VERSION",
    "STATE_FILENAME",
    "formal_eval_envelope_seconds",
]
