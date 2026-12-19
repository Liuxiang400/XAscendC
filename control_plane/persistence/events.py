"""Append-only search event log.

Stage 1 keeps an in-memory log with monotonically increasing sequence
numbers; when a path is provided each event is also appended as one JSON
line.  Sequence numbers are the foundation for idempotent replay in the
Stage 2 checkpoint layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import json
import os
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Optional



ITERATION_START = "iteration_start"
CANDIDATE_GENERATED = "candidate_generated"
GENERATION_ERROR = "generation_error"
CANDIDATE_DUPLICATE = "candidate_duplicate"
PLANNING_START = "planning_start"
PLAN_BATCH_READY = "plan_batch_ready"
EVALUATION_COMPLETE = "evaluation_complete"
# A measurement outcome left a generated source not yet evaluated to a final
# verdict; the controller retries the same source before normal selection.
EVALUATION_PENDING = "evaluation_pending"
INFRASTRUCTURE_ERROR = "infrastructure_error"
AGENT_SESSION_TIMEOUT = "agent_session_timeout"
NODE_ATTACHED = "node_attached"
BACKPROPAGATED = "backpropagated"
TERMINAL_MARKED = "terminal_marked"
EXHAUSTED_MARKED = "exhausted_marked"
PRUNING_UPDATED = "pruning_updated"
BEST_UPDATED = "best_updated"
SEARCH_COMPLETE = "search_complete"
SEARCH_ABORTED = "search_aborted"


class EventLog:
    def __init__(
        self,
        path: Optional[Path] = None,
        fsync: bool = False,
        start_sequence: int = 0,
    ) -> None:
        self._events: List[SearchEvent] = []
        self._sequence = start_sequence
        self._fsync = fsync
        self._path = Path(path) if path is not None else None
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def events(self) -> List[SearchEvent]:
        return list(self._events)

    @property
    def next_sequence(self) -> int:
        return self._sequence + 1

    def append(
        self, kind: str, iteration: int, node_id: str = "", **payload
    ) -> SearchEvent:
        self._sequence += 1
        event = SearchEvent(
            kind=kind,
            sequence=self._sequence,
            iteration=iteration,
            node_id=node_id,
            payload=payload,
        )
        self._events.append(event)
        if self._path is not None:
            with self._path.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(event.to_json(), ensure_ascii=False) + "\n"
                )
                if self._fsync:
                    stream.flush()
                    os.fsync(stream.fileno())
        return event

    def of_kind(self, kind: str) -> Iterable[SearchEvent]:
        return [event for event in self._events if event.kind == kind]


@dataclass(frozen=True)
class SearchEvent:
    kind: str
    sequence: int
    iteration: int
    node_id: str = ""
    payload: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> Mapping[str, Any]:
        return {
            "kind": self.kind,
            "sequence": self.sequence,
            "iteration": self.iteration,
            "node_id": self.node_id,
            "payload": dict(self.payload),
        }