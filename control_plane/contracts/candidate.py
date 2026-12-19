"""Candidate schemas exchanged between the Controller and the Programmer.

The Programmer never sees UCT scores, visit counts or rewards of other nodes;
it only receives the generation mode, the immutable parent snapshot reference
and controller-curated feedback / Search Memory excerpts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional


INITIAL = "initial"
DEBUG = "debug"
OPTIMIZE = "optimize"

GENERATION_MODES = frozenset({INITIAL, DEBUG, OPTIMIZE})


@dataclass(frozen=True)
class CandidateRequest:
    """Everything the Programmer is allowed to see for one expansion."""

    generation_mode: str
    parent_node_id: str
    parent_status: str
    parent_source_ref: str = ""
    feedback: str = ""
    memory_excerpt: str = ""
    # Full recall payload (records, budget, audit, text hash) computed once by
    # the controller; ``None`` means a legacy caller did not supply one, while
    # an empty mapping is an authoritative empty recall.
    memory_recall: Optional[Mapping[str, Any]] = None
    attempt_index: int = 0
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.generation_mode not in GENERATION_MODES:
            raise ValueError(
                f"unknown generation mode: {self.generation_mode!r}"
            )


@dataclass(frozen=True)
class CandidateOutput:
    """Programmer response.

    A response without ``source`` is not an evaluator candidate.  The
    ``infrastructure`` bit is reserved for failures in the backend/session
    layer (for example a timeout or a service/process failure); the
    Controller records those as void/retryable events instead of turning them
    into scored search nodes.  Ordinary agent failures such as completing a
    turn without writing a source remain generation failures so the parent
    can receive repair feedback.
    """

    source: Optional[bytes] = None
    strategy_summary: str = ""
    error: str = ""
    infrastructure: bool = False
    # The task-wide deadline stopped this session.  It is a normal budget stop,
    # not a backend/infrastructure failure.
    budget_exhausted: bool = False
    # Controller-facing delivery metadata read from change_intent.json after
    # the turn: declared deviations, per-step self-assessment and the plan
    # binding.  Advisory only; the controller performs its own static check.
    change_intent: Mapping[str, Any] = field(default_factory=dict)
    # Stable diagnostic category for event logs and retry accounting.  This
    # deliberately remains separate from the human-readable error string.
    failure_kind: str = ""
    session_id: str = ""
    timed_out: bool = False
    salvaged_from_timeout: bool = False

    @property
    def ok(self) -> bool:
        return self.source is not None

    @property
    def source_sha256(self) -> str:
        if self.source is None:
            return ""
        return hashlib.sha256(self.source).hexdigest()


@dataclass(frozen=True)
class CandidateSubmission:
    """Immutable submission handed to the deterministic Evaluator."""

    source_sha256: str
    source: bytes
    generation_mode: str
    parent_node_id: str
    strategy_summary: str = ""
    parent_source_sha256: str = ""


__all__ = [
    "CandidateOutput",
    "CandidateRequest",
    "CandidateSubmission",
    "DEBUG",
    "GENERATION_MODES",
    "INITIAL",
    "OPTIMIZE",
]
