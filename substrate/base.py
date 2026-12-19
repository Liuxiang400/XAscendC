"""Provider-neutral backend protocol and schemas.

Agent role (Programmer / Planner) and LLM backend are separate layers: the
controller talks to roles, roles talk to backends through this protocol.  Adding a new backend only requires implementing ``LLMBackend``
and registering a factory; controller, MCTS loop and Programmer stay
untouched.

``InvocationResult`` is the only surface that reaches the controller.
Provider-specific detail (``claude_*`` metric keys etc.) stays in the raw
trace and in ``provider_metrics`` for the linear aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, runtime_checkable


ROLE_EXECUTOR = "executor"
# The unified planner owns initial architecture planning and optimization
# planning; it runs one read-only turn per planning batch.
ROLE_PLANNER = "planner"
SUPPORTED_ROLES = frozenset({ROLE_EXECUTOR, ROLE_PLANNER})


@dataclass(frozen=True)
class BackendCapabilities:
    """What ``probe()`` reports before any invocation."""

    provider: str
    binary: str = ""
    version: str = ""
    available: bool = False
    supports_mcp: bool = True
    supports_streaming_trace: bool = True


@dataclass(frozen=True)
class InvocationRequest:
    """Everything one backend turn needs.  No search-state leaks in here."""

    role: str
    prompt: str
    workspace: Path
    tool_policy: List[str] = field(default_factory=list)
    mcp_servers: Optional[Path] = None
    timeout_seconds: Optional[float] = None
    sandbox_policy: Optional[str] = None
    ephemeral: Optional[bool] = None
    response_schema: Optional[Mapping[str, Any]] = None
    trace_path: Optional[Path] = None
    stderr_path: Optional[Path] = None
    settings_path: Optional[Path] = None
    child_env: Mapping[str, str] = field(default_factory=dict)
    # Optional whole-candidate monotonic deadline.
    deadline_monotonic: Optional[float] = None


@dataclass(frozen=True)
class InvocationResult:
    """Unified outcome of one backend invocation."""

    status: str  # "completed" | "failed"
    provider: str
    returncode: Optional[int]
    timed_out: bool
    provider_session_id: Optional[str] = None
    final_message: Optional[str] = None
    structured_output: Optional[Mapping[str, Any]] = None
    token_usage: Mapping[str, Any] = field(default_factory=dict)
    tool_calls: int = 0
    stop_reason: Optional[str] = None
    error_kind: Optional[str] = None
    trace_path: Optional[Path] = None
    stderr_path: Optional[Path] = None
    started: float = 0.0
    provider_metrics: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLMBackend(Protocol):
    name: str

    def probe(self) -> BackendCapabilities:
        ...

    def resolve_binary(self) -> str:
        ...

    def invoke(self, request: InvocationRequest) -> InvocationResult:
        ...


def result_from_metrics(
    provider: str,
    returncode: Optional[int],
    timed_out: bool,
    metrics: Mapping[str, Any],
    *,
    started: float,
    trace_path: Optional[Path],
    stderr_path: Optional[Path],
) -> InvocationResult:
    """Build the unified result from a parsed provider metrics block."""
    is_error = bool(metrics.get("claude_is_error"))
    status = "failed" if (timed_out or is_error or returncode not in (0, None)) else "completed"
    return InvocationResult(
        status=status,
        provider=provider,
        returncode=returncode,
        timed_out=timed_out,
        provider_session_id=metrics.get("session_id"),
        final_message=metrics.get("claude_result"),
        token_usage={
            key: metrics.get(key)
            for key in (
                "input_tokens",
                "output_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
                "cost_usd",
            )
        },
        tool_calls=int(metrics.get("tool_calls", 0)),
        stop_reason=metrics.get("claude_stop_reason"),
        error_kind=metrics.get("claude_error_type"),
        trace_path=trace_path,
        stderr_path=stderr_path,
        started=started,
        provider_metrics=dict(metrics),
    )


AgentBackend = LLMBackend
