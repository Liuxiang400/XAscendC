"""Agent-session contracts: one harness invocation (not one whole run)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Mapping, Optional


@dataclass(frozen=True)
class AgentSessionContext:
    """Harness-neutral description of an agent session's working environment."""
    prompt: str
    working_dir: Path
    allowed_tools: List[str] = field(default_factory=list)
    mcp_servers_path: Optional[Path] = None
    settings_path: Optional[Path] = None
    child_env: Mapping[str, str] = field(default_factory=dict)
    timeout_seconds: float = 1800.0
    ephemeral: bool = True
    trace_path: Optional[Path] = None
    stderr_path: Optional[Path] = None
    files_manifest: Mapping[str, str] = field(default_factory=dict)
    response_schema: Optional[Mapping[str, Any]] = None
    # Optional whole-candidate monotonic deadline.
    deadline_monotonic: Optional[float] = None


@dataclass(frozen=True)
class AgentSessionRequest:
    """Request to invoke an LLM agent role via a backend."""
    role: str
    session_id: str
    context: AgentSessionContext
    effort: Optional[str] = None
    model: Optional[str] = None
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentSessionResult:
    """Result of an invoked agent session."""
    completed: bool
    timed_out: bool = False
    returncode: int = 0
    final_message: str = ""
    stdout: str = ""
    stderr: str = ""
    trace_path: Optional[Path] = None
    token_usage: Mapping[str, Any] = field(default_factory=dict)
    error_class: str = ""
    infrastructure: bool = False
    stop_reason: str = ""
    provider_metrics: Mapping[str, Any] = field(default_factory=dict)
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.completed and not self.timed_out and self.returncode == 0
