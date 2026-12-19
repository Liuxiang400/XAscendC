"""Agent execution substrate: CLI backends, process, isolation and traces."""
from .base import (
    ROLE_EXECUTOR,
    ROLE_PLANNER,
    SUPPORTED_ROLES,
    AgentBackend,
    BackendCapabilities,
    InvocationRequest,
    InvocationResult,
    LLMBackend,
    result_from_metrics,
)
from .claude_code import ClaudeCodeCliBackend
from .codex import CodexCliBackend
from .isolation import (
    broker,
    isolated_session,
    isolation_configured,
    policy_for,
    wrap_command,
)
from .process import (
    ProcessOutcome,
    invocation_timeout,
    probe_version,
    resolve_binary,
    run_cli_process,
)
from .registry import BackendRegistry, default_registry, register_backend
from .runner import SessionRunner
from .trace import (
    new_metrics,
    parse_claude_stream,
    parse_codex_stream,
    parse_stream,
)

__all__ = [
    "AgentBackend",
    "BackendCapabilities",
    "BackendRegistry",
    "ClaudeCodeCliBackend",
    "CodexCliBackend",
    "InvocationRequest",
    "InvocationResult",
    "LLMBackend",
    "ProcessOutcome",
    "ROLE_EXECUTOR",
    "ROLE_PLANNER",
    "SUPPORTED_ROLES",
    "SessionRunner",
    "broker",
    "default_registry",
    "invocation_timeout",
    "isolated_session",
    "isolation_configured",
    "new_metrics",
    "parse_claude_stream",
    "parse_codex_stream",
    "parse_stream",
    "policy_for",
    "probe_version",
    "register_backend",
    "resolve_binary",
    "result_from_metrics",
    "run_cli_process",
    "wrap_command",
]
