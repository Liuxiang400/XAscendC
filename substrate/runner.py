"""Session runner executing agent requests via configured backend."""
from __future__ import annotations

from dataclasses import dataclass

from substrate.base import AgentBackend, InvocationRequest, InvocationResult
from substrate.session import AgentSessionRequest, AgentSessionResult


@dataclass
class SessionRunner:
    """Executes agent turns via an AgentBackend without search-state dependencies."""

    backend: AgentBackend

    def run(self, request: AgentSessionRequest) -> AgentSessionResult:
        ctx = request.context
        invocation = InvocationRequest(
            role=request.role,
            response_schema=ctx.response_schema,
            prompt=ctx.prompt,
            workspace=ctx.working_dir,
            tool_policy=list(ctx.allowed_tools),
            mcp_servers=ctx.mcp_servers_path,
            timeout_seconds=ctx.timeout_seconds,
            ephemeral=ctx.ephemeral,
            trace_path=ctx.trace_path,
            stderr_path=ctx.stderr_path,
            settings_path=ctx.settings_path,
            child_env=dict(ctx.child_env),
            deadline_monotonic=ctx.deadline_monotonic,
        )
        res: InvocationResult = self.backend.invoke(invocation)
        is_infra = bool(res.timed_out or (res.error_kind in ("api_error", "timeout", "process_error")))
        return AgentSessionResult(
            completed=(res.status == "completed"),
            timed_out=res.timed_out,
            returncode=res.returncode if res.returncode is not None else -1,
            final_message=str(res.final_message or ""),
            stdout="",
            stderr="",
            trace_path=res.trace_path,
            token_usage=dict(res.token_usage),
            error_class=str(res.error_kind or ""),
            infrastructure=is_infra,
            stop_reason=str(res.stop_reason or ""),
            provider_metrics=dict(res.provider_metrics),
            details={"tool_calls": res.tool_calls},
        )
