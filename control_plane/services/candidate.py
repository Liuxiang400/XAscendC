"""Candidate generation service.

Owns one complete candidate turn: workspace provisioning, single-turn harness
invocation, source capture and delivery metadata.  The controller submits a
``CandidateRequest`` and receives one ``CandidateOutput``; it never drives a
backend or a workspace directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field, is_dataclass, replace
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from cannbench_adapter.fsutil import atomic_write_json, read_json
from cannbench_adapter.trials import session_record
from substrate.session import (
    AgentSessionRequest,
    AgentSessionResult,
)
from control_plane.contracts.candidate import CandidateOutput, CandidateRequest
from control_plane.context.builder import ContextBuilder
from control_plane.context.candidate_prompts import (
    build_candidate_prompt,
    extract_summary_section,
    summarize_submission_layout,
)
from substrate.registry import BackendRegistry, default_registry
from substrate.runner import SessionRunner
from control_plane.persistence.source_store import SourceStore
from control_plane.services.timeout_salvage import (
    autofill_change_intent,
    has_active_smoke_job,
    try_timeout_salvage,
    write_session_clock,
)

DEFAULT_TIMEOUT_SECONDS = 1800.0

_RETRYABLE_TRANSPORT_MARKERS = (
    "connection reset",
    "connection refused",
    "connection aborted",
    "broken pipe",
    "connection closed",
    "disconnected",
    "disconnect",
    "reconnect",
    "network",
    "service unavailable",
    "temporarily unavailable",
    "unexpected eof",
    "timed out",
    "timeout",
)

PrepareWorkspace = Callable[[CandidateRequest], Path]
ReadSource = Callable[[Path], Optional[bytes]]
PromptBuilder = Callable[[CandidateRequest, str], str]
McpConfigFactory = Callable[[Path, CandidateRequest], Path]
ToolPolicyFactory = Callable[[CandidateRequest], List[str]]


def _status_code(value: Any) -> Optional[int]:
    """Extract an HTTP-like status code from provider-specific diagnostics."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            code = int(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return code if 100 <= code <= 999 else None
    match = re.search(r"\b([1-9]\d{2})\b", str(value))
    return int(match.group(1)) if match else None


def _session_made_active_progress(result: AgentSessionResult) -> bool:
    """Return True if the timed-out agent session showed real model/tool activity (not dead-on-start)."""
    details = result.details if isinstance(result.details, dict) else {}
    tool_calls = details.get("tool_calls")
    if isinstance(tool_calls, (list, tuple)) and len(tool_calls) > 0:
        return True
    metrics = result.provider_metrics if isinstance(result.provider_metrics, dict) else {}
    for key in ("turns", "num_turns", "output_tokens", "tool_calls_count"):
        val = metrics.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            return True
    usage = metrics.get("usage")
    if isinstance(usage, dict):
        out_tok = usage.get("output_tokens") or usage.get("completion_tokens") or 0
        if isinstance(out_tok, (int, float)) and not isinstance(out_tok, bool) and out_tok > 0:
            return True
    trace_path = getattr(result, "trace_path", None)
    if trace_path:
        path = Path(trace_path)
        if path.is_file():
            try:
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        evt = json.loads(stripped)
                    except ValueError:
                        continue
                    if not isinstance(evt, dict):
                        continue
                    etype = str(evt.get("type") or "").lower()
                    role = str(evt.get("role") or "").lower()
                    item = evt.get("item") if isinstance(evt.get("item"), dict) else {}
                    item_type = str(item.get("type") or "").lower()
                    if (
                        role == "assistant"
                        or etype in {"assistant", "tool_use", "turn.completed", "item.completed", "message"}
                        or item_type in {"agent_message", "mcp_tool_call", "command_execution", "reasoning"}
                    ):
                        return True
            except OSError:
                pass
    return False


def _invocation_failure_kind(result: AgentSessionResult) -> str:
    """Classify a failed backend turn without parsing it in the controller."""
    if result.timed_out:
        return (
            "agent_session_timeout"
            if _session_made_active_progress(result)
            else "backend_unresponsive_timeout"
        )

    metrics = result.provider_metrics or {}
    error_kind = str(
        result.error_class or metrics.get("claude_error_type") or ""
    ).strip().lower()
    terminal_reason = str(
        result.stop_reason or metrics.get("terminal_reason") or ""
    ).strip().lower()
    detail = " ".join(
        str(value)
        for value in (
            result.final_message,
            result.error_class,
            result.stop_reason,
            metrics.get("claude_result"),
        )
        if value
    ).lower()

    if error_kind == "max_output_tokens" or (
        "response exceeded" in detail and "output token maximum" in detail
    ):
        return ""

    provider_status = _status_code(metrics.get("claude_api_error_status"))
    if provider_status is None:
        provider_status = _status_code(detail)
    if provider_status is not None and 500 <= provider_status <= 599:
        return "api_5xx"

    if error_kind in {
        "connection_error",
        "network_error",
        "transport_error",
        "reconnect",
    }:
        return "transport_error"
    if terminal_reason in {
        "connection_error",
        "network_error",
        "transport_error",
        "reconnect",
    }:
        return "transport_error"
    if any(marker in detail for marker in _RETRYABLE_TRANSPORT_MARKERS):
        return "transport_error"

    if terminal_reason == "process_error" or result.returncode not in (0, None):
        return "process_error"

    if not result.completed:
        return "backend_failure"
    return ""


def _read_submission_source(workspace: Path, source_relpath: str) -> Optional[bytes]:
    candidate = Path(workspace) / source_relpath
    return candidate.read_bytes() if candidate.is_file() else None


@dataclass
class CandidateService:
    """One candidate turn: request -> backend session -> source + delivery data."""

    backend_kind: str
    workspace_root: Path
    source_relpath: str
    config: Dict[str, Any] = field(default_factory=dict)
    registry: BackendRegistry = default_registry
    prepare_workspace: Optional[PrepareWorkspace] = None
    read_source: Optional[ReadSource] = None
    prompt_builder: Optional[PromptBuilder] = None
    mcp_config_factory: Optional[McpConfigFactory] = None
    tool_policy_factory: Optional[ToolPolicyFactory] = None
    operator: str = ""
    allowed_tools: List[str] = field(default_factory=lambda: ["Read", "Write", "Edit"])
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    source_store: Optional[SourceStore] = None
    # Optional session clock directory & 4-gate timeout salvage context
    mcp_config_dir: Optional[Path] = None
    salvage_task: Optional[Any] = None
    salvage_profile: Optional[Any] = None
    salvage_device: Any = 0
    salvage_report_root: Optional[Path] = None
    calls: int = 0

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root)
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        agent_cfg = self.config.get("agent") or {}
        ratio = agent_cfg.get("session_soft_wrapup_ratio", 0.80)
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0.4 <= float(ratio) <= 0.9:
            raise ValueError("agent.session_soft_wrapup_ratio must be in [0.4, 0.9]")
        urgent = agent_cfg.get("session_urgent_wrapup_seconds", 240.0)
        if isinstance(urgent, bool) or not isinstance(urgent, (int, float)) or float(urgent) < 0:
            raise ValueError("agent.session_urgent_wrapup_seconds must be >= 0")

    def _soft_wrapup_settings(self) -> tuple[bool, float, float]:
        agent_cfg = self.config.get("agent") or {}
        enabled = bool(agent_cfg.get("soft_wrapup_enabled", True))
        ratio = float(agent_cfg.get("session_soft_wrapup_ratio", 0.80))
        urgent = float(agent_cfg.get("session_urgent_wrapup_seconds", 240.0))
        return enabled, ratio, urgent

    def _write_session_clock(self, workspace: Path, remaining_seconds: float) -> Optional[Path]:
        enabled, ratio, urgent_secs = self._soft_wrapup_settings()
        clock_root = (
            Path(self.mcp_config_dir)
            if self.mcp_config_dir is not None
            else (self.workspace_root.parent / "mcp_configs")
        )
        return write_session_clock(
            workspace,
            remaining_seconds=remaining_seconds,
            enabled=enabled,
            ratio=ratio,
            urgent_seconds=urgent_secs,
            clock_root=clock_root,
        )

    def _has_active_smoke_job(self, workspace: Path) -> bool:
        return has_active_smoke_job(workspace)

    def _try_timeout_salvage(
        self,
        workspace: Path,
        request: CandidateRequest,
        result: AgentSessionResult,
        *,
        budget_exhausted: bool,
    ) -> Optional[CandidateOutput]:
        return try_timeout_salvage(
            workspace=workspace,
            request=request,
            result=result,
            budget_exhausted=budget_exhausted,
            read_source_fn=self._read,
            source_store=self.source_store,
            salvage_task=self.salvage_task,
            salvage_profile=self.salvage_profile,
            salvage_device=self.salvage_device,
            salvage_report_root=self.salvage_report_root,
        )

    def _prepare(self, request: CandidateRequest) -> Path:
        if self.prepare_workspace is not None:
            return Path(self.prepare_workspace(request))
        workspace = self.workspace_root / f"candidate-{self.calls:04d}"
        workspace.mkdir(parents=True, exist_ok=True)
        return workspace

    def _read(self, workspace: Path) -> Optional[bytes]:
        if self.read_source is not None:
            return self.read_source(workspace)
        return _read_submission_source(workspace, self.source_relpath)

    def _mcp_config(self, workspace: Path) -> Path:
        mcp_config = workspace / "mcp.json"
        if not mcp_config.exists():
            mcp_config.write_text(json.dumps({}), encoding="utf-8")
        return mcp_config

    def _settings(self, workspace: Path) -> Path:
        settings = workspace / "settings.json"
        if not settings.exists():
            settings.write_text(
                json.dumps(
                    {
                        "permissions": {"deny": ["WebFetch", "WebSearch"]},
                        "mcpServers": {},
                    }
                ),
                encoding="utf-8",
            )
        return settings

    def _child_env(self) -> Dict[str, str]:
        env = (self.config.get("agent") or {}).get("env") or {}
        return {str(key): str(value) for key, value in dict(env).items()}

    def generate(self, request: CandidateRequest) -> CandidateOutput:
        self._active_workspace = None
        output = self._generate(request)
        workspace = self._active_workspace
        if workspace is not None:
            sources = getattr(self.prepare_workspace, "sources", None)
            if sources is not None:
                session_record(workspace, sources.root, output)
            output = replace(output, session_id=workspace.name)
        if output.ok and output.source and self.source_store is not None:
            digest = hashlib.sha256(output.source).hexdigest()
            if digest != output.source_sha256:
                raise ValueError("candidate source digest changed after capture")
            if self.source_store.put(output.source) != digest:
                raise ValueError("candidate source store returned a different digest")
        return output

    def _generate(self, request: CandidateRequest) -> CandidateOutput:
        self.calls += 1
        requested_remaining = request.extra.get("remaining_wall_seconds")
        started = time.monotonic()
        budget_deadline = (
            started + float(requested_remaining)
            if requested_remaining is not None
            else None
        )
        deadline = started + min(
            self.timeout_seconds,
            float(requested_remaining)
            if requested_remaining is not None
            else self.timeout_seconds,
        )
        try:
            backend = self.registry.create(self.backend_kind, self.config)
            runner = SessionRunner(backend)
            workspace = self._prepare(request)
            self._active_workspace = workspace
            trace_dir = workspace / "traces"
            trace_dir.mkdir(parents=True, exist_ok=True)
            initial_remaining = max(0.0, deadline - time.monotonic())
            clock_path = self._write_session_clock(workspace, initial_remaining)
            mcp_request = (
                replace(request, extra={**dict(request.extra), "session_clock_path": str(clock_path)})
                if clock_path is not None
                else request
            )
            mcp_servers = (
                self.mcp_config_factory(workspace, mcp_request)
                if self.mcp_config_factory is not None
                else self._mcp_config(workspace)
            )
            settings_path = self._settings(workspace)
        except Exception as exc:
            return CandidateOutput(
                error=f"backend/session or feedback-tool setup failed: {exc}",
                infrastructure=True,
                failure_kind="backend_setup",
            )

        builder = ContextBuilder(
            task_name=self.operator,
            timeout_seconds=self.timeout_seconds,
            child_env=self._child_env(),
        )
        tools = list(
            self.tool_policy_factory(request)
            if self.tool_policy_factory is not None
            else self.allowed_tools
        )
        prompt_request = request
        extra = request.extra if isinstance(getattr(request, "extra", None), Mapping) else {}
        if not extra.get("submission_summary"):
            inputs = read_json(workspace / "candidate_inputs.json")
            submission_summary = (
                str(inputs.get("submission_summary") or "").strip()
                if isinstance(inputs, Mapping)
                else ""
            )
            if not submission_summary:
                submission_summary = summarize_submission_layout(workspace / "submission")
            if submission_summary and is_dataclass(request):
                prompt_request = replace(
                    request,
                    extra={**dict(extra), "submission_summary": submission_summary},
                )
        prompt = (self.prompt_builder or build_candidate_prompt)(prompt_request, self.operator)
        now = time.monotonic()
        remaining = deadline - now
        if remaining <= 0:
            exhausted = budget_deadline is not None and now >= budget_deadline
            return CandidateOutput(
                error="candidate deadline expired before backend invocation",
                infrastructure=not exhausted,
                budget_exhausted=exhausted,
                failure_kind="budget_deadline" if exhausted else "timeout",
            )
        context = builder.build_programmer_context(
            workspace=workspace,
            prompt=prompt,
            allowed_tools=tools,
            mcp_servers_path=mcp_servers,
            settings_path=settings_path,
            timeout_seconds=remaining,
            deadline_monotonic=deadline,
            trace_name="programmer.jsonl",
            stderr_name="programmer.stderr.log",
        )
        try:
            result = runner.run(
                AgentSessionRequest(
                    role="executor",
                    session_id=workspace.name,
                    context=context,
                )
            )
        except Exception as exc:  # backend crash is a void/retryable event
            return CandidateOutput(
                error=f"backend {self.backend_kind} failed: {exc}",
                infrastructure=True,
                failure_kind="backend_exception",
            )
        sources = getattr(self.prepare_workspace, "sources", None)
        if sources is not None:
            path = sources.root.parent / "sessions" / f"{workspace.name}.json"
            record = read_json(path) or {}
            marker = str(result.final_message or "").rfind("SUMMARY:")
            record["agent_claim"] = (
                str(result.final_message)[marker + len("SUMMARY:"):].strip()
                if marker >= 0
                else ""
            )
            atomic_write_json(path, record)
        failure_kind = _invocation_failure_kind(result)
        budget_exhausted = bool(
            result.timed_out
            and budget_deadline is not None
            and time.monotonic() >= budget_deadline
        )
        if result.timed_out or not result.completed:
            detail = result.final_message or f"returncode {result.returncode}"
            if budget_exhausted:
                failure_kind = "budget_deadline"
            if (
                result.timed_out
                and failure_kind == "agent_session_timeout"
                and not budget_exhausted
            ):
                salvaged = self._try_timeout_salvage(
                    workspace, request, result, budget_exhausted=budget_exhausted
                )
                if salvaged is not None:
                    return salvaged
            is_agent_timeout = result.timed_out and failure_kind == "agent_session_timeout"
            return CandidateOutput(
                error=(
                    "agent session timed out after active progress"
                    if is_agent_timeout
                    else (
                        "backend invocation timed out"
                        if result.timed_out
                        else f"backend invocation failed: {detail}"
                    )
                ),
                infrastructure=bool(failure_kind) and not budget_exhausted and not is_agent_timeout,
                budget_exhausted=budget_exhausted,
                failure_kind=failure_kind or "agent_failure",
                timed_out=bool(result.timed_out),
            )
        try:
            source = self._read(workspace)
        except Exception as exc:
            return CandidateOutput(
                error=f"source read failed: {exc}",
                infrastructure=True,
                failure_kind="source_read_error",
            )
        if source is None:
            return CandidateOutput(
                error=f"backend produced no source at {self.source_relpath!r}",
                failure_kind="no_source",
            )
        store = self.source_store or getattr(self.prepare_workspace, "sources", None)
        change_intent = autofill_change_intent(workspace, request, store)
        return CandidateOutput(
            source=source,
            strategy_summary=extract_summary_section(result.final_message or ""),
            change_intent=change_intent,
        )

    def get_state(self) -> dict:
        return {"calls": self.calls}

    def restore_state(self, state: dict) -> None:
        self.calls = int(state.get("calls", 0))


__all__ = ["CandidateService"]
