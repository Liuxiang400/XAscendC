"""One-shot agent session adapter over the substrate primitives.

Callers provide the workspace, prompt, MCP/settings files and allowed tools;
this module resolves the configured CLI backend, enforces the optional version
pin, runs one session and returns the aggregate provider metrics.  It contains
no task, evaluation or search semantics.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from substrate import InvocationRequest, default_registry
from substrate.config import agent_backend
from substrate.process import probe_version
from substrate.trace import parse_stream

__all__ = [
    "AgentRun",
    "claude_version",
    "executable_version",
    "infrastructure_failure",
    "parse_stream",
    "require_configured_version",
    "resolve_executables",
    "run_agent",
    "write_settings",
]


@dataclass
class AgentRun:
    python_binary: str
    claude_binary: str
    claude_version: str
    started: float
    timed_out: bool
    returncode: int | None
    metrics: dict[str, Any]
    backend: str = "claude_code"
    agent_binary: str | None = None
    agent_version: str | None = None
    role: str = "executor"


def resolve_executables(config: dict[str, Any]) -> tuple[str, str]:
    agent = config["agent"]
    backend = agent_backend(config)
    python = (
        os.environ.get("ASCEND_EXP_PYTHON")
        or os.environ.get("CANNBENCH_PYTHON")
        or agent.get("python")
        or os.environ.get("ASCENDC_EVAL_PYTHON")
        or shutil.which("python3")
        or shutil.which("python")
    )
    if not python:
        raise RuntimeError("Python executable is unavailable; set ASCEND_EXP_PYTHON")
    python_path = shutil.which(str(python)) or str(python)
    if not os.path.isfile(python_path) or not os.access(python_path, os.X_OK):
        raise RuntimeError(
            f"Python executable is unavailable: {python!r}; set ASCEND_EXP_PYTHON"
        )
    backend_impl = default_registry.create(backend, config)
    return os.path.realpath(python_path), backend_impl.resolve_binary()


def executable_version(executable: str) -> str:
    return probe_version(executable)


def claude_version(claude: str) -> str:
    """Version probe helper for callers that need the raw CLI version."""
    return executable_version(claude)


def require_configured_version(config: dict[str, Any], version_output: str) -> None:
    agent = config["agent"]
    backend = agent_backend(config)
    version_key = "codex_version" if backend == "codex" else "claude_version"
    enforce_key = "enforce_codex_version" if backend == "codex" else "enforce_claude_version"
    expected = agent.get(version_key)
    if not expected or not agent.get(enforce_key, False):
        return
    actual = version_output.split()[0] if version_output else "unknown"
    if actual != str(expected) and os.environ.get("ASCEND_EXP_ALLOW_VERSION_MISMATCH") != "1":
        raise RuntimeError(
            f"{backend} version is {actual}, configured version is {expected}; "
            f"update agent.{version_key}, install that version, or set "
            "ASCEND_EXP_ALLOW_VERSION_MISMATCH=1 for a non-comparable run"
        )


def write_settings(
    config: dict[str, Any],
    root: Path,
    workspace: Path,
    python: str,
    output: Path,
    extra_env: dict[str, str] | None = None,
) -> Path:
    base_path = root / ".claude" / "settings.json"
    settings = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else {}
    if not isinstance(settings, dict):
        raise ValueError(f"settings must be a JSON object: {base_path}")
    agent = config["agent"]
    environment = settings.setdefault("env", {})
    environment.update(extra_env or {})
    if agent.get("disable_thinking", False):
        environment["CLAUDE_CODE_DISABLE_THINKING"] = "1"
        environment["MAX_THINKING_TOKENS"] = "0"
    else:
        environment.pop("CLAUDE_CODE_DISABLE_THINKING", None)
        environment.pop("MAX_THINKING_TOKENS", None)
    if agent.get("allow_subagents", False):
        subagent_model = agent.get("subagent_model") or agent.get("model")
        if subagent_model:
            environment["CLAUDE_CODE_SUBAGENT_MODEL"] = str(subagent_model)
    permissions = settings.setdefault("permissions", {})
    denied = list(permissions.get("deny") or [])
    for rule in ("WebFetch", "WebSearch"):
        if rule not in denied:
            denied.append(rule)
    permissions["deny"] = denied
    if agent.get("workspace_guard", True):
        guard_args = [
            python,
            str(root / "substrate" / "workspace_guard.py"),
            "--workspace",
            str(workspace),
        ]
        command = shlex.join(guard_args)
        settings["hooks"] = {
            "PreToolUse": [
                {
                    "matcher": "Read|Write|Edit|Glob|Grep|Bash",
                    "hooks": [{"type": "command", "command": command, "timeout": 10}],
                }
            ]
        }
    else:
        settings.pop("hooks", None)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    output.chmod(0o600)
    return output


def infrastructure_failure(config: dict[str, Any], timed_out: bool, metrics: dict[str, Any]) -> bool:
    # Timeouts, output-token exhaustion, and other ordinary agent failures are
    # task outcomes. They must not stop an entire batch. Only a terminal API
    # failure is classified here; evaluator/container/device failures are added
    # by the controller after the agent exits.
    del timed_out
    result = str(metrics.get("claude_result") or "").lower()
    output_limit_exhausted = (
        metrics.get("claude_error_type") == "max_output_tokens"
        or ("response exceeded" in result and "output token maximum" in result)
    )
    if output_limit_exhausted:
        return False
    policy = config["infrastructure_failure_policy"]
    return bool(
        metrics.get("terminal_reason") in policy.get("terminal_reasons", [])
        or metrics.get("claude_api_error_status") in policy.get("http_statuses", [])
    )


def run_agent(
    config: dict[str, Any],
    *,
    prompt: str,
    workspace: Path,
    mcp_config: Path,
    settings: Path,
    trace: Path,
    stderr: Path,
    allowed_tools: list[str],
    child_env: dict[str, str] | None = None,
) -> AgentRun:
    backend_name = agent_backend(config)
    python, binary = resolve_executables(config)
    version = executable_version(binary)
    require_configured_version(config, version)
    backend_impl = default_registry.create(backend_name, config)
    request = InvocationRequest(
        role="executor",
        prompt=prompt,
        workspace=workspace,
        tool_policy=list(allowed_tools),
        mcp_servers=mcp_config,
        timeout_seconds=config["agent"].get("session_timeout_seconds"),
        trace_path=trace,
        stderr_path=stderr,
        settings_path=settings,
        child_env=dict(child_env or {}),
    )
    result = backend_impl.invoke(request)
    return AgentRun(
        python_binary=python,
        claude_binary=binary,
        claude_version=version,
        started=result.started,
        timed_out=result.timed_out,
        returncode=result.returncode,
        metrics=result.provider_metrics,
        backend=backend_name,
        agent_binary=binary,
        agent_version=version,
    )
