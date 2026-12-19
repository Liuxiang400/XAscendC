"""Claude Code CLI backend.

Command construction and tool-policy selection for the Claude Code CLI.
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from substrate.base import (
    BackendCapabilities,
    InvocationRequest,
    InvocationResult,
    ROLE_PLANNER,
    result_from_metrics,
)
from substrate.process import invocation_timeout, probe_version, resolve_binary, run_cli_process
from substrate.trace import parse_stream

LABEL = "Claude Code"
ENV_BINARY_NAMES = ("ASCEND_EXP_CLAUDE_BIN", "CANNBENCH_CLAUDE_BIN")
CONFIG_BINARY_KEY = "claude_binary"
FALLBACK_NAME = "claude"

PLANNER_DENIED_TOOLS = {"Bash", "Write", "Edit", "Agent"}


def _select_tools(request: InvocationRequest, agent: Dict[str, Any]) -> List[str]:
    selected_tools = list(dict.fromkeys(request.tool_policy))
    if request.role == ROLE_PLANNER:
        # The unified planner runs one read-only turn; never grant write or
        # delegation tools even when the executor configuration allows them.
        selected_tools = [
            tool for tool in selected_tools if tool not in PLANNER_DENIED_TOOLS
        ]
    elif agent.get("allow_subagents", False) and "Agent" not in selected_tools:
        selected_tools.append("Agent")
    return selected_tools


@dataclass
class ClaudeCodeCliBackend:
    """Claude Code CLI as a replaceable LLM backend."""

    config: Dict[str, Any]
    name: str = "claude_code"

    def resolve_binary(self) -> str:
        return resolve_binary(
            env_names=ENV_BINARY_NAMES,
            configured=self.config["agent"].get(CONFIG_BINARY_KEY),
            fallback_name=FALLBACK_NAME,
            label=LABEL,
        )

    def probe(self) -> BackendCapabilities:
        try:
            binary = self.resolve_binary()
            version = probe_version(binary)
            return BackendCapabilities(
                provider=self.name, binary=binary, version=version, available=True
            )
        except (RuntimeError, FileNotFoundError, OSError, subprocess.SubprocessError):
            return BackendCapabilities(provider=self.name, available=False)

    def _command(self, request: InvocationRequest, binary: str, tools: str) -> List[str]:
        agent = self.config["agent"]
        command = [
            binary,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--permission-mode",
            agent["permission_mode"],
            "--tools",
            tools,
            "--allowedTools",
            tools,
            "--strict-mcp-config",
            "--mcp-config",
            str(request.mcp_servers),
            "--settings",
            str(request.settings_path),
        ]
        if request.role == ROLE_PLANNER:
            command += ["--disallowedTools", "Agent,Bash,Write,Edit"]
            command.append("--no-session-persistence")
        elif not agent.get("allow_subagents", False):
            command += ["--disallowedTools", "Agent"]
        if request.role != ROLE_PLANNER and not agent.get("session_persistence", True):
            command.append("--no-session-persistence")
        if agent.get("model"):
            command += ["--model", str(agent["model"])]
        if agent.get("effort"):
            command += ["--effort", str(agent["effort"])]
        return command

    def invoke(self, request: InvocationRequest) -> InvocationResult:
        if (self.config.get("experiment") or {}).get("isolation_launcher"):
            raise RuntimeError("isolated model execution is currently supported by the Codex backend only")
        agent = self.config["agent"]
        binary = self.resolve_binary()
        environment = os.environ.copy()
        environment.update(dict(request.child_env))
        tools = ",".join(_select_tools(request, agent))
        command = self._command(request, binary, tools)
        started = time.time()
        outcome = run_cli_process(
            command,
            cwd=Path(request.workspace),
            environment=environment,
            stdin_text=request.prompt,
            timeout_seconds=invocation_timeout(agent.get("session_timeout_seconds"), request.deadline_monotonic),
            trace_path=Path(request.trace_path),
            stderr_path=Path(request.stderr_path),
        )
        metrics = parse_stream(Path(request.trace_path), backend=self.name)
        if outcome.returncode not in (0, None) and not metrics.get("claude_is_error"):
            metrics["claude_is_error"] = True
            metrics["claude_result"] = f"{self.name} exited with code {outcome.returncode}"
            metrics["terminal_reason"] = "process_error"
        return result_from_metrics(
            self.name,
            outcome.returncode,
            outcome.timed_out,
            metrics,
            started=started,
            trace_path=request.trace_path,
            stderr_path=request.stderr_path,
        )
