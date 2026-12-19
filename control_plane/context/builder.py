"""Context builder aggregating role, phase, task, parent, plan, feedback and capabilities."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Sequence

from substrate.session import AgentSessionContext


@dataclass
class ContextBuilder:
    """Assembles prompt and runtime parameters into a concrete AgentSessionContext."""

    task_name: str
    timeout_seconds: float = 1800.0
    child_env: Mapping[str, str] = field(default_factory=dict)

    def build_programmer_context(
        self,
        *,
        workspace: Path,
        prompt: str,
        allowed_tools: Sequence[str],
        mcp_servers_path: Optional[Path] = None,
        settings_path: Optional[Path] = None,
        timeout_seconds: Optional[float] = None,
        files_manifest: Optional[Mapping[str, str]] = None,
        deadline_monotonic: Optional[float] = None,
        trace_name: str = "agent.jsonl",
        stderr_name: str = "agent.stderr.log",
    ) -> AgentSessionContext:
        workspace = Path(workspace)
        trace_dir = workspace / "traces"
        trace_dir.mkdir(parents=True, exist_ok=True)

        return AgentSessionContext(
            prompt=prompt,
            working_dir=workspace,
            allowed_tools=list(allowed_tools),
            mcp_servers_path=mcp_servers_path,
            settings_path=settings_path,
            child_env=dict(self.child_env),
            timeout_seconds=timeout_seconds if timeout_seconds is not None else self.timeout_seconds,
            ephemeral=True,
            trace_path=trace_dir / trace_name,
            stderr_path=trace_dir / stderr_name,
            files_manifest=dict(files_manifest or {}),
            deadline_monotonic=deadline_monotonic,
        )

    def build_planner_context(
        self,
        *,
        workspace: Path,
        prompt: str,
        allowed_tools: Sequence[str] = ("Read", "Glob", "Grep"),
        timeout_seconds: Optional[float] = None,
        files_manifest: Optional[Mapping[str, str]] = None,
        deadline_monotonic: Optional[float] = None,
    ) -> AgentSessionContext:
        workspace = Path(workspace)
        trace_dir = workspace / "traces"
        trace_dir.mkdir(parents=True, exist_ok=True)

        mcp_path = workspace / "mcp.json"
        if not mcp_path.exists():
            mcp_path.write_text(json.dumps({}), encoding="utf-8")

        settings_path = workspace / "settings.json"
        if not settings_path.exists():
            settings_path.write_text(
                json.dumps({
                    "permissions": {"deny": ["WebFetch", "WebSearch"]},
                    "mcpServers": {},
                }),
                encoding="utf-8",
            )

        return AgentSessionContext(
            prompt=prompt,
            working_dir=workspace,
            allowed_tools=list(allowed_tools),
            mcp_servers_path=mcp_path,
            settings_path=settings_path,
            child_env=dict(self.child_env),
            timeout_seconds=timeout_seconds if timeout_seconds is not None else self.timeout_seconds,
            ephemeral=True,
            trace_path=trace_dir / "planner.jsonl",
            stderr_path=trace_dir / "planner.stderr.log",
            files_manifest=dict(files_manifest or {}),
            deadline_monotonic=deadline_monotonic,
        )
