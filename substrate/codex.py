"""Codex CLI backend.

Command construction, per-session CODEX_HOME preparation and MCP preflight
live here.  Callers reach this backend through :class:`SessionRunner` or the
one-shot :mod:`substrate.agent` adapter.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict

from substrate.base import (
    BackendCapabilities,
    InvocationRequest,
    InvocationResult,
    ROLE_PLANNER,
    result_from_metrics,
)
from substrate.process import invocation_timeout, probe_version, resolve_binary, run_cli_process
from substrate.trace import parse_stream
from substrate.isolation import isolation_configured, isolated_session, wrap_command

LABEL = "Codex"
ENV_BINARY_NAMES = ("ASCEND_EXP_CODEX_BIN", "CANNBENCH_CODEX_BIN")
CONFIG_BINARY_KEY = "codex_binary"
FALLBACK_NAME = "codex"


def _toml_string(value: Any) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def _copy_model_catalog(agent: dict, source_settings: dict, base_home: Path, session_home: Path) -> str | None:
    configured = source_settings.get("model_catalog_json")
    if configured is None:
        return None
    if not isinstance(configured, str) or not configured.strip():
        raise ValueError("model_catalog_json must name a reviewed JSON file inside the base Codex home")
    source = Path(configured).expanduser()
    if not source.is_absolute():
        source = base_home / source
    source = source.resolve(strict=True)
    if not source.is_relative_to(base_home.resolve()) or not source.is_file():
        raise ValueError("model_catalog_json must resolve to a file inside the base Codex home")
    content = source.read_bytes()
    catalog = json.loads(content)
    models = catalog.get("models") if isinstance(catalog, dict) else None
    if not isinstance(models, list) or not models:
        raise ValueError("model_catalog_json must contain a nonempty models array")
    slugs = [model.get("slug") if isinstance(model, dict) else None for model in models]
    if any(not isinstance(slug, str) or not slug.strip() for slug in slugs) or len(set(slugs)) != len(slugs):
        raise ValueError("model_catalog_json models must have unique nonempty slugs")
    if agent.get("model") and agent["model"] not in slugs:
        raise ValueError(f"configured model {agent['model']!r} is missing from model_catalog_json")
    target = session_home / "models.json"
    identity_path = session_home / "model-catalog-identity.json"
    if session_home.is_symlink() or target.is_symlink() or identity_path.is_symlink():
        raise ValueError("session model catalog destinations must not be symlinks")
    target.write_bytes(content)
    target.chmod(0o600)
    identity_path.write_text(json.dumps({
        "source_path": str(source), "sha256": hashlib.sha256(content).hexdigest(),
        "models": slugs,
    }, indent=2) + "\n", encoding="utf-8")
    identity_path.chmod(0o600)
    return f"model_catalog_json = {_toml_string(target.resolve())}"


def _prepare_codex_home(config: Dict[str, Any], mcp_config: Path) -> Path:
    agent = config["agent"]
    configured_home = (
        agent.get("codex_home")
        or os.environ.get("CODEX_HOME")
        or str(Path.home() / ".codex")
    )
    base_home = Path(str(configured_home)).expanduser()
    session_home = (
        (mcp_config.parent / "codex_home")
        if isolation_configured(config)
        else mcp_config.parent.parent / "codex_home" / mcp_config.stem
    )
    session_home.mkdir(parents=True, exist_ok=True)
    target_config = session_home / "config.toml"
    source_config = base_home / "config.toml"
    if source_config.is_file():
        if isolation_configured(config):
            # Provider routing is configuration; history, plugins, extra MCP servers,
            # instructions and permissions are not allowed inputs to a isolated run.
            lines = []
            source_text = source_config.read_text(encoding="utf-8")
            source_settings = tomllib.loads(source_text)
            catalog_line = _copy_model_catalog(agent, source_settings, base_home, session_home)
            if catalog_line:
                lines.append(catalog_line)
            if "web_search" in source_settings:
                web_search = source_settings["web_search"]
                if web_search not in ("disabled", "cached", "live"):
                    raise ValueError("Codex web_search must be disabled, cached, or live")
                lines.append(f"web_search = {_toml_string(web_search)}")
            provider_section = False
            for line in source_text.splitlines():
                if line.strip().startswith("["):
                    provider_section = line.strip().startswith("[model_providers.")
                if provider_section or line.strip().startswith("model_provider ="):
                    lines.append(line)
            target_config.write_text("\n".join(lines) + "\n")
        else:
            shutil.copy2(source_config, target_config)
    else:
        target_config.write_text("", encoding="utf-8")
    if isolation_configured(config):
        auth = base_home / "auth.json"
        if auth.is_file():
            shutil.copy2(auth, session_home / "auth.json")
    payload = json.loads(mcp_config.read_text(encoding="utf-8"))
    servers = payload.get("mcpServers") or {}
    existing = target_config.read_text(encoding="utf-8")
    permission_profile = "" if isolation_configured(config) else str(agent.get("codex_permission_profile") or "").strip()
    if permission_profile and (
        "sandbox_mode =" in existing
        or "[sandbox_workspace_write" in existing
        or "default_permissions =" in existing
    ):
        raise ValueError(
            "codex_permission_profile cannot be combined with sandbox_mode, "
            "sandbox_workspace_write, or default_permissions in the base Codex config"
        )
    if permission_profile:
        target_config.write_text(
            f"default_permissions = {_toml_string(permission_profile)}\n" + existing,
            encoding="utf-8",
        )
    elif "sandbox_mode =" not in existing:
        # Root settings must precede provider/plugin TOML tables.
        target_config.write_text('sandbox_mode = "workspace-write"\n' + existing, encoding="utf-8")
    with target_config.open("a", encoding="utf-8") as stream:
        if permission_profile:
            workspace = mcp_config.parent.resolve()
            stream.write("\n# Least-privilege CANN Bench experiment profile.\n")
            profile_section = f"permissions.{json.dumps(permission_profile)}"
            stream.write(f"\n[{profile_section}]\n")
            stream.write(
                'description = "Write the current submission; read only its task material and toolchain."\n'
            )
            stream.write(f"\n[{profile_section}.filesystem]\n")
            stream.write('":minimal" = "read"\n')
            stream.write(f"{_toml_string(workspace)} = \"read\"\n")
            for read_root in agent.get("codex_read_roots") or ["/usr/local/Ascend"]:
                root = Path(str(read_root)).expanduser()
                if root.exists():
                    stream.write(f"{_toml_string(root.resolve())} = \"read\"\n")
            stream.write(f"\n[{profile_section}.filesystem.\":workspace_roots\"]\n")
            stream.write('"." = "write"\n')
        stream.write("\n# CANN Bench session MCP servers\n")
        for name, server in servers.items():
            section = f"mcp_servers.{json.dumps(str(name))}"
            stream.write(f"\n[{section}]\n")
            stream.write(f"command = {_toml_string(server.get('command', ''))}\n")
            args = [str(value) for value in server.get("args", [])]
            stream.write(f"args = {json.dumps(args, ensure_ascii=False)}\n")
            for key in ("required", "startup_timeout_sec", "tool_timeout_sec", "default_tools_approval_mode"):
                if key not in server:
                    continue
                value = server[key]
                if isinstance(value, bool):
                    rendered = "true" if value else "false"
                elif isinstance(value, (int, float)):
                    rendered = str(value)
                else:
                    rendered = _toml_string(value)
                stream.write(f"{key} = {rendered}\n")
            if "enabled_tools" in server:
                stream.write(f"enabled_tools = {json.dumps([str(value) for value in server['enabled_tools']], ensure_ascii=False)}\n")
            environment = server.get("env") or {}
            if environment:
                stream.write(f"\n[{section}.env]\n")
                for key, value in sorted(environment.items()):
                    stream.write(f"{key} = {_toml_string(value)}\n")
    target_config.chmod(0o600)
    return session_home


def _codex_command(
    config: Dict[str, Any],
    binary: str,
    workspace: Path,
    *,
    role: str = "executor",
) -> list:
    agent = config["agent"]
    command = [
        binary,
        "exec",
        "--json",
        "--skip-git-repo-check",
        "--cd",
        str(workspace),
    ]
    if isolation_configured(config):
        # Outer OS wrapper enforces read boundaries even for agent subprocesses.
        command += ["--sandbox", "danger-full-access"]
    elif agent.get("codex_permission_profile"):
        # default_permissions in the per-session config selects the isolated
        # beta permission profile; codex exec has no --ask-for-approval flag.
        pass
    elif role == ROLE_PLANNER:
        # The unified planner is a read-only planning turn: its workspace is
        # controller-materialized input, never a place to edit or build.
        command += ["--sandbox", "read-only"]
    elif agent.get("codex_dangerously_bypass", False):
        command.append("--dangerously-bypass-approvals-and-sandbox")
    elif agent.get("codex_approve_for_me", True):
        command.append("--approve-for-me")
    else:
        command += ["--sandbox", str(agent.get("codex_sandbox", "workspace-write"))]
    if agent.get("model"):
        command += ["--model", str(agent["model"])]
    if agent.get("allow_subagents") is False:
        # CLI defaults can enable collaboration even with a clean CODEX_HOME.
        # Enforce the configured boundary at runtime, rather than in prose.
        command += ["--config", "features.multi_agent=false",
                    "--config", "features.multi_agent_v2=false"]
    if agent.get("effort") and not agent.get("disable_thinking", False):
        command += ["--config", f"model_reasoning_effort={json.dumps(str(agent['effort']))}"]
    if (
        isolation_configured(config)
        or not agent.get("session_persistence", True)
        or not agent.get("codex_session_persistence", True)
    ):
        command.append("--ephemeral")
    command.append("-")
    return command


def _planner_suffix() -> str:
    return (
        "\n\n## Codex planning turn\nYou are running read-only from the "
        "`submission/` directory. Read the supplied task material, formal "
        "results, profile report, history and current source. Do not edit, "
        "build, run, or benchmark anything. Your final message must be exactly "
        "the JSON object requested by the main prompt.\n"
    )


def _experience_suffix() -> str:
    return (
        "\n\nShared experience retrieval is available through "
        "`mcp__experience__recall_experience(query=...)`. After reading the task "
        "and considering the required operation, call it with your own concise "
        "capability need and relevant hardware/dtype/layout constraints before "
        "finalizing the plan or implementation. Describe the subproblem you "
        "need to solve, not a source operator or a guessed historical node. "
        "Do not paste the whole task, phase or error log. Recall calls share the "
        "session's configured summary budget and call limit. Returned cards include "
        "a concise semantic code skeleton and an inline `Files` list showing exact "
        "archive paths and key symbol line ranges. Read applicability and caveats "
        "first; only when deeper implementation details matter, call "
        "`mcp__experience__read_experience_source(record_id=..., paths=[...])` "
        "passing the exact file paths from the card's `Files` section directly "
        "(do NOT call `paths=[]` first unless `Files` is missing; fallback "
        "manifest-only `paths=[]` does not consume source quota). Use page=0 and "
        "one path for a bounded page of a large file, or omit paths for a full "
        "read within the 128000-character per-call limit. Use only record IDs "
        "returned by recall; source reads follow the session's configured per-channel "
        "or shared call limits. Follow kernel, host, launch and build dependencies; "
        "selected files are not a complete implementation. Repeated source reads "
        "point to the first workspace result instead of replaying source. Check "
        "applicability to this operator, dtype, layout and current source. "
        "Historical case IDs and scores belong to their source operator; transfer "
        "applicability remains unverified. Agent descriptions are claims; only "
        "controller-provided formal evaluator results prove correctness/performance. "
        "Archived sources are historical implementations with their stated evidence. "
        "The persisted task/experience_recall.json contains the same tool response; "
        "inspect specific fields only when needed instead of printing the entire "
        "JSON again. Do not retrieve raw traces."
    )


def _executor_suffix(has_mcp_tools: bool) -> str:
    working_directory = (
        "\n\n## Codex working directory\nYou are running from the `submission/` "
        "directory. Edit files in the current directory. Task material is at "
        "`../task/` and `../TASK.md`; do not create files outside this workspace.\n"
    )
    if has_mcp_tools:
        return working_directory + (
            "\n## Codex execution contract\nThis is a controller-evaluated "
            "implementation turn: implement the assigned plan and make a concrete "
            "source change. Use only the exposed feedback tools for device checks "
            "- compile_check, smoke_evaluate, smoke_result, cancel_smoke, probe_perf when "
            "enabled, and check_candidate before finishing. Do not finish with a "
            "running smoke job, and do not claim validation of source edited "
            "after the reported check. Cancel an active smoke through cancel_smoke(job_id) "
            "and require cleanup_complete=true before another device check; never shell-kill "
            "a service or worker PID. Avoid repetitive directory listings or re-running "
            "smoke on unchanged source. If any MCP tool response includes "
            "`session_wrapup_warning`, immediately stop new exploration, perform only "
            "minimal wrap-up (update change_intent.json and check_candidate), and end "
            "with SUMMARY: before the session deadline.\n"
        )
    return working_directory + (
        "\n## Codex execution contract\nThis is a controller-evaluated MCTS "
        "implementation turn. No evaluator or feedback MCP tool is exposed, so "
        "do not search for or call one. Do not build, run, profile, or benchmark. "
        "Implement the assigned plan in the current directory and finish with a "
        "concise summary; the controller evaluates it afterward.\n"
    )


def _feedback_direct_tool_overrides(codex_home: Path, servers: dict) -> list[str]:
    """Keep long feedback calls outside code-mode's model-visible exec/wait loop."""
    if "cannbench_feedback" not in servers:
        return []
    settings = tomllib.loads((codex_home / "config.toml").read_text(encoding="utf-8"))
    code_mode = (settings.get("features") or {}).get("code_mode", {})
    overrides = []
    if isinstance(code_mode, bool):
        # Converting the legacy boolean feature to its structured form must
        # preserve the user's explicit enabled/disabled setting.
        overrides += ["--config", f"features.code_mode.enabled={str(code_mode).lower()}"]
        namespaces = []
    else:
        namespaces = code_mode.get("direct_only_tool_namespaces") or []
    if not isinstance(namespaces, list) or any(not isinstance(n, str) for n in namespaces):
        raise ValueError("features.code_mode.direct_only_tool_namespaces must be a string array")
    namespaces = list(dict.fromkeys([*namespaces, "mcp__cannbench_feedback"]))
    return overrides + [
        "--config", "features.code_mode.direct_only_tool_namespaces=" + json.dumps(namespaces),
    ]


def _require_final_response(metrics: dict, final_path: Path) -> None:
    """Require a nonempty CLI last-message artifact; JSONL may include status text."""
    final = final_path.read_text(encoding="utf-8") if final_path.is_file() else ""
    if final.strip():
        metrics["claude_result"] = final
    else:
        metrics["claude_is_error"] = True
        metrics["claude_error_type"] = "missing_final_response"
        metrics["terminal_reason"] = "missing_final_response"
        metrics["claude_result"] = "Codex exited without a final response"


@dataclass
class CodexCliBackend:
    """Codex CLI as a replaceable LLM backend."""

    config: Dict[str, Any]
    name: str = "codex"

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

    def invoke(self, request: InvocationRequest) -> InvocationResult:
        with isolated_session(self.config, Path(request.workspace), request.mcp_servers,
                              deadline_monotonic=request.deadline_monotonic) as (mcp, private):
            return self._invoke(replace(request, mcp_servers=mcp), private)

    def _invoke(self, request: InvocationRequest, private=None) -> InvocationResult:
        agent = self.config["agent"]
        binary = self.resolve_binary()
        workspace = Path(request.workspace)
        mcp_config = Path(request.mcp_servers)
        environment = os.environ.copy()
        environment.update(dict(request.child_env))
        # Codex workspace-write expects project metadata dirs before it builds
        # its bubblewrap mount table; pre-create both possible project roots.
        for root in (workspace, workspace / "submission"):
            for name in (".agents", ".codex", ".git"):
                metadata_dir = root / name
                metadata_dir.mkdir(parents=True, exist_ok=True)
                metadata_dir.chmod(0o755)
        codex_home = _prepare_codex_home(self.config, mcp_config)
        environment["CODEX_HOME"] = str(codex_home)
        catalog_identity = codex_home / "model-catalog-identity.json"
        # Preserve each invocation's actual static model metadata, including its
        # instruction template, separately from mutable per-session CLI state.
        if isolation_configured(self.config) and catalog_identity.is_file():
            native_settings = tomllib.loads((codex_home / "config.toml").read_text())
            if native_settings.get("model_catalog_json"):
                trace = Path(request.trace_path)
                trace.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(codex_home / "models.json", trace.with_suffix(".model-catalog.json"))
                shutil.copyfile(catalog_identity, trace.with_suffix(".model-catalog-identity.json"))
        # Codex workspace-write cannot mount the controller-created hidden
        # .codex/.agents directories at the workspace root.  Running from the
        # submission root keeps the same safe sandbox while leaving ../task
        # readable and the evaluator MCP workspace path unchanged.
        command = _codex_command(
            self.config,
            binary,
            workspace / "submission",
            role=request.role,
        )
        saved_final_path = Path(request.trace_path).with_suffix(".final.txt").resolve()
        final_path = (private / "final.txt") if private is not None else saved_final_path
        final_path.parent.mkdir(parents=True, exist_ok=True)
        final_path.unlink(missing_ok=True)
        command[-1:-1] = ["--output-last-message", str(final_path)]
        if request.response_schema is not None:
            schema_path = workspace / "response-schema.json"
            schema_path.write_text(json.dumps(dict(request.response_schema), indent=2) + "\n", encoding="utf-8")
            command[-1:-1] = ["--output-schema", str(schema_path.resolve())]
        payload = json.loads(mcp_config.read_text(encoding="utf-8"))
        servers = payload.get("mcpServers") or {}
        command[-1:-1] = _feedback_direct_tool_overrides(codex_home, servers)
        agent_prompt = request.prompt
        if "experience" in servers:
            agent_prompt += _experience_suffix()
        if payload.get("mcpServers") and agent.get("codex_mcp_preflight", True) and not isolation_configured(self.config):
            probe = subprocess.run(
                [binary, "mcp", "list"],
                cwd=str(workspace),
                env=environment,
                text=True,
                capture_output=True,
                timeout=30,
            )
            if probe.returncode != 0:
                detail = (probe.stderr or probe.stdout or "unknown Codex MCP error").strip()
                raise RuntimeError(f"Codex MCP preflight failed: {detail[-1200:]}")
        # The experience-only server grants no device/feedback capabilities.
        has_mcp_tools = any(name.startswith("cannbench_") for name in servers)
        if request.role == ROLE_PLANNER:
            agent_prompt += _planner_suffix()
        else:
            agent_prompt += _executor_suffix(has_mcp_tools)
        command, environment = wrap_command(self.config, workspace, private, command, environment)
        started = time.time()
        outcome = run_cli_process(
            command,
            cwd=workspace,
            environment=environment,
            stdin_text=agent_prompt,
            timeout_seconds=invocation_timeout(agent.get("session_timeout_seconds"), request.deadline_monotonic),
            trace_path=Path(request.trace_path),
            stderr_path=Path(request.stderr_path),
        )
        if final_path.is_file() and final_path != saved_final_path:
            shutil.copyfile(final_path, saved_final_path)
        metrics = parse_stream(Path(request.trace_path), backend=self.name)
        if outcome.returncode not in (0, None) and not metrics.get("claude_is_error"):
            metrics["claude_is_error"] = True
            metrics["claude_result"] = f"{self.name} exited with code {outcome.returncode}"
            metrics["terminal_reason"] = "process_error"
        if not metrics.get("claude_is_error") and not outcome.timed_out:
            _require_final_response(metrics, final_path)
        result = result_from_metrics(
            self.name,
            outcome.returncode,
            outcome.timed_out,
            metrics,
            started=started,
            trace_path=request.trace_path,
            stderr_path=request.stderr_path,
        )
        return result
