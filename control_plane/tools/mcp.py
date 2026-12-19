"""MCP server configuration generators for agent backends."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
import yaml

from cannbench_adapter.catalog import CannBenchCatalog
from cannbench_adapter.fsutil import atomic_write_json
from control_plane.contracts.candidate import OPTIMIZE
from control_plane.memory.route import (
    EXPERIENCE_MCP_TOOL as EXPERIENCE_MCP_TOOL,
    EXPERIENCE_MCP_TOOLS as EXPERIENCE_MCP_TOOLS,
    EXPERIENCE_SOURCE_MCP_TOOL as EXPERIENCE_SOURCE_MCP_TOOL,
)
from control_plane.tools.capabilities import (
    feedback_mechanisms,
    source_query_enabled,
)

ROOT = Path(__file__).resolve().parents[2]


FEEDBACK_MCP_PREFIX = "mcp__cannbench_feedback__"
_FEEDBACK_MCP_PREFIX = FEEDBACK_MCP_PREFIX


def build_experience_mcp(*, settings, run_dir: Path, operator: str, hardware: str,
                         budget_chars: int, top_k: int, curated_top_k: int,
                         curated_max_chars: int, role: str,
                         max_recall_calls: int | None = None,
                         max_source_calls: int | None = None,
                         base_factory=None):
    """Add one bounded shared-experience service to a role's existing MCP table."""
    resolved_recall_calls = int(
        max_recall_calls if max_recall_calls is not None else getattr(settings, "max_recall_calls", 4)
    )
    resolved_source_calls = int(
        max_source_calls if max_source_calls is not None else getattr(settings, "max_source_calls", 4)
    )
    decoupled_source_quotas = bool(getattr(settings, "decoupled_source_quotas", True))
    tier1_max_source_calls = int(getattr(settings, "tier1_max_source_calls", 1))
    tier2_max_source_calls = int(getattr(settings, "tier2_max_source_calls", 4))
    phase_aware_quotas = bool(getattr(settings, "phase_aware_quotas", True))
    source_tool_allowed = resolved_source_calls > 0 and (
        not decoupled_source_quotas or (tier1_max_source_calls + tier2_max_source_calls) > 0
    )

    def build(workspace: Path, request) -> Path:
        base = base_factory(workspace, request) if base_factory is not None else None
        extra = getattr(request, "extra", None)
        memory_policy = (
            getattr(request, "memory_policy", None)
            or (extra.get("memory_policy") if isinstance(extra, dict) else None)
            or "inherit"
        )
        if str(memory_policy).strip().lower() == "disabled":
            if base is not None:
                return Path(base)
            root = Path(run_dir) / "mcp_configs"
            identity = f"{role}__{workspace.name}"
            path = root / f"experience_disabled__{identity}.json"
            atomic_write_json(path, {"mcpServers": {}})
            return path
        payload = json.loads(base.read_text()) if base is not None else {"mcpServers": {}}
        identity = f"{role}__{workspace.name}"
        root = Path(run_dir) / "mcp_configs"
        scene = []
        cases = workspace / "task" / "cases.yaml"
        if cases.is_file():
            data = yaml.safe_load(cases.read_text(encoding="utf-8"))
            scene = data.get("cases", []) if isinstance(data, dict) else (data or [])
        clock_candidate = (
            Path(extra["session_clock_path"])
            if isinstance(extra, dict) and extra.get("session_clock_path")
            else (root / f"session_clock__{workspace.name}.json")
        )
        session_clock_str = str(clock_candidate.resolve()) if clock_candidate.is_file() else ""
        values = {"skillbook": settings.to_dict(), "run_dir": str(Path(run_dir).resolve()),
                  "source_artifacts_root": str((ROOT / "artifacts").resolve()),
                  "workspace": str(workspace.resolve()), "operator": operator,
                  "hardware": hardware, "role": role, "scene": scene,
                  "phase": str(getattr(request, "phase", getattr(request, "generation_mode", ""))),
                  "failure_kind": (str(getattr(request, "parent_status", "") or "")
                                   if getattr(request, "parent_status", "") in
                                   {"INCORRECT", "COMPILE_ERROR", "RUNTIME_ERROR", "STATIC_INVALID"} else ""),
                  "budget_chars": int(budget_chars), "top_k": int(top_k),
                  "curated_top_k": int(curated_top_k), "curated_max_chars": int(curated_max_chars),
                  "max_recall_calls": resolved_recall_calls, "max_source_calls": resolved_source_calls,
                  "decoupled_source_quotas": decoupled_source_quotas,
                  "tier1_max_source_calls": tier1_max_source_calls,
                  "tier2_max_source_calls": tier2_max_source_calls,
                  "phase_aware_quotas": phase_aware_quotas,
                  "state_path": str((Path(run_dir) / "recall_sessions" / f"{identity}.json").resolve())}
        config_path = root / f"experience_settings__{identity}.json"
        atomic_write_json(config_path, values, durable=True)
        config_path.chmod(0o600)
        exp_args = [str(ROOT / "tool_services" / "experience_memory.py"),
                    "--settings", str(config_path.resolve()), "--settings-sha256",
                    hashlib.sha256(config_path.read_bytes()).hexdigest()]
        if session_clock_str:
            exp_args += ["--session-clock", session_clock_str]
        payload.setdefault("mcpServers", {})["experience"] = {
            "command": sys.executable,
            "args": exp_args,
            "env": mcp_child_environment(), "required": True,
            "startup_timeout_sec": 30, "tool_timeout_sec": 60,
            "default_tools_approval_mode": "auto",
            "enabled_tools": ["recall_experience"] + (
                ["read_experience_source"] if source_tool_allowed else []
            )}
        path = root / f"experience__{identity}.json"
        atomic_write_json(path, payload)
        return path
    return build


def build_programmer_feedback_mcp(
    *,
    config_path: Path,
    profile_path: Path,
    catalog: CannBenchCatalog,
    task,
    physical_device: int,
    run_dir: Path,
    command_timeout: int,
):
    """Create a per-candidate MCP config without exposing memory services."""
    probe_config = json.loads(config_path.read_text()).get("mcts") or {}
    probe_timeout = int(probe_config.get("probe_timeout_seconds", 300))
    probe_enabled = bool(probe_config.get("probe_enabled", True))
    source_queries = source_query_enabled({"mcts": probe_config})
    mechanisms = feedback_mechanisms({"mcts": probe_config})

    def build(workspace: Path, request) -> Path:
        optimize = request.generation_mode == OPTIMIZE and probe_enabled
        enabled = ["compile_check", "smoke_evaluate", "smoke_result", "cancel_smoke", "read_node_result", "read_node_source", "check_candidate"]
        if not source_queries:
            enabled.remove("read_node_source")
        if optimize:
            enabled.append("probe_perf")
        args = [
            str(ROOT / "tool_services" / "cannbench_feedback.py"),
            "--mcp",
            "--workspace",
            str(workspace),
            "--operator",
            task.name,
            "--device",
            str(physical_device),
            "--profile",
            str(Path(profile_path).absolute()),
            "--config",
            str(Path(config_path).absolute()),
            "--lock",
            str(catalog.lock_path),
            "--reports-dir",
            str((Path(run_dir) / "evaluations").absolute()),
            "--command-timeout",
            str(command_timeout),
            "--probe-timeout", str(probe_timeout), "--allow-completion-review",
        ]
        registry = Path(run_dir) / "query_registries" / f"{workspace.name}.json"
        if not registry.is_file():
            raise ValueError("controller current-run query registry is missing")
        args += ["--registry", str(registry.resolve()), "--registry-sha256",
                 hashlib.sha256(registry.read_bytes()).hexdigest(),
                 "--trial-root", str((Path(run_dir) / "trials").resolve()), "--session-id", workspace.name]
        if optimize:
            args.append("--allow-probe-perf")
        if not source_queries:
            args.append("--disable-source-query")
        if mechanisms["mechanism_ledger_enabled"]:
            args.append("--mechanism-ledger")
        extra = getattr(request, "extra", None)
        clock_candidate = (
            Path(extra["session_clock_path"])
            if isinstance(extra, dict) and extra.get("session_clock_path")
            else (Path(run_dir) / "mcp_configs" / f"session_clock__{workspace.name}.json")
        )
        if clock_candidate.is_file():
            args += ["--session-clock", str(clock_candidate.resolve())]
        feedback_env = mcp_child_environment()
        if os.environ.get("ASCEND_EXP_EXPERIMENT_POLICY"):
            feedback_env["ASCEND_EXP_EXPERIMENT_POLICY"] = os.environ["ASCEND_EXP_EXPERIMENT_POLICY"]
        config = {
            "mcpServers": {
                "cannbench_feedback": {
                    "command": sys.executable,
                    "args": args,
                    "env": feedback_env,
                    "required": True,
                    "startup_timeout_sec": 30,
                    # smoke timeout_seconds accepts up to 7200s; the client must
                    # leave room for owned worker cleanup and result delivery.
                    "tool_timeout_sec": max(7200 + 120, command_timeout + 120),
                    "default_tools_approval_mode": "auto",
                    "enabled_tools": enabled,
                }
            }
        }
        path = (
            Path(run_dir)
            / "mcp_configs"
            / f"feedback__{task.slug}__{workspace.name}.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        return path

    return build


_MCP_RUNTIME_ENV = (
    "ASCEND_EXP_EVAL_LAUNCHER",
    "ASCEND_EXP_EVAL_PYTHON",
    "ASCEND_EXP_CANN_BENCH_REPO",
    "LD_LIBRARY_PATH",
    "ASCEND_EXP_PROBE_LAUNCHER",
)


def mcp_child_environment() -> dict:
    """Environment shared by every MCP tool service this session spawns."""
    environment = {"PYTHONPATH": str(ROOT)}
    for name in _MCP_RUNTIME_ENV:
        value = os.environ.get(name)
        if value:
            environment[name] = value
    return environment


