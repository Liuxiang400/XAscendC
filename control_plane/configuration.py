from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from substrate.config import agent_backend


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "control_plane" / "config" / "experiment.json"
DEFAULT_RUN_BUDGET_SECONDS = 21600.0


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    configured = path or os.environ.get("ASCEND_EXP_CONFIG") or DEFAULT_CONFIG
    config_path = Path(configured).expanduser().resolve()
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 2:
        raise ValueError(f"unsupported experiment configuration: {config_path}")
    for key in ("agent", "conditions", "cannbench", "deployment"):
        if not isinstance(data.get(key), dict):
            raise ValueError(f"missing configuration section {key!r}: {config_path}")
    _reject_removed_sections(data, config_path)
    _reject_legacy_memory(data, config_path)
    roles = data.get("roles") or {}
    if not isinstance(roles, dict):
        raise ValueError(f"roles must be an object: {config_path}")
    if "profiler" in roles:
        raise ValueError(
            "roles.profiler was removed: initial and optimization planning share "
            f"the single roles.planner entry ({config_path})"
        )
    for name, condition in data["conditions"].items():
        if not isinstance(condition, dict):
            raise ValueError(f"condition {name!r} must be an object: {config_path}")
        if "auto_profile" in condition and type(condition["auto_profile"]) is not bool:
            raise ValueError(f"conditions.{name}.auto_profile must be boolean: {config_path}")
    agent_backend(data)
    run_budget_seconds(data)
    data["_config_path"] = str(config_path)
    return data


def _reject_legacy_memory(data: dict[str, Any], config_path: Path) -> None:
    memory = data.get("memory") or {}
    if "reme" in memory:
        raise ValueError(f"memory.reme was retired; use memory.skillbook ({config_path})")
    backend = memory.get("backend", "skillbook")
    if backend not in {"canonical", "skillbook"}:
        raise ValueError(f"memory.backend must be canonical or skillbook ({config_path})")


def _reject_removed_sections(data: dict[str, Any], config_path: Path) -> None:
    """Fail loudly instead of silently ignoring pre-planner experiment keys."""
    removed = {
        "profile_analysis_agent": (
            "profile_analysis_agent was removed: the unified planner reads the "
            "controller-collected profile, so configure models under roles.planner"
        ),
    }
    for key, message in removed.items():
        if key in data:
            raise ValueError(f"{message} ({config_path})")
    mcts = data.get("mcts") or {}
    for key in ("profiler_role_mode", "diagnostic_mode"):
        if key in mcts:
            raise ValueError(
                f"mcts.{key} was removed: profiling is controller-internal and the "
                f"planner owns diagnosis; delete the key ({config_path})"
            )
    removed_budget_keys = {
        "max_wall_time_seconds": "use top-level run_budget_seconds",
        "evaluation_closeout_seconds": "formal evaluations started before the deadline continue automatically",
        "max_candidates": "training is bounded by run_budget_seconds only",
        "max_llm_sessions": "training is bounded by run_budget_seconds only",
        "max_iterations": "training is bounded by run_budget_seconds only",
        "max_profile_collections": "profile collection is not a global count budget",
        "max_probe_sessions": "use mcts.probe_enabled to enable the probe tool",
    }
    for key, replacement in removed_budget_keys.items():
        if key in mcts:
            raise ValueError(
                f"mcts.{key} was removed: {replacement}; delete the key ({config_path})"
            )
    policy = data.get("performance_optimization") or {}
    for key, replacement in {
        "max_total_wall_time_seconds": "use top-level run_budget_seconds",
        "max_agent_sessions": "training is bounded by run_budget_seconds only",
        "max_no_progress_sessions": "training is bounded by run_budget_seconds only",
        "max_unique_candidates": "training is bounded by run_budget_seconds only",
        "max_profile_collections": "profile collection is not a global count budget",
        "max_profile_collections_per_planning": "configure it under mcts only",
    }.items():
        if key in policy:
            raise ValueError(
                f"performance_optimization.{key} was removed: {replacement}; "
                f"delete the key ({config_path})"
            )
    for name, condition in data["conditions"].items():
        if "interactive_profiler" in condition:
            raise ValueError(
                f"conditions.{name}.interactive_profiler was removed; rename it to "
                f"auto_profile to enable controller-side profile collection ({config_path})"
            )


def run_budget_seconds(config: dict[str, Any]) -> float:
    """Return the single task-wide wall-clock budget.

    ``0`` means no deadline and exists only for tests or explicitly bounded
    maintenance helpers.  Training templates set 21600.
    """
    value = config.get("run_budget_seconds", DEFAULT_RUN_BUDGET_SECONDS)
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError("run_budget_seconds must be a number")
    value = float(value)
    if value < 0:
        raise ValueError("run_budget_seconds must be >= 0")
    return value


def condition_config(config: dict[str, Any], condition: str) -> dict[str, Any]:
    try:
        value = config["conditions"][condition]
    except KeyError as exc:
        raise ValueError(f"unknown condition: {condition}") from exc
    return value


def dotted_value(config: dict[str, Any], dotted: str) -> Any:
    value: Any = config
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(dotted)
        value = value[part]
    return value


@dataclass(frozen=True)
class ResolvedConfig:
    """Validated effective configuration showing parameter provenance and effective settings."""
    raw_config: dict[str, Any]
    config_path: Path
    controller_kind: str
    condition: str
    backend: str
    roles: dict[str, Any]
    physical_device: int
    auto_profile: bool
    track_performance: bool
    memory_backend: Optional[str]
    run_budget_seconds: float
    config_hash: str

    @classmethod
    def resolve(
        cls,
        config: dict[str, Any] | Path | str | None,
        condition: str,
        logical_device: int = 0,
    ) -> "ResolvedConfig":
        if not isinstance(config, dict):
            config = load_config(config)
        cond_cfg = condition_config(config, condition)
        controller = config.get("controller") or {}
        kind = str(controller.get("kind", "mcts")).strip().lower()
        if kind == "linear":
            raise ValueError(
                "controller.kind=linear was removed; use controller.kind=mcts"
            )
        if kind != "mcts":
            raise ValueError(f"unsupported controller kind {kind!r}")
        backend = agent_backend(config)
        roles = config.get("roles") or {}
        physical_devices = config.get("deployment", {}).get("experiment", {}).get("physical_devices", [0])
        if logical_device < 0 or logical_device >= len(physical_devices):
            raise ValueError(f"logical device {logical_device} out of range 0..{len(physical_devices)-1}")
        phys_dev = int(physical_devices[logical_device])

        mem_backend = (config.get("memory") or {}).get("backend")
        if mem_backend == "skillbook" and kind != "mcts":
            raise ValueError("Skillbook integration currently requires controller.kind=mcts")

        config_bytes = json.dumps(config, sort_keys=True).encode("utf-8")
        cfg_hash = hashlib.sha256(config_bytes).hexdigest()
        cfg_path = Path(config.get("_config_path") or DEFAULT_CONFIG)

        return cls(
            raw_config=dict(config),
            config_path=cfg_path,
            controller_kind=kind,
            condition=condition,
            backend=backend,
            roles=dict(roles),
            physical_device=phys_dev,
            auto_profile=bool(cond_cfg.get("auto_profile")),
            track_performance=bool(cond_cfg.get("track_performance")),
            memory_backend=mem_backend,
            run_budget_seconds=run_budget_seconds(config),
            config_hash=cfg_hash,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_path": str(self.config_path),
            "controller_kind": self.controller_kind,
            "condition": self.condition,
            "backend": self.backend,
            "roles": self.roles,
            "physical_device": self.physical_device,
            "auto_profile": self.auto_profile,
            "track_performance": self.track_performance,
            "memory_backend": self.memory_backend,
            "run_budget_seconds": self.run_budget_seconds,
            "stop_conditions": {
                "run_budget_seconds": self.run_budget_seconds,
                "target_speedup": float(
                    (self.raw_config.get("mcts") or {}).get("target_speedup", 0.0)
                ),
                "max_infra_failures": int(
                    (self.raw_config.get("mcts") or {}).get("max_infra_failures", 5)
                ),
                "max_measurement_retries": int(
                    (self.raw_config.get("mcts") or {}).get(
                        "max_measurement_retries", 2
                    )
                ),
            },
            "config_hash": self.config_hash,
        }


def load_and_resolve_config(
    path: Path | str | None = None,
    condition: str = "full",
    logical_device: int = 0,
) -> ResolvedConfig:
    """Helper to load configuration from path and resolve for a given condition."""
    return ResolvedConfig.resolve(path, condition, logical_device=logical_device)


def evaluation_device(config: dict, logical_device: int) -> int:
    physical_devices = config["deployment"]["experiment"]["physical_devices"]
    if logical_device < 0 or logical_device >= len(physical_devices):
        raise ValueError(
            f"logical device {logical_device} is outside configured mapping 0..{len(physical_devices) - 1}"
        )
    return int(physical_devices[logical_device])


def profiler_image(config: dict) -> str:
    return str(config["cannbench"]["runtime"]["profiler_image"])
