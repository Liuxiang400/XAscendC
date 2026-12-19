"""Skillbook configuration schema and parser."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Mapping

from control_plane.memory.handbook.models import (
    ATTRIBUTION_MODES,
    CURATION_MODES,
    DEFAULT_CURATOR_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_REFLECTOR_MODEL,
    HW_RULE_MODES,
    RANKING_MODES,
    VALID_REASONING_EFFORTS,
)


def reject_memory_reme(config: Mapping[str, Any]) -> None:
    memory = config.get("memory") or {}
    if "reme" in memory:
        raise ValueError("memory.reme was retired; configure memory.skillbook instead")
    if (config.get("agent") or {}).get("reme") is not None:
        raise ValueError("agent.reme was retired; use memory.backend=skillbook")


@dataclass(frozen=True)
class SkillbookConfig:
    memory_root: str
    timeout_seconds: float = 20
    recall_max_chars: int | None = 32000
    recall_top_k: int = 5
    curated_max_chars: int = 8000
    curated_top_k: int = 4
    max_recall_calls: int = 4
    max_source_calls: int = 4
    curation_mode: str = "curated"
    reflector_model: str | None = DEFAULT_REFLECTOR_MODEL
    curator_model: str | None = DEFAULT_CURATOR_MODEL
    openai_base_url: str | None = DEFAULT_OPENAI_BASE_URL
    reflector_reasoning_effort: str | None = DEFAULT_REASONING_EFFORT
    curator_reasoning_effort: str | None = DEFAULT_REASONING_EFFORT
    reflector_temperature: float | None = 0.0
    curator_max_requests: int = 8
    embedding_enabled: bool = False
    embedding_model: str | None = DEFAULT_EMBEDDING_MODEL
    source_run_dirs: list[str] | None = None
    # Post-eval causal attribution, bounded Bayesian ranking, 3-state soft retirement
    attribution_mode: str = "post_eval_causal"
    ranking_mode: str = "bounded_bayesian"
    bayesian_prior_alpha: float = 2.0
    bayesian_prior_beta: float = 2.0
    bayesian_utility_weight: float = 0.50
    lifecycle_enabled: bool = True
    # LLM-first untruncated semantic code skeleton & inline file/symbol manifest
    semantic_skeleton_enabled: bool = True
    inline_manifest_enabled: bool = True
    # Hardware constraint rule template mode (schema_anchored vs pure_emergent)
    hw_rule_mode: str = "schema_anchored"
    # Phase-aware Tier 1/2 recall quotas & decoupled source-read pools
    phase_aware_quotas: bool = True
    explore_curated_top_k: int = 2
    explore_curated_max_chars: int = 4000
    explore_recall_top_k: int = 6
    debug_curated_top_k: int = 4
    debug_curated_max_chars: int = 10000
    debug_recall_top_k: int = 4
    decoupled_source_quotas: bool = True
    tier1_max_source_calls: int = 1
    tier2_max_source_calls: int = 4

    @property
    def endpoint(self) -> str:
        """Audit URI for the shared file-backed Skillbook."""
        return f"skillbook://{self.memory_root}"

    @classmethod
    def parse(cls, values: Any) -> "SkillbookConfig":
        if not isinstance(values, dict):
            raise ValueError("memory.skillbook must be an object")
        fields = {
            "memory_root", "timeout_seconds", "recall_max_chars", "recall_top_k",
            "curated_max_chars", "curated_top_k", "max_recall_calls", "max_source_calls",
            "curation_mode", "reflector_model", "curator_model",
            "openai_base_url", "reflector_reasoning_effort", "curator_reasoning_effort",
            "reflector_temperature", "curator_max_requests", "embedding_enabled",
            "embedding_model", "source_run_dirs",
            "attribution_mode", "ranking_mode", "bayesian_prior_alpha",
            "bayesian_prior_beta", "bayesian_utility_weight", "lifecycle_enabled",
            "semantic_skeleton_enabled", "inline_manifest_enabled", "hw_rule_mode",
            "phase_aware_quotas", "explore_curated_top_k", "explore_curated_max_chars",
            "explore_recall_top_k", "debug_curated_top_k", "debug_curated_max_chars",
            "debug_recall_top_k", "decoupled_source_quotas",
            "tier1_max_source_calls", "tier2_max_source_calls",
        }
        if set(values) - fields:
            raise ValueError("unknown memory.skillbook setting")
        root = Path(str(values.get("memory_root", ""))).expanduser()
        if not values.get("memory_root") or not root.is_absolute():
            raise ValueError("memory.skillbook.memory_root must be an absolute path")
        parsed: dict[str, Any] = {"memory_root": str(root)}
        timeout = values.get("timeout_seconds", 20)
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or not 1 <= timeout <= 120):
            raise ValueError("Skillbook timeout_seconds must be in [1, 120]")
        parsed["timeout_seconds"] = float(timeout)
        if "recall_max_chars" in values:
            recall_max_chars = values.get("recall_max_chars")
            if recall_max_chars is None:
                parsed["recall_max_chars"] = None
            else:
                if (isinstance(recall_max_chars, bool) or not isinstance(recall_max_chars, int)
                        or not 0 <= recall_max_chars <= 64000):
                    raise ValueError("Skillbook recall_max_chars must be in [0, 64000]")
                parsed["recall_max_chars"] = recall_max_chars
        for name, default, minimum, maximum in (
            ("recall_top_k", 5, 0, 15),
            ("curated_max_chars", 8000, 0, 20000),
            ("curated_top_k", 4, 0, 10),
            ("max_recall_calls", 4, 1, 8),
            ("max_source_calls", 4, 0, 8),
            ("curator_max_requests", 8, 1, 32),
            ("explore_curated_top_k", 2, 0, 10),
            ("explore_curated_max_chars", 4000, 0, 20000),
            ("explore_recall_top_k", 6, 0, 15),
            ("debug_curated_top_k", 4, 0, 10),
            ("debug_curated_max_chars", 10000, 0, 20000),
            ("debug_recall_top_k", 4, 0, 15),
            ("tier1_max_source_calls", 1, 0, 4),
            ("tier2_max_source_calls", 4, 0, 8),
        ):
            value = values.get(name, default)
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                raise ValueError(f"Skillbook {name} must be in [{minimum}, {maximum}]")
            parsed[name] = value
        if "curation_mode" in values:
            curation_mode = values.get("curation_mode")
            if not isinstance(curation_mode, str) or curation_mode not in CURATION_MODES:
                raise ValueError("Skillbook curation_mode must be 'curated' or 'raw'")
            parsed["curation_mode"] = curation_mode
        for enum_key, allowed in (
            ("attribution_mode", ATTRIBUTION_MODES),
            ("ranking_mode", RANKING_MODES),
            ("hw_rule_mode", HW_RULE_MODES),
        ):
            if enum_key in values:
                val = values.get(enum_key)
                if not isinstance(val, str) or val not in allowed:
                    raise ValueError(f"Skillbook {enum_key} must be one of {allowed}")
                parsed[enum_key] = val
        for bool_key in (
            "embedding_enabled",
            "lifecycle_enabled",
            "semantic_skeleton_enabled",
            "inline_manifest_enabled",
            "phase_aware_quotas",
            "decoupled_source_quotas",
        ):
            if bool_key in values:
                val = values.get(bool_key)
                if not isinstance(val, bool):
                    raise ValueError(f"Skillbook {bool_key} must be a boolean")
                parsed[bool_key] = val
        for float_key, minimum, maximum in (
            ("bayesian_prior_alpha", 0.1, 20.0),
            ("bayesian_prior_beta", 0.1, 20.0),
            ("bayesian_utility_weight", 0.0, 1.0),
        ):
            if float_key in values:
                val = values.get(float_key)
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or not minimum <= float(val) <= maximum:
                    raise ValueError(f"Skillbook {float_key} must be in [{minimum}, {maximum}]")
                parsed[float_key] = float(val)
        for str_key in ("reflector_model", "curator_model", "openai_base_url", "embedding_model"):
            if str_key in values:
                val = values[str_key]
                if val is None:
                    parsed[str_key] = None
                elif not isinstance(val, str) or not val.strip():
                    raise ValueError(f"Skillbook {str_key} must be a non-empty string or null")
                else:
                    parsed[str_key] = val.strip()
        for effort_key in ("reflector_reasoning_effort", "curator_reasoning_effort"):
            if effort_key in values:
                val = values[effort_key]
                if val is None:
                    parsed[effort_key] = None
                elif not isinstance(val, str) or val.strip().lower() not in VALID_REASONING_EFFORTS:
                    raise ValueError(
                        f"Skillbook {effort_key} must be one of {sorted(VALID_REASONING_EFFORTS)} or null"
                    )
                else:
                    parsed[effort_key] = val.strip().lower()
        if "reflector_temperature" in values:
            temp = values["reflector_temperature"]
            if temp is not None:
                if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not 0.0 <= float(temp) <= 2.0:
                    raise ValueError("Skillbook reflector_temperature must be in [0.0, 2.0] or null")
                parsed["reflector_temperature"] = float(temp)
            else:
                parsed["reflector_temperature"] = None
        roots = values.get("source_run_dirs")
        if roots is not None:
            if (not isinstance(roots, list) or any(
                    not isinstance(item, str) or not Path(item).is_absolute()
                    or ".." in Path(item).parts for item in roots)
                    or len(set(roots)) != len(roots)):
                raise ValueError("Skillbook source_run_dirs must be unique absolute run directories")
            parsed["source_run_dirs"] = list(roots)
        return cls(**parsed)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def configured_skillbook(config: Mapping[str, Any]) -> SkillbookConfig | None:
    values = (config.get("agent") or {}).get("skillbook")
    return SkillbookConfig.parse(values) if values is not None else None

