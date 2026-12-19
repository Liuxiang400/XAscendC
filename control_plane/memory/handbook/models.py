"""Core Skillbook constants, Pydantic models (HandbookEntry, CardAttributionVerdict), and ID helpers."""
from __future__ import annotations

import re
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, Field, field_validator, model_validator

from control_plane.memory.handbook.skeleton import (
    SKELETON_VALIDATOR_MAX_CHARS,
    SKELETON_VALIDATOR_MAX_LINES,
    _validate_untruncated_snippet,
)

SCHEMA_VERSION = "4.0"
FAST_RECIPE_MIN_SPEEDUP = 0.10
SLOW_BASELINE_MIN_SPEEDUP = 0.01
MAX_PITFALLS_PER_OP = 2
MAX_TOTAL_PITFALLS = 16
MAX_EMERGENT_HW_RULES = 12
MAX_RECENT_ATTRIBUTIONS = 12

CURATION_MODES = ("curated", "raw")
ATTRIBUTION_MODES = ("post_eval_causal", "v3_heuristic")
RANKING_MODES = ("bounded_bayesian", "v3_linear")
HW_RULE_MODES = ("schema_anchored", "pure_emergent")
LIFECYCLE_STATES = ("active", "quarantine", "retired")
POSITIVE_STATUSES = frozenset({"SUCCESS", "CORRECT_PERF_PARTIAL"})

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_REFLECTOR_MODEL = "gpt-5"
DEFAULT_CURATOR_MODEL = "gpt-5"
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_REQUEST_TIMEOUT = 120.0
VALID_REASONING_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})

PROVENANCE_FIELDS = (
    "authority",
    "run_id",
    "node_id",
    "operator",
    "compute_pattern",
    "hardware",
    "status",
    "speedup_vs_official",
    "source_ref",
)

_REASONING_MODEL_RE = re.compile(r"^(?:o[134](?:$|[-.])|gpt-[56](?:$|[-.])|.*reasoner)")

_HOLLOW_ADVICE_RE = re.compile(
    r"(?:retrieve|inspect|check)\s+(?:the\s+)?(?:logs?|diagnostics?|archived\s+source)"
    r"|reproduce\s+(?:the\s+)?failure",
    re.IGNORECASE,
)


def _clip(text: Any, max_len: int) -> str:
    cleaned = str(text or "").strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(0, max_len - 3)].rstrip() + "..."


def _first_int(*containers: Mapping[str, Any], key: str) -> int | None:
    for container in containers:
        if not isinstance(container, Mapping):
            continue
        val = container.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def resolve_score_eligible(
    *sources: Mapping[str, Any],
    status: str,
    speedup: float | None,
) -> bool | None:
    """Resolve formal score_eligible from record sources, defaulting SUCCESS+speedup to True."""
    resolved: bool | None = None
    for src in sources:
        if not isinstance(src, Mapping):
            continue
        val = src.get("score_eligible")
        if val is False:
            return False
        if val is True and resolved is None:
            resolved = True
    if resolved is not None:
        return resolved
    if status == "SUCCESS" and speedup is not None:
        return True
    return None


def normalize_operator_name(operator: str) -> str:
    """Normalize CamelCase or level-prefixed CannBench operator names to snake_case."""
    text = str(operator or "").strip()
    if not text:
        return ""
    if "/" in text:
        text = text.rsplit("/", 1)[-1]
    text = re.sub(r"^level\d+[-_]+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"([a-z])([A-Z0-9])", r"\1_\2", text)
    text = re.sub(r"([A-Z0-9]+)([A-Z][a-z])", r"\1_\2", text)
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


def normalize_keywords(values: Sequence[str] | str | None, *, limit: int = 12) -> list[str]:
    if values is None:
        return []
    raw_items = [values] if isinstance(values, str) else list(values)
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        for tok in re.split(r"[\s,;]+", str(item or "").strip().lower()):
            clean = tok.strip(".,:;()[]{}\"'`")
            if clean and clean not in seen:
                seen.add(clean)
                out.append(clean)
                if len(out) >= limit:
                    return out
    return out



class CardAttributionVerdict(BaseModel):
    """Post-eval causal attribution verdict for one recalled/read card (INV-01)."""

    card_id: str
    verdict: Literal["ADOPTED_HELPFUL", "ADOPTED_HARMFUL", "IGNORED_NOOP"]
    confidence: Literal["high", "medium", "low"] = "medium"
    evidence_summary: str = ""
    matched_symbols: list[str] = Field(default_factory=list)
    was_source_read: bool = False
    downgraded_reason: str = ""

    @field_validator("evidence_summary", mode="before")
    @classmethod
    def _val_evidence(cls, v: Any) -> str:
        return _clip(v, 240)

    @field_validator("matched_symbols", mode="before")
    @classmethod
    def _val_symbols(cls, v: Any) -> list[str]:
        if not v:
            return []
        if isinstance(v, str):
            v = [v]
        out: list[str] = []
        for item in v:
            clean = str(item or "").strip()
            if clean and clean not in out:
                out.append(clean)
                if len(out) >= 12:
                    break
        return out


class HandbookEntry(BaseModel):
    """Structured Skillbook handbook card."""

    id: str
    tier: Literal["hardware_general", "pattern_recipe"]
    subkind: Literal[
        "hw_constraint_rule",
        "hw_verified_repair",
        "positive_recipe",
        "correct_slow_baseline",
        "negative_pitfall",
    ]

    title: str
    trigger_condition: str
    hardware_constraint: str
    strategy_rule: str
    code_snippet: str = ""
    source_manifest_index: list[dict[str, Any]] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    rule_origin: Literal["none", "template_anchored", "llm_emergent"] = "none"

    authority: str = "formal_evaluator"
    hardware: str = ""
    operator: str = ""
    normalized_operator: str = ""
    compute_pattern: str = ""
    pattern_family: str = ""
    run_id: str = ""
    node_id: str = ""
    parent_id: str = ""
    status: str = ""
    passed_cases: int | None = None
    total_cases: int | None = None
    speedup_vs_official: float | None = None
    score_eligible: bool | None = None
    source_ref: str = ""
    stage: str = ""
    failure_signature_hash: str = ""
    diagnostic_summary: str = ""
    verified_fix_count: int = 0
    example_transition: str = ""
    verified_transitions: list[str] = Field(default_factory=list)
    operators_observed: list[str] = Field(default_factory=list)

    recalled_count: int = 0
    source_read_count: int = 0
    helpful_count: int = 0
    harmful_count: int = 0
    adopted_helpful_count: int = 0
    adopted_harmful_count: int = 0
    ignored_noop_count: int = 0
    recalled_by_nodes: list[str] = Field(default_factory=list)
    source_read_by_nodes: list[str] = Field(default_factory=list)
    attributed_by_nodes: list[str] = Field(default_factory=list)
    verified_transfers: list[dict[str, Any]] = Field(default_factory=list)
    recent_attributions: list[dict[str, Any]] = Field(default_factory=list)

    lifecycle_state: Literal["active", "quarantine", "retired"] = "active"
    lifecycle_reason: str = ""
    lifecycle_changed_at: str = ""
    dominated_by: str = ""
    active: bool = True
    created_at: str = ""
    updated_at: str = ""

    @field_validator("title", mode="before")
    @classmethod
    def _val_title(cls, v: Any) -> str:
        return _clip(v, 120)

    @field_validator("trigger_condition", mode="before")
    @classmethod
    def _val_trigger(cls, v: Any) -> str:
        return _clip(v, 350)

    @field_validator("hardware_constraint", mode="before")
    @classmethod
    def _val_hw_constraint(cls, v: Any) -> str:
        return _clip(v, 450)

    @field_validator("strategy_rule", mode="before")
    @classmethod
    def _val_strategy(cls, v: Any) -> str:
        return _clip(v, 900)

    @field_validator("code_snippet", mode="before")
    @classmethod
    def _val_snippet(cls, v: Any) -> str:
        return _validate_untruncated_snippet(
            v, max_lines=SKELETON_VALIDATOR_MAX_LINES, max_chars=SKELETON_VALIDATOR_MAX_CHARS
        )

    @field_validator("diagnostic_summary", mode="before")
    @classmethod
    def _val_diag(cls, v: Any) -> str:
        return _clip(v, 1200)

    @field_validator("keywords", mode="before")
    @classmethod
    def _val_keywords(cls, v: Any) -> list[str]:
        return normalize_keywords(v)

    @field_validator("operators_observed", mode="before")
    @classmethod
    def _val_ops(cls, v: Any) -> list[str]:
        if not v:
            return []
        seen: set[str] = set()
        out: list[str] = []
        for item in v:
            norm = normalize_operator_name(str(item or "")) or str(item or "").strip().lower()
            if norm and norm not in seen:
                seen.add(norm)
                out.append(norm)
        return out

    @model_validator(mode="after")
    def _sync_invariants(self) -> "HandbookEntry":
        if self.adopted_helpful_count == 0 and self.helpful_count > 0:
            self.adopted_helpful_count = self.helpful_count
        elif self.helpful_count != self.adopted_helpful_count:
            self.helpful_count = self.adopted_helpful_count
        if self.adopted_harmful_count == 0 and self.harmful_count > 0:
            self.adopted_harmful_count = self.harmful_count
        elif self.harmful_count != self.adopted_harmful_count:
            self.harmful_count = self.adopted_harmful_count
        if self.active is False and self.lifecycle_state != "retired":
            self.lifecycle_state = "retired"
        elif self.lifecycle_state == "retired":
            self.active = False
        else:
            self.active = True
        return self


def make_entry_id(
    *,
    subkind: str,
    hardware: str,
    compute_pattern: str = "",
    norm_op: str = "",
    slug: str = "",
    stage: str = "",
    sig_hash: str = "",
    run_id: str = "",
    node_id: str = "",
    curation_mode: str = "curated",
) -> str:
    """Build deterministic Skillbook entry ID."""
    hw = str(hardware or "npu").strip().lower()
    if subkind == "hw_constraint_rule":
        clean_slug = re.sub(r"[^a-z0-9-]+", "-", str(slug or "rule").lower()).strip("-") or "rule"
        return f"hw-rule:{hw}:{clean_slug}"
    if subkind == "hw_verified_repair":
        clean_stage = re.sub(r"[^a-z0-9_]+", "_", str(stage or "unknown").lower()).strip("_") or "unknown"
        return f"hw-repair:{hw}:{clean_stage}:{sig_hash or '0000'}"

    pat = str(compute_pattern or "unknown").strip()
    op = str(norm_op or "operator").strip()
    if subkind == "positive_recipe":
        base = f"recipe:{hw}:{pat}:{op}"
    elif subkind == "correct_slow_baseline":
        base = f"baseline:{hw}:{pat}:{op}"
    else:
        base = f"pitfall:{hw}:{pat}:{op}:{sig_hash or '0000'}"
    if curation_mode == "raw" and run_id and node_id:
        return f"{base}:{run_id}:{node_id}"
    return base

