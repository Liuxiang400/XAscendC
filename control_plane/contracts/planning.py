"""Unified planning schema shared by initial and optimization planning.

The planner covers two scenarios: ``initial`` (propose 1-3 distinct hardware
architectures before any candidate exists) and ``optimize`` (propose independent
change plans for one correct parent using its formal results and profile).
Plans carry target cases, bottleneck evidence, concrete transformations, source
locations, work partition, resource limits, validation focus, and optional
``required_steps``/``complexity``/``fallback``/``falsifiers``/``memory_policy``.
The controller assigns ``plan_id`` and binds plans; the planner never mutates search state.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from control_plane.contracts.profile_metrics import (
    detect_profile_hotspot,
    profile_is_available,
)

INITIAL = "initial"
OPTIMIZE = "optimize"
PLAN_PHASES = frozenset({INITIAL, OPTIMIZE})
# Replan kinds carried by the controller's planning request: ``tune`` keeps the
# parent's algorithm family, ``replan`` changes it because the measured
# behaviour says the current family cannot reach the target.
PLAN_KINDS = frozenset({"tune", "replan"})

BOTTLENECK_KINDS = ("memory", "compute", "mixed", "parallelism", "sync", "unknown")
COMPUTE_UNITS = ("vector", "cube", "mix")

# Plan-contract bounds: short, checkable plans instead of prose portfolios.
MAX_REQUIRED_STEPS = 8
MAX_FALSIFIERS = 8
COMPLEXITY_KEYS = ("input_reads", "scalar_ops_bound", "work_growth", "repeated_scan")

DEFAULT_MAX_FAMILIES = 3
MAX_FORMAL_REPORT_CASES = 64
MAX_TARGET_CASES = MAX_FORMAL_REPORT_CASES

# Fixed planner-facing shape of the normalized formal report.  The raw adapter
# result stays on disk: it embeds runtime/environment inventories and report
# paths that must not be copied into agent material.
_FORMAL_REPORT_KEYS = (
    "report_status",
    "report_error",
    "performance_status",
    "performance_error",
    "status",
    "final_passed",
    "speedup",
    "evaluation_run_id",
    "wheel_sha256",
    "source_tree_sha256",
    "task_sha256",
    "device",
    "correctness_contract",
    "verdict_stage",
    "coverage",
    "cases",
)


@dataclass(frozen=True)
class Plan:
    """One executable plan; the controller owns ``plan_id`` assignment."""

    plan_id: str
    phase: str
    family_id: str
    title: str
    bottleneck_kind: str
    bottleneck_basis: str
    bottleneck_is_inference: bool
    target_cases: Tuple[int, ...]
    change: str
    source_locations: Tuple[str, ...] = ()
    work_partition: str = ""
    resource_limits: str = ""
    validation_focus: str = ""
    hardware_risk: str = ""
    # Initial-architecture descriptors; empty for optimization plans.
    compute_unit: str = ""
    dataflow: str = ""
    sync_model: str = ""
    output_ownership: str = ""
    applicable_shapes: str = ""
    is_fallback: bool = False
    # Plan contract (optional; empty for old plans and controller fallbacks).
    # ``required_steps`` entries: {id, kind, description, applies_to_cases[]}.
    # ``complexity``: {input_reads, scalar_ops_bound, work_growth, repeated_scan}.
    # ``fallback``: {allowed, scope_cases[], condition}.  ``falsifiers``: {condition, action}.
    required_steps: Tuple[Mapping[str, Any], ...] = ()
    complexity: Mapping[str, Any] = field(default_factory=dict)
    fallback: Mapping[str, Any] = field(default_factory=dict)
    falsifiers: Tuple[Mapping[str, Any], ...] = ()
    # Memory policy for anti-anchoring root branches ("inherit" | "disabled").
    memory_policy: str = "inherit"

    def to_dict(self) -> Dict[str, Any]:
        return {item.name: _json_value(getattr(self, item.name)) for item in fields(self)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Plan":
        values = {item.name: payload[item.name] for item in fields(cls) if item.name in payload}
        if "target_cases" in values:
            values["target_cases"] = _case_numbers(values["target_cases"])
        if "source_locations" in values:
            values["source_locations"] = _locations(values["source_locations"])
        if "required_steps" in values:
            values["required_steps"] = _required_steps(values["required_steps"])
        if "complexity" in values:
            values["complexity"] = _complexity(values["complexity"])
        if "fallback" in values:
            values["fallback"] = _fallback(values["fallback"])
        if "falsifiers" in values:
            values["falsifiers"] = _falsifiers(values["falsifiers"])
        return cls(**values)

    def with_plan_id(self, plan_id: str) -> "Plan":
        return replace(self, plan_id=plan_id)


@dataclass(frozen=True)
class PlanningRequest:
    """Everything one planner session may read; no search-tree state leaks in."""

    phase: str
    task_name: str
    available_plans: int = 1
    task_material_dir: Optional[Path] = None
    family_id: str = ""
    parent_node_id: str = ""
    parent_status: str = ""
    parent_source: Optional[bytes] = None
    parent_source_sha256: str = ""
    parent_speedup: Optional[float] = None
    # Controller-curated feedback text (failure message and compile excerpt,
    # or the parent node summary) in addition to the structured reports.
    feedback: str = ""
    formal_report: Optional[Mapping[str, Any]] = None
    profile: Optional[Mapping[str, Any]] = None
    profile_status: str = ""
    profile_error: str = ""
    recent_candidates: Tuple[Mapping[str, Any], ...] = ()
    other_best_candidates: Tuple[Mapping[str, Any], ...] = ()
    memory_excerpt: str = ""
    # Full recall payload (records, budget, audit, text hash) computed once by
    # the controller; ``None`` means a legacy caller did not supply one, while
    # an empty mapping is an authoritative empty recall.
    memory_recall: Optional[Mapping[str, Any]] = None
    max_families: int = DEFAULT_MAX_FAMILIES
    # Contract-driven replan material (all optional; old constructors keep working).
    # ``tune`` keeps the parent's algorithm family, ``replan`` changes it.
    plan_kind: str = ""
    parent_performance_status: str = ""
    parent_observed_cases: Tuple[Mapping[str, Any], ...] = ()
    parent_deviations: Tuple[Mapping[str, Any], ...] = ()
    deadline_monotonic: Optional[float] = None
    memory_policy: str = "inherit"

    def __post_init__(self) -> None:
        if self.phase not in PLAN_PHASES:
            raise ValueError(f"unknown planning phase {self.phase!r}")
        if self.available_plans < 1:
            raise ValueError("planning requires at least one available plan slot")
        if self.plan_kind and self.plan_kind not in PLAN_KINDS:
            raise ValueError(
                f"unknown planning request kind {self.plan_kind!r}; expected one of "
                + ", ".join(sorted(PLAN_KINDS))
            )
        if self.memory_policy not in {"inherit", "disabled"}:
            raise ValueError(f"unknown memory_policy {self.memory_policy!r}; expected 'inherit' or 'disabled'")


# validation / parsing


def format_plan_id(sequence: int) -> str:
    return f"plan-{sequence:06d}"


def extract_json_object(text: str) -> Optional[dict]:
    """Pull the first balanced JSON object out of free-form model text."""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start : index + 1])
                    except json.JSONDecodeError:
                        break
                    return parsed if isinstance(parsed, dict) else None
        start = text.find("{", start + 1)
    return None


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return "; ".join(str(item).strip() for item in value if str(item).strip())
    return ""


def _first_text(*values: Any) -> str:
    for value in values:
        text = _text(value)
        if text:
            return text
    return ""


def _case_numbers(value: Any) -> Tuple[int, ...]:
    if value is None:
        return ()
    items = value if isinstance(value, (list, tuple)) else [value]
    numbers: List[int] = []
    for item in items:
        try:
            number = int(str(item).strip())
        except (TypeError, ValueError):
            continue
        if number > 0 and number not in numbers:
            numbers.append(number)
    if len(numbers) > MAX_TARGET_CASES:
        raise ValueError(f"plan case scope exceeds {MAX_TARGET_CASES}; split the plan explicitly")
    return tuple(numbers)


def _locations(value: Any) -> Tuple[str, ...]:
    if value is None:
        return ()
    items = value if isinstance(value, (list, tuple)) else [value]
    result: List[str] = []
    for item in items:
        text = str(item).strip()
        if text and text not in result:
            result.append(text)
    return tuple(result)


def _slug(value: Any, fallback: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", str(value or "").strip().lower()).strip("-")
    return text[:60] or fallback


def _bool_value(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    text = _text(value).lower()
    if text in {"true", "yes", "1", "on"}:
        return True
    if text in {"false", "no", "0", "off"}:
        return False
    return None


def _required_steps(value: Any) -> Tuple[Mapping[str, Any], ...]:
    """Normalize required steps; a malformed step is dropped, the plan is not."""
    if not isinstance(value, (list, tuple)):
        return ()
    steps: List[Mapping[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        step_id = _first_text(item.get("id"), item.get("step_id"))[:80]
        if not step_id or any(step["id"] == step_id for step in steps):
            continue
        steps.append(
            {
                "id": step_id,
                "kind": _text(item.get("kind"))[:60],
                "description": _first_text(item.get("description"), item.get("change"))[:400],
                "applies_to_cases": _case_numbers(
                    item.get("applies_to_cases") or item.get("target_cases")
                ),
            }
        )
        if len(steps) >= MAX_REQUIRED_STEPS:
            break
    return tuple(steps)


def _complexity(value: Any) -> Mapping[str, Any]:
    """Keep the declared complexity bound only; free-form prose is dropped."""
    if not isinstance(value, Mapping):
        return {}
    result: Dict[str, Any] = {}
    for key in COMPLEXITY_KEYS:
        if key not in value:
            continue
        raw = value[key]
        if key == "repeated_scan":
            flag = _bool_value(raw)
            if flag is not None:
                result[key] = flag
            continue
        if isinstance(raw, bool):
            continue
        if isinstance(raw, (int, float)):
            if math.isfinite(float(raw)):
                result[key] = raw
            continue
        text = _text(raw)
        if text:
            result[key] = text[:240]
    return result


def _fallback(value: Any) -> Mapping[str, Any]:
    """Keep the declared fallback scope only (allowed/scope_cases/condition)."""
    if not isinstance(value, Mapping):
        return {}
    result: Dict[str, Any] = {}
    allowed = _bool_value(value.get("allowed"))
    if allowed is not None:
        result["allowed"] = allowed
    scope = _case_numbers(value.get("scope_cases") or value.get("cases"))
    if scope:
        result["scope_cases"] = scope
    condition = _first_text(value.get("condition"), value.get("when"))
    if condition:
        result["condition"] = condition[:400]
    return result


def _falsifiers(value: Any) -> Tuple[Mapping[str, Any], ...]:
    """Keep only falsifiers that state both a condition and an action."""
    if not isinstance(value, (list, tuple)):
        return ()
    items: List[Mapping[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        condition = _first_text(item.get("condition"), item.get("if"))
        if not condition:
            continue
        items.append(
            {
                "condition": condition[:400],
                "action": _first_text(item.get("action"), item.get("then"))[:200],
            }
        )
        if len(items) >= MAX_FALSIFIERS:
            break
    return tuple(items)


_BOTTLENECK_ALIASES = {
    "memory_bound": "memory",
    "memory-bound": "memory",
    "bandwidth": "memory",
    "compute_bound": "compute",
    "compute-bound": "compute",
    "mixed_bound": "mixed",
    "parallel": "parallelism",
    "parallelism_bound": "parallelism",
    "latency": "parallelism",
    "parallelism-latency": "parallelism",
    "sync_bound": "sync",
    "synchronization": "sync",
    "synchronisation": "sync",
    "unknown": "unknown",
}


def _bottleneck(payload: Mapping[str, Any], *, phase: str) -> Tuple[str, str, bool]:
    nested = payload.get("bottleneck")
    if isinstance(nested, Mapping):
        kind = _text(nested.get("kind") or nested.get("type"))
        basis = _first_text(nested.get("basis"), nested.get("evidence"))
        inference = nested.get("inference", nested.get("is_inference"))
    else:
        kind = _text(nested) or _text(payload.get("bottleneck_kind"))
        basis = _first_text(payload.get("bottleneck_basis"))
        inference = payload.get("bottleneck_is_inference", payload.get("inference"))
    kind = _BOTTLENECK_ALIASES.get(kind.strip().lower(), kind.strip().lower())
    if kind not in BOTTLENECK_KINDS:
        kind = "unknown"
    if phase == INITIAL:
        return kind, basis, True
    return kind, basis, bool(inference) if inference is not None else True


def validate_plan_payload(
    payload: Any,
    *,
    phase: str,
    family_id: str = "",
    index: int = 0,
) -> Optional[Plan]:
    """Normalize one planner payload; return ``None`` when a required part is missing."""
    if not isinstance(payload, Mapping):
        return None
    if phase not in PLAN_PHASES:
        raise ValueError(f"unknown planning phase {phase!r}")
    family = _slug(payload.get("family_id") or family_id, fallback="")
    if phase == INITIAL and not family:
        return None
    if phase == OPTIMIZE:
        family = _slug(payload.get("family_id") or family_id, fallback=f"family-{index + 1}")
    title = _first_text(payload.get("title"), payload.get("name"))
    bottleneck_kind, bottleneck_basis, is_inference = _bottleneck(payload, phase=phase)
    if not title or not bottleneck_basis:
        return None
    target_cases = _case_numbers(payload.get("target_cases") or payload.get("cases"))
    if not target_cases:
        return None
    change = _first_text(
        payload.get("change"),
        payload.get("proposed_change"),
        payload.get("transformation"),
        payload.get("architecture"),
    )
    source_locations = _locations(payload.get("source_locations") or payload.get("sources"))
    if not change or not source_locations:
        return None
    work_partition = _first_text(payload.get("work_partition"), payload.get("partition"))
    resource_limits = _first_text(payload.get("resource_limits"), payload.get("resources"))
    validation_focus = _first_text(payload.get("validation_focus"), payload.get("validation"))
    if not work_partition or not resource_limits or not validation_focus:
        return None
    hardware_risk = _first_text(payload.get("hardware_risk"), payload.get("risk"))
    compute_unit = _text(payload.get("compute_unit")).strip().lower()
    compute_unit = {"vector-only": "vector", "cube-only": "cube", "hybrid": "mix"}.get(
        compute_unit, compute_unit
    )
    dataflow = _text(payload.get("dataflow"))
    sync_model = _text(payload.get("sync_model"))
    if phase == INITIAL:
        if compute_unit not in COMPUTE_UNITS or not dataflow or not sync_model:
            return None
    else:
        compute_unit = ""
        dataflow = ""
        sync_model = ""
    return Plan(
        plan_id="",
        phase=phase,
        family_id=family,
        title=title[:400],
        bottleneck_kind=bottleneck_kind,
        bottleneck_basis=bottleneck_basis[:1200],
        bottleneck_is_inference=is_inference,
        target_cases=target_cases,
        change=change[:2400],
        source_locations=source_locations,
        work_partition=work_partition[:1200],
        resource_limits=resource_limits[:1200],
        validation_focus=validation_focus[:1200],
        hardware_risk=(hardware_risk or "Not stated by the planner; treat as a hypothesis.")[:1200],
        compute_unit=compute_unit,
        dataflow=dataflow[:1600],
        sync_model=sync_model[:800],
        output_ownership=_text(payload.get("output_ownership"))[:800],
        applicable_shapes=_text(payload.get("applicable_shapes"))[:800],
        required_steps=_required_steps(payload.get("required_steps") or payload.get("steps")),
        complexity=_complexity(payload.get("complexity")),
        fallback=_fallback(payload.get("fallback")),
        falsifiers=_falsifiers(payload.get("falsifiers") or payload.get("falsifier")),
    )


def planning_response_schema(phase: str, max_plans: int) -> Dict[str, Any]:
    """Native structured-output schema; semantic validation still runs locally."""
    if max_plans < 1:
        raise ValueError("planning schema requires at least one plan slot")

    def obj(properties: dict) -> dict:
        return {"type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False}

    text = {"type": "string"}
    cases = {"type": "array", "items": {"type": "integer", "minimum": 1},
             "maxItems": MAX_TARGET_CASES}
    properties = {key: text for key in (
        "family_id", "title", "change", "work_partition", "resource_limits",
        "validation_focus", "hardware_risk")}
    properties.update({
        "bottleneck": obj({"kind": {"type": "string", "enum": list(BOTTLENECK_KINDS)},
                           "basis": text, "inference": {"type": "boolean"}}),
        "target_cases": dict(cases, minItems=1),
        "source_locations": {"type": "array", "items": text, "minItems": 1},
        "required_steps": {"type": "array", "maxItems": MAX_REQUIRED_STEPS,
                           "items": obj({"id": text, "kind": text, "description": text,
                                         "applies_to_cases": cases})},
        "complexity": obj({"input_reads": text, "scalar_ops_bound": text,
                           "work_growth": text, "repeated_scan": {"type": "boolean"}}),
        "fallback": obj({"allowed": {"type": "boolean"}, "scope_cases": cases,
                         "condition": text}),
        "falsifiers": {"type": "array", "maxItems": MAX_FALSIFIERS,
                       "items": obj({"condition": text, "action": text})},
    })
    if phase == INITIAL:
        properties.update({key: text for key in (
            "dataflow", "sync_model", "output_ownership", "applicable_shapes")})
        properties["compute_unit"] = {"type": "string", "enum": list(COMPUTE_UNITS)}
    elif phase != OPTIMIZE:
        raise ValueError(f"unknown planning phase {phase!r}")
    return obj({"families" if phase == INITIAL else "plans": {
        "type": "array", "minItems": 1, "maxItems": max_plans,
        "items": obj(properties)}})


def _parse_plans(
    text: str,
    *,
    phase: str,
    max_plans: int,
    family_id: str = "",
) -> Optional[List[Plan]]:
    try:
        payload = json.loads(text or "")
    except (json.JSONDecodeError, TypeError):
        return None
    key = "families" if phase == INITIAL else "plans"
    if not isinstance(payload, dict) or set(payload) != {key}:
        return None
    raw = payload[key]
    if not isinstance(raw, list) or not raw:
        return None
    plans: List[Plan] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        plan = validate_plan_payload(item, phase=phase, family_id=family_id, index=len(plans))
        if plan is None:
            return None
        key = plan.family_id if phase == INITIAL else f"{index}:{plan.title}"
        if key in seen:
            return None
        seen.add(key)
        plans.append(plan)
        if len(plans) >= max_plans:
            break
    return plans or None


def parse_initial_plans(text: str, max_families: int = DEFAULT_MAX_FAMILIES) -> Optional[List[Plan]]:
    """Parse the INITIAL planner JSON; ``None`` when nothing usable was returned."""
    return _parse_plans(text, phase=INITIAL, max_plans=max(1, min(3, int(max_families))))


def parse_optimization_plans(
    text: str,
    max_plans: int,
    family_id: str = "",
) -> Optional[List[Plan]]:
    """Parse the OPTIMIZE planner JSON; at most ``max_plans`` independent plans."""
    return _parse_plans(
        text, phase=OPTIMIZE, max_plans=max(1, int(max_plans)), family_id=family_id
    )


# rendering


def _render_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _render_step_lines(data: Mapping[str, Any], *, prefix: str = "") -> List[str]:
    """Required steps as one line each."""
    steps = data.get("required_steps") or ()
    if not steps:
        return [f"{prefix}Required steps: (none declared)"]
    lines = [f"{prefix}Required steps:"]
    indent = "    " if prefix else "  "
    for index, step in enumerate(steps, 1):
        if not isinstance(step, Mapping):
            continue
        cases = ", ".join(str(case) for case in step.get("applies_to_cases") or ()) or "all target cases"
        kind = f" [{step.get('kind')}]" if step.get("kind") else ""
        description = f": {step.get('description')}" if step.get("description") else ""
        lines.append(
            f"{indent}{index}. {step.get('id', '')}{kind}{description} "
            f"-- cases: {cases}"
        )
    return lines


def _render_contract_lines(data: Mapping[str, Any], *, prefix: str = "") -> List[str]:
    lines = _render_step_lines(data, prefix=prefix)
    complexity = data.get("complexity") or {}
    if isinstance(complexity, Mapping) and complexity:
        rendered = "; ".join(
            f"{key}={_render_scalar(value)}" for key, value in complexity.items()
        )
        lines.append(f"{prefix}Complexity bound: {rendered}")
    else:
        lines.append(f"{prefix}Complexity bound: (not declared)")
    fallback = data.get("fallback") or {}
    if isinstance(fallback, Mapping) and fallback:
        allowed = fallback.get("allowed")
        allowed_text = (
            "allowed" if allowed is True else "not allowed" if allowed is False else "unspecified"
        )
        scope = ", ".join(str(case) for case in fallback.get("scope_cases") or ()) or "not limited"
        condition = fallback.get("condition") or "no condition declared"
        lines.append(f"{prefix}Fallback: {allowed_text}; scope cases: {scope}; condition: {condition}")
    else:
        lines.append(f"{prefix}Fallback: (not declared; record every departure as a deviation)")
    falsifiers = data.get("falsifiers") or ()
    rendered_falsifiers = "; ".join(
        f"if {item.get('condition', '')} -> {item.get('action') or 'replan'}"
        for item in falsifiers
        if isinstance(item, Mapping)
    )
    lines.append(
        f"{prefix}Falsifiers: {rendered_falsifiers}"
        if rendered_falsifiers
        else f"{prefix}Falsifiers: (none declared)"
    )
    return lines


def render_plan(plan: Mapping[str, Any] | Plan) -> str:
    """Render the complete plan for a programmer prompt or feedback summary."""
    data = plan.to_dict() if isinstance(plan, Plan) else dict(plan)
    lines = [
        f"Plan: {data.get('plan_id') or '(assigned by controller)'} | "
        f"family `{data.get('family_id', '')}` | phase `{data.get('phase', '')}`",
        f"Title: {data.get('title', '')}",
        f"Target cases: {', '.join(str(case) for case in data.get('target_cases') or [])}",
        f"Bottleneck: {data.get('bottleneck_kind', 'unknown')} -- "
        f"{data.get('bottleneck_basis', '')} "
        f"({'inference' if data.get('bottleneck_is_inference') else 'evidence-backed'})",
        f"Change: {data.get('change', '')}",
        f"Source locations: {', '.join(data.get('source_locations') or [])}",
        f"Work partition: {data.get('work_partition', '')}",
        f"Resource limits: {data.get('resource_limits', '')}",
        f"Validation focus: {data.get('validation_focus', '')}",
        f"Hardware risk: {data.get('hardware_risk', '')}",
    ]
    if data.get("phase") == INITIAL:
        lines.extend(
            [
                f"Compute unit: {data.get('compute_unit', '')}",
                f"Dataflow: {data.get('dataflow', '')}",
                f"Sync model: {data.get('sync_model', '')}",
                f"Output ownership: {data.get('output_ownership', '')}",
                f"Applicable shapes: {data.get('applicable_shapes', '')}",
            ]
        )
    lines.extend(_render_contract_lines(data))
    if data.get("is_fallback"):
        lines.append(
            "Plan source: deterministic controller fallback (the planner session "
            "was unavailable); treat the bottleneck as an explicit inference."
        )
    return "\n".join(lines)


def render_initial_brief(plan: Mapping[str, Any] | Plan) -> str:
    """Render one assigned architecture for the INITIAL programmer prompt."""
    data = plan.to_dict() if isinstance(plan, Plan) else dict(plan)
    lines = [
        f"Assigned architecture family: {data.get('family_id', '')} "
        f"({data.get('title', '')})",
        f"- Compute unit: {data.get('compute_unit', '')}",
        f"- Work partition: {data.get('work_partition', '')}",
        f"- Dataflow: {data.get('dataflow', '')}",
        f"- Output ownership: {data.get('output_ownership', '')}",
        f"- Sync model: {data.get('sync_model', '')}",
        f"- Resource limits: {data.get('resource_limits', '')}",
        f"- Applicable shapes: {data.get('applicable_shapes', '')}",
        f"- Change: {data.get('change', '')}",
        f"- Target cases: {', '.join(str(case) for case in data.get('target_cases') or [])}",
        f"- Source locations: {', '.join(str(item) for item in data.get('source_locations') or ())}",
        f"- Bottleneck hypothesis ({'inference' if data.get('bottleneck_is_inference') else 'evidence'}): "
        f"{data.get('bottleneck_kind', 'unknown')} -- {data.get('bottleneck_basis', '')}",
        f"- Validation focus: {data.get('validation_focus', '')}",
        f"- Hardware risk: {data.get('hardware_risk', '')}",
    ]
    lines.extend(_render_contract_lines(data, prefix="- "))
    return "\n".join(lines)


# formal per-case report normalization (planner input material)


def formal_case_report(
    raw: Optional[Mapping[str, Any]], node_status: str = ""
) -> Dict[str, Any]:
    """Normalize one raw adapter result into the bounded planner report.

    The controller stores raw adapter results under
    ``evaluations/reports/<source-prefix>/adapter_result.json``.  That summary
    only records the identity and verdict of the evaluation; the official
    per-case evidence lives in the reports referenced by its ``reports``
    mapping.  This helper reuses
    :func:`cannbench_adapter.node_query.formal_result` to read those reports
    and returns exactly the fixed keys below, so planning material carries
    per-case evidence without runtime/environment inventories or local paths.

    Availability is decided *before* extraction: a missing/unreadable
    final/verdict report yields ``report_status="unavailable"``,
    ``report_error`` and ``cases=[]``; a report that exists but cannot be
    parsed does the same instead of raising into the controller.  Missing
    performance evidence yields ``performance_status="unavailable"`` while
    the correctness evidence remains usable.  Nothing is inferred or
    zero-filled: absent case fields are omitted.

    Idempotent: a mapping that already carries ``report_status`` is cropped to
    the same fixed shape and returned as a copy.
    """
    if isinstance(raw, Mapping) and "report_status" in raw:
        return _crop_formal_case_report(raw)
    if not isinstance(raw, Mapping):
        return _unavailable_formal_case_report(
            None, node_status, "the evaluation result is not a mapping"
        )
    reports = raw.get("reports")
    if not isinstance(reports, Mapping) or not reports:
        return _unavailable_formal_case_report(
            raw, node_status, "the evaluation result records no official report paths"
        )
    from cannbench_adapter.correctness import verdict_report

    try:
        verdict_path = verdict_report(dict(reports))
    except Exception as exc:  # malformed reports mapping: never fail planning
        return _unavailable_formal_case_report(
            raw,
            node_status,
            f"cannot resolve the official formal report: {type(exc).__name__}: {exc}",
        )
    if not verdict_path:
        return _unavailable_formal_case_report(
            raw, node_status, "the evaluation result records no final/verdict formal report"
        )
    if not _readable_formal_report(verdict_path):
        return _unavailable_formal_case_report(
            raw,
            node_status,
            f"the official formal report is missing or unreadable: {verdict_path}",
        )
    performance_path = reports.get("performance")
    performance_readable = _readable_formal_report(performance_path)
    from cannbench_adapter.node_query import formal_result
    from cannbench_adapter.performance_history import extract_official_performance

    try:
        normalized = formal_result(dict(raw), str(node_status or ""))
        performance = extract_official_performance(dict(raw))
    except Exception as exc:  # unreadable/corrupt report: explicit unavailable
        return _unavailable_formal_case_report(
            raw,
            node_status,
            f"reading the official formal report failed: {type(exc).__name__}: {exc}",
        )
    speedup = _positive_number(performance.get("speedup_vs_official_baseline"))
    cases: List[Dict[str, Any]] = []
    for case in normalized.get("cases") or []:
        if len(cases) >= MAX_FORMAL_REPORT_CASES:
            break
        if isinstance(case, Mapping):
            cases.append(_formal_case(case))
    performance_available = bool(
        speedup is not None
        or any(_case_has_performance(case) for case in cases)
    )
    report: Dict[str, Any] = {key: None for key in _FORMAL_REPORT_KEYS}
    report.update(
        report_status="available",
        report_error="",
        performance_status="available" if performance_available else "unavailable",
        performance_error=(
            ""
            if performance_available
            else _performance_unavailable_error(performance_path, performance_readable)
        ),
        status=normalized.get("status")
        or (str(node_status) if node_status else None),
        final_passed=raw.get("final_passed"),
        speedup=speedup,
        evaluation_run_id=normalized.get("evaluation_run_id"),
        wheel_sha256=normalized.get("wheel_sha256"),
        source_tree_sha256=normalized.get("source_tree_sha256"),
        task_sha256=normalized.get("task_sha256"),
        device=normalized.get("device"),
        correctness_contract=normalized.get("correctness_contract"),
        verdict_stage=normalized.get("verdict_stage"),
        coverage=_coverage(normalized.get("coverage")),
        cases=cases,
    )
    return report


def _crop_formal_case_report(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Copy a normalized report back into the fixed bounded shape."""
    result: Dict[str, Any] = {key: report.get(key) for key in _FORMAL_REPORT_KEYS}
    report_status = report.get("report_status")
    result["report_status"] = "available" if report_status == "available" else "unavailable"
    result["report_error"] = str(report.get("report_error") or "")
    if report_status not in {"available", "unavailable"}:
        result["report_error"] = result["report_error"] or "invalid report_status"
    performance_status = report.get("performance_status")
    result["performance_status"] = (
        "available" if performance_status == "available" else "unavailable"
    )
    result["performance_error"] = str(report.get("performance_error") or "")
    result["coverage"] = _coverage(report.get("coverage"))
    cases: List[Dict[str, Any]] = []
    for case in report.get("cases") or []:
        if len(cases) >= MAX_FORMAL_REPORT_CASES:
            break
        if isinstance(case, Mapping):
            cases.append(_formal_case(case))
    result["cases"] = cases
    return result


def _unavailable_formal_case_report(
    raw: Optional[Mapping[str, Any]], node_status: str, error: str
) -> Dict[str, Any]:
    """Explicit unavailable report; only adapter-recorded summary identity is kept."""
    report: Dict[str, Any] = {key: None for key in _FORMAL_REPORT_KEYS}
    report.update(
        report_status="unavailable",
        report_error=error,
        performance_status="unavailable",
        performance_error=(
            "official performance evidence is unavailable because the formal report is unavailable"
        ),
        cases=[],
    )
    if isinstance(raw, Mapping):
        report.update(
            status=raw.get("status") or (str(node_status) if node_status else None),
            final_passed=raw.get("final_passed"),
            evaluation_run_id=raw.get("evaluation_run_id"),
            wheel_sha256=raw.get("wheel_sha256"),
            correctness_contract=raw.get("correctness_contract"),
        )
    elif node_status:
        report["status"] = str(node_status)
    return report


def _formal_case(case: Mapping[str, Any]) -> Dict[str, Any]:
    """One case row: fixed allowed fields, no zero-filling, no big payloads."""
    from cannbench_adapter.report_contract import case_number

    row: Dict[str, Any] = {}
    case_id = case.get("case_id")
    number = case.get("case_number")
    if number is None and case_id is not None:
        number = case_number(case_id)
    for key, value in (("case_id", case_id), ("case_number", number)):
        if value is not None:
            row[key] = value
    for key in ("status", "passed", "elapsed_us", "baseline_perf_us", "speedup", "failure_type"):
        value = case.get(key)
        if value is not None:
            row[key] = value
    error = case.get("error")
    if error is None:
        error = case.get("error_msg")
    if error:
        row["error"] = error
    return row


def _case_has_performance(case: Mapping[str, Any]) -> bool:
    return any(
        case.get(key) is not None
        for key in ("elapsed_us", "baseline_perf_us", "speedup")
    )


def _performance_unavailable_error(performance_path: Any, readable: bool) -> str:
    if performance_path and not readable:
        return f"the official performance report is missing or unreadable: {performance_path}"
    if performance_path:
        return "the official performance report contains no usable per-case timing"
    return "the evaluation result records no official performance report"


def _positive_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _coverage(value: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(value, Mapping):
        return None
    return {str(key): item for key, item in value.items()}


def _readable_formal_report(value: Any) -> bool:
    """Existing regular file that can be opened; parsing is checked later."""
    if not value:
        return False
    try:
        path = Path(str(value))
        if not path.is_file():
            return False
        with path.open("rb") as stream:
            stream.read(1)
    except (OSError, ValueError):
        return False
    return True


# deterministic fallbacks (never more than one planner failure degrades the run)


def _fallback_plan(**values: Any) -> Plan:
    base: Dict[str, Any] = {
        "plan_id": "",
        "phase": INITIAL,
        "family_id": "",
        "title": "",
        "bottleneck_kind": "unknown",
        "bottleneck_basis": (
            "No planner session was available; hardware inference from the task "
            "signature only. Do not treat this as a measured conclusion."
        ),
        "bottleneck_is_inference": True,
        "target_cases": (1,),
        "change": "",
        "source_locations": ("submission/",),
        "work_partition": "Derive a legal work partition from the task shapes and case count.",
        "resource_limits": (
            "Keep on-chip buffers explicitly bounded and tiled; choose block count "
            "from parallel work and dependency structure."
        ),
        "validation_focus": "All public cases; include the largest/tail layout and one regression case.",
        "hardware_risk": "Unverified generic architecture; confirm resource fit before tuning.",
        "is_fallback": True,
    }
    base.update(values)
    return Plan(**base)


def fallback_initial_plans(max_families: int = DEFAULT_MAX_FAMILIES) -> List[Plan]:
    """Generic hardware strategies used only when initial planning fails twice.

    These are deliberately not the old reduction-only portfolio: they cover a
    direct multi-core vector pipeline, a Cube/Vector mixed strategy and a
    staged multi-kernel strategy, leaving applicability to the programmer.
    """
    plans = [
        _fallback_plan(
            family_id="fallback-vector-tiling",
            title="Direct output-tiled multi-core Vector pipeline",
            compute_unit="vector",
            work_partition=(
                "Partition independent output elements (or rows) across AI cores; "
                "each block owns a disjoint output region."
            ),
            dataflow="GM -> UB tiles -> Vector compute -> GM, with explicit tails and multi-buffering.",
            sync_model="No cross-core synchronization; every output element has one owner.",
            output_ownership="Each output element is written by exactly one block.",
            applicable_shapes="All cases; any shape where independent output work can be tiled.",
            change=(
                "Implement the operator as a tiled Vector kernel: host tiling that maps "
                "independent output work to blocks, UB-sized tiles with tail handling, "
                "and a single owner per output element."
            ),
            target_cases=(1,),
            validation_focus="All public cases; largest shape and a non-divisible tail.",
        ),
        _fallback_plan(
            family_id="fallback-cube-vector",
            title="Cube and Vector cooperation for contraction-heavy phases",
            compute_unit="mix",
            work_partition=(
                "Tile the contraction/matrix-like phase into Cube blocks (L1/L0 tiles); "
                "Vector handles epilogue, elementwise and reduction phases."
            ),
            dataflow="GM -> L1 -> L0A/L0B -> Cube -> L0C -> UB -> Vector epilogue -> GM.",
            sync_model="Pipeline synchronization inside each core; stream-ordered kernels if multiple phases.",
            output_ownership="Cube block ownership for contraction outputs; Vector owns epilogue writes.",
            applicable_shapes=(
                "Tasks whose dominant math is a matmul/contraction. If the operator has "
                "no such structure, implement the closest legal mixed variant and record the deviation."
            ),
            change=(
                "Use the Cube unit for the dominant contraction and Vector code for the "
                "remaining math, with explicit L1/L0 tiling and bounded UB epilogue buffers."
            ),
            target_cases=(1,),
            validation_focus="All public cases; verify numerical ordering and dtype behavior of the Cube path.",
        ),
        _fallback_plan(
            family_id="fallback-staged-pipeline",
            title="Staged multi-kernel pipeline with bounded GM scratch",
            compute_unit="vector",
            work_partition=(
                "Partition work into independent local phases; cross-block dependencies are "
                "resolved by a stream-ordered second phase over a bounded scratch buffer."
            ),
            dataflow="Phase 1: GM -> UB -> local result -> GM scratch. Phase 2: GM scratch -> UB -> final GM output.",
            sync_model="Stream-ordered kernel boundary; no in-kernel cross-core barriers assumption.",
            output_ownership="Each final output element has one phase-2 owner; phase-1 scratch is private per block.",
            applicable_shapes=(
                "Operators with cross-block scan/reduction or global dependencies. If the "
                "task has no such dependency, implement the direct pipeline and record the deviation."
            ),
            change=(
                "Split the operator into a local phase plus a bounded merge/fixup phase, "
                "using GM scratch sized explicitly against the task shapes."
            ),
            target_cases=(1,),
            validation_focus="All public cases; verify the phase boundary preserves tie/NaN/index semantics.",
        ),
    ]
    count = max(1, min(3, int(max_families)))
    return plans[:count]


def fallback_optimization_plan(
    *,
    family_id: str,
    target_cases: Sequence[int],
    profile: Optional[Mapping[str, Any]] = None,
    recent_candidates: Sequence[Mapping[str, Any]] = (),
) -> Plan:
    """One deterministic optimize plan when the planner session fails.

    It is deliberately narrow: use the formal per-case timings (and the profile
    report when available) to name one hotspot and make one focused change.
    Every attempt is still decided by the official evaluator.
    """
    cases = tuple(int(case) for case in target_cases if int(case) > 0)[:MAX_TARGET_CASES] or (1,)
    bottleneck_kind, unknown_basis = "unknown", ""
    basis = "Planner session unavailable; inferred from formal per-case latency only. Do not claim a measured hardware bottleneck."
    repeated = [str(item.get("plan_id") or "") for item in recent_candidates if item.get("status") == "SUCCESS" and item.get("plan_id")]
    note = (" Avoid repeating these already-evaluated plan ids: " + ", ".join(repeated[-3:]) + ".") if repeated else ""
    change = (
        "Read the parent source and formal per-case results, identify the dominant cost "
        "on the target cases, and make one focused improvement (tiling, pipeline overlap, "
        "dataflow, or work partition) that preserves the parent's correct algorithm." + note
    )
    work_partition = "Preserve the parent's output ownership; adjust block/tiling geometry only with evidence."
    if isinstance(profile, Mapping):
        for case in profile.get("cases") or []:
            diagnosis = (case or {}).get("diagnosis") or {}
            candidate = str(diagnosis.get("bottleneck") or "").strip().lower()
            if candidate in BOTTLENECK_KINDS and candidate != "unknown":
                bottleneck_kind = candidate
                basis = f"Profile report case {case.get('case_number')} diagnosis: {candidate} ({diagnosis.get('confidence', 'unknown')} confidence)."
                break
            if candidate == "unknown" and not unknown_basis:
                unknown_basis = f"Profile report case {case.get('case_number')} diagnosis: unknown ({diagnosis.get('confidence', 'unknown')} confidence)."
        if bottleneck_kind == "unknown":
            hotspot = detect_profile_hotspot(profile)
            if hotspot and hotspot["kind"] == "parallelism":
                bottleneck_kind = "parallelism"
                p50 = f"{hotspot['p50_us']} us" if hotspot["p50_us"] is not None else "unknown"
                basis = f"Profile report case {hotspot['case_number']} kernel {hotspot['kernel_name']} ran single-block (block_dims={hotspot['block_dims']}, p50_us={p50})."
                change = ("Repartition the single-block hotspot across AI cores using multi-core work partitioning or multi-pass local-plus-merge decomposition with bounded GM scratch." + note)
                work_partition = "Replace single-block ownership with multi-core work partitioning across AI cores (or multi-pass local-plus-merge); assign each block a disjoint output or scratch slice."
            elif hotspot and hotspot["kind"] == "compute":
                bottleneck_kind = "compute"
                p50 = f"{hotspot['p50_us']} us" if hotspot["p50_us"] is not None else "unknown"
                basis = f"Profile report case {hotspot['case_number']} kernel {hotspot['kernel_name']} is scalar-bound (aiv_scalar_ratio={hotspot['aiv_scalar_ratio']}%, p50_us={p50})."
                change = ("Vectorize the scalar-bound hotspot loop with AscendC vector intrinsics or add multi-shape dispatch for the hot shapes instead of keeping the scalar loop." + note)
                work_partition = "Keep or refine multi-core output partitioning while replacing the scalar inner loop with vectorized UB tiles or shape-specialized dispatch."
            elif unknown_basis:
                basis = unknown_basis
    return _fallback_plan(
        phase=OPTIMIZE,
        family_id=family_id or "fallback-family",
        title="Focused optimization of the measured hotspot",
        bottleneck_kind=bottleneck_kind,
        bottleneck_basis=basis,
        bottleneck_is_inference=not profile_is_available(profile),
        target_cases=cases,
        change=change,
        source_locations=("submission/",),
        work_partition=work_partition,
        resource_limits="Stay within the parent's on-chip budget; re-check tail and non-divisible shapes.",
        validation_focus="Target cases plus a separate regression case; compile and smoke before delivery. The controller performs the formal evaluation.",
        is_fallback=True,
    )


# source-location alignment (omission detection, never a verdict)


def _normalize_location(value: str) -> str:
    text = str(value or "").strip().replace("\\", "/")
    # Locations may include a line number, symbol, or human description after
    # the file path. Those annotations are not part of the source filename.
    match = re.match(r"^([^\s:()]+\.[A-Za-z0-9_]+)(?=[:\s(]|$)", text)
    if match:
        text = match.group(1)
    for prefix in ("./submission/", "submission/", "./"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    return text.strip("/")


def check_plan_alignment(
    plan: Mapping[str, Any] | Plan,
    parent_files: Mapping[str, bytes],
    child_files: Mapping[str, bytes],
) -> Dict[str, Any]:
    """Compare the plan's declared locations with the actual source change.

    The result is advisory: it surfaces planned locations that were not touched
    so the controller can record an omission, while the formal evaluator keeps
    full authority over correctness and performance.
    """
    data = plan.to_dict() if isinstance(plan, Plan) else dict(plan)
    changed = sorted(
        path for path in child_files if parent_files.get(path) != child_files[path]
    )
    removed = sorted(set(parent_files) - set(child_files))
    planned = [
        location
        for location in (
            _normalize_location(item) for item in data.get("source_locations") or []
        )
        if location
    ]
    touched: List[str] = []
    untouched: List[str] = []
    for location in planned:
        matched = any(
            path == location or path.startswith(location + "/") for path in changed
        ) or any(
            path == location or path.startswith(location + "/") for path in removed
        )
        (touched if matched else untouched).append(location)
    return {
        "plan_id": data.get("plan_id", ""),
        "planned": planned,
        "planned_touched": touched,
        "planned_untouched": [
            location for location in untouched if location and location != "."
        ],
        "changed_paths": changed[:50],
        "removed_paths": removed[:50],
        "note": (
            "Advisory omission check only: an untouched planned location may be "
            "intentional; the programmer records deviations in change_intent.json "
            "and the official evaluator owns the verdict."
        ),
    }


def _json_value(value: Any) -> Any:
    """Deep JSON-safe copy: plan-contract fields nest mappings and tuples."""
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


__all__ = [
    "BOTTLENECK_KINDS",
    "COMPLEXITY_KEYS",
    "COMPUTE_UNITS",
    "DEFAULT_MAX_FAMILIES",
    "INITIAL",
    "MAX_FALSIFIERS",
    "MAX_FORMAL_REPORT_CASES",
    "MAX_REQUIRED_STEPS",
    "MAX_TARGET_CASES",
    "OPTIMIZE",
    "PLAN_KINDS",
    "PLAN_PHASES",
    "Plan",
    "PlanningRequest",
    "check_plan_alignment",
    "extract_json_object",
    "fallback_initial_plans",
    "fallback_optimization_plan",
    "formal_case_report",
    "format_plan_id",
    "planning_response_schema",
    "parse_initial_plans",
    "parse_optimization_plans",
    "render_initial_brief",
    "render_plan",
    "validate_plan_payload",
]
