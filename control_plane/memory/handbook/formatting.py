"""Retrieval helpers: bounded Bayesian utility, phase quotas, inline-manifest card formatting."""
from __future__ import annotations

import math
from typing import Any, Mapping


def _bounded_bayesian_utility(
    entry: Mapping[str, Any],
    *,
    alpha: float = 2.0,
    beta: float = 2.0,
    weight: float = 0.50,
    tau_n: float = 3.0,
) -> float:
    """Bounded empirical-Bayes utility bonus strictly in [-weight, +weight]."""
    h = int(entry.get("adopted_helpful_count", entry.get("helpful_count") or 0))
    b = int(entry.get("adopted_harmful_count", entry.get("harmful_count") or 0))
    n = h + b
    if n <= 0 or weight <= 0.0:
        return 0.0
    p_hat = (h + alpha) / (n + alpha + beta)
    confidence_scale = 1.0 - math.exp(-n / tau_n)
    return float(weight * (2.0 * p_hat - 1.0) * confidence_scale)


def _is_quarantined(entry: Mapping[str, Any]) -> bool:
    return str(entry.get("lifecycle_state") or "active") == "quarantine"


def _resolve_phase_quotas(
    phase: str,
    failure_kind: str,
    settings: Any,
    *,
    top_k: int,
    curated_top_k: int,
    curated_max_chars: int,
) -> tuple[int, int, int]:
    """Resolve effective (tier2_top_k, tier1_top_k, tier1_max_chars) by search phase."""
    if not bool(getattr(settings, "phase_aware_quotas", True)):
        return max(0, int(top_k)), max(0, int(curated_top_k)), max(0, int(curated_max_chars))

    is_debug = str(phase or "").strip().lower() == "debug" or bool(str(failure_kind or "").strip())
    if is_debug:
        phase_t2 = int(getattr(settings, "debug_recall_top_k", 4))
        phase_t1 = int(getattr(settings, "debug_curated_top_k", 4))
        phase_t1_chars = int(getattr(settings, "debug_curated_max_chars", 10000))
    else:
        phase_t2 = int(getattr(settings, "explore_recall_top_k", 6))
        phase_t1 = int(getattr(settings, "explore_curated_top_k", 2))
        phase_t1_chars = int(getattr(settings, "explore_curated_max_chars", 4000))

    cfg_t2 = int(getattr(settings, "recall_top_k", 5))
    cfg_t1 = int(getattr(settings, "curated_top_k", 4))
    cfg_t1_chars = int(getattr(settings, "curated_max_chars", 8000))

    eff_t2 = 0 if top_k <= 0 else (phase_t2 if top_k == cfg_t2 else min(int(top_k), phase_t2))
    eff_t1 = 0 if curated_top_k <= 0 else (phase_t1 if curated_top_k == cfg_t1 else min(int(curated_top_k), phase_t1))
    eff_t1_chars = (
        0
        if curated_max_chars <= 0
        else (phase_t1_chars if curated_max_chars == cfg_t1_chars else min(int(curated_max_chars), phase_t1_chars))
    )
    return max(0, eff_t2), max(0, eff_t1), max(0, eff_t1_chars)



def _finite_speedup(entry: Mapping[str, Any]) -> float | None:
    val = entry.get("speedup_vs_official")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None



def _format_handbook_entry(
    entry: Mapping[str, Any],
    *,
    allow_source: bool,
    budget: int,
    pattern_tier: int | None = None,
    inline_manifest: bool = True,
    semantic_skeleton: bool = True,
) -> str:
    if budget < 80:
        return ""
    eid = str(entry.get("id") or "")
    tier = str(entry.get("tier") or "")
    subkind = str(entry.get("subkind") or "")
    op = str(entry.get("operator") or "")
    pattern = str(entry.get("compute_pattern") or "")
    family = str(entry.get("pattern_family") or "")
    sp = _finite_speedup(entry)
    speed_str = f"{sp:.3f}x" if sp is not None else "n/a"

    header_parts = [f"[Skillbook] {eid}", f"tier={tier}", f"subkind={subkind}"]
    if op:
        header_parts.append(f"op={op}")
    if pattern:
        header_parts.append(f"pattern={pattern}")
    if family:
        header_parts.append(f"family={family}")

    lines: list[str] = [" | ".join(header_parts)]
    if _is_quarantined(entry):
        q_reason = str(entry.get("lifecycle_reason") or "low_utility")
        lines.append(f"[Quarantined: {q_reason}]")
    if pattern_tier == 1:
        lines.append("[Cross-pattern fallback — adapt host/UB mechanics only]")
    if subkind == "correct_slow_baseline":
        lines.append("[Correctness baseline ONLY (0.01x–0.10x) — do NOT copy for cross-operator perf]")

    title = str(entry.get("title") or "").strip()
    if title:
        lines.append(f"Title: {title}")

    h_cnt = int(entry.get("adopted_helpful_count", entry.get("helpful_count") or 0))
    b_cnt = int(entry.get("adopted_harmful_count", entry.get("harmful_count") or 0))
    usage = (
        f"Outcome/Usage: status={entry.get('status') or 'n/a'} speedup={speed_str} "
        f"helpful={h_cnt} "
        f"harmful={b_cnt} "
        f"recalled={int(entry.get('recalled_count') or 0)} "
        f"source_read={int(entry.get('source_read_count') or 0)}"
    )
    obs = entry.get("operators_observed") or ()
    if tier == "hardware_general" and obs:
        usage += f" ops_observed={','.join(str(x) for x in obs[:8])}"
    lines.append(usage)

    trigger = str(entry.get("trigger_condition") or "").strip()
    if trigger:
        lines.append(f"Trigger: {trigger}")
    constraint = str(entry.get("hardware_constraint") or "").strip()
    if constraint:
        lines.append(f"Constraint: {constraint}")
    strategy = str(entry.get("strategy_rule") or "").strip()
    if strategy:
        lines.append(f"Strategy: {strategy}")

    if subkind in {"negative_pitfall", "hw_verified_repair"} and entry.get("diagnostic_summary"):
        lines.append(f"Diagnostics: {str(entry.get('diagnostic_summary'))[:300]}")

    run_id = str(entry.get("run_id") or "")
    source_ref = str(entry.get("source_ref") or "")
    manifest = entry.get("source_manifest_index") or ()
    if run_id or source_ref:
        src_line = f"Source: {run_id or 'unknown'}:{entry.get('node_id') or 'unknown'}"
        if allow_source and run_id and source_ref:
            if inline_manifest and manifest:
                src_line += f" | call read_experience_source(record_id={eid!r}, paths=[...]) using exact paths below"
            else:
                src_line += f" | call read_experience_source(record_id={eid!r}) if source matters"
        lines.append(src_line)

    if inline_manifest and manifest:
        manifest_lines = ["Files (pass exact paths to read_experience_source, no paths=[] needed):"]
        for item in manifest[:8]:
            if not isinstance(item, Mapping) or not item.get("path"):
                continue
            path_str = str(item["path"])
            n_lines = item.get("lines")
            line_tag = f" ({n_lines}L)" if isinstance(n_lines, int) and n_lines > 0 else ""
            syms = [str(s) for s in (item.get("symbols") or ()) if s][:4]
            sym_tag = f" [{', '.join(syms)}]" if syms else ""
            manifest_lines.append(f"  - {path_str}{line_tag}{sym_tag}")
        if len(manifest_lines) > 1:
            candidate_core = "\n".join([*lines, *manifest_lines])
            if len(candidate_core) <= budget:
                lines.extend(manifest_lines)

    core_text = "\n".join(lines)
    snippet = str(entry.get("code_snippet") or "").strip()
    if snippet:
        if semantic_skeleton:
            # All-or-nothing semantic skeleton: never truncate mid-statement or mid-line!
            snippet_block = f"Code Skeleton:\n{snippet}"
            combined = f"{core_text}\n{snippet_block}"
            if len(combined) <= budget:
                return combined
            omit_note = "\n[Code skeleton omitted by recall budget; inspect exact files above via read_experience_source]"
            if len(core_text) + len(omit_note) <= budget:
                return core_text + omit_note
        else:
            snippet_block = f"Code Snippet / Diff:\n{snippet}"
            combined = f"{core_text}\n{snippet_block}"
            if len(combined) <= budget:
                return combined
            rem_for_snip = budget - len(core_text) - len("\nCode Snippet / Diff:\n") - 20
            if rem_for_snip >= 120:
                return f"{core_text}\nCode Snippet / Diff:\n{snippet[:rem_for_snip].rstrip()}\n..."

    if len(core_text) <= budget:
        return core_text
    suffix = "\n[truncated by recall budget]"
    if budget <= len(suffix) + 16:
        return core_text[:budget]
    return core_text[: budget - len(suffix)] + suffix


def _offer_source(
    result: dict[str, Any],
    entry: Mapping[str, Any],
    *,
    allow_source: bool,
    hardware: str,
    channel: str,
) -> None:
    if not allow_source:
        return
    run_id = str(entry.get("run_id") or "").strip()
    source_ref = str(entry.get("source_ref") or "").strip()
    if not run_id or not source_ref:
        return
    eid = str(entry.get("id") or "")
    identity = {
        "run_id": run_id,
        "candidate_id": entry.get("node_id"),
        "operator": entry.get("operator"),
        "hardware": entry.get("hardware") or hardware,
        "source_ref": source_ref,
        "status": entry.get("status"),
    }
    files = [
        str(item["path"])
        for item in (entry.get("source_manifest_index") or ())
        if isinstance(item, Mapping) and item.get("path")
    ]
    option: dict[str, Any] = {
        "record_id": eid,
        "record": identity,
        "complete": True,
        "origin_channel": channel,
    }
    if files:
        option["files"] = files
    result["source_options"].append(option)

