"""Post-eval causal attribution grounding verifier and 3-state soft-retirement lifecycle."""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from cannbench_adapter.fsutil import finite_float, utc_now
from control_plane.memory.handbook.code_utils import (
    _API_STRONG_TOKENS,
    _CPP_KEYWORDS,
    _strip_cpp_comments,
)
from control_plane.memory.handbook.models import (
    FAST_RECIPE_MIN_SPEEDUP,
    LIFECYCLE_STATES,
    MAX_RECENT_ATTRIBUTIONS,
    POSITIVE_STATUSES,
    SLOW_BASELINE_MIN_SPEEDUP,
    CardAttributionVerdict,
    normalize_operator_name,
)


_GENERIC_ATTRIBUTION_TOKENS = frozenset({
    "910b2", "ascend", "ascendc", "cann", "success", "error", "runtime", "compile",
    "correctness", "performance", "kernel", "host", "tiling", "float", "half",
    "bfloat16", "int32", "int64", "uint32", "uint8", "vector", "cube", "tensor",
    "norm_quant_elem", "tensor_core", "aggregation_scan_select", "indexed_memory",
    "elementwise", "normalization", "reduction", "prefix_scan", "sort_select",
    "matrix_contraction", "positive_recipe", "correct_slow_baseline", "negative_pitfall",
    "hw_constraint_rule", "hw_verified_repair",
})


def _card_characteristic_symbols(entry: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Return (strong_api_tokens, distinctive_keywords) for code-diff grounding."""
    blob = "\n".join(
        str(entry.get(k) or "")
        for k in ("code_snippet", "strategy_rule", "hardware_constraint", "title")
    )
    strong = [tok for tok in _API_STRONG_TOKENS if tok in blob]
    distinctive: list[str] = []
    for kw in (entry.get("keywords") or ()):
        clean = str(kw or "").strip()
        low = clean.lower()
        if len(clean) >= 4 and low not in _GENERIC_ATTRIBUTION_TOKENS and low not in _CPP_KEYWORDS:
            if clean not in distinctive:
                distinctive.append(clean)
    return strong, distinctive


def _symbol_hits_haystack(symbol: str, haystack: str, haystack_lower: str) -> bool:
    clean = str(symbol or "").strip().rstrip("(")
    if len(clean) < 3:
        return False
    low = clean.lower()
    if low in _GENERIC_ATTRIBUTION_TOKENS or low in _CPP_KEYWORDS:
        return False
    if clean in haystack:
        return True
    if re.search(rf"\b{re.escape(low)}\b", haystack_lower):
        return True
    return False


def verify_card_attributions(
    raw_verdicts: Sequence[Mapping[str, Any] | CardAttributionVerdict],
    *,
    recalled_entries: Sequence[Mapping[str, Any]],
    source_read_ids: Sequence[str] = (),
    record: Mapping[str, Any],
    parent_record: Mapping[str, Any] | None = None,
    parent_to_child_diff: str = "",
    child_files: Mapping[str, str] | None = None,
) -> list[CardAttributionVerdict]:
    """Deterministically ground-check LLM/fallback card attributions against code diff & formal outcome (INV-01)."""
    entry_by_id: dict[str, Mapping[str, Any]] = {
        str(e.get("id") or ""): e
        for e in recalled_entries
        if isinstance(e, Mapping) and e.get("id")
    }
    reads_set = {str(x) for x in source_read_ids if x}
    allowed_ids = set(entry_by_id) | reads_set

    status = str(record.get("status") or "").strip().upper()
    speedup = finite_float(
        record.get("speedup_vs_official")
        if record.get("speedup_vs_official") is not None
        else record.get("speedup")
    )
    parent_status = str((parent_record or {}).get("status") or "").strip().upper()
    parent_speedup = finite_float(
        (parent_record or {}).get("speedup_vs_official")
        if (parent_record or {}).get("speedup_vs_official") is not None
        else (parent_record or {}).get("speedup")
    )
    target_norm_op = normalize_operator_name(str(record.get("operator") or ""))

    if parent_to_child_diff and parent_to_child_diff.strip():
        added_lines = [
            ln[1:] for ln in parent_to_child_diff.splitlines()
            if ln.startswith("+") and not ln.startswith("+++")
        ]
        raw_haystack = "\n".join(added_lines) if added_lines else parent_to_child_diff
    elif child_files:
        raw_haystack = "\n".join(str(v or "") for v in child_files.values())
    else:
        raw_haystack = ""
    haystack = _strip_cpp_comments(raw_haystack)
    haystack_lower = haystack.lower()

    verified: list[CardAttributionVerdict] = []
    seen_ids: set[str] = set()
    for item in raw_verdicts:
        if isinstance(item, CardAttributionVerdict):
            data = item.model_dump()
        elif isinstance(item, Mapping):
            data = dict(item)
        else:
            continue
        cid = str(data.get("card_id") or "").strip()
        if not cid or cid not in allowed_ids or cid in seen_ids:
            continue
        seen_ids.add(cid)

        raw_v = str(data.get("verdict") or "IGNORED_NOOP").strip().upper()
        if raw_v not in {"ADOPTED_HELPFUL", "ADOPTED_HARMFUL", "IGNORED_NOOP"}:
            raw_v = "IGNORED_NOOP"
        conf = str(data.get("confidence") or "medium").strip().lower()
        if conf not in {"high", "medium", "low"}:
            conf = "medium"
        matched_syms = [
            str(s).strip() for s in (data.get("matched_symbols") or ())
            if str(s).strip()
        ]
        was_read = cid in reads_set
        card = entry_by_id.get(cid, {})
        downgraded = ""
        final_verdict = raw_v

        if raw_v in {"ADOPTED_HELPFUL", "ADOPTED_HARMFUL"}:
            # 1) Code-diff / child-source symbol grounding check
            grounded_syms = [s for s in matched_syms if _symbol_hits_haystack(s, haystack, haystack_lower)]
            card_strong, card_distinct = _card_characteristic_symbols(card)
            strong_hits = [s for s in card_strong if _symbol_hits_haystack(s, haystack, haystack_lower)]
            distinct_hits = [s for s in card_distinct if _symbol_hits_haystack(s, haystack, haystack_lower)]

            # If the attributor explicitly claimed matched_symbols, require at least one claimed
            # symbol to actually appear in the code diff (prevents generic boilerplate rescue).
            if matched_syms:
                code_grounded = bool(grounded_syms)
            else:
                code_grounded = bool(strong_hits or len(distinct_hits) >= 2)
            if not code_grounded:
                final_verdict = "IGNORED_NOOP"
                downgraded = "no_code_diff_match"
            else:
                matched_syms = list(dict.fromkeys([*grounded_syms, *strong_hits, *distinct_hits]))[:12]

        if final_verdict == "ADOPTED_HELPFUL":
            # 2a) Formal outcome directionality hard gate for HELPFUL (INV-01)
            card_norm_op = str(
                card.get("normalized_operator")
                or normalize_operator_name(str(card.get("operator") or ""))
            )
            is_tier1 = str(card.get("tier") or "") == "hardware_general"
            is_cross_op = bool(target_norm_op and card_norm_op != target_norm_op)
            repaired_from_fail = bool(parent_status and parent_status not in POSITIVE_STATUSES)
            first_success_fast = (
                (not parent_status or parent_status == "ROOT")
                and speedup is not None
                and speedup >= FAST_RECIPE_MIN_SPEEDUP
            )
            improved_5pct = (
                parent_speedup is not None
                and parent_speedup > 0
                and speedup is not None
                and speedup >= parent_speedup * 1.05
            )
            formal_gain = (
                status in POSITIVE_STATUSES
                and (is_cross_op or is_tier1)
                and (first_success_fast or repaired_from_fail or improved_5pct)
            )
            if not formal_gain:
                final_verdict = "IGNORED_NOOP"
                downgraded = "no_formal_gain"

        elif final_verdict == "ADOPTED_HARMFUL":
            # 2b) Formal outcome directionality hard gate for HARMFUL (INV-01)
            failed_status = status in {"COMPILE_ERROR", "RUNTIME_ERROR", "INCORRECT"}
            regressed_15pct = (
                status == "SUCCESS"
                and parent_speedup is not None
                and parent_speedup > 0
                and speedup is not None
                and speedup < parent_speedup * 0.85
            )
            sub_001_bottleneck = (
                status == "SUCCESS"
                and (speedup is None or speedup < SLOW_BASELINE_MIN_SPEEDUP)
            )
            if not (failed_status or regressed_15pct or sub_001_bottleneck):
                final_verdict = "IGNORED_NOOP"
                downgraded = "formal_outcome_improved"

        verified.append(CardAttributionVerdict(
            card_id=cid,
            verdict=final_verdict,  # type: ignore[arg-type]
            confidence=conf,  # type: ignore[arg-type]
            evidence_summary=str(data.get("evidence_summary") or ""),
            matched_symbols=matched_syms,
            was_source_read=was_read,
            downgraded_reason=downgraded,
        ))

    # Ensure every recalled/read card has an explicit verdict (default IGNORED_NOOP)
    for cid in dict.fromkeys([*(str(e.get("id") or "") for e in recalled_entries if e.get("id")), *source_read_ids]):
        if cid and cid not in seen_ids:
            verified.append(CardAttributionVerdict(
                card_id=cid,
                verdict="IGNORED_NOOP",
                confidence="low",
                evidence_summary="",
                matched_symbols=[],
                was_source_read=(cid in reads_set),
                downgraded_reason="",
            ))
            seen_ids.add(cid)

    return verified


def deterministic_card_attributions(
    *,
    recalled_entries: Sequence[Mapping[str, Any]],
    source_read_ids: Sequence[str] = (),
    record: Mapping[str, Any],
    parent_record: Mapping[str, Any] | None = None,
    parent_to_child_diff: str = "",
    child_files: Mapping[str, str] | None = None,
) -> list[CardAttributionVerdict]:
    """Deterministic attribution fallback when allow_llm=False or LLM is unavailable."""
    reads_set = {str(x) for x in source_read_ids if x}
    status = str(record.get("status") or "").strip().upper()
    speedup = finite_float(
        record.get("speedup_vs_official")
        if record.get("speedup_vs_official") is not None
        else record.get("speedup")
    )
    parent_speedup = finite_float(
        (parent_record or {}).get("speedup_vs_official")
        if (parent_record or {}).get("speedup_vs_official") is not None
        else (parent_record or {}).get("speedup")
    )
    if parent_to_child_diff and parent_to_child_diff.strip():
        added_lines = [
            ln[1:] for ln in parent_to_child_diff.splitlines()
            if ln.startswith("+") and not ln.startswith("+++")
        ]
        raw_haystack = "\n".join(added_lines) if added_lines else parent_to_child_diff
    elif child_files:
        raw_haystack = "\n".join(str(v or "") for v in child_files.values())
    else:
        raw_haystack = ""
    haystack = _strip_cpp_comments(raw_haystack)
    haystack_lower = haystack.lower()

    is_negative_outcome = (
        status in {"COMPILE_ERROR", "RUNTIME_ERROR", "INCORRECT"}
        or (status == "SUCCESS" and (speedup is None or speedup < SLOW_BASELINE_MIN_SPEEDUP))
        or (
            status == "SUCCESS"
            and parent_speedup is not None
            and parent_speedup > 0
            and speedup is not None
            and speedup < parent_speedup * 0.85
        )
    )

    proposals: list[dict[str, Any]] = []
    for entry in recalled_entries:
        cid = str(entry.get("id") or "").strip()
        if not cid:
            continue
        card_strong, card_distinct = _card_characteristic_symbols(entry)
        strong_hits = [s for s in card_strong if _symbol_hits_haystack(s, haystack, haystack_lower)]
        distinct_hits = [s for s in card_distinct if _symbol_hits_haystack(s, haystack, haystack_lower)]
        was_read = cid in reads_set
        adopted = (was_read and bool(strong_hits or distinct_hits)) or (len(strong_hits) >= 2)
        if adopted:
            verdict = "ADOPTED_HARMFUL" if is_negative_outcome else "ADOPTED_HELPFUL"
            syms = list(dict.fromkeys([*strong_hits, *distinct_hits]))[:8]
            proposals.append({
                "card_id": cid,
                "verdict": verdict,
                "confidence": "medium" if was_read else "low",
                "matched_symbols": syms,
                "evidence_summary": (
                    f"Deterministic match ({'source_read' if was_read else 'diff_api_overlap'}): "
                    f"symbols={', '.join(syms[:4])}; status={status}"
                ),
            })
        else:
            proposals.append({
                "card_id": cid,
                "verdict": "IGNORED_NOOP",
                "confidence": "low",
                "matched_symbols": [],
                "evidence_summary": "",
            })
    return verify_card_attributions(
        proposals,
        recalled_entries=recalled_entries,
        source_read_ids=source_read_ids,
        record=record,
        parent_record=parent_record,
        parent_to_child_diff=parent_to_child_diff,
        child_files=child_files,
    )



def _merge_usage_counters(target: dict[str, Any], donor: Mapping[str, Any]) -> None:
    for field in (
        "recalled_count",
        "source_read_count",
        "helpful_count",
        "harmful_count",
        "adopted_helpful_count",
        "adopted_harmful_count",
        "ignored_noop_count",
    ):
        target[field] = max(int(target.get(field) or 0), int(donor.get(field) or 0))
    # Keep helpful_count/adopted_helpful_count & harmful_count/adopted_harmful_count synced
    h_val = max(int(target.get("helpful_count") or 0), int(target.get("adopted_helpful_count") or 0))
    b_val = max(int(target.get("harmful_count") or 0), int(target.get("adopted_harmful_count") or 0))
    target["helpful_count"] = h_val
    target["adopted_helpful_count"] = h_val
    target["harmful_count"] = b_val
    target["adopted_harmful_count"] = b_val

    for list_field in ("recalled_by_nodes", "source_read_by_nodes", "attributed_by_nodes", "verified_transitions"):
        merged = list(dict.fromkeys([*(target.get(list_field) or ()), *(donor.get(list_field) or ())]))
        target[list_field] = merged
    if donor.get("verified_transfers") and not target.get("verified_transfers"):
        target["verified_transfers"] = list(donor["verified_transfers"])
    if donor.get("recent_attributions"):
        existing_attr = list(target.get("recent_attributions") or ())
        seen_keys = {(a.get("run_id"), a.get("node_id")) for a in existing_attr if isinstance(a, Mapping)}
        for a in donor["recent_attributions"]:
            if isinstance(a, Mapping) and (a.get("run_id"), a.get("node_id")) not in seen_keys:
                existing_attr.append(dict(a))
                seen_keys.add((a.get("run_id"), a.get("node_id")))
        target["recent_attributions"] = existing_attr[-MAX_RECENT_ATTRIBUTIONS:]
    if donor.get("source_manifest_index") and not target.get("source_manifest_index"):
        target["source_manifest_index"] = list(donor["source_manifest_index"])
    if donor.get("created_at"):
        if not target.get("created_at") or str(donor["created_at"]) < str(target["created_at"]):
            target["created_at"] = donor["created_at"]


def _set_lifecycle_state(
    entry: dict[str, Any],
    state: str,
    *,
    reason: str = "",
    dominated_by: str = "",
    now: str | None = None,
) -> bool:
    """Update lifecycle_state/active invariants on entry in-place; return True if state changed."""
    prev_state = str(entry.get("lifecycle_state") or ("retired" if entry.get("active", True) is False else "active"))
    ts = now or utc_now()
    changed = prev_state != state
    entry["lifecycle_state"] = state
    entry["active"] = state != "retired"
    if reason:
        entry["lifecycle_reason"] = reason
    if dominated_by:
        entry["dominated_by"] = dominated_by
    if changed:
        entry["lifecycle_changed_at"] = ts
        entry["updated_at"] = ts
    return changed


def apply_lifecycle_transitions(
    entries: Mapping[str, Mapping[str, Any]],
    *,
    enabled: bool = True,
) -> dict[str, dict[str, Any]]:
    """Enforce active -> quarantine -> retired 3-state soft-retirement state machine."""
    out: dict[str, dict[str, Any]] = {
        str(eid): dict(raw)
        for eid, raw in entries.items()
        if isinstance(raw, Mapping)
    }
    now = utc_now()
    for entry in out.values():
        ls = str(entry.get("lifecycle_state") or "")
        if ls not in LIFECYCLE_STATES:
            ls = "retired" if entry.get("active", True) is False else "active"
            entry["lifecycle_state"] = ls
        entry["active"] = ls != "retired"
    if not enabled:
        return out

    # Precompute active positive_recipes by compute_pattern for pattern-dominance check
    active_pos_by_pattern: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for eid, entry in out.items():
        if (
            entry.get("lifecycle_state") == "active"
            and entry.get("subkind") == "positive_recipe"
        ):
            pat = str(entry.get("compute_pattern") or "")
            if pat:
                active_pos_by_pattern.setdefault(pat, []).append((eid, entry))

    for eid, entry in out.items():
        if entry.get("authority") != "formal_evaluator":
            continue
        state = str(entry.get("lifecycle_state") or "active")
        if state == "retired":
            entry["active"] = False
            continue

        h = int(entry.get("adopted_helpful_count", entry.get("helpful_count") or 0))
        b = int(entry.get("adopted_harmful_count", entry.get("harmful_count") or 0))
        adopted_total = h + b
        harmful_ratio = (b / adopted_total) if adopted_total > 0 else 0.0
        recalled = int(entry.get("recalled_count") or 0)
        src_reads = int(entry.get("source_read_count") or 0)
        subkind = str(entry.get("subkind") or "")

        # 1) High harmful ratio
        if state == "quarantine" and b >= 4 and harmful_ratio >= 0.50:
            _set_lifecycle_state(entry, "retired", reason="high_harmful_ratio", now=now)
            continue
        if b >= 4 and harmful_ratio >= 0.50:
            _set_lifecycle_state(entry, "retired", reason="high_harmful_ratio", now=now)
            continue
        if state == "active" and b >= 2 and harmful_ratio >= 0.40:
            _set_lifecycle_state(entry, "quarantine", reason="high_harmful_ratio", now=now)
            continue

        # 2) High recall zero adoption noise (Tier 1 hw_constraint_rule protected from zero-adoption retirement)
        if state == "quarantine" and recalled >= 45 and adopted_total == 0 and subkind != "hw_constraint_rule":
            _set_lifecycle_state(entry, "retired", reason="high_recall_zero_adoption", now=now)
            continue
        if state == "active" and recalled >= 25 and adopted_total == 0 and src_reads <= 1:
            _set_lifecycle_state(entry, "quarantine", reason="high_recall_zero_adoption", now=now)
            continue

        # 3) Weak recipe dominated within same compute_pattern
        if state == "active" and subkind == "positive_recipe":
            sp = finite_float(entry.get("speedup_vs_official"))
            pat = str(entry.get("compute_pattern") or "")
            if sp is not None and sp < 0.30 and h == 0 and recalled >= 15 and pat:
                dominators = [
                    other_id
                    for other_id, other in active_pos_by_pattern.get(pat, ())
                    if other_id != eid
                    and (finite_float(other.get("speedup_vs_official")) or 0.0) >= 2.0 * sp
                    and int(other.get("adopted_helpful_count", other.get("helpful_count") or 0)) >= 1
                ]
                if len(dominators) >= 3:
                    _set_lifecycle_state(
                        entry,
                        "quarantine",
                        reason="dominated_in_pattern",
                        dominated_by=dominators[0],
                        now=now,
                    )
                    continue

        # 4) Recovery from quarantine on sustained positive causal utility
        if state == "quarantine" and h >= 3 and harmful_ratio < 0.25:
            _set_lifecycle_state(entry, "active", reason="recovered_positive_utility", now=now)
            continue

    return out

