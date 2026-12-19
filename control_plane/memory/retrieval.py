"""Dual-channel pattern-, family-, phase-, and utility-aware retrieval for Skillbook."""
from __future__ import annotations

import hashlib
import math
import re
import time
from typing import Any, Mapping, Sequence

from rank_bm25 import BM25Okapi

from control_plane.memory.handbook.formatting import (
    _bounded_bayesian_utility,
    _finite_speedup,
    _format_handbook_entry,
    _is_quarantined,
    _offer_source,
    _resolve_phase_quotas,
)
from control_plane.memory.handbook_curation import normalize_operator_name
from control_plane.memory.patterns import computation_pattern, computation_pattern_family

ERRORS = (OSError, ValueError, RuntimeError, TimeoutError)

_ERROR_QUERY_RE = re.compile(
    r"(?:compile|runtime|incorrect|error|fail|fault|ez\d{3,}|507\d{3}|nan|mismatch|overflow|align|abi|tiling|barrier|sync)",
    re.IGNORECASE,
)



def _tokenize(text: str) -> list[str]:
    camel = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(text or ""))
    camel = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", camel)
    tokens: list[str] = []
    for tok in re.findall(r"[a-z0-9_]+", camel.lower()):
        if len(tok) <= 1:
            continue
        tokens.append(tok)
        if "_" in tok:
            for sub in tok.split("_"):
                if len(sub) > 1:
                    tokens.append(sub)
    return tokens


def _entry_run_ids(entry: Mapping[str, Any]) -> set[str]:
    runs: set[str] = set()
    if entry.get("run_id"):
        runs.add(str(entry["run_id"]))
    return runs


def _exact_match(query: str, entry: Mapping[str, Any]) -> bool:
    eid = str(entry.get("id") or "")
    candidates = [eid]
    run_id = str(entry.get("run_id") or "")
    node_id = str(entry.get("node_id") or "")
    if run_id and node_id:
        candidates.append(f"{run_id}:{node_id}")
    if node_id:
        candidates.append(node_id)
    return any(
        re.search(r"(?<![\w:-])" + re.escape(val) + r"(?![\w-])", query)
        for val in candidates
        if val
    )


def _bm25_scores(entries: Sequence[Mapping[str, Any]], query: str) -> dict[str, float]:
    if not entries:
        return {}
    query_tokens = _tokenize(query)
    if not query_tokens:
        return {str(e.get("id") or ""): 0.0 for e in entries}
    corpus = [
        _tokenize(
            " ".join(
                part
                for part in (
                    str(e.get("id") or ""),
                    str(e.get("title") or ""),
                    str(e.get("trigger_condition") or ""),
                    str(e.get("hardware_constraint") or ""),
                    str(e.get("strategy_rule") or ""),
                    str(e.get("diagnostic_summary") or ""),
                    " ".join(str(k) for k in (e.get("keywords") or ())),
                    " ".join(str(op) for op in (e.get("operators_observed") or ())),
                    str(e.get("operator") or ""),
                    str(e.get("compute_pattern") or ""),
                    str(e.get("pattern_family") or ""),
                    str(e.get("stage") or ""),
                )
                if part
            )
        )
        for e in entries
    ]
    raw = None
    try:
        bm25 = BM25Okapi(corpus)
        raw = bm25.get_scores(query_tokens)
    except (ValueError, TypeError, ZeroDivisionError):
        raw = None
    if raw is not None:
        max_score = max((float(v) for v in raw), default=0.0)
        if max_score > 0:
            return {
                str(e.get("id") or ""): max(0.0, float(val)) / max_score
                for e, val in zip(entries, raw)
            }
    qset = set(query_tokens)
    return {
        str(e.get("id") or ""): (len(qset & set(doc)) / len(qset)) if doc else 0.0
        for e, doc in zip(entries, corpus)
    }



def _rank_tier1(
    entries: Sequence[Mapping[str, Any]],
    *,
    query: str,
    phase: str,
    failure_kind: str,
    ranking_mode: str = "bounded_bayesian",
    bayesian_alpha: float = 2.0,
    bayesian_beta: float = 2.0,
    utility_weight: float = 0.50,
    phase_aware_quotas: bool = True,
) -> list[dict[str, Any]]:
    lex = _bm25_scores(entries, query)
    is_debug_context = (
        str(phase or "").lower() == "debug"
        or bool(str(failure_kind or "").strip())
        or bool(_ERROR_QUERY_RE.search(query))
    )
    q_tokens = set(_tokenize(query + " " + str(failure_kind or "")))
    fk_low = str(failure_kind or "").lower()

    ranked: list[dict[str, Any]] = []
    for entry in entries:
        eid = str(entry.get("id") or "")
        subkind = str(entry.get("subkind") or "")
        stage = str(entry.get("stage") or "").lower()
        exact = _exact_match(query, entry)
        sim = lex.get(eid, 0.0)
        obs_count = len(entry.get("operators_observed") or ())
        net_fb = (
            int(entry.get("adopted_helpful_count", entry.get("helpful_count") or 0))
            - int(entry.get("adopted_harmful_count", entry.get("harmful_count") or 0))
        )
        quarantined = _is_quarantined(entry)
        utility_bonus = _bounded_bayesian_utility(
            entry, alpha=bayesian_alpha, beta=bayesian_beta, weight=utility_weight
        )
        quarantine_penalty = -0.40 if quarantined else 0.0
        explore_rule_bonus = (
            0.10 if (phase_aware_quotas and not is_debug_context and subkind == "hw_constraint_rule") else 0.0
        )
        t1_score = 0.8 * sim + 0.15 * min(obs_count, 6) / 6.0 + utility_bonus + quarantine_penalty + explore_rule_bonus

        debug_boost = 0
        if is_debug_context and subkind == "hw_verified_repair":
            diag_tokens = set(_tokenize(
                f"{stage} {entry.get('diagnostic_summary') or ''} {' '.join(entry.get('keywords') or ())}"
            ))
            if (stage and stage in fk_low) or (stage and stage in q_tokens) or (q_tokens & diag_tokens):
                debug_boost = 2
            else:
                debug_boost = 1

        ranked.append({
            "entry": entry,
            "id": eid,
            "exact": exact,
            "debug_boost": debug_boost,
            "similarity": sim,
            "obs_count": obs_count,
            "net_feedback": net_fb,
            "utility_bonus": utility_bonus,
            "quarantined": quarantined,
            "t1_score": t1_score,
        })

    if ranking_mode == "bounded_bayesian":
        ranked.sort(
            key=lambda item: (
                -int(item["exact"]),
                -int(item["debug_boost"]),
                -round(item["t1_score"], 4),
                item["id"],
            )
        )
    else:
        ranked.sort(
            key=lambda item: (
                -int(item["exact"]),
                -int(item["debug_boost"]),
                -round(item["similarity"], 4),
                -item["obs_count"],
                -item["net_feedback"],
                item["id"],
            )
        )
    return ranked


def _select_tier1(ranked: Sequence[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    """Prefer active (or exact-ID) Tier 1 entries; backfill with quarantined only if active < limit."""
    if limit <= 0 or not ranked:
        return []
    primary = [item for item in ranked if item["exact"] or not item.get("quarantined")]
    if len(primary) >= limit:
        return primary[:limit]
    selected = list(primary)
    seen = {item["id"] for item in selected}
    for item in ranked:
        if len(selected) >= limit:
            break
        if item["id"] not in seen:
            selected.append(item)
            seen.add(item["id"])
    return selected[:limit]


def _rank_tier2(
    entries: Sequence[Mapping[str, Any]],
    *,
    query: str,
    phase: str,
    failure_kind: str,
    target_operator: str = "",
    target_pattern: str,
    target_family: str,
    self_run_id: str,
    ranking_mode: str = "bounded_bayesian",
    bayesian_alpha: float = 2.0,
    bayesian_beta: float = 2.0,
    utility_weight: float = 0.50,
) -> list[dict[str, Any]]:
    lex = _bm25_scores(entries, query)
    is_debug = str(phase or "").lower() == "debug"
    q_tokens = set(_tokenize(query + " " + str(failure_kind or "")))
    fk_low = str(failure_kind or "").lower()
    target_norm_op = normalize_operator_name(target_operator)

    ranked: list[dict[str, Any]] = []
    for entry in entries:
        eid = str(entry.get("id") or "")
        subkind = str(entry.get("subkind") or "")
        exact = _exact_match(query, entry)
        is_cross_run = bool(self_run_id) and (self_run_id not in _entry_run_ids(entry))

        pat = str(entry.get("compute_pattern") or computation_pattern(str(entry.get("operator") or "")))
        fam = str(entry.get("pattern_family") or computation_pattern_family(pat))
        if pat == target_pattern:
            pattern_tier = 3
        elif fam == target_family and not target_family.startswith("family:operator:"):
            pattern_tier = 2
        else:
            pattern_tier = 1

        entry_norm_op = str(
            entry.get("normalized_operator")
            or normalize_operator_name(str(entry.get("operator") or ""))
            or ""
        )
        is_cross_op_slow_baseline = (
            subkind == "correct_slow_baseline"
            and bool(target_norm_op)
            and entry_norm_op != target_norm_op
        )
        op_component_match = (
            subkind == "positive_recipe"
            and bool(entry_norm_op)
            and bool(target_norm_op)
            and entry_norm_op != target_norm_op
            and (entry_norm_op in target_norm_op or target_norm_op in entry_norm_op)
        )

        sim = lex.get(eid, 0.0)
        stage = str(entry.get("stage") or "").lower()
        diag_tokens = set(_tokenize(
            f"{stage} {entry.get('diagnostic_summary') or ''} {' '.join(entry.get('keywords') or ())}"
        ))
        failure_match = (
            (bool(stage) and (stage in fk_low or stage in q_tokens))
            or bool(q_tokens & diag_tokens)
            or (sim > 0.0)
        )

        if is_debug:
            if subkind == "negative_pitfall" and failure_match:
                quality_tier = 3
            elif subkind == "positive_recipe":
                quality_tier = 2
            elif subkind == "negative_pitfall":
                quality_tier = 1
            elif is_cross_op_slow_baseline:
                quality_tier = 0
            else:
                quality_tier = 1
        else:
            if subkind == "positive_recipe":
                quality_tier = 3
            elif subkind == "correct_slow_baseline" and not is_cross_op_slow_baseline:
                quality_tier = 2
            elif subkind == "negative_pitfall":
                quality_tier = 1
            else:
                quality_tier = 0

        sp = _finite_speedup(entry)
        if subkind == "positive_recipe" and sp is not None and sp > 0:
            speedup_score = min(2.0, math.log10(max(sp, 0.01)) + 1.0)
        else:
            speedup_score = 0.0
        net_fb = (
            int(entry.get("adopted_helpful_count", entry.get("helpful_count") or 0))
            - int(entry.get("adopted_harmful_count", entry.get("harmful_count") or 0))
        )
        component_boost = 0.75 if op_component_match else 0.0
        quarantined = _is_quarantined(entry)
        utility_bonus = _bounded_bayesian_utility(
            entry, alpha=bayesian_alpha, beta=bayesian_beta, weight=utility_weight
        )
        quarantine_penalty = -0.40 if quarantined else 0.0
        if ranking_mode == "bounded_bayesian":
            combined = speedup_score + 0.8 * sim + utility_bonus + component_boost + quarantine_penalty
        else:
            combined = speedup_score + 0.8 * sim + 0.1 * net_fb + component_boost

        ranked.append({
            "entry": entry,
            "id": eid,
            "subkind": subkind,
            "exact": exact,
            "is_cross_run": is_cross_run,
            "pattern_tier": pattern_tier,
            "quality_tier": quality_tier,
            "is_cross_op_slow_baseline": is_cross_op_slow_baseline,
            "op_component_match": op_component_match,
            "similarity": sim,
            "speedup_score": speedup_score,
            "net_feedback": net_fb,
            "utility_bonus": utility_bonus,
            "quarantined": quarantined,
            "combined_score": combined,
        })

    ranked.sort(
        key=lambda item: (
            -int(item["exact"]),
            -int(item["is_cross_run"]),
            int(bool(item["quarantined"]) and not item["exact"]),
            -int(item["pattern_tier"]),
            -int(item["quality_tier"]),
            -round(item["combined_score"], 6),
            item["id"],
        )
    )
    return ranked


def _select_tier2(
    ranked: Sequence[dict[str, Any]],
    *,
    limit: int,
    phase: str,
) -> tuple[list[dict[str, Any]], bool]:
    if limit <= 0 or not ranked:
        return [], False

    is_debug = str(phase or "").lower() == "debug"
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    seen_pos_ops: set[str] = set()
    pitfall_count = 0

    def _norm_op(item: Mapping[str, Any]) -> str:
        e = item["entry"]
        return str(e.get("normalized_operator") or str(e.get("operator") or "").lower() or item["id"])

    # 1) Exact ID matches first
    for item in ranked:
        if item["exact"] and len(selected) < limit:
            selected.append(item)
            selected_ids.add(item["id"])
            if item["subkind"] in {"positive_recipe", "correct_slow_baseline"}:
                seen_pos_ops.add(_norm_op(item))
            elif item["subkind"] == "negative_pitfall":
                pitfall_count += 1

    # 2) Primary pool: pattern_tier >= 2 (same pattern or same pattern family)
    primary_pool = [item for item in ranked if item["id"] not in selected_ids and item["pattern_tier"] >= 2]
    primary_positives = [item for item in primary_pool if item["subkind"] == "positive_recipe"]
    primary_same_baselines = [
        item for item in primary_pool
        if item["subkind"] == "correct_slow_baseline" and not item["is_cross_op_slow_baseline"]
    ]
    primary_cross_baselines = [
        item for item in primary_pool
        if item["is_cross_op_slow_baseline"]
    ]
    pos_base_in_primary = primary_positives + primary_same_baselines

    if is_debug:
        for item in primary_pool:
            if len(selected) >= limit:
                break
            if item["is_cross_op_slow_baseline"]:
                continue
            if item["subkind"] in {"positive_recipe", "correct_slow_baseline"}:
                nop = _norm_op(item)
                if nop in seen_pos_ops:
                    continue
                seen_pos_ops.add(nop)
            selected.append(item)
            selected_ids.add(item["id"])
    else:
        # In initial/optimize: prioritize positive_recipe > same-op correct_slow_baseline,
        # reserving at most 1 pitfall slot when limit >= 2 and positives/same-op baselines exist.
        primary_pitfalls = [item for item in primary_pool if item["subkind"] == "negative_pitfall"]
        reserve_pitfall = bool(primary_pitfalls and limit >= 2 and len(pos_base_in_primary) > 0)
        pos_cap = limit - 1 if reserve_pitfall else limit

        for item in pos_base_in_primary:
            if len(selected) >= pos_cap:
                break
            nop = _norm_op(item)
            if nop in seen_pos_ops:
                continue
            seen_pos_ops.add(nop)
            selected.append(item)
            selected_ids.add(item["id"])

        if primary_pitfalls and len(selected) < limit and pitfall_count < 1:
            top_pitfall = primary_pitfalls[0]
            selected.append(top_pitfall)
            selected_ids.add(top_pitfall["id"])
            pitfall_count += 1

        for item in pos_base_in_primary:
            if len(selected) >= limit:
                break
            if item["id"] in selected_ids:
                continue
            nop = _norm_op(item)
            if nop in seen_pos_ops:
                continue
            seen_pos_ops.add(nop)
            selected.append(item)
            selected_ids.add(item["id"])

    # 3) Cross-pattern fallback (pattern_tier == 1):
    # ONLY if fewer than top_k positive/same-op-baseline candidates exist in pattern_tier >= 2;
    # NEVER admit correct_slow_baseline or negative_pitfall as pattern_tier == 1 fallback!
    total_pos_base_tier2plus = sum(
        1 for item in ranked
        if item["pattern_tier"] >= 2
        and (
            item["subkind"] == "positive_recipe"
            or (item["subkind"] == "correct_slow_baseline" and not item["is_cross_op_slow_baseline"])
        )
    )
    used_cross_pattern = False
    if len(selected) < limit and total_pos_base_tier2plus < limit:
        fallback_positives = [
            item for item in ranked
            if item["id"] not in selected_ids
            and item["pattern_tier"] == 1
            and item["subkind"] == "positive_recipe"
        ]
        for item in fallback_positives:
            if len(selected) >= limit:
                break
            nop = _norm_op(item)
            if nop in seen_pos_ops:
                continue
            seen_pos_ops.add(nop)
            selected.append(item)
            selected_ids.add(item["id"])
            used_cross_pattern = True

    # 4) Backfill remaining slots:
    # (a) secondary positives/same-op-baselines in pattern_tier >= 2
    if len(selected) < limit:
        for item in pos_base_in_primary:
            if len(selected) >= limit:
                break
            if item["id"] not in selected_ids:
                selected.append(item)
                selected_ids.add(item["id"])
    # (b) secondary fallback positives in pattern_tier == 1
    if len(selected) < limit and total_pos_base_tier2plus < limit:
        for item in ranked:
            if len(selected) >= limit:
                break
            if (
                item["id"] not in selected_ids
                and item["pattern_tier"] == 1
                and item["subkind"] == "positive_recipe"
            ):
                selected.append(item)
                selected_ids.add(item["id"])
                used_cross_pattern = True
    # (c) cross-op correct_slow_baseline ONLY in pattern_tier >= 2 if slots remain after all positives
    if len(selected) < limit:
        for item in primary_cross_baselines:
            if len(selected) >= limit:
                break
            if item["id"] not in selected_ids:
                nop = _norm_op(item)
                if nop in seen_pos_ops:
                    continue
                seen_pos_ops.add(nop)
                selected.append(item)
                selected_ids.add(item["id"])
        for item in primary_cross_baselines:
            if len(selected) >= limit:
                break
            if item["id"] not in selected_ids:
                selected.append(item)
                selected_ids.add(item["id"])
    # (d) pitfalls when no positives/same-op baselines exist
    if len(selected) < limit and not pos_base_in_primary:
        for item in primary_pool:
            if len(selected) >= limit:
                break
            if item["id"] not in selected_ids and item["subkind"] == "negative_pitfall":
                selected.append(item)
                selected_ids.add(item["id"])

    return selected[:limit], used_cross_pattern



def recall_payload(
    publisher: Any,
    *,
    query_text: str,
    role: str,
    phase: str,
    operator: str = "",
    hardware: str = "",
    failure_kind: str = "",
    target_cases: Sequence[Any] = (),
    annotate: Sequence[str] = (),
    budget_chars: int = 32000,
    top_k: int = 5,
    curated_top_k: int = 4,
    curated_max_chars: int = 8000,
    include_trials: bool = False,
) -> dict[str, Any]:
    del annotate, include_trials
    if not isinstance(query_text, str) or not query_text.strip() or len(query_text) > 2000:
        raise ValueError("query_text must be an agent-written query of 1–2000 characters")
    query = query_text.strip()
    operator = operator or publisher.operator
    hardware = hardware or publisher.hardware
    pattern = computation_pattern(operator)
    family = computation_pattern_family(pattern)

    settings = publisher.settings
    budget = max(0, int(budget_chars))
    eff_top_k, eff_curated_top_k, eff_curated_max_chars = _resolve_phase_quotas(
        phase,
        failure_kind,
        settings,
        top_k=int(top_k),
        curated_top_k=int(curated_top_k),
        curated_max_chars=int(curated_max_chars),
    )
    limit = max(0, eff_top_k)
    knowledge_limit = max(0, eff_curated_top_k) if eff_curated_max_chars > 0 else 0
    knowledge_budget = (
        min(max(0, eff_curated_max_chars), max(0, budget - 600) if limit > 0 else budget)
        if knowledge_limit
        else 0
    )

    self_run_id = str(getattr(publisher, "run_id", "") or "")
    max_src = int(getattr(settings, "max_source_calls", 4))
    decoupled_src = bool(getattr(settings, "decoupled_source_quotas", True))
    t1_src = int(getattr(settings, "tier1_max_source_calls", 1))
    t2_src = int(getattr(settings, "tier2_max_source_calls", 4))
    allow_source = max_src > 0 and (not decoupled_src or (t1_src + t2_src) > 0)
    ranking_mode = str(getattr(settings, "ranking_mode", "bounded_bayesian"))
    b_alpha = float(getattr(settings, "bayesian_prior_alpha", 2.0))
    b_beta = float(getattr(settings, "bayesian_prior_beta", 2.0))
    b_weight = float(getattr(settings, "bayesian_utility_weight", 0.50))
    phase_aware = bool(getattr(settings, "phase_aware_quotas", True))
    inline_manifest = bool(getattr(settings, "inline_manifest_enabled", True))
    semantic_skeleton = bool(getattr(settings, "semantic_skeleton_enabled", True))

    audit: dict[str, Any] = {
        "query": {
            "text": query,
            "origin": "agent",
            "role": role,
            "phase": phase,
            "operator": operator,
            "hardware": hardware,
            "compute_pattern": pattern,
            "pattern_family": family,
            "failure_kind": failure_kind,
            "target_cases": list(target_cases),
        },
        "scope": "shared_live",
        "endpoint": settings.endpoint,
        "cross_run_only": True,
        "pattern_scope": pattern,
        "pattern_family": family,
        "ranking_mode": ranking_mode,
        "effective_quotas": {
            "phase_aware": phase_aware,
            "tier1_top_k": knowledge_limit,
            "tier1_max_chars": knowledge_budget,
            "tier2_top_k": limit,
        },
        "cross_pattern_fallback": False,
        "ranked": [],
        "curated": {"records": [], "budget": knowledge_budget, "ranked": []},
        "read_errors": [],
    }
    result: dict[str, Any] = {
        "text": "",
        "records": [],
        "source_options": [],
        "skipped": [],
        "status": "ok",
        "budget": {"soft": budget, "used": 0, "overflow": 0, "top1_forced": False},
        "audit": audit,
        "error": "",
    }
    if not budget or not (limit or knowledge_limit):
        audit["disabled"] = True
        return result

    started = time.monotonic()
    deadline = started + max(2.0, min(30.0, float(settings.timeout_seconds)))
    if time.monotonic() >= deadline:
        raise TimeoutError("skillbook search deadline exhausted")

    try:
        active = publisher.store.active_entries(hardware=hardware)
    except ERRORS as exc:
        audit["read_errors"].append({"action": "load", "error": f"{type(exc).__name__}: {exc}"[:250]})
        result["status"] = "unavailable"
        result["error"] = f"Recall channel errors: {type(exc).__name__}: {exc}"[:250]
        return result

    tier1_entries = [e for e in active if e.get("tier") == "hardware_general"]
    tier2_entries = [
        e for e in active
        if e.get("tier") != "hardware_general"
        and not (bool(self_run_id) and self_run_id in _entry_run_ids(e))
    ]

    # Channel 1: Tier 1 hardware_general
    knowledge_blocks: list[str] = []
    if knowledge_limit and knowledge_budget > 0 and tier1_entries:
        ranked_t1 = _rank_tier1(
            tier1_entries,
            query=query,
            phase=phase,
            failure_kind=failure_kind,
            ranking_mode=ranking_mode,
            bayesian_alpha=b_alpha,
            bayesian_beta=b_beta,
            utility_weight=b_weight,
            phase_aware_quotas=phase_aware,
        )
        audit["curated"]["ranked"] = [
            {
                "record_id": item["id"],
                "similarity": round(item["similarity"], 4),
                "debug_boost": item["debug_boost"],
                "ops_observed": item["obs_count"],
                "net_feedback": item["net_feedback"],
                "utility_bonus": round(item["utility_bonus"], 4),
                "t1_score": round(item["t1_score"], 4),
                "quarantined": bool(item["quarantined"]),
                "same_source_measurements": [],
            }
            for item in ranked_t1[: max(knowledge_limit * 2, 8)]
        ]
        selected_t1 = _select_tier1(ranked_t1, limit=knowledge_limit)
        for item in selected_t1:
            entry = item["entry"]
            used_ch1 = sum(len(b) for b in knowledge_blocks) + 2 * len(knowledge_blocks)
            rem_ch1 = knowledge_budget - used_ch1
            if rem_ch1 < 120:
                result["skipped"].append({"record_id": item["id"], "reason": "curated_budget"})
                continue
            entry_allows_source = allow_source and not (
                bool(self_run_id) and self_run_id in _entry_run_ids(entry)
            )
            block = _format_handbook_entry(
                entry,
                allow_source=entry_allows_source,
                budget=rem_ch1,
                inline_manifest=inline_manifest,
                semantic_skeleton=semantic_skeleton,
            )
            if not block:
                result["skipped"].append({"record_id": item["id"], "reason": "curated_budget"})
                continue
            knowledge_blocks.append(block)
            audit["curated"]["records"].append(item["id"])
            result["records"].append(item["id"])
            if entry_allows_source:
                _offer_source(
                    result,
                    entry,
                    allow_source=entry_allows_source,
                    hardware=hardware,
                    channel="knowledge",
                )

    ch1_chars = sum(len(b) for b in knowledge_blocks) + max(0, 2 * (len(knowledge_blocks) - 1))
    candidate_budget = max(0, budget - ch1_chars - (2 if knowledge_blocks and limit > 0 else 0))

    # Channel 2: Tier 2 pattern_recipe
    candidate_blocks: list[str] = []
    if limit > 0 and candidate_budget > 0 and tier2_entries:
        ranked_t2 = _rank_tier2(
            tier2_entries,
            query=query,
            phase=phase,
            failure_kind=failure_kind,
            target_operator=operator,
            target_pattern=pattern,
            target_family=family,
            self_run_id=self_run_id,
            ranking_mode=ranking_mode,
            bayesian_alpha=b_alpha,
            bayesian_beta=b_beta,
            utility_weight=b_weight,
        )
        audit["candidates"] = len(ranked_t2)
        audit["ranked"] = [
            {
                "skill_id": item["id"],
                "subkind": item["subkind"],
                "pattern_tier": item["pattern_tier"],
                "quality_tier": item["quality_tier"],
                "similarity": round(item["similarity"], 4),
                "combined_score": round(item["combined_score"], 4),
                "utility_bonus": round(item["utility_bonus"], 4),
                "quarantined": bool(item["quarantined"]),
                "net_feedback": item["net_feedback"],
                "run_id": item["entry"].get("run_id"),
                "operator": item["entry"].get("operator"),
            }
            for item in ranked_t2[: max(limit * 3, 12)]
        ]
        selected_t2, used_fallback = _select_tier2(ranked_t2, limit=limit, phase=phase)
        audit["cross_pattern_fallback"] = bool(used_fallback)

        for item in selected_t2:
            entry = item["entry"]
            used_ch2 = sum(len(b) for b in candidate_blocks) + 2 * len(candidate_blocks)
            rem_ch2 = candidate_budget - used_ch2
            if rem_ch2 < 120:
                result["skipped"].append({"record_id": item["id"], "reason": "summary_budget"})
                continue
            block = _format_handbook_entry(
                entry,
                allow_source=allow_source,
                budget=rem_ch2,
                pattern_tier=item["pattern_tier"],
                inline_manifest=inline_manifest,
                semantic_skeleton=semantic_skeleton,
            )
            if not block:
                result["skipped"].append({"record_id": item["id"], "reason": "summary_budget"})
                continue
            candidate_blocks.append(block)
            if item["id"] not in result["records"]:
                result["records"].append(item["id"])
            _offer_source(
                result,
                entry,
                allow_source=allow_source,
                hardware=hardware,
                channel="pattern_recipe",
            )

    all_blocks = [*knowledge_blocks, *candidate_blocks]
    text = "\n\n".join(all_blocks)
    if len(text) > budget:
        text = text[:budget]
    result["text"] = text
    audit["included"] = list(result["records"])
    audit["text_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    result["budget"].update(used=len(text), overflow=max(0, len(text) - budget))
    return result
