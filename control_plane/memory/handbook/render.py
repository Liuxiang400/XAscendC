"""Handbook statistics aggregation and Markdown rendering (including Retired Audit Index)."""
from __future__ import annotations

import json
from typing import Any, Mapping

from cannbench_adapter.fsutil import finite_float, utc_now
from control_plane.memory.handbook.models import SCHEMA_VERSION


def compute_handbook_stats(entries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    by_tier: dict[str, int] = {}
    by_subkind: dict[str, int] = {}
    by_family: dict[str, int] = {}
    by_lifecycle: dict[str, int] = {"active": 0, "quarantine": 0, "retired": 0}
    by_rule_origin: dict[str, int] = {"template_anchored": 0, "llm_emergent": 0}
    active_count = 0
    for entry in entries.values():
        if not isinstance(entry, Mapping):
            continue
        ls = str(entry.get("lifecycle_state") or ("retired" if entry.get("active", True) is False else "active"))
        if ls not in by_lifecycle:
            ls = "retired" if entry.get("active", True) is False else "active"
        by_lifecycle[ls] += 1
        if entry.get("active", True) is False or ls == "retired":
            continue
        active_count += 1
        tier = str(entry.get("tier") or "pattern_recipe")
        subkind = str(entry.get("subkind") or "unknown")
        family = str(entry.get("pattern_family") or "")
        by_tier[tier] = by_tier.get(tier, 0) + 1
        by_subkind[subkind] = by_subkind.get(subkind, 0) + 1
        if tier == "pattern_recipe" and family:
            by_family[family] = by_family.get(family, 0) + 1
        origin = str(entry.get("rule_origin") or "none")
        if origin in by_rule_origin:
            by_rule_origin[origin] += 1
    return {
        "total_entries": len(entries),
        "active_entries": active_count,
        "by_tier": by_tier,
        "by_subkind": by_subkind,
        "by_family": by_family,
        "by_lifecycle": by_lifecycle,
        "by_rule_origin": by_rule_origin,
    }


def _snippet_fence_lang(snippet: str) -> str:
    text = str(snippet or "").lstrip()
    if text.startswith(("--- a/", "+++ b/", "@@ ")):
        return "diff"
    return "cpp"


def render_handbook_markdown(entries: Mapping[str, Mapping[str, Any]]) -> str:
    """Render the Skillbook store as a crisp, human-readable HANDBOOK.md."""
    active = [
        dict(e) for e in entries.values()
        if isinstance(e, Mapping)
        and e.get("active", True) is not False
        and str(e.get("lifecycle_state") or "active") != "retired"
    ]
    retired = [
        dict(e) for e in entries.values()
        if isinstance(e, Mapping)
        and (e.get("active", True) is False or str(e.get("lifecycle_state") or "") == "retired")
    ]
    stats = compute_handbook_stats(entries)
    lines: list[str] = [
        "# AscendC Structured Kernel Handbook (Skillbook)",
        "",
        f"- **Schema Version**: `{SCHEMA_VERSION}`",
        f"- **Updated At**: `{utc_now()}`",
        f"- **Active/Quarantined Entries**: `{stats['active_entries']}` "
        f"(Tier 1 `hardware_general`: `{stats['by_tier'].get('hardware_general', 0)}`, "
        f"Tier 2 `pattern_recipe`: `{stats['by_tier'].get('pattern_recipe', 0)}`)",
        f"- **By Subkind**: `{json.dumps(stats['by_subkind'], ensure_ascii=False, sort_keys=True)}`",
        f"- **By Lifecycle**: `{json.dumps(stats['by_lifecycle'], ensure_ascii=False, sort_keys=True)}`",
        f"- **By Rule Origin**: `{json.dumps(stats['by_rule_origin'], ensure_ascii=False, sort_keys=True)}`",
        "",
    ]

    # Operator coverage table
    op_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for e in active:
        if e.get("tier") != "pattern_recipe":
            continue
        hw = str(e.get("hardware") or "910b2")
        op = str(e.get("normalized_operator") or e.get("operator") or "unknown")
        row = op_rows.setdefault((hw, op), {
            "operator": e.get("operator") or op,
            "pattern": e.get("compute_pattern") or "",
            "family": e.get("pattern_family") or "",
            "best_speedup": None,
            "tier_label": "pitfall_only",
            "pitfalls": 0,
        })
        sub = str(e.get("subkind") or "")
        sp = finite_float(e.get("speedup_vs_official"))
        if sub == "positive_recipe":
            row["tier_label"] = "positive_recipe (>=0.10x)"
            if sp is not None and (row["best_speedup"] is None or sp > row["best_speedup"]):
                row["best_speedup"] = sp
        elif sub == "correct_slow_baseline":
            if row["tier_label"] == "pitfall_only":
                row["tier_label"] = "slow_baseline (0.01x-0.10x)"
            if sp is not None and (row["best_speedup"] is None or sp > row["best_speedup"]):
                row["best_speedup"] = sp
        elif sub == "negative_pitfall":
            row["pitfalls"] += 1

    if op_rows:
        lines.extend([
            "## Operator Coverage",
            "",
            "| Hardware | Operator | Pattern | Family | Best Speedup | Status | Pitfalls |",
            "|---|---|---|---|---:|---|---:|",
        ])
        for (hw, _), row in sorted(op_rows.items()):
            sp_str = f"{row['best_speedup']:.3f}x" if row["best_speedup"] is not None else "n/a"
            lines.append(
                f"| `{hw}` | `{row['operator']}` | `{row['pattern']}` | `{row['family']}` "
                f"| `{sp_str}` | {row['tier_label']} | {row['pitfalls']} |"
            )
        lines.append("")

    # Section 1: Tier 1 hardware_general
    lines.extend(["## 1. 通用硬件约束与 ABI 规范 (Tier 1: `hardware_general`)", ""])
    tier1 = [e for e in active if e.get("tier") == "hardware_general"]
    tier1.sort(key=lambda e: (
        0 if e.get("subkind") == "hw_constraint_rule" else 1,
        -len(e.get("operators_observed") or ()),
        str(e.get("id") or ""),
    ))
    if not tier1:
        lines.extend(["_No Tier 1 entries recorded yet._", ""])
    else:
        for e in tier1:
            sp = finite_float(e.get("speedup_vs_official"))
            sp_str = f"{sp:.3f}x" if sp is not None else "n/a"
            ref_short = str(e.get("source_ref") or "")[:12] or "none"
            obs = ", ".join(str(x) for x in (e.get("operators_observed") or ())) or str(e.get("normalized_operator") or "n/a")
            ls = str(e.get("lifecycle_state") or "active")
            origin = str(e.get("rule_origin") or "none")
            lines.extend([
                f"### `{e.get('id')}` — {e.get('title')}",
                f"- **Subkind**: `{e.get('subkind')}` | **Origin**: `{origin}` | **Lifecycle**: `{ls}` | **Observed Ops**: `{obs}` | **Donor**: `{e.get('operator')}` (`{sp_str}`, `source_ref={ref_short}`)",
                f"- **Usage**: `recalled={e.get('recalled_count', 0)}`, `source_read={e.get('source_read_count', 0)}`, `helpful={e.get('helpful_count', 0)}`, `harmful={e.get('harmful_count', 0)}`, `noop={e.get('ignored_noop_count', 0)}`, `verified_fixes={e.get('verified_fix_count', 0)}`",
                f"- **触发条件**: {e.get('trigger_condition')}",
                f"- **硬件/ABI 约束**: {e.get('hardware_constraint')}",
                f"- **核心做法**: {e.get('strategy_rule')}",
            ])
            snippet = str(e.get("code_snippet") or "").strip()
            if snippet:
                lang = _snippet_fence_lang(snippet)
                lines.extend(["", f"```{lang}", snippet, "```"])
            lines.append("")

    # Section 2: Tier 2 pattern_recipe
    lines.extend(["## 2. 算子家族与模式配方 (Tier 2: `pattern_recipe`)", ""])
    tier2 = [e for e in active if e.get("tier") == "pattern_recipe"]
    if not tier2:
        lines.extend(["_No Tier 2 entries recorded yet._", ""])
    else:
        families = sorted({str(e.get("pattern_family") or "family:unknown") for e in tier2})
        for family in families:
            fam_entries = [e for e in tier2 if str(e.get("pattern_family") or "family:unknown") == family]
            lines.extend([f"### Family: `{family}`", ""])
            for subkind_label, subkind_key in (
                ("Positive Recipes (`>= 0.10x`)", "positive_recipe"),
                ("Correctness Baselines (`0.01x–0.10x` — temporary correctness fallback ONLY; DO NOT use for cross-op perf transfer)", "correct_slow_baseline"),
                ("Negative Pitfalls (`< 0.01x` or Failed)", "negative_pitfall"),
            ):
                bucket = [e for e in fam_entries if e.get("subkind") == subkind_key]
                if not bucket:
                    continue
                bucket.sort(key=lambda e: (
                    -(finite_float(e.get("speedup_vs_official")) or -1.0),
                    str(e.get("id") or ""),
                ))
                lines.extend([f"#### {subkind_label}", ""])
                for e in bucket:
                    sp = finite_float(e.get("speedup_vs_official"))
                    sp_str = f"{sp:.3f}x" if sp is not None else "n/a"
                    ls = str(e.get("lifecycle_state") or "active")
                    lines.extend([
                        f"- **`{e.get('id')}`** — {e.get('title')}",
                        f"  - **Meta**: op=`{e.get('operator')}`, pattern=`{e.get('compute_pattern')}`, status=`{e.get('status')}`, speedup=`{sp_str}`, score_eligible=`{e.get('score_eligible')}`, lifecycle=`{ls}`",
                        f"  - **Usage**: `recalled={e.get('recalled_count', 0)}`, `source_read={e.get('source_read_count', 0)}`, `helpful={e.get('helpful_count', 0)}`, `harmful={e.get('harmful_count', 0)}`, `noop={e.get('ignored_noop_count', 0)}`",
                        f"  - **触发条件**: {e.get('trigger_condition')}",
                        f"  - **硬件/ABI 约束**: {e.get('hardware_constraint')}",
                        f"  - **核心做法**: {e.get('strategy_rule')}",
                    ])
                    if subkind_key == "negative_pitfall" and e.get("diagnostic_summary"):
                        lines.append(f"  - **诊断摘要**: {str(e.get('diagnostic_summary'))[:360]}")
                    snippet = str(e.get("code_snippet") or "").strip()
                    if snippet:
                        lang = _snippet_fence_lang(snippet)
                        lines.extend(["", f"```{lang}", snippet, "```"])
                    lines.append("")

    if retired:
        lines.extend([
            "## 3. Retired Audit Index",
            "",
            "| Card ID | Subkind | Operator | Reason | Dominated By |",
            "|---|---|---|---|---|",
        ])
        for e in sorted(retired, key=lambda x: str(x.get("id") or "")):
            lines.append(
                f"| `{e.get('id')}` | `{e.get('subkind')}` | `{e.get('operator')}` "
                f"| `{e.get('lifecycle_reason') or 'retired'}` | `{e.get('dominated_by') or ''}` |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
