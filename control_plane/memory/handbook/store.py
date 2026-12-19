"""File-backed Skillbook store with flock-safe writes and causal feedback accounting."""
from __future__ import annotations

import fcntl
from pathlib import Path
from typing import Any, Mapping, Sequence

from cannbench_adapter.fsutil import atomic_write_json, atomic_write_text, finite_float, read_json, utc_now
from control_plane.memory.handbook.config import SkillbookConfig
from control_plane.memory.handbook_curation import (
    CURATION_MODES,
    CardAttributionVerdict,
    FAST_RECIPE_MIN_SPEEDUP,
    HandbookEntry,
    MAX_RECENT_ATTRIBUTIONS,
    POSITIVE_STATUSES,
    SCHEMA_VERSION,
    SLOW_BASELINE_MIN_SPEEDUP,
    apply_lifecycle_transitions,
    compute_handbook_stats,
    maintain_handbook_invariants,
    merge_entry_into_store,
    normalize_operator_name,
    render_handbook_markdown,
)


class SkillbookStore:
    """File-backed Skillbook store under memory_root (skills.json + HANDBOOK.md)."""

    def __init__(self, settings: SkillbookConfig) -> None:
        self.settings = settings
        self.root = Path(settings.memory_root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.skills_path = self.root / "skills.json"
        self.handbook_path = self.root / "HANDBOOK.md"
        self.lock_path = self.root / ".skillbook.lock"
        self._ensure_layout()

    def _ensure_layout(self) -> None:
        if not self.skills_path.is_file():
            self._write_payload({})

    def _serialize(self, entries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        clean = {str(k): dict(v) for k, v in entries.items() if isinstance(v, Mapping)}
        return {
            "schema_version": SCHEMA_VERSION,
            "skills": clean,
            "stats": compute_handbook_stats(clean),
            "updated_at": utc_now(),
        }

    def _write_payload(self, entries: Mapping[str, Mapping[str, Any]]) -> None:
        serialized = self._serialize(entries)
        atomic_write_json(self.skills_path, serialized, durable=True)
        atomic_write_text(
            self.handbook_path,
            render_handbook_markdown(serialized["skills"]),
            durable=True,
        )

    @staticmethod
    def _parse_payload(payload: Any) -> dict[str, dict[str, Any]]:
        if not isinstance(payload, Mapping):
            return {}
        raw_map = payload.get("skills")
        if raw_map is None:
            raw_map = payload.get("entries")
        if not raw_map:
            if payload.get("schema_version") is not None and str(payload.get("schema_version")) != SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported skills.json schema_version={payload.get('schema_version')!r}; expected {SCHEMA_VERSION!r}"
                )
            return {}
        if str(payload.get("schema_version", "")) != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported skills.json schema_version={payload.get('schema_version')!r}; expected {SCHEMA_VERSION!r}"
            )
        if not isinstance(raw_map, Mapping):
            raise ValueError("skills.json skills field must be an object")
        return {
            str(k): dict(v)
            for k, v in raw_map.items()
            if isinstance(v, Mapping)
        }

    def load(self) -> dict[str, dict[str, Any]]:
        payload = read_json(self.skills_path) or {}
        return self._parse_payload(payload)

    def _read_skills(self) -> dict[str, dict[str, Any]]:
        return self.load()

    def load_skill(self, skill_id: str) -> dict[str, Any] | None:
        return self.load().get(skill_id)

    def active_entries(
        self,
        *,
        hardware: str | None = None,
        include_quarantined: bool = True,
    ) -> list[dict[str, Any]]:
        """Return non-retired HandbookEntry dicts filtered optionally by hardware & lifecycle."""
        entries = self.load()
        rows: list[dict[str, Any]] = []
        target_hw = str(hardware or "").strip().lower()
        for entry in entries.values():
            ls = str(entry.get("lifecycle_state") or ("retired" if entry.get("active", True) is False else "active"))
            if entry.get("active", True) is False or ls == "retired":
                continue
            if not include_quarantined and ls == "quarantine":
                continue
            entry_hw = str(entry.get("hardware") or "").strip().lower()
            if target_hw and entry_hw and entry_hw != target_hw:
                continue
            rows.append(entry)
        return rows

    def upsert_and_maintain(
        self,
        entries_to_upsert: Sequence[Mapping[str, Any] | HandbookEntry],
        *,
        hardware: str = "",
        curation_mode: str | None = None,
        donor_candidates: Sequence[Mapping[str, Any]] = (),
        donor_files_map: Mapping[str, Mapping[str, str]] | None = None,
        observed_operators: Sequence[str] = (),
        require_formal: bool = True,
        hw_rule_mode: str | None = None,
        lifecycle_enabled: bool | None = None,
        semantic_skeleton_enabled: bool | None = None,
    ) -> tuple[dict[str, dict[str, Any]], list[str]]:
        """Atomically upsert entries, enforce curated invariants, and write skills.json + HANDBOOK.md."""
        mode = curation_mode or self.settings.curation_mode
        if mode not in CURATION_MODES:
            raise ValueError(f"Unsupported curation_mode={mode!r}")
        eff_hw_rule_mode = hw_rule_mode or self.settings.hw_rule_mode
        eff_lifecycle = self.settings.lifecycle_enabled if lifecycle_enabled is None else bool(lifecycle_enabled)
        eff_skeleton = (
            self.settings.semantic_skeleton_enabled
            if semantic_skeleton_enabled is None
            else bool(semantic_skeleton_enabled)
        )

        prepared: list[dict[str, Any]] = []
        for item in entries_to_upsert:
            d = item.model_dump() if isinstance(item, HandbookEntry) else dict(item)
            if require_formal and d.get("authority") != "formal_evaluator":
                raise ValueError("Skillbook mutations require authority='formal_evaluator'")
            prepared.append(d)

        with self.lock_path.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            entries = self.load()
            touched_ids: list[str] = []
            for item in prepared:
                eid = merge_entry_into_store(entries, item)
                if eid not in touched_ids:
                    touched_ids.append(eid)

            if mode == "curated":
                entries = maintain_handbook_invariants(
                    entries,
                    hardware=hardware,
                    donor_candidates=donor_candidates,
                    donor_files_map=donor_files_map,
                    observed_operators=observed_operators,
                    hw_rule_mode=eff_hw_rule_mode,
                    lifecycle_enabled=eff_lifecycle,
                    semantic_skeleton_enabled=eff_skeleton,
                )
            elif eff_lifecycle:
                entries = apply_lifecycle_transitions(entries, enabled=True)

            self._write_payload(entries)
            kept_touched = [eid for eid in touched_ids if eid in entries]
            return entries, kept_touched or touched_ids

    def record_usage_and_feedback(
        self,
        *,
        run_id: str,
        node_id: str,
        operator: str,
        status: str,
        speedup: Any = None,
        parent_status: str = "",
        parent_speedup: Any = None,
        failure_sig_hash: str = "",
        recalled_ids: Sequence[str] = (),
        source_read_ids: Sequence[str] = (),
        attributions: Sequence[CardAttributionVerdict | Mapping[str, Any]] = (),
        attribution_mode: str | None = None,
    ) -> list[str]:
        """Idempotently record objective recall, source-read, and causal/heuristic outcome counters."""
        clean_recalled = list(dict.fromkeys(str(x) for x in recalled_ids if x))
        clean_reads = list(dict.fromkeys(str(x) for x in source_read_ids if x))
        attr_by_id: dict[str, CardAttributionVerdict] = {}
        for item in attributions:
            if isinstance(item, CardAttributionVerdict):
                attr_by_id[item.card_id] = item
            elif isinstance(item, Mapping) and item.get("card_id"):
                attr_by_id[str(item["card_id"])] = CardAttributionVerdict(**dict(item))
        if not clean_recalled and not clean_reads and not attr_by_id:
            return []

        eff_attr_mode = attribution_mode or self.settings.attribution_mode
        node_ref = f"{run_id}:{node_id}"
        norm_op = normalize_operator_name(operator) or str(operator or "").lower()
        sp = finite_float(speedup)
        p_sp = finite_float(parent_speedup)
        speedup_delta = (sp - p_sp) if (sp is not None and p_sp is not None) else None
        recalled_set = set(clean_recalled)
        reads_set = set(clean_reads)

        with self.lock_path.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            entries = self.load()
            updated_ids: list[str] = []
            now = utc_now()

            for rid in dict.fromkeys([*clean_recalled, *clean_reads, *attr_by_id.keys()]):
                if rid not in entries:
                    continue
                entry = dict(entries[rid])
                changed = False

                if rid in recalled_set:
                    rec_nodes = list(entry.get("recalled_by_nodes") or ())
                    if node_ref not in rec_nodes:
                        rec_nodes.append(node_ref)
                        entry["recalled_by_nodes"] = rec_nodes
                        entry["recalled_count"] = int(entry.get("recalled_count") or 0) + 1
                        changed = True

                        if eff_attr_mode == "v3_heuristic":
                            entry_norm_op = str(
                                entry.get("normalized_operator")
                                or normalize_operator_name(str(entry.get("operator") or ""))
                            )
                            is_cross_op = bool(norm_op and entry_norm_op != norm_op)
                            improved_over_parent = (
                                (sp is not None and p_sp is not None and sp > p_sp)
                                or (
                                    bool(parent_status)
                                    and parent_status not in POSITIVE_STATUSES
                                    and status == "SUCCESS"
                                    and sp is not None
                                    and sp >= SLOW_BASELINE_MIN_SPEEDUP
                                )
                            )
                            if (
                                is_cross_op
                                and status == "SUCCESS"
                                and ((sp is not None and sp >= FAST_RECIPE_MIN_SPEEDUP) or improved_over_parent)
                            ):
                                h_next = int(entry.get("adopted_helpful_count", entry.get("helpful_count") or 0)) + 1
                                entry["helpful_count"] = h_next
                                entry["adopted_helpful_count"] = h_next
                                transfers = list(entry.get("verified_transfers") or ())
                                transfers.append({
                                    "run_id": run_id,
                                    "node_id": node_id,
                                    "operator": operator,
                                    "normalized_operator": norm_op,
                                    "status": status,
                                    "speedup": sp,
                                })
                                entry["verified_transfers"] = transfers

                if rid in reads_set:
                    src_nodes = list(entry.get("source_read_by_nodes") or ())
                    if node_ref not in src_nodes:
                        src_nodes.append(node_ref)
                        entry["source_read_by_nodes"] = src_nodes
                        entry["source_read_count"] = int(entry.get("source_read_count") or 0) + 1
                        changed = True

                        if eff_attr_mode == "v3_heuristic":
                            failed_same_sig = (
                                status in {"COMPILE_ERROR", "RUNTIME_ERROR", "INCORRECT"}
                                and bool(failure_sig_hash)
                                and str(entry.get("failure_signature_hash") or "") == failure_sig_hash
                            )
                            copied_slow_to_sub_001 = (
                                entry.get("subkind") == "correct_slow_baseline"
                                and status == "SUCCESS"
                                and (sp is None or sp < SLOW_BASELINE_MIN_SPEEDUP)
                            )
                            if failed_same_sig or copied_slow_to_sub_001:
                                b_next = int(entry.get("adopted_harmful_count", entry.get("harmful_count") or 0)) + 1
                                entry["harmful_count"] = b_next
                                entry["adopted_harmful_count"] = b_next

                if eff_attr_mode == "post_eval_causal":
                    verdict_obj = attr_by_id.get(rid)
                    if verdict_obj is None and (rid in recalled_set or rid in reads_set):
                        verdict_obj = CardAttributionVerdict(
                            card_id=rid,
                            verdict="IGNORED_NOOP",
                            confidence="low",
                            was_source_read=(rid in reads_set),
                        )
                    if verdict_obj is not None:
                        attr_nodes = list(entry.get("attributed_by_nodes") or ())
                        if node_ref not in attr_nodes:
                            attr_nodes.append(node_ref)
                            entry["attributed_by_nodes"] = attr_nodes
                            changed = True
                            if verdict_obj.verdict == "ADOPTED_HELPFUL":
                                h_next = int(entry.get("adopted_helpful_count", entry.get("helpful_count") or 0)) + 1
                                entry["adopted_helpful_count"] = h_next
                                entry["helpful_count"] = h_next
                                transfers = list(entry.get("verified_transfers") or ())
                                transfers.append({
                                    "run_id": run_id,
                                    "node_id": node_id,
                                    "operator": operator,
                                    "normalized_operator": norm_op,
                                    "status": status,
                                    "speedup": sp,
                                    "matched_symbols": list(verdict_obj.matched_symbols),
                                })
                                entry["verified_transfers"] = transfers
                            elif verdict_obj.verdict == "ADOPTED_HARMFUL":
                                b_next = int(entry.get("adopted_harmful_count", entry.get("harmful_count") or 0)) + 1
                                entry["adopted_harmful_count"] = b_next
                                entry["harmful_count"] = b_next
                            else:
                                entry["ignored_noop_count"] = int(entry.get("ignored_noop_count") or 0) + 1

                            recent = list(entry.get("recent_attributions") or ())
                            recent.append({
                                "run_id": run_id,
                                "node_id": node_id,
                                "operator": operator,
                                "verdict": verdict_obj.verdict,
                                "evidence_summary": verdict_obj.evidence_summary,
                                "speedup_delta": speedup_delta,
                                **({"downgraded_reason": verdict_obj.downgraded_reason} if verdict_obj.downgraded_reason else {}),
                            })
                            entry["recent_attributions"] = recent[-MAX_RECENT_ATTRIBUTIONS:]

                if changed:
                    entry["updated_at"] = now
                    entries[rid] = entry
                    updated_ids.append(rid)

            if updated_ids:
                if self.settings.lifecycle_enabled:
                    entries = apply_lifecycle_transitions(entries, enabled=True)
                self._write_payload(entries)
            return updated_ids

