"""AscendC Structured Kernel Handbook (Skillbook): cross-run experience publisher and facade."""
from __future__ import annotations

import logging
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from cannbench_adapter.fsutil import atomic_write_json, read_json, utc_now
from control_plane.memory.handbook.config import (
    SkillbookConfig,
    configured_skillbook,
    reject_memory_reme,
)
from control_plane.memory.handbook.store import SkillbookStore
from control_plane.memory.handbook_curation import (
    AscendHandbookDistiller,
    CardAttributionVerdict,
    HandbookEntry,
    build_source_manifest_index,
    compute_unified_cpp_diff,
    deterministic_card_attributions,
    failure_signature_hash,
)
from control_plane.memory.patterns import computation_pattern
from control_plane.memory.recalled_source import RecalledSource
from control_plane.memory.run_identity import memory_run_id
from control_plane.memory.source_excerpt import SourceTextTooLarge


def enable_skillbook(config: dict[str, Any], condition: str) -> SkillbookConfig | None:
    """Attach Skillbook when backend and condition memory flag both enable it."""
    reject_memory_reme(config)
    memory = config.get("memory") or {}
    backend = memory.get("backend", "skillbook")
    if backend not in {"canonical", "skillbook"}:
        raise ValueError("memory.backend must be canonical or skillbook")
    config["agent"].pop("skillbook", None)
    config["agent"].pop("reme", None)
    if backend != "skillbook" or not config["conditions"][condition].get("memory"):
        return None
    raw_sb = dict(memory.get("skillbook") or {})
    settings = SkillbookConfig.parse(raw_sb)
    from control_plane.configuration import agent_backend
    if agent_backend(config) != "codex":
        raise ValueError("Skillbook integration currently requires the Codex backend")
    config["agent"]["skillbook"] = settings.to_dict()
    return settings



class ExperiencePublisher:
    """Publish formal evaluator observations through AscendHandbookDistiller."""

    def __init__(
        self,
        settings: SkillbookConfig,
        run_dir: Path | str,
        operator: str,
        hardware: str,
        source_loader=None,
        recall_source_loader=None,
        *,
        distiller: AscendHandbookDistiller | None = None,
        llm_model: str | None = None,
        llm_client: Any = None,
        allow_llm: bool = True,
    ) -> None:
        self.settings = settings
        self.store = SkillbookStore(settings)
        self.root = Path(run_dir)
        self.run_id = memory_run_id(self.root, create=True)
        self.operator = operator
        self.hardware = hardware
        self.source_loader = source_loader
        self.recall_source_loader = (
            recall_source_loader if recall_source_loader is not None
            else RecalledSource(
                Path(__file__).resolve().parents[2] / "artifacts",
                self.root,
                settings.source_run_dirs,
            )
        )
        self.distiller = (
            distiller if distiller is not None
            else AscendHandbookDistiller(
                settings,
                llm_model=llm_model,
                llm_client=llm_client,
                allow_llm=allow_llm,
            )
        )
        self._source_files_cache: dict[tuple[str, str], dict[str, str]] = {}
        self._manifest_files_cache: dict[tuple[str, str], dict[str, str]] = {}
        self.scene: list[dict[str, Any]] = []
        self.path = self.root / "experience_publication.json"
        self.state = read_json(self.path) or {"published": {}, "errors": {}}

    @staticmethod
    def _parse_recalled_source_files(loaded: Any, *, cpp_only: bool = True) -> dict[str, str]:
        if not isinstance(loaded, Mapping):
            return {}
        text = str(loaded.get("text") or "")
        if not text:
            return {}
        parts = re.split(r"(?:^|\n\n)// file: ([^\n]+)\n", text)
        if len(parts) < 3:
            return {}
        files: dict[str, str] = {}
        for idx in range(1, len(parts) - 1, 2):
            name = parts[idx].strip()
            if not cpp_only or name.endswith((".cpp", ".h")):
                files[name] = parts[idx + 1]
        return files

    def _load_archive_files(self, source_ref: str, *, run_id: str = "", cpp_only: bool = True) -> dict[str, str]:
        digest = str(source_ref or "").strip().lower()
        if not digest:
            return {}
        if self.source_loader is not None:
            try:
                blob = self.source_loader(digest)
                if isinstance(blob, Mapping):
                    return {
                        str(name): (
                            content.decode("utf-8", errors="replace")
                            if isinstance(content, (bytes, bytearray))
                            else str(content)
                        )
                        for name, content in blob.items()
                        if not cpp_only or str(name).endswith((".cpp", ".h"))
                    }
                if isinstance(blob, (bytes, bytearray)):
                    from cannbench_adapter.source_archive import archive_files

                    raw_files = archive_files(bytes(blob), digest)
                    return {
                        name: content.decode("utf-8", errors="replace")
                        for name, content in raw_files.items()
                        if not cpp_only or name.endswith((".cpp", ".h"))
                    }
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, LookupError) as exc:
                logging.getLogger(__name__).debug("source_loader failed for %s: %s", digest, exc)
        if self.recall_source_loader is not None:
            target_run = run_id or self.run_id
            try:
                loaded = self.recall_source_loader({"run_id": target_run, "source_ref": digest})
                return self._parse_recalled_source_files(loaded, cpp_only=cpp_only)
            except SourceTextTooLarge as exc:
                manifest = getattr(exc, "manifest", {}) or {}
                files_out: dict[str, str] = {}
                for entry in manifest.get("files") or ():
                    path = str((entry or {}).get("path") or "")
                    if cpp_only and not path.endswith((".cpp", ".h")):
                        continue
                    try:
                        part = self.recall_source_loader(
                            {"run_id": target_run, "source_ref": digest},
                            paths=[path],
                        )
                        files_out.update(self._parse_recalled_source_files(part, cpp_only=cpp_only))
                    except (OSError, ValueError, KeyError, TypeError, RuntimeError, LookupError) as part_exc:
                        logging.getLogger(__name__).debug(
                            "recall_source_loader failed for %s (%s): %s", digest, path, part_exc
                        )
                        continue
                return files_out
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, LookupError) as exc:
                logging.getLogger(__name__).debug("recall_source_loader failed for %s: %s", digest, exc)
        return {}

    def _load_source_files(self, source_ref: str, *, run_id: str = "") -> dict[str, str]:
        return self._load_archive_files(source_ref, run_id=run_id, cpp_only=True)

    def _cached_source_files(self, source_ref: str, *, run_id: str = "") -> dict[str, str]:
        digest = str(source_ref or "").strip().lower()
        if not digest:
            return {}
        target_run = run_id or self.run_id
        cache_key = (target_run, digest)
        if cache_key not in self._source_files_cache:
            self._source_files_cache[cache_key] = self._load_source_files(digest, run_id=target_run)
        return self._source_files_cache[cache_key]

    def _cached_manifest_files(self, source_ref: str, *, run_id: str = "") -> dict[str, str]:
        digest = str(source_ref or "").strip().lower()
        if not digest:
            return {}
        target_run = run_id or self.run_id
        cache_key = (target_run, digest)
        if cache_key not in self._manifest_files_cache:
            self._manifest_files_cache[cache_key] = self._load_archive_files(
                digest, run_id=target_run, cpp_only=False
            )
        return self._manifest_files_cache[cache_key]

    @staticmethod
    def _strip_leading_banner_comments(text: str) -> str:
        """Strip leading license/copyright/divider comment blocks at the top of a source file."""
        lines = str(text or "").splitlines()
        idx = 0
        total = len(lines)
        while idx < total:
            stripped = lines[idx].strip()
            if not stripped:
                idx += 1
                continue
            if stripped.startswith("//"):
                idx += 1
                continue
            if stripped.startswith("/*"):
                while idx < total and "*/" not in lines[idx]:
                    idx += 1
                if idx < total:
                    idx += 1
                continue
            break
        trimmed = "\n".join(lines[idx:]).lstrip("\n")
        return trimmed or str(text or "")

    @staticmethod
    def _preview_priority_key(name: str) -> tuple[int, str]:
        low = name.lower()
        is_cpp = low.endswith(".cpp")
        in_kernel_dir = "op_kernel" in low or "/kernel" in low or low.startswith("kernel")
        in_plugin_dir = "op_plugin" in low
        in_host_dir = "op_host" in low
        if in_kernel_dir and is_cpp:
            tier = 0
        elif is_cpp and not in_plugin_dir and not in_host_dir:
            tier = 1
        elif in_plugin_dir and is_cpp:
            tier = 2
        elif in_host_dir and is_cpp:
            tier = 3
        elif in_kernel_dir:
            tier = 4
        elif low.endswith(".h") and not in_host_dir:
            tier = 5
        else:
            tier = 6
        return (tier, name)

    def _source_diff_for_node(
        self,
        parent_record: Mapping[str, Any] | None,
        child_record: Mapping[str, Any],
    ) -> str:
        child_ref = str(child_record.get("source_ref") or "").strip()
        if not child_ref:
            return ""
        child_files = self._cached_source_files(
            child_ref, run_id=str(child_record.get("run_id") or self.run_id)
        )
        if not child_files:
            return ""
        parent_ref = str((parent_record or {}).get("source_ref") or "").strip()
        if parent_ref and parent_ref != child_ref:
            parent_files = self._cached_source_files(
                parent_ref, run_id=str((parent_record or {}).get("run_id") or self.run_id)
            )
            if parent_files:
                diff = compute_unified_cpp_diff(parent_files, child_files, max_chars=24000)
                if diff:
                    return diff
        budget = 45000
        ordered = sorted(child_files, key=self._preview_priority_key)
        rendered: list[tuple[str, str]] = []
        total_len = 0
        for name in ordered:
            cleaned = self._strip_leading_banner_comments(child_files[name])
            block = f"// file: {name}\n{cleaned}"
            rendered.append((name, block))
            total_len += len(block) + (2 if len(rendered) > 1 else 0)

        if total_len <= budget:
            return "\n\n".join(block for _, block in rendered)

        chunks: list[str] = []
        remaining = budget
        omitted: list[str] = []
        for idx, (name, block) in enumerate(rendered):
            sep = 2 if chunks else 0
            if remaining <= sep + 80:
                omitted.extend(n for n, _ in rendered[idx:])
                break
            if len(block) + sep <= remaining:
                chunks.append(block)
                remaining -= len(block) + sep
            else:
                snippet = block[: max(0, remaining - sep - 32)] + "\n// ... truncated (>45000 chars)"
                chunks.append(snippet)
                remaining = 0
                omitted.extend(n for n, _ in rendered[idx + 1 :])
                break
        if omitted:
            chunks.append(f"// omitted lower-priority files ({len(omitted)}): {', '.join(omitted[:12])}")
        return "\n\n".join(chunks)

    def _recalled_skill_ids_for_node(
        self,
        node_id: str,
        source_sha256: str | None,
        sessions: Sequence[Mapping[str, Any]],
    ) -> tuple[list[str], list[str]]:
        recall_dir = self.root / "recall_sessions"
        if not recall_dir.is_dir():
            return [], []
        session_ids: list[str] = []
        for sess in sessions:
            if not isinstance(sess, Mapping):
                continue
            if sess.get("node_id") == node_id or (
                source_sha256 and sess.get("node_archive_sha256") == source_sha256
            ):
                sid = str(sess.get("session_id") or "").strip()
                if sid:
                    session_ids.append(sid)
        recalled: list[str] = []
        source_reads: list[str] = []
        for sid in session_ids:
            for role in ("programmer", "planner"):
                state = read_json(recall_dir / f"{role}__{sid}.json")
                if not isinstance(state, Mapping):
                    continue
                for call in state.get("calls") or ():
                    if not isinstance(call, Mapping):
                        continue
                    call_status = call.get("status")
                    if call_status is not None and call_status not in {"completed", "partial"}:
                        continue
                    res = call.get("result") or {}
                    for rid in res.get("records") or ():
                        if isinstance(rid, str) and rid and rid not in recalled:
                            recalled.append(rid)
                for src_call in state.get("source_calls") or ():
                    if not isinstance(src_call, Mapping):
                        continue
                    if src_call.get("status") != "completed" or src_call.get("manifest_only"):
                        continue
                    rid = src_call.get("record_id")
                    if isinstance(rid, str) and rid and rid not in source_reads:
                        source_reads.append(rid)
        return recalled, source_reads

    def _publish(
        self,
        key: str,
        record: Mapping[str, Any],
        *,
        parent_record: Mapping[str, Any] | None = None,
        source_diff: str = "",
        recalled_skill_ids: Sequence[str] = (),
        source_read_ids: Sequence[str] = (),
    ) -> None:
        if str(record.get("authority") or "") != "formal_evaluator":
            return
        full_record = {
            **record,
            "compute_pattern": str(record.get("compute_pattern") or computation_pattern(self.operator)),
        }
        compact_record = {
            k: v for k, v in full_record.items()
            if k not in {"source_excerpt", "cases", "runtime", "source_projection", "source_manifest"}
        }
        previous = self.state["published"].get(key) or {}
        skip_compare = {
            "curation_engine",
            "skill_ids",
            "subkind",
            "title",
            "ace_engine",
            "key_insight",
            "reflection",
            "sm_error",
            "kope_effect",
            "kope_discounted_reward",
        }
        already_published = {
            k: v for k, v in previous.items() if k not in skip_compare
        } == {
            k: v for k, v in compact_record.items() if k not in skip_compare
        }
        sig_hash = failure_signature_hash(full_record)

        def _record_usage(
            attributions: Sequence[CardAttributionVerdict | Mapping[str, Any]] = (),
        ) -> None:
            if not recalled_skill_ids and not source_read_ids and not attributions:
                return
            self.store.record_usage_and_feedback(
                run_id=str(full_record.get("run_id") or self.run_id),
                node_id=str(full_record.get("candidate_id") or key),
                operator=str(full_record.get("operator") or self.operator),
                status=str(full_record.get("status") or ""),
                speedup=full_record.get("speedup_vs_official"),
                parent_status=str((parent_record or {}).get("status") or ""),
                parent_speedup=(parent_record or {}).get("speedup_vs_official"),
                failure_sig_hash=sig_hash,
                recalled_ids=recalled_skill_ids,
                source_read_ids=source_read_ids,
                attributions=attributions,
                attribution_mode=self.settings.attribution_mode,
            )

        if already_published:
            try:
                backfill_attrs: list[CardAttributionVerdict] = []
                if (
                    (recalled_skill_ids or source_read_ids)
                    and self.settings.attribution_mode == "post_eval_causal"
                ):
                    existing_entries = self.store.load()
                    recalled_entries = [
                        existing_entries[rid]
                        for rid in recalled_skill_ids
                        if rid in existing_entries
                    ]
                    c_ref = str(full_record.get("source_ref") or "").strip()
                    c_files = (
                        self._cached_source_files(c_ref, run_id=str(full_record.get("run_id") or self.run_id))
                        if c_ref
                        else {}
                    )
                    p_ref = str((parent_record or {}).get("source_ref") or "").strip()
                    p_files = (
                        self._cached_source_files(p_ref, run_id=str((parent_record or {}).get("run_id") or self.run_id))
                        if p_ref and p_ref != c_ref
                        else {}
                    )
                    diff_for_attr = compute_unified_cpp_diff(p_files, c_files) if p_files and c_files else ""
                    backfill_attrs = deterministic_card_attributions(
                        recalled_entries=recalled_entries,
                        source_read_ids=source_read_ids,
                        record=full_record,
                        parent_record=parent_record,
                        parent_to_child_diff=diff_for_attr,
                        child_files=c_files,
                    )
                _record_usage(backfill_attrs)
                if key in self.state["errors"]:
                    self.state["errors"].pop(key, None)
                    self.state["updated_at"] = utc_now()
                    atomic_write_json(self.path, self.state, durable=True)
            except Exception as exc:
                self.state["errors"][key] = f"{type(exc).__name__}: {exc}"[:300]
                self.state["updated_at"] = utc_now()
                atomic_write_json(self.path, self.state, durable=True)
            return

        child_ref = str(full_record.get("source_ref") or "").strip()
        child_run = str(full_record.get("run_id") or self.run_id)
        child_files = (
            self._cached_source_files(child_ref, run_id=child_run)
            if child_ref
            else {}
        )
        manifest_files = (
            self._cached_manifest_files(child_ref, run_id=child_run)
            if child_ref
            else {}
        )
        parent_ref = str((parent_record or {}).get("source_ref") or "").strip()
        parent_files = (
            self._cached_source_files(parent_ref, run_id=str((parent_record or {}).get("run_id") or self.run_id))
            if parent_ref and parent_ref != child_ref
            else {}
        )
        if not source_diff:
            source_diff = self._source_diff_for_node(parent_record, full_record)

        try:
            existing_entries = self.store.load()
            recalled_entries = [
                existing_entries[rid]
                for rid in recalled_skill_ids
                if rid in existing_entries
            ]
            entries_to_upsert, verified_attributions, engine, skipped = self.distiller.distill(
                record=full_record,
                parent_record=parent_record,
                source_diff=source_diff,
                child_files=child_files,
                parent_files=parent_files,
                manifest_files=manifest_files or child_files,
                recalled_entries=recalled_entries,
                source_read_ids=source_read_ids,
                curation_mode=self.settings.curation_mode,
                hw_rule_mode=self.settings.hw_rule_mode,
                semantic_skeleton_enabled=self.settings.semantic_skeleton_enabled,
            )

            _record_usage(verified_attributions)

            touched_ids: list[str] = []
            if entries_to_upsert and not skipped:
                manifest_idx = build_source_manifest_index(manifest_files or child_files) if (manifest_files or child_files) else []
                enriched_entries: list[HandbookEntry] = []
                for e in entries_to_upsert:
                    if manifest_idx and not e.source_manifest_index:
                        enriched_entries.append(e.model_copy(update={"source_manifest_index": manifest_idx}))
                    else:
                        enriched_entries.append(e)
                donor_files_map = {
                    digest: files
                    for (_, digest), files in self._source_files_cache.items()
                    if digest and files
                }
                if child_ref and child_files:
                    donor_files_map[child_ref.lower()] = child_files
                _, touched_ids = self.store.upsert_and_maintain(
                    enriched_entries,
                    hardware=self.hardware,
                    curation_mode=self.settings.curation_mode,
                    donor_files_map=donor_files_map,
                    observed_operators=[self.operator],
                    hw_rule_mode=self.settings.hw_rule_mode,
                    lifecycle_enabled=self.settings.lifecycle_enabled,
                    semantic_skeleton_enabled=self.settings.semantic_skeleton_enabled,
                )
                compact_record["subkind"] = enriched_entries[0].subkind
                compact_record["title"] = enriched_entries[0].title

            compact_record["curation_engine"] = engine
            compact_record["skill_ids"] = touched_ids
            self.state["published"][key] = compact_record
            self.state["errors"].pop(key, None)
        except Exception as exc:
            self.state["errors"][key] = f"{type(exc).__name__}: {exc}"[:300]

        self.state["updated_at"] = utc_now()
        atomic_write_json(self.path, self.state, durable=True)

    def publish_record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Extract one formal record. Empty source with no diagnostic is not stored."""
        if str(record.get("authority") or "") != "formal_evaluator":
            return {"skipped": "not_formal"}
        if not str(record.get("source_ref") or "").strip() and not str(record.get("diagnostic_excerpt") or "").strip():
            return {"skipped": "no_source_archive"}
        key = str(record.get("candidate_id") or record.get("node_id") or "final")
        self._publish(key, record)
        return {
            "published": list(self.state["published"]),
            "errors": dict(self.state["errors"]),
        }

    def sync(
        self,
        records: Sequence[Mapping[str, Any]],
        sessions: Sequence[Mapping[str, Any]] | None = None,
        trials: Sequence[Mapping[str, Any]] = (),
        *,
        scene: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        """Store formal records. Callers project evaluation-stack nodes first."""
        del trials
        try:
            self._sync(records, sessions, scene=scene)
        except Exception as exc:
            self.state["errors"]["projection"] = f"{type(exc).__name__}: {exc}"[:300]
            atomic_write_json(self.path, self.state, durable=True)

    def _sync(
        self,
        records: Sequence[Mapping[str, Any]],
        sessions: Sequence[Mapping[str, Any]] | None = None,
        *,
        scene: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        if sessions is None:
            sessions_dir = self.root / "sessions"
            sessions = (
                [read_json(p) or {} for p in sorted(sessions_dir.glob("*.json"))]
                if sessions_dir.is_dir()
                else ()
            )

        if scene is not None:
            self.scene = [
                {k: c.get(k) for k in ("case_id", "input_shape", "dtype", "attrs")}
                for c in scene
            ]
        by_id = {
            str(record.get("candidate_id") or ""): record
            for record in records
            if str(record.get("authority") or "") == "formal_evaluator"
        }
        for record in records:
            if str(record.get("authority") or "") != "formal_evaluator":
                continue
            full = dict(record)
            parent_snapshot = full.pop("parent_snapshot", None)
            parent_id = full.get("parent_id")
            parent_record = by_id.get(str(parent_id or "")) if parent_id else None
            if parent_record is None and parent_snapshot:
                parent_record = parent_snapshot
            recalled_ids, source_read_ids = self._recalled_skill_ids_for_node(
                str(full.get("candidate_id") or ""),
                full.get("source_ref"),
                sessions,
            )
            self._publish(
                str(full.get("candidate_id") or ""),
                full,
                parent_record=parent_record,
                recalled_skill_ids=recalled_ids,
                source_read_ids=source_read_ids,
            )

    def finish(self, records: Sequence[Mapping[str, Any]]) -> None:
        try:
            sessions = [read_json(p) or {} for p in sorted((self.root / "sessions").glob("*.json"))]
            self.sync(records, sessions)
        except (OSError, ValueError) as exc:
            self.state["errors"]["finalization"] = str(exc)[:300]
            atomic_write_json(self.path, self.state)

    def recall_payload(
        self,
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
        from control_plane.memory.retrieval import recall_payload

        return recall_payload(
            self,
            query_text=query_text,
            role=role,
            phase=phase,
            operator=operator,
            hardware=hardware,
            failure_kind=failure_kind,
            target_cases=target_cases,
            annotate=annotate,
            budget_chars=budget_chars,
            top_k=top_k,
            curated_top_k=curated_top_k,
            curated_max_chars=curated_max_chars,
            include_trials=include_trials,
        )


skillbook_configured = configured_skillbook

__all__ = [
    "CURATION_MODES",
    "ExperiencePublisher",
    "SkillbookConfig",
    "SkillbookStore",
    "configured_skillbook",
    "enable_skillbook",
    "reject_memory_reme",
    "skillbook_configured",
]
