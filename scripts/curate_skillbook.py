"""Offline Skillbook replay CLI: trace/eval/diff -> AscendHandbookDistiller -> HANDBOOK.md.

Reads existing CannBench run directories strictly read-only, enriches missing
compiler/runtime diagnostics from local evaluation reports/logs, computes
parent->child .cpp/.h diffs, and drives ExperiencePublisher (AscendHandbookDistiller)
to build a structured Kernel Handbook (skills.json + HANDBOOK.md) under --output.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.fsutil import atomic_write_json, read_json
from cannbench_adapter.node_query import formal_result
from cannbench_adapter.source_archive import pack_source
from control_plane.memory.eval_diagnostics import (
    build_enriched_diagnostic_excerpt,
    find_eval_report_files,
    resolve_case_counts,
)
from control_plane.memory.handbook_curation import (
    MAX_PITFALLS_PER_OP,
    POSITIVE_STATUSES,
    AscendHandbookDistiller,
    classify_outcome_subkind,
    compute_handbook_stats,
    failure_signature_hash,
    negative_pitfall_rank_key,
    normalize_operator_name,
    positive_recipe_rank_key,
)
from control_plane.memory.patterns import computation_pattern, computation_pattern_family
from control_plane.memory.recalled_source import RecalledSource
from control_plane.memory.run_identity import memory_run_id
from control_plane.adapters.cannbench_experience import sync_observed
from control_plane.memory.skillbook import ExperiencePublisher, SkillbookConfig, SkillbookStore

DEFAULT_BENCHMARK_OPERATORS = (
    "level2/arg_max",
    "level2/cummin",
    "level3/conv_2d",
    "level3/add_rms_norm_dynamic_quant",
)

_PLACEHOLDER_ERROR = "(error detail not captured)"
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_COMPILE_MARKERS = (
    "error:",
    "fatal error",
    "undefined reference",
    "static assertion failed",
    "undeclared identifier",
    "not declared",
    "no matching function",
    "no member named",
)


@dataclass
class RunBundle:
    slug: str
    run_dir: Path
    run_id: str
    operator: str
    hardware: str
    nodes: list[dict[str, Any]]
    sessions: list[dict[str, Any]]
    raw_by_node: dict[str, dict[str, Any]]


def discover_run_dirs(campaign_root: Path) -> list[Path]:
    for base in (campaign_root / "campaign" / "runs", campaign_root / "runs", campaign_root):
        if base.is_dir():
            found = sorted(
                path for path in base.iterdir()
                if path.is_dir() and (path / "checkpoints" / "latest.json").is_file()
            )
            if found:
                return found
    return []


def _read_donor_run_id(run_dir: Path, published: Mapping[str, Any]) -> str:
    if (run_dir / "memory_identity.json").is_file():
        return memory_run_id(run_dir, create=False)
    for rec in published.values():
        if isinstance(rec, Mapping) and rec.get("run_id"):
            return str(rec["run_id"])
    return run_dir.name


def _resolve_report_file(raw: Mapping[str, Any], report_dir: Path, key: str, filename: str) -> Path | None:
    rel = (raw.get("reports") or {}).get(key)
    if isinstance(rel, str) and rel.strip():
        candidate = Path(rel)
        if candidate.is_file():
            return candidate
    direct = report_dir / filename
    if direct.is_file():
        return direct
    eval_run_id = str(raw.get("evaluation_run_id") or "")
    if eval_run_id and "/" not in eval_run_id:
        in_run = report_dir / "runs" / eval_run_id / "reports" / filename
        if in_run.is_file():
            return in_run
    matches = sorted(report_dir.glob(f"**/{filename}"))
    return matches[-1] if matches else None


def _compile_log_diagnostic(report_dir: Path, raw: Mapping[str, Any]) -> str:
    run_id = str(raw.get("evaluation_run_id") or "")
    log = report_dir / "runs" / run_id / "build" / "_compile.log" if run_id and "/" not in run_id else None
    if log is None or not log.is_file():
        logs = sorted(report_dir.glob("runs/*/build/_compile.log"))
        log = logs[-1] if logs else None
    if log is None or not log.is_file():
        return ""
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    hits = [
        idx for idx, line in enumerate(lines)
        if any(marker in _ANSI_RE.sub("", line).lower() for marker in _COMPILE_MARKERS)
    ]
    if not hits:
        return "\n".join(lines[-20:])
    selected: set[int] = set()
    for idx in hits:
        selected.update(range(max(0, idx - 1), min(len(lines), idx + 2)))
    return "\n".join(lines[idx] for idx in sorted(selected))[:4000]


def enrich_raw_result(run_dir: Path, node: Mapping[str, Any]) -> dict[str, Any]:
    raw = dict(node.get("raw_result") or {})
    digest = str(node.get("source_sha256") or "").strip()
    report_dir = (run_dir / "evaluations" / "reports" / digest[:16]) if digest else None
    has_report_dir = bool(report_dir is not None and report_dir.is_dir())

    if has_report_dir and report_dir is not None:
        adapter_payload = read_json(report_dir / "adapter_result.json") or {}
        merged = {**adapter_payload, **raw}
        for key in ("cases", "reports", "evaluation_run_id", "compilation_error", "error"):
            if not merged.get(key) and adapter_payload.get(key):
                merged[key] = adapter_payload[key]
    else:
        merged = dict(raw)

    reports = dict(merged.get("reports") or {})
    if has_report_dir and report_dir is not None:
        for key, filename in (
            ("compile_failed", "compile_failed.json"),
            ("final", "final.json"),
            ("correctness", "correctness.json"),
        ):
            found = _resolve_report_file(merged, report_dir, key, filename)
            if found is not None:
                reports[key] = str(found)
    merged["reports"] = reports

    if str(merged.get("compilation_error") or "").strip() == _PLACEHOLDER_ERROR:
        merged["compilation_error"] = ""
    existing_tail = str(merged.get("diagnostic_tail") or "").strip()

    report_files = find_eval_report_files(merged, report_dir if has_report_dir else None)

    for compile_failed in report_files.get("compile_failed") or ():
        payload = read_json(compile_failed) or {}
        cf_errors: list[str] = []
        for op in payload.get("operators") or ():
            err = str(op.get("compilation_error") or "").strip()
            if err and err != _PLACEHOLDER_ERROR:
                cf_errors.append(err)
            for case in op.get("cases") or ():
                msg = str(case.get("error_msg") or "").strip()
                if msg and msg != _PLACEHOLDER_ERROR:
                    cf_errors.append(msg)
        if cf_errors and (not existing_tail or existing_tail == _PLACEHOLDER_ERROR):
            merged["diagnostic_tail"] = "\n".join(dict.fromkeys(cf_errors))
            break

    tail_now = str(merged.get("diagnostic_tail") or "").strip()
    if (not tail_now or tail_now == _PLACEHOLDER_ERROR) and has_report_dir and report_dir is not None:
        log_diag = _compile_log_diagnostic(report_dir, merged)
        if log_diag:
            merged["diagnostic_tail"] = log_diag

    for rep_path in [*(report_files.get("final_json") or ()), *(report_files.get("correctness_json") or ())]:
        rep_payload = read_json(rep_path) or {}
        if not merged.get("cases"):
            rep_cases = [c for op in (rep_payload.get("operators") or ()) for c in (op.get("cases") or ())]
            if rep_cases:
                merged["cases"] = rep_cases
                break

    passed_cases, total_cases = resolve_case_counts(
        node, merged, report_files=report_files
    )
    if merged.get("passed_cases") is None and passed_cases is not None:
        merged["passed_cases"] = passed_cases
    if merged.get("total_cases") is None and total_cases is not None:
        merged["total_cases"] = total_cases

    enriched_diag = build_enriched_diagnostic_excerpt(
        node, merged, report_files=report_files, max_chars=4000
    )
    if enriched_diag:
        merged["diagnostic_tail"] = enriched_diag
    return merged


def load_run_bundles(run_dirs: Sequence[Path], *, default_hardware: str = "910b2") -> list[RunBundle]:
    bundles: list[RunBundle] = []
    for run_dir in run_dirs:
        checkpoint = read_json(run_dir / "checkpoints" / "latest.json") or {}
        nodes = [dict(n) for n in (checkpoint.get("nodes") or ()) if isinstance(n, Mapping)]
        pub_payload = read_json(run_dir / "experience_publication.json") or {}
        published = dict(pub_payload.get("published") or {})
        run_id = _read_donor_run_id(run_dir, published)
        operator = str(checkpoint.get("operator") or "")
        hardware = str(checkpoint.get("hardware") or "")
        for rec in published.values():
            if isinstance(rec, Mapping):
                operator = operator or str(rec.get("operator") or "")
                hardware = hardware or str(rec.get("hardware") or "")
                if operator and hardware:
                    break
        if not operator:
            operator = run_dir.name.split("-", 1)[-1] if "-" in run_dir.name else run_dir.name
        if not hardware:
            hardware = default_hardware
        sessions = [read_json(p) or {} for p in sorted((run_dir / "sessions").glob("*.json"))]
        raw_by_node = {
            str(node.get("node_id") or ""): enrich_raw_result(run_dir, node)
            for node in nodes
        }
        bundles.append(RunBundle(
            slug=run_dir.name,
            run_dir=run_dir,
            run_id=run_id,
            operator=operator,
            hardware=hardware,
            nodes=nodes,
            sessions=sessions,
            raw_by_node=raw_by_node,
        ))
    return bundles


def _read_source_blob(run_dir: Path, digest: str) -> bytes:
    path = run_dir / "sources" / str(digest).strip().lower()
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return path.read_bytes()


def _read_submission_cpp_files(sub_dir: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    if not sub_dir.is_dir():
        return files
    for path in sorted(sub_dir.rglob("*")):
        if path.is_file() and path.suffix in {".cpp", ".h"}:
            try:
                files[str(path.relative_to(sub_dir))] = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
    return files


def _workspace_source_fallback(
    run_dir: Path,
    nodes: Sequence[Mapping[str, Any]],
    sessions: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, str]]:
    """Fallback index mapping missing source_sha256 -> .cpp/.h files from workspaces/*/submission."""
    by_digest: dict[str, dict[str, str]] = {}
    node_sha = {
        str(n.get("node_id") or ""): str(n.get("source_sha256") or "").strip().lower()
        for n in nodes
        if n.get("node_id") and n.get("source_sha256")
    }
    wanted_shas = set(node_sha.values())

    for sess in sessions:
        if not isinstance(sess, Mapping):
            continue
        sid = str(sess.get("session_id") or "").strip()
        if not sid:
            continue
        digest = str(
            sess.get("node_archive_sha256")
            or sess.get("archive_sha256")
            or node_sha.get(str(sess.get("node_id") or ""), "")
        ).strip().lower()
        if not digest or digest in by_digest:
            continue
        if (run_dir / "sources" / digest).is_file():
            continue
        sub_dir = run_dir / "workspaces" / sid / "submission"
        if not sub_dir.is_dir():
            raw_ws = str(sess.get("workspace") or "").strip()
            if raw_ws:
                sub_dir = Path(raw_ws) / "submission"
        files = _read_submission_cpp_files(sub_dir)
        if files:
            by_digest[digest] = files

    missing_shas = {sha for sha in wanted_shas if sha not in by_digest and not (run_dir / "sources" / sha).is_file()}
    workspaces_dir = run_dir / "workspaces"
    if missing_shas and workspaces_dir.is_dir():
        for sub_dir in sorted(workspaces_dir.glob("*/submission")):
            if not sub_dir.is_dir():
                continue
            blob = pack_source(sub_dir)
            if not blob:
                continue
            sha = hashlib.sha256(blob).hexdigest().lower()
            if sha in missing_shas:
                files = _read_submission_cpp_files(sub_dir)
                if files:
                    by_digest[sha] = files
                    missing_shas.discard(sha)
    return by_digest


def _select_curated_llm_nodes(
    nodes: Sequence[Mapping[str, Any]],
    *,
    run_dir: Path | None = None,
) -> set[str]:
    """Identify the minimal subset of formal nodes per run that can survive curated invariants."""
    formal_by_id: dict[str, dict[str, Any]] = {}
    ordered_records: list[dict[str, Any]] = []
    for node in nodes:
        raw = node.get("raw_result") or {}
        status = str(node.get("status") or "")
        if not raw or status in {"GENERATION_ERROR", "STATIC_INVALID"}:
            continue
        nid = str(node.get("node_id") or "").strip()
        if not nid:
            continue
        result = formal_result(raw, status)
        speedup = (
            node.get("speedup")
            if status == "SUCCESS" and result.get("performance_completed") is True
            else None
        )
        digest = str(node.get("source_sha256") or "").strip()
        subkind = classify_outcome_subkind(status, speedup)
        diag = ""
        if subkind == "negative_pitfall":
            report_dir = (run_dir / "evaluations" / "reports" / digest[:16]) if (run_dir and digest) else None
            report_files = find_eval_report_files(raw, report_dir if report_dir and report_dir.is_dir() else None)
            diag = build_enriched_diagnostic_excerpt(
                node, raw, result, report_files=report_files, max_chars=4000
            )
        score_eligible = node.get("score_eligible")
        if score_eligible is None and "score_eligible" in raw:
            score_eligible = raw.get("score_eligible")
        rec = {
            "node_id": nid,
            "candidate_id": nid,
            "parent_id": node.get("parent_id"),
            "status": status,
            "speedup_vs_official": speedup,
            "correctness_passed_cases": node.get("correctness_passed_cases"),
            "correctness_total_cases": node.get("correctness_total_cases"),
            "source_ref": digest,
            "failure_kind": result.get("failure_kind"),
            "performance_status": node.get("performance_status", ""),
            "diagnostic_excerpt": diag,
            **({"score_eligible": bool(score_eligible)} if score_eligible is not None else {}),
        }
        formal_by_id[nid] = rec
        ordered_records.append(rec)

    selected: set[str] = set()
    positives: list[dict[str, Any]] = []
    baselines: list[dict[str, Any]] = []
    pitfalls_by_sig: dict[str, dict[str, Any]] = {}

    for rec in ordered_records:
        subkind = classify_outcome_subkind(rec["status"], rec.get("speedup_vs_official"))
        if subkind == "positive_recipe":
            positives.append(rec)
        elif subkind == "correct_slow_baseline":
            baselines.append(rec)
        else:
            sig_hash = failure_signature_hash(rec, subkind="negative_pitfall")
            prev = pitfalls_by_sig.get(sig_hash)
            if prev is None or negative_pitfall_rank_key(rec) > negative_pitfall_rank_key(prev):
                pitfalls_by_sig[sig_hash] = rec

        pid = str(rec.get("parent_id") or "").strip()
        parent_rec = formal_by_id.get(pid)
        if (
            rec["status"] in POSITIVE_STATUSES
            and parent_rec is not None
            and str(parent_rec.get("status") or "") not in POSITIVE_STATUSES
        ):
            selected.add(rec["node_id"])

    if positives:
        selected.add(max(positives, key=positive_recipe_rank_key)["node_id"])
    elif baselines:
        selected.add(max(baselines, key=positive_recipe_rank_key)["node_id"])

    top_pitfalls = sorted(
        pitfalls_by_sig.values(),
        key=negative_pitfall_rank_key,
        reverse=True,
    )[:MAX_PITFALLS_PER_OP]
    for pit in top_pitfalls:
        selected.add(pit["node_id"])
    return selected


class _NodeFilteredDistiller:
    """Invoke LLM distillation only on surviving nodes while preserving deterministic accounting."""

    def __init__(self, inner: AscendHandbookDistiller, allowed_node_ids: set[str]) -> None:
        self._inner = inner
        self._allowed_node_ids = allowed_node_ids

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def distill(self, *, record: Mapping[str, Any], **kwargs: Any):
        nid = str(record.get("candidate_id") or record.get("node_id") or "").strip()
        if nid in self._allowed_node_ids:
            return self._inner.distill(record=record, **kwargs)
        prev_allow = self._inner._allow_llm
        self._inner._allow_llm = False
        try:
            return self._inner.distill(record=record, **kwargs)
        finally:
            self._inner._allow_llm = prev_allow


def replay_runs_to_skillbook(
    bundles: Sequence[RunBundle],
    output_dir: Path,
    *,
    reflector_model: str | None = None,
    curator_model: str | None = None,
    openai_base_url: str | None = None,
    reasoning_effort: str | None = None,
    curation_mode: str = "curated",
    hw_rule_mode: str = "schema_anchored",
    reset: bool = False,
    exclude_nodes: Sequence[str] = (),
    distiller=None,
    llm_model: str | None = None,
    llm_client=None,
    allow_llm: bool = True,
) -> dict[str, Any]:
    """Replay run bundles through ExperiencePublisher (AscendHandbookDistiller)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if reset:
        for name in ("skills.json", "HANDBOOK.md", ".skillbook.lock"):
            (output_dir / name).unlink(missing_ok=True)

    excluded = {item.strip() for item in exclude_nodes if item.strip()}
    effective_curator = llm_model or curator_model
    cfg = SkillbookConfig.parse({
        "memory_root": str(output_dir.resolve()),
        "curation_mode": curation_mode,
        "hw_rule_mode": hw_rule_mode,
        **({"reflector_model": reflector_model} if reflector_model else {}),
        **({"curator_model": effective_curator} if effective_curator else {}),
        **({"openai_base_url": openai_base_url} if openai_base_url else {}),
        **({"reflector_reasoning_effort": reasoning_effort, "curator_reasoning_effort": reasoning_effort} if reasoning_effort else {}),
    })

    base_distiller = (
        distiller
        if distiller is not None
        else AscendHandbookDistiller(
            cfg,
            llm_model=llm_model,
            llm_client=llm_client,
            allow_llm=allow_llm,
        )
    )

    errors: dict[str, dict[str, str]] = {}
    engines: set[str] = set()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        for bundle in bundles:
            stage = tmp_root / bundle.slug
            stage.mkdir(parents=True, exist_ok=True)
            atomic_write_json(stage / "memory_identity.json", {"schema_version": 1, "run_id": bundle.run_id})
            recall_src = bundle.run_dir / "recall_sessions"
            if recall_src.is_dir():
                shutil.copytree(recall_src, stage / "recall_sessions", dirs_exist_ok=True)

            norm_op = normalize_operator_name(bundle.operator)
            filtered_nodes = []
            for node in bundle.nodes:
                nid = str(node.get("node_id") or "")
                if any(tok in excluded for tok in (f"{bundle.slug}:{nid}", f"{bundle.operator}:{nid}", f"{norm_op}:{nid}")):
                    continue
                node_copy = dict(node)
                enriched_raw = bundle.raw_by_node.get(nid, node.get("raw_result") or {})
                node_copy["raw_result"] = enriched_raw
                if node_copy.get("correctness_passed_cases") is None and enriched_raw.get("passed_cases") is not None:
                    node_copy["correctness_passed_cases"] = enriched_raw["passed_cases"]
                if node_copy.get("correctness_total_cases") is None and enriched_raw.get("total_cases") is not None:
                    node_copy["correctness_total_cases"] = enriched_raw["total_cases"]
                if node_copy.get("score_eligible") is None and enriched_raw.get("score_eligible") is not None:
                    node_copy["score_eligible"] = bool(enriched_raw["score_eligible"])
                claim = str(node.get("agent_claim") or node.get("strategy_summary") or "").strip()
                if not claim:
                    sha = str(node.get("source_sha256") or "").strip()
                    for sess in reversed(bundle.sessions):
                        if sess.get("node_id") == nid or (sha and sess.get("node_archive_sha256") == sha):
                            claim = str(sess.get("agent_claim") or sess.get("summary") or "").strip()
                            if claim:
                                break
                node_copy["agent_claim"] = claim
                filtered_nodes.append(node_copy)

            ws_fallback = _workspace_source_fallback(bundle.run_dir, bundle.nodes, bundle.sessions)

            def _load_source(digest: str, r: Path = bundle.run_dir, fb: Mapping[str, dict[str, str]] = ws_fallback):
                key = str(digest or "").strip().lower()
                try:
                    return _read_source_blob(r, key)
                except FileNotFoundError:
                    if key in fb:
                        return fb[key]
                    raise

            recall_loader = None
            if not bundle.run_dir.is_symlink():
                recall_loader = RecalledSource(bundle.run_dir, stage, [str(bundle.run_dir)])

            run_distiller: Any = base_distiller
            if (
                curation_mode == "curated"
                and allow_llm
                and isinstance(base_distiller, AscendHandbookDistiller)
                and base_distiller.has_llm_backend()
            ):
                llm_node_ids = _select_curated_llm_nodes(filtered_nodes, run_dir=bundle.run_dir)
                run_distiller = _NodeFilteredDistiller(base_distiller, llm_node_ids)

            pub = ExperiencePublisher(
                cfg,
                stage,
                bundle.operator,
                bundle.hardware,
                source_loader=_load_source,
                recall_source_loader=recall_loader,
                distiller=run_distiller,
                llm_model=llm_model,
                llm_client=llm_client,
                allow_llm=allow_llm,
            )
            sync_observed(pub, filtered_nodes, bundle.sessions)
            if pub.state.get("errors"):
                errors[bundle.slug] = dict(pub.state["errors"])
            for rec in (pub.state.get("published") or {}).values():
                if isinstance(rec, Mapping) and rec.get("curation_engine"):
                    engines.add(str(rec["curation_engine"]))

    store = SkillbookStore(cfg)
    entries = store.load()
    stats = compute_handbook_stats(entries)
    summary = {
        "output_dir": str(output_dir),
        "handbook_path": str(output_dir / "HANDBOOK.md"),
        "hw_rule_mode": hw_rule_mode,
        "runs_processed": len(bundles),
        "total_skills": stats["total_entries"],
        "active_skills": stats["active_entries"],
        "by_tier": stats["by_tier"],
        "by_subkind": stats["by_subkind"],
        "by_family": stats["by_family"],
        "by_lifecycle": stats.get("by_lifecycle", {}),
        "by_rule_origin": stats.get("by_rule_origin", {}),
        "engines_used": sorted(engines),
        "errors": errors,
    }
    atomic_write_json(output_dir / "curation_report.json", summary)
    return summary


def run_recall_benchmark(
    output_dir: Path,
    bundles: Sequence[RunBundle] = (),
    *,
    hardware: str = "910b2",
    operators: Sequence[str] = DEFAULT_BENCHMARK_OPERATORS,
) -> dict[str, Any]:
    """Run simulated cross-run recall_payload queries with unconditional self-run exclusion."""
    cfg = SkillbookConfig.parse({"memory_root": str(output_dir.resolve())})
    run_id_by_op = {
        normalize_operator_name(b.operator): b.run_id
        for b in bundles
    }
    cases: list[dict[str, Any]] = []
    md_lines: list[str] = [
        "# Skillbook Recall Benchmark (Cross-Run Only)",
        "",
        f"- **Memory Root**: `{output_dir}`",
        f"- **Hardware**: `{hardware}`",
        "",
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        for op_slug in operators:
            op_name = op_slug.split("/")[-1]
            norm_op = normalize_operator_name(op_name)
            stage = tmp_root / f"bench_{norm_op}"
            stage.mkdir(parents=True, exist_ok=True)
            donor_run_id = run_id_by_op.get(norm_op) or f"bench-{norm_op}"
            atomic_write_json(stage / "memory_identity.json", {"schema_version": 1, "run_id": donor_run_id})
            pub = ExperiencePublisher(cfg, stage, op_name, hardware, allow_llm=False)

            pattern = computation_pattern(op_name)
            family = computation_pattern_family(pattern)
            for phase, query in (
                ("initial", f"{op_name} {pattern} {family} {hardware} AscendC UB alignment fp32"),
                ("debug", f"{op_name} {pattern} compile runtime error EZ8802 507035 DataCopyPad PipeBarrier"),
            ):
                payload = pub.recall_payload(
                    query_text=query,
                    role="programmer",
                    phase=phase,
                    operator=op_name,
                    hardware=hardware,
                    failure_kind=("RUNTIME_ERROR" if phase == "debug" else ""),
                )
                curated_ids = list((payload.get("audit") or {}).get("curated", {}).get("records") or [])
                all_ids = list(payload.get("records") or [])
                t2_ids = [rid for rid in all_ids if rid not in set(curated_ids)]
                case = {
                    "operator_slug": op_slug,
                    "operator": op_name,
                    "compute_pattern": pattern,
                    "pattern_family": family,
                    "phase": phase,
                    "excluded_self_run_id": donor_run_id,
                    "tier1_records": curated_ids,
                    "tier2_records": t2_ids,
                    "cross_pattern_fallback": bool((payload.get("audit") or {}).get("cross_pattern_fallback")),
                    "budget_used": int((payload.get("budget") or {}).get("used") or 0),
                    "text_preview": str(payload.get("text") or "")[:600],
                }
                cases.append(case)
                md_lines.extend([
                    f"## `{op_slug}` — phase=`{phase}` (`{pattern}` / `{family}`)",
                    f"- **Tier 1 (`hardware_general`)**: `{curated_ids}`",
                    f"- **Tier 2 (`pattern_recipe`)**: `{t2_ids}`",
                    f"- **Cross-pattern fallback**: `{case['cross_pattern_fallback']}` | **Chars**: `{case['budget_used']}`",
                    "",
                ])

    report = {"hardware": hardware, "cases": cases}
    atomic_write_json(output_dir / "recall_benchmark.json", report)
    (output_dir / "recall_benchmark.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--hardware", default="910b2")
    parser.add_argument("--model", default=None)
    parser.add_argument("--curator-model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--curation-mode", default="curated", choices=["curated", "raw"])
    parser.add_argument("--hw-rule-mode", default="schema_anchored", choices=["schema_anchored", "pure_emergent"])
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--exclude-node", action="append", default=[])
    parser.add_argument("--benchmark-recall", action="store_true")
    args = parser.parse_args(argv)

    run_dirs: list[Path] = []
    if args.campaign_root is not None:
        run_dirs.extend(discover_run_dirs(args.campaign_root.resolve(strict=True)))
    for rd in args.run_dir:
        resolved = rd.resolve(strict=True)
        if resolved not in run_dirs:
            run_dirs.append(resolved)

    out_dir = args.output.resolve()
    bundles: list[RunBundle] = []
    report: dict[str, Any] = {}
    if run_dirs:
        bundles = load_run_bundles(run_dirs, default_hardware=args.hardware)
        summary = replay_runs_to_skillbook(
            bundles,
            out_dir,
            curator_model=args.model or args.curator_model,
            openai_base_url=args.base_url,
            reasoning_effort=args.reasoning_effort,
            curation_mode=args.curation_mode,
            hw_rule_mode=args.hw_rule_mode,
            reset=args.reset,
            exclude_nodes=args.exclude_node,
            allow_llm=not args.no_llm,
        )
        report = {
            "runs_discovered": [
                {
                    "slug": b.slug,
                    "run_id": b.run_id,
                    "operator": b.operator,
                    "hardware": b.hardware,
                    "node_count": len(b.nodes),
                }
                for b in bundles
            ],
            **summary,
        }
    elif not args.benchmark_recall:
        parser.error("provide --campaign-root or --run-dir with at least one valid run directory")

    if args.benchmark_recall:
        report["recall_benchmark"] = run_recall_benchmark(out_dir, bundles, hardware=args.hardware)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
