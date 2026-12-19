#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.catalog import CannBenchCatalog
from cannbench_adapter.config import DEFAULT_PROFILE, load_profile
from cannbench_adapter.evaluator import evaluate_submission
from cannbench_adapter.locking import sync_official_tasks, verify_lock
from cannbench_adapter.packaging import (
    build_zip,
    merge_operator_sources,
    package_operator,
    source_hash,
    validate_source,
    validate_zip,
)
from cannbench_adapter.snapshots import restore_task_snapshot
from cannbench_adapter.source_archive import unpack_source
from cannbench_adapter.workspace import prepare_workspace
from control_plane.contracts.evidence import CORRECT_PERF_PARTIAL
from control_plane.controllers.mcts.tree import SearchTree
from control_plane.persistence.checkpoint import node_from_dict
from control_plane.persistence.source_store import SourceStore


def _json(value) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2))


def _profile_and_catalog(args):
    profile = load_profile(args.profile)
    lock_path = args.lock or profile.lock_path
    return profile, CannBenchCatalog(lock_path, expected_count=profile.expected_operators)


def command_sync(args) -> int:
    profile = load_profile(args.profile)
    lock_path = sync_official_tasks(profile, fetch_git=not args.no_fetch)
    _json(verify_lock(lock_path, profile.version))
    return 0


def command_catalog(args) -> int:
    _profile, catalog = _profile_and_catalog(args)
    _json(catalog.to_dict())
    return 0


def command_restore_tasks(args) -> int:
    profile = load_profile(args.profile)
    lock_path = restore_task_snapshot(profile, args.manifest)
    _json(verify_lock(lock_path, profile.version))
    return 0


def command_prepare(args) -> int:
    profile, catalog = _profile_and_catalog(args)
    task = prepare_workspace(profile, catalog, args.operator, args.workspace)
    _json({"workspace": str(args.workspace), "submission": str(args.workspace / "submission"), **task.to_dict()})
    return 0


def command_validate(args) -> int:
    profile, catalog = _profile_and_catalog(args)
    task = catalog.get(args.operator)
    result = validate_source(args.source, task)
    if args.zip:
        result["zip"] = validate_zip(args.zip, profile.max_zip_bytes)
    _json(result)
    return 0 if result["valid"] else 2


def command_package(args) -> int:
    profile, catalog = _profile_and_catalog(args)
    result = package_operator(profile, catalog, args.operator, args.source, args.output, args.report)
    _json(result)
    return 0


def command_evaluate(args) -> int:
    profile, catalog = _profile_and_catalog(args)
    result = evaluate_submission(
        profile,
        catalog,
        args.operator,
        args.source,
        args.reports_dir,
        execute=args.execute,
        device=args.device,
    )
    _json(result)
    return 0


def _read_json_optional(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _formal_report(path: Path, *, allow_fallback: bool = False) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if allow_fallback:
        status = str(data.get("status") or "")
        if data.get("compile_success") is False or status == "official_compile_failed":
            raise ValueError(f"candidate failed compilation and cannot be merged: {path}")
        if (
            data.get("final_passed") is True
            or data.get("compile_success") is True
            or data.get("correctness_passed") is True
            or status in {"correct_perf_partial", "CORRECT_PERF_PARTIAL"}
        ):
            return data
        raise ValueError(f"fallback merge requires compile_success or partial/passed status: {path}")
    if not all(
        data.get(key) is True
        for key in (
            "official_evaluation_completed",
            "compile_success",
            "correctness_passed",
            "final_passed",
        )
    ):
        raise ValueError(f"formal official pass is required before merge: {path}")
    return data


def _first_existing(candidates: list[Path], description: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"missing {description}; checked: {', '.join(str(path) for path in candidates)}")


def _is_run_dir(path: Path) -> bool:
    return path.is_dir() and any(
        (path / rel).is_file()
        for rel in ("result.json", "run.json", "checkpoints/latest.json")
    )


def _discover_run_dirs(runs_roots: list[Path], run_dirs: list[Path]) -> list[Path]:
    discovered: list[Path] = []
    seen: set[Path] = set()

    def _add(candidate: Path) -> None:
        resolved = candidate.expanduser().resolve()
        if resolved not in seen and candidate.is_dir():
            seen.add(resolved)
            discovered.append(resolved)

    for explicit in run_dirs:
        _add(explicit)
    for root in runs_roots:
        if _is_run_dir(root):
            _add(root)
            continue
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir(), key=lambda p: p.name):
            if _is_run_dir(child):
                _add(child)
    return discovered


def _load_checkpoint_tree(run_dir: Path) -> SearchTree | None:
    payload = _read_json_optional(run_dir / "checkpoints" / "latest.json")
    raw_nodes = payload.get("nodes")
    if isinstance(raw_nodes, dict):
        node_list = list(raw_nodes.values())
    elif isinstance(raw_nodes, list):
        node_list = raw_nodes
    else:
        return None
    tree = SearchTree()
    restored = [
        node_from_dict(item)
        for item in node_list
        if isinstance(item, dict) and item.get("node_id") and item.get("node_id") != tree.root.node_id
    ]
    for node in sorted(restored, key=lambda n: (n.depth, n.node_id)):
        tree.restore_node(node)
    return tree


def _run_operator_aliases(result_doc: dict, run_doc: dict) -> set[str]:
    identity = run_doc.get("run_identity") if isinstance(run_doc.get("run_identity"), dict) else {}
    names = [
        result_doc.get("operator"),
        result_doc.get("function_name"),
        identity.get("operator"),
    ]
    return {str(v).strip().lower() for v in names if isinstance(v, str) and str(v).strip()}


def _run_matches_task(task, result_doc: dict, run_doc: dict) -> bool:
    aliases = _run_operator_aliases(result_doc, run_doc)
    task_keys = {task.name.lower(), task.slug.lower(), task.function_name.lower()}
    return bool(aliases & task_keys)


def _materialize_candidate_source(
    run_dir: Path, source_sha256: str, destination: Path
) -> str:
    if destination.exists():
        shutil.rmtree(destination)
    if source_sha256:
        store = SourceStore(run_dir / "sources")
        if store.contains(source_sha256):
            unpack_source(store.get(source_sha256), source_sha256, destination)
            return "sources"
    ws_sub = run_dir / "workspace" / "submission"
    if ws_sub.is_dir():
        shutil.copytree(ws_sub, destination)
        return "workspace/submission"
    return ""


def _pick_run_candidate(run_dir: Path, *, allow_fallback: bool) -> dict:
    result_doc = _read_json_optional(run_dir / "result.json")
    run_doc = _read_json_optional(run_dir / "run.json")
    report = result_doc.get("mcts_report")
    if not isinstance(report, dict) or not report:
        report = run_doc.get("report") if isinstance(run_doc.get("report"), dict) else {}
    details = run_doc.get("details") if isinstance(run_doc.get("details"), dict) else {}
    final_eval = (
        result_doc.get("final_evaluation")
        if isinstance(result_doc.get("final_evaluation"), dict)
        else {}
    )
    restore = (
        result_doc.get("best_candidate_restore")
        if isinstance(result_doc.get("best_candidate_restore"), dict)
        else {}
    )

    def _get(key: str, default=None):
        if key in report and report[key] not in (None, ""):
            return report[key]
        if key in details and details[key] not in (None, ""):
            return details[key]
        return default

    tree = None
    best_score_node_id = str(_get("best_score_node_id", "") or "")
    best_score_sha = str(_get("best_score_source_sha256", "") or "")
    best_node_id = str(_get("best_node_id", "") or "")
    best_sha = str(_get("best_source_sha256", "") or "")
    best_overall_score = _get("best_overall_score")
    best_speedup = _get("best_speedup")

    best_fb_node_id = str(_get("best_fallback_node_id", "") or "")
    best_fb_sha = str(_get("best_fallback_source_sha256", "") or "")
    best_fb_passed = _get("best_fallback_passed_cases")
    best_fb_compile = _get("best_fallback_compile_success")
    best_partial_node_id = str(_get("best_partial_node_id", "") or "")
    best_partial_sha = str(_get("best_partial_source_sha256", "") or "")

    if not (best_score_node_id or best_node_id or best_fb_node_id or best_partial_node_id):
        tree = _load_checkpoint_tree(run_dir)
        if tree is not None:
            score_node = tree.best_score_success()
            if score_node is not None:
                best_score_node_id = score_node.node_id
                best_score_sha = score_node.source_sha256
                best_overall_score = score_node.overall_score
                best_speedup = score_node.speedup
            succ_node = tree.best_success()
            if succ_node is not None:
                best_node_id = succ_node.node_id
                best_sha = succ_node.source_sha256
                if best_speedup is None:
                    best_speedup = succ_node.speedup
            fb_node = tree.best_fallback_candidate()
            if fb_node is not None:
                best_fb_node_id = fb_node.node_id
                best_fb_sha = fb_node.source_sha256
                best_fb_passed = fb_node.correctness_passed_cases
                best_fb_compile = fb_node.compile_success
                if fb_node.status == CORRECT_PERF_PARTIAL:
                    best_partial_node_id = fb_node.node_id
                    best_partial_sha = fb_node.source_sha256

    if best_score_node_id or best_node_id or result_doc.get("final_passed") is True:
        node_id = best_score_node_id or best_node_id or str(restore.get("node_id") or "")
        sha = best_score_sha or best_sha or str(restore.get("source_sha256") or "")
        score = best_overall_score if best_overall_score is not None else result_doc.get("score")
        return {
            "tier": "20/20",
            "eligible": True,
            "node_id": node_id,
            "source_sha256": sha,
            "compile_success": True,
            "correctness_passed": True,
            "final_passed": True,
            "passed_cases": final_eval.get("passed_cases") or restore.get("correctness_passed_cases"),
            "total_cases": final_eval.get("total_cases") or restore.get("correctness_total_cases"),
            "overall_score": score,
            "speedup": best_speedup if best_speedup is not None else restore.get("speedup"),
            "reason": "",
            "final_eval": final_eval,
        }

    fb_status = ""
    if best_fb_node_id:
        if tree is None and (best_partial_node_id != best_fb_node_id):
            tree = _load_checkpoint_tree(run_dir)
        if tree is not None and best_fb_node_id in tree:
            fb_status = tree.get(best_fb_node_id).status
        elif best_partial_node_id == best_fb_node_id:
            fb_status = CORRECT_PERF_PARTIAL
        node_id, sha = best_fb_node_id, best_fb_sha
        compile_ok = True if fb_status == CORRECT_PERF_PARTIAL and best_fb_compile is None else best_fb_compile
        passed_cases = best_fb_passed
        total_cases = final_eval.get("total_cases") or restore.get("correctness_total_cases")
        fb_score = final_eval.get("overall_score") or result_doc.get("score")
    elif best_partial_node_id:
        node_id, sha = best_partial_node_id, best_partial_sha
        fb_status = CORRECT_PERF_PARTIAL
        compile_ok = True
        passed_cases = restore.get("correctness_passed_cases") or final_eval.get("passed_cases")
        total_cases = restore.get("correctness_total_cases") or final_eval.get("total_cases")
        fb_score = final_eval.get("overall_score") or result_doc.get("score")
    elif restore.get("restored") and (
        restore.get("status") == CORRECT_PERF_PARTIAL
        or final_eval.get("compile_success") is True
        or result_doc.get("compile_success") is True
    ):
        node_id = str(restore.get("node_id") or "")
        sha = str(restore.get("source_sha256") or "")
        fb_status = str(restore.get("status") or "")
        compile_ok = True if fb_status == CORRECT_PERF_PARTIAL else bool(
            final_eval.get("compile_success") or result_doc.get("compile_success")
        )
        passed_cases = restore.get("correctness_passed_cases") or final_eval.get("passed_cases")
        total_cases = restore.get("correctness_total_cases") or final_eval.get("total_cases")
        fb_score = final_eval.get("overall_score") or result_doc.get("score")
    else:
        return {
            "tier": "skipped/missing",
            "eligible": False,
            "node_id": "",
            "source_sha256": "",
            "compile_success": result_doc.get("compile_success"),
            "correctness_passed": result_doc.get("correctness_passed"),
            "final_passed": False,
            "passed_cases": final_eval.get("passed_cases"),
            "total_cases": final_eval.get("total_cases"),
            "overall_score": None,
            "speedup": None,
            "reason": "no_compiled_or_passing_candidate",
            "final_eval": final_eval,
        }

    is_partial = fb_status == CORRECT_PERF_PARTIAL or (
        isinstance(passed_cases, int) and passed_cases > 0
    )
    if is_partial:
        tier = "partial/fallback"
    elif compile_ok is True:
        tier = "compile-only"
    else:
        tier = "skipped/missing"
    eligible = bool(
        allow_fallback and (compile_ok is True or fb_status == CORRECT_PERF_PARTIAL)
    )
    return {
        "tier": tier,
        "eligible": eligible,
        "node_id": node_id,
        "source_sha256": sha,
        "compile_success": compile_ok,
        "correctness_passed": fb_status == CORRECT_PERF_PARTIAL,
        "final_passed": False,
        "passed_cases": passed_cases,
        "total_cases": total_cases,
        "overall_score": fb_score,
        "speedup": None,
        "reason": "" if eligible else ("fallback_disabled" if tier != "skipped/missing" else "compile_failed"),
        "final_eval": final_eval,
    }


def _tier_rank(tier: str) -> int:
    return {"20/20": 3, "partial/fallback": 2, "compile-only": 1}.get(tier, 0)


def command_export_runs(args) -> int:
    profile, catalog = _profile_and_catalog(args)
    run_dirs = _discover_run_dirs(args.runs_root, args.run_dir)
    if not run_dirs:
        raise FileNotFoundError("no MCTS run directories found under --runs-root / --run-dir")

    run_records: list[tuple[Path, dict, dict]] = [
        (
            rd,
            _read_json_optional(rd / "result.json"),
            _read_json_optional(rd / "run.json"),
        )
        for rd in run_dirs
    ]

    export_dir = args.export_dir.expanduser().resolve()
    sources_root = export_dir / "sources"
    reports_root = export_dir / "reports"
    sources_root.mkdir(parents=True, exist_ok=True)
    reports_root.mkdir(parents=True, exist_ok=True)

    counts = {
        "20/20": 0,
        "partial/fallback": 0,
        "compile-only": 0,
        "skipped/missing": 0,
        "exported": 0,
        "valid": 0,
    }
    operators_summary: list[dict] = []

    for task in catalog.tasks:
        matching_runs = [
            rd for rd, res_doc, run_doc in run_records if _run_matches_task(task, res_doc, run_doc)
        ]
        if not matching_runs:
            counts["skipped/missing"] += 1
            operators_summary.append(
                {
                    "operator": task.name,
                    "slug": task.slug,
                    "run_dir": None,
                    "tier": "skipped/missing",
                    "selected": False,
                    "node_id": "",
                    "source_sha256": "",
                    "source_origin": "",
                    "compile_success": None,
                    "passed_cases": None,
                    "total_cases": None,
                    "overall_score": None,
                    "speedup": None,
                    "static_valid": None,
                    "validation_errors": [],
                    "reason": "run_missing",
                }
            )
            continue

        best_choice = None
        best_run_dir = None
        for rd in matching_runs:
            choice = _pick_run_candidate(rd, allow_fallback=args.allow_fallback)
            score_val = choice["overall_score"] if isinstance(choice["overall_score"], (int, float)) else -1.0
            passed_val = choice["passed_cases"] if isinstance(choice["passed_cases"], int) else 0
            key = (_tier_rank(choice["tier"]), passed_val, score_val, str(rd))
            if best_choice is None or key > best_choice[0]:
                best_choice = (key, choice)
                best_run_dir = rd

        if best_choice is None or best_run_dir is None:
            continue
        picked = best_choice[1]
        tier = picked["tier"]
        selected = bool(picked["eligible"])
        source_origin = ""
        static_valid = None
        validation_errors: list[str] = []
        reason = picked["reason"]

        if selected:
            dest_submission = sources_root / task.slug / "submission"
            source_origin = _materialize_candidate_source(
                best_run_dir, picked["source_sha256"], dest_submission
            )
            if not source_origin:
                selected = False
                tier = "skipped/missing"
                reason = "source_missing"
            else:
                validation = validate_source(dest_submission, task)
                static_valid = bool(validation["valid"])
                validation_errors = list(validation["errors"])
                if not static_valid:
                    shutil.rmtree(dest_submission, ignore_errors=True)
                    selected = False
                    tier = "skipped/missing"
                    reason = "static_validation_failed"
                else:
                    report_dir = reports_root / task.slug
                    report_dir.mkdir(parents=True, exist_ok=True)
                    eval_report = dict(picked["final_eval"]) if isinstance(picked["final_eval"], dict) else {}
                    report_payload = {
                        **eval_report,
                        "operator": task.name,
                        "slug": task.slug,
                        "selection_tier": tier,
                        "node_id": picked["node_id"],
                        "source_sha256": picked["source_sha256"],
                        "official_evaluation_completed": True if tier == "20/20" else bool(eval_report.get("official_evaluation_completed")),
                        "compile_success": True if tier == "20/20" else picked["compile_success"],
                        "correctness_passed": True if tier == "20/20" else picked["correctness_passed"],
                        "final_passed": True if tier == "20/20" else False,
                        "passed_cases": picked["passed_cases"],
                        "total_cases": picked["total_cases"],
                        "score": picked["overall_score"],
                        "overall_score": picked["overall_score"],
                        "status": "correct_perf_partial" if tier == "partial/fallback" else eval_report.get("status", "evaluated"),
                    }
                    (report_dir / "result.json").write_text(
                        json.dumps(report_payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                        encoding="utf-8",
                    )

        counts[tier] += 1
        if selected:
            counts["exported"] += 1
            if static_valid:
                counts["valid"] += 1

        operators_summary.append(
            {
                "operator": task.name,
                "slug": task.slug,
                "run_dir": str(best_run_dir),
                "tier": tier,
                "selected": selected,
                "node_id": picked["node_id"],
                "source_sha256": picked["source_sha256"],
                "source_origin": source_origin,
                "compile_success": picked["compile_success"],
                "passed_cases": picked["passed_cases"],
                "total_cases": picked["total_cases"],
                "overall_score": picked["overall_score"],
                "speedup": picked["speedup"],
                "static_valid": static_valid,
                "validation_errors": validation_errors,
                "reason": reason,
            }
        )

    summary = {
        "schema_version": 1,
        "benchmark": profile.slug,
        "version": profile.version,
        "allow_fallback": bool(args.allow_fallback),
        "export_dir": str(export_dir),
        "sources_root": str(sources_root),
        "reports_root": str(reports_root),
        "counts": counts,
        "operators": operators_summary,
    }
    summary_path = (args.summary or (export_dir / "export_summary.json")).expanduser().resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    if args.json:
        _json({"summary": str(summary_path), **summary})
    else:
        print(
            "[export-runs] "
            f"20/20={counts['20/20']} "
            f"partial/fallback={counts['partial/fallback']} "
            f"compile-only={counts['compile-only']} "
            f"skipped/missing={counts['skipped/missing']} "
            f"exported={counts['exported']} valid={counts['valid']} "
            f"(summary={summary_path})"
        )
        for row in operators_summary:
            extra = (
                f"node={row['node_id']} sha={row['source_sha256'][:12]} "
                f"valid={row['static_valid']}"
                if row["selected"]
                else f"reason={row['reason']}"
            )
            score_txt = (
                f" score={row['overall_score']:.4f}"
                if isinstance(row["overall_score"], (int, float))
                else ""
            )
            print(f"  - {row['operator']} ({row['slug']}): {row['tier']} | {extra}{score_txt}")
    return 0


def command_merge(args) -> int:
    profile, catalog = _profile_and_catalog(args)
    summary_doc = _read_json_optional(args.export_summary) if args.export_summary else {}
    paths = list(args.paths)
    if args.export_summary and len(paths) == 2:
        sources_root = Path(summary_doc.get("sources_root") or "")
        reports_root = Path(summary_doc.get("reports_root") or "")
        merged_source, output = paths
    elif len(paths) == 4:
        sources_root, reports_root, merged_source, output = paths
    else:
        raise ValueError(
            "merge expects <sources_root> <reports_root> <merged_source> <output> "
            "or --export-summary <summary.json> <merged_source> <output>"
        )

    summary_tiers = {
        str(row.get("operator") or ""): str(row.get("tier") or "")
        for row in (summary_doc.get("operators") or [])
        if isinstance(row, dict)
    }

    sources: dict[str, Path] = {}
    reports: dict[str, dict] = {}
    report_paths: dict[str, Path] = {}
    operator_tiers: dict[str, str] = {}
    skipped_operators: list[dict[str, str]] = []

    for task in catalog.tasks:
        try:
            source = _first_existing(
                [
                    sources_root / task.slug / "workspace" / "submission",
                    sources_root / task.slug / "submission",
                ],
                f"source for {task.name}",
            )
            report = _first_existing(
                [
                    reports_root / task.slug / "adapter_result.json",
                    reports_root / task.slug / "result.json",
                ],
                f"official adapter report for {task.name}",
            )
            if not source.is_dir():
                raise NotADirectoryError(f"submission source is not a directory: {source}")
            validation = validate_source(source, task)
            if not validation["valid"]:
                raise ValueError("; ".join(validation["errors"]))
            report_data = _formal_report(report, allow_fallback=args.allow_fallback)
        except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
            if not args.allow_fallback:
                raise
            skipped_operators.append({"operator": task.name, "slug": task.slug, "reason": str(exc)})
            continue
        sources[task.name] = source
        reports[task.name] = report_data
        report_paths[task.name] = report
        operator_tiers[task.name] = summary_tiers.get(task.name) or str(
            report_data.get("selection_tier")
            or ("20/20" if report_data.get("final_passed") is True else "fallback")
        )

    if not args.allow_fallback and len(sources) != profile.expected_operators:
        raise ValueError(f"merge requires exactly {profile.expected_operators} formally passed operators")
    if not sources:
        raise ValueError("no valid operator submissions available to merge")

    tasks = merge_operator_sources(profile, catalog, sources, merged_source)
    packaged = build_zip(merged_source, output, profile.max_zip_bytes)
    validation = validate_zip(output, profile.max_zip_bytes)
    if not validation["valid"]:
        raise ValueError("; ".join(validation["errors"]))
    manifest = {
        "schema_version": 1,
        "benchmark": profile.slug,
        "version": profile.version,
        "hardware": profile.hardware,
        "allow_fallback": bool(args.allow_fallback),
        "operators": [task.name for task in tasks],
        "operator_tiers": operator_tiers,
        "skipped_operators": skipped_operators,
        "source_sha256": source_hash(merged_source),
        "task_sha256": {task.name: task.task_sha256 for task in tasks},
        "metadata_sha256": catalog.lock["metadata_sha256"],
        "individual_reports": {
            name: str(report_paths[name]) for name in reports
        },
        "combined_official_report": None,
        **{key: packaged[key] for key in ("zip_sha256", "zip_bytes", "files")},
    }
    sidecar = output.with_suffix(output.suffix + ".manifest.json")
    sidecar.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    _json({
        "manifest": str(sidecar),
        "zip_validation": validation,
        "included_count": len(tasks),
        "skipped_operators": skipped_operators,
        **packaged,
    })
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AscendC experiment CANN Bench adapter")
    parser.add_argument("--profile", "--config", dest="profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--lock", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    sync = sub.add_parser("sync", help="sync and immutably lock the accepted official task release")
    sync.add_argument("--no-fetch", action="store_true")
    sync.set_defaults(handler=command_sync)

    restore = sub.add_parser("restore-tasks", help="verify and restore a frozen official task snapshot offline")
    restore.add_argument("manifest", type=Path)
    restore.set_defaults(handler=command_restore_tasks)

    catalog = sub.add_parser("catalog", help="print the locked dynamic task catalog")
    catalog.set_defaults(handler=command_catalog)

    prepare = sub.add_parser("prepare", help="prepare an isolated per-operator workspace")
    prepare.add_argument("operator")
    prepare.add_argument("workspace", type=Path)
    prepare.set_defaults(handler=command_prepare)

    validate = sub.add_parser("validate", help="statically validate a submission source root")
    validate.add_argument("operator")
    validate.add_argument("source", type=Path)
    validate.add_argument("--zip", type=Path)
    validate.set_defaults(handler=command_validate)

    package = sub.add_parser("package", help="build a deterministic single-operator submission zip")
    package.add_argument("operator")
    package.add_argument("source", type=Path)
    package.add_argument("output", type=Path)
    package.add_argument("--report", type=Path, action="append", default=[])
    package.set_defaults(handler=command_package)

    evaluate = sub.add_parser("evaluate", help="run or prepare official staged evaluation")
    evaluate.add_argument("operator")
    evaluate.add_argument("source", type=Path)
    evaluate.add_argument("reports_dir", type=Path)
    evaluate.add_argument("--execute", action="store_true")
    evaluate.add_argument("--device", type=int, default=0)
    evaluate.set_defaults(handler=command_evaluate)

    export_runs = sub.add_parser(
        "export-runs",
        help="select, unpack, and validate best/fallback submissions from MCTS runs",
    )
    export_runs.add_argument("export_dir", type=Path)
    export_runs.add_argument("--runs-root", type=Path, action="append", default=[])
    export_runs.add_argument("--run-dir", type=Path, action="append", default=[])
    export_runs.add_argument("--allow-fallback", action="store_true")
    export_runs.add_argument("--summary", type=Path, default=None)
    export_runs.add_argument("--json", action="store_true")
    export_runs.set_defaults(handler=command_export_runs)

    merge = sub.add_parser("merge", help="merge operator submissions into a multi-op zip")
    merge.add_argument("paths", nargs="+", type=Path)
    merge.add_argument("--allow-fallback", action="store_true")
    merge.add_argument("--export-summary", type=Path, default=None)
    merge.set_defaults(handler=command_merge)

    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
