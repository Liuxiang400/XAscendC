"""Turn CannBench search nodes into formal records a memory route can extract.

The memory route stores the record. It does not read CannBench verdict objects.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from cannbench_adapter.feedback_summary import compact_cases
from cannbench_adapter.node_query import formal_result
from control_plane.memory.eval_diagnostics import (
    build_enriched_diagnostic_excerpt,
    find_eval_report_files,
    resolve_case_counts,
)
from control_plane.memory.patterns import computation_pattern


def project_formal_records(
    nodes: Sequence[Mapping[str, Any]],
    *,
    run_dir: Path,
    run_id: str,
    operator: str,
    hardware: str,
) -> list[dict[str, Any]]:
    """Project evaluator-backed nodes. Generation and static failures are omitted."""
    formal: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    by_id = {str(node.get("node_id") or ""): node for node in nodes}
    for node in nodes:
        raw = node.get("raw_result") or {}
        status = str(node.get("status") or "")
        if not raw or status in {"GENERATION_ERROR", "STATIC_INVALID"}:
            continue
        result = formal_result(raw, status)
        node_id = str(node.get("node_id") or "")
        digest = str(node.get("source_sha256") or "").strip()
        report_dir = (Path(run_dir) / "evaluations" / "reports" / digest[:16]) if digest else None
        report_files = find_eval_report_files(
            raw, report_dir if report_dir is not None and report_dir.is_dir() else None
        )
        passed_cases, total_cases = resolve_case_counts(
            node, raw, result, report_files=report_files
        )
        diag = build_enriched_diagnostic_excerpt(
            node, raw, result, report_files=report_files, max_chars=4000
        )
        record = {
            "authority": "formal_evaluator",
            "run_id": run_id,
            "candidate_id": node_id,
            "parent_id": node.get("parent_id"),
            "operator": operator,
            "hardware": hardware,
            "compute_pattern": computation_pattern(operator),
            "status": status,
            "source_ref": node.get("source_sha256"),
            "agent_claim": str(node.get("agent_claim") or node.get("strategy_summary") or ""),
            "correctness_passed_cases": passed_cases,
            "correctness_total_cases": total_cases,
            "speedup_vs_official": (
                node.get("speedup")
                if status == "SUCCESS" and result.get("performance_completed") is True
                else None
            ),
            "compile_success": result.get("compile_success"),
            "failure_kind": result.get("failure_kind"),
            "coverage": result.get("coverage"),
            "performance_completed": result.get("performance_completed"),
            "performance_status": node.get("performance_status", ""),
            "cases": compact_cases(result.get("cases") or []),
            "diagnostic_excerpt": diag,
        }
        score_eligible = node.get("score_eligible")
        if score_eligible is None and isinstance(raw, Mapping) and "score_eligible" in raw:
            score_eligible = raw.get("score_eligible")
        if score_eligible is not None:
            record["score_eligible"] = bool(score_eligible)
        parent_id = node.get("parent_id")
        parent = by_id.get(str(parent_id or ""))
        if parent is not None and (
            parent.get("source_sha256") or parent.get("status")
        ):
            record["parent_snapshot"] = {
                "run_id": run_id,
                "candidate_id": parent_id,
                "source_ref": parent.get("source_sha256"),
                "status": parent.get("status"),
                "speedup_vs_official": parent.get("speedup"),
            }
        formal[node_id] = record
        order.append(node_id)
    return [formal[node_id] for node_id in order]


def sync_observed(publisher: Any, nodes: Sequence[Mapping[str, Any]], sessions=None, trials=(), *, scene=None) -> None:
    """Project CannBench nodes, then hand the records to the memory route."""
    records = project_formal_records(
        nodes,
        run_dir=publisher.root,
        run_id=publisher.run_id,
        operator=publisher.operator,
        hardware=publisher.hardware,
    )
    publisher.sync(records, sessions, trials, scene=scene)


def finish_observed(publisher: Any, nodes: Sequence[Mapping[str, Any]]) -> None:
    records = project_formal_records(
        nodes,
        run_dir=publisher.root,
        run_id=publisher.run_id,
        operator=publisher.operator,
        hardware=publisher.hardware,
    )
    publisher.finish(records)
