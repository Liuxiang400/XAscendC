#!/usr/bin/env python3
"""Summarize planner and programmer session timings separately from formal scores."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics
import sys
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _parse_iso_ts(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip()).timestamp()
    except ValueError:
        return None


def _mtime_diff(start_path: Path, end_candidates: tuple[Path, ...]) -> float | None:
    if not start_path.is_file():
        return None
    for end_path in end_candidates:
        if end_path.is_file():
            return max(0.0, end_path.stat().st_mtime - start_path.stat().st_mtime)
    return None


def _parse_mcp_result(item: dict[str, Any]) -> dict[str, Any] | None:
    result = item.get("result")
    if not isinstance(result, dict):
        return None
    content = result.get("content")
    if isinstance(content, list) and content:
        first = content[0]
        if isinstance(first, dict) and isinstance(first.get("text"), str):
            try:
                parsed = json.loads(first["text"])
            except ValueError:
                return None
            return parsed if isinstance(parsed, dict) else None
    return result


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _scan_trace_jsonl(jsonl_paths: list[Path]) -> dict[str, Any]:
    commands_by_id: dict[str, tuple[str, bool]] = {}
    unkeyed_cmds = 0
    unkeyed_sdk_cmds = 0
    reconn = 0
    compile_n = 0
    compile_live_s = 0.0
    compile_cached_n = 0
    smoke_jobs_elapsed: dict[str, float] = {}
    smoke_jobs_seen: set[str] = set()
    unkeyed_smoke_n = 0
    unkeyed_smoke_s = 0.0
    probe_n = 0
    probe_s = 0.0

    for path in jsonl_paths:
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue

            ev_type = event.get("type")
            if ev_type == "error" and "reconnect" in str(event.get("message") or "").lower():
                reconn += 1
                continue

            item = event.get("item")
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")

            if item_type == "command_execution" and ev_type in ("item.started", "item.completed"):
                cmd_text = str(item.get("command") or "")
                item_id = item.get("id")
                is_completed = ev_type == "item.completed"
                if isinstance(item_id, str) and item_id:
                    prev = commands_by_id.get(item_id)
                    if prev is None or is_completed:
                        commands_by_id[item_id] = (cmd_text, is_completed)
                elif is_completed:
                    unkeyed_cmds += 1
                    if "/usr/local/Ascend" in cmd_text:
                        unkeyed_sdk_cmds += 1
                continue

            if item_type == "mcp_tool_call" and ev_type == "item.completed":
                tool = item.get("tool")
                if tool not in ("compile_check", "smoke_evaluate", "smoke_result", "probe_perf"):
                    continue
                payload = _parse_mcp_result(item)
                if payload is None:
                    continue
                elapsed = _numeric(payload.get("elapsed_seconds"))
                is_cached = payload.get("cached") is True

                if tool == "compile_check":
                    if is_cached:
                        compile_cached_n += 1
                    else:
                        compile_n += 1
                        if elapsed is not None:
                            compile_live_s += elapsed
                elif tool in ("smoke_evaluate", "smoke_result"):
                    job_id = payload.get("job_id")
                    if isinstance(job_id, str) and job_id:
                        smoke_jobs_seen.add(job_id)
                        if elapsed is not None and job_id not in smoke_jobs_elapsed:
                            smoke_jobs_elapsed[job_id] = elapsed
                    elif tool == "smoke_evaluate":
                        unkeyed_smoke_n += 1
                        if elapsed is not None:
                            unkeyed_smoke_s += elapsed
                elif tool == "probe_perf" and not is_cached:
                    probe_n += 1
                    if elapsed is not None:
                        probe_s += elapsed

    cmds = unkeyed_cmds + len(commands_by_id)
    sdk_cmds = unkeyed_sdk_cmds + sum(
        1 for cmd_text, _ in commands_by_id.values() if "/usr/local/Ascend" in cmd_text
    )
    return {
        "cmds": cmds,
        "sdk_cmds": sdk_cmds,
        "reconn": reconn,
        "compile_n": compile_n,
        "compile_live_s": compile_live_s,
        "compile_cached_n": compile_cached_n,
        "smoke_n": len(smoke_jobs_seen) + unkeyed_smoke_n,
        "smoke_s": sum(smoke_jobs_elapsed.values()) + unkeyed_smoke_s,
        "probe_n": probe_n,
        "probe_s": probe_s,
    }


def _planner_root(run_dir: Path) -> Path | None:
    for name in ("planning_workspaces", "planner_workspaces"):
        candidate = run_dir / name
        if candidate.is_dir():
            return candidate
    return None


def _summarize_planner_calls(
    run_dir: Path, planning_batches: dict[str, Any]
) -> list[dict[str, Any]]:
    root = _planner_root(run_dir)
    if root is None:
        return []
    rows: list[dict[str, Any]] = []
    for pw in sorted(root.iterdir()):
        if not pw.is_dir() or pw.is_symlink():
            continue
        traces_dir = pw / "traces"
        req = _load_json(pw / "planning_request.json")
        err_path = pw / "response-error.json"
        resp_path = pw / "response.txt"
        if not (traces_dir.is_dir() or req or err_path.is_file() or resp_path.is_file()):
            continue

        status = "ERR" if err_path.is_file() or not resp_path.is_file() else "OK"
        wall_s = _mtime_diff(
            traces_dir / "planner.prompt.md",
            (err_path, resp_path, traces_dir / "planner.jsonl"),
        )
        if wall_s is None:
            meta = _load_json(pw / "session.json") or _load_json(pw / "planning_result.json")
            start_ts = _parse_iso_ts(meta.get("started_at"))
            end_ts = _parse_iso_ts(meta.get("completed_at"))
            if start_ts is not None and end_ts is not None:
                wall_s = max(0.0, end_ts - start_ts)

        jsonl_files = sorted(traces_dir.glob("planner*.jsonl")) if traces_dir.is_dir() else []
        trace_stats = _scan_trace_jsonl(jsonl_files)
        parent_node_id = str(req.get("parent_node_id") or "")
        batch = planning_batches.get(parent_node_id) if parent_node_id else None
        fallback = bool(batch.get("fallback", False)) if isinstance(batch, dict) else False

        rows.append({
            "session_id": pw.name,
            "parent_node_id": parent_node_id,
            "status": status,
            "wall_s": wall_s,
            "cmds": trace_stats["cmds"],
            "sdk_cmds": trace_stats["sdk_cmds"],
            "reconn": trace_stats["reconn"],
            "fallback": fallback,
        })
    return rows


def _summarize_programmer_candidates(run_dir: Path) -> list[dict[str, Any]]:
    sessions_dir = run_dir / "sessions"
    workspaces_dir = run_dir / "workspaces"
    candidate_ids: set[str] = set()
    if sessions_dir.is_dir():
        candidate_ids.update(p.stem for p in sessions_dir.glob("candidate-*.json") if p.is_file())
    if workspaces_dir.is_dir():
        candidate_ids.update(
            p.name for p in workspaces_dir.glob("candidate-*") if p.is_dir() and not p.is_symlink()
        )

    rows: list[dict[str, Any]] = []
    for cid in sorted(candidate_ids):
        session = _load_json(sessions_dir / f"{cid}.json")
        traces_dir = workspaces_dir / cid / "traces"

        main_s = _mtime_diff(
            traces_dir / "programmer.prompt.md",
            (traces_dir / "programmer.final.txt", traces_dir / "programmer.jsonl"),
        )
        cont_s = 0.0
        has_cont = False
        if traces_dir.is_dir():
            for cont_prompt in sorted(traces_dir.glob("programmer.continuation-*.prompt.md")):
                has_cont = True
                prefix = cont_prompt.name[: -len(".prompt.md")]
                dur = _mtime_diff(
                    cont_prompt,
                    (traces_dir / f"{prefix}.final.txt", traces_dir / f"{prefix}.jsonl"),
                )
                if dur is not None:
                    cont_s += dur

        start_ts = _parse_iso_ts(session.get("started_at"))
        end_ts = _parse_iso_ts(session.get("completed_at"))
        if start_ts is not None and end_ts is not None:
            tot_s: float | None = max(0.0, end_ts - start_ts)
        elif main_s is not None:
            tot_s = main_s + cont_s
        elif has_cont:
            tot_s = cont_s
        else:
            tot_s = None

        jsonl_files = sorted(traces_dir.glob("programmer*.jsonl")) if traces_dir.is_dir() else []
        stats = _scan_trace_jsonl(jsonl_files)
        llm_bash_s = (
            tot_s - stats["compile_live_s"] - stats["smoke_s"] - stats["probe_s"]
            if tot_s is not None
            else None
        )

        rows.append({
            "candidate_id": cid,
            "mode": str(session.get("generation_mode") or ""),
            "status": str(session.get("status") or "unknown"),
            "delivery_status": str(session.get("delivery_status") or "unknown"),
            "tot_s": tot_s,
            "main_s": main_s,
            "cont_s": cont_s,
            "compile_n": stats["compile_n"],
            "compile_live_s": stats["compile_live_s"],
            "compile_cached_n": stats["compile_cached_n"],
            "smoke_n": stats["smoke_n"],
            "smoke_s": stats["smoke_s"],
            "probe_n": stats["probe_n"],
            "probe_s": stats["probe_s"],
            "llm_bash_s": llm_bash_s,
            "cmds": stats["cmds"],
            "sdk_cmds": stats["sdk_cmds"],
            "reconn": stats["reconn"],
            "salvaged": bool(session.get("salvaged_from_timeout", False)),
        })
    return rows


def _resolve_final_report(run_dir: Path, final_eval: dict[str, Any]) -> dict[str, Any]:
    reports = final_eval.get("reports")
    if not isinstance(reports, dict):
        return {}
    raw_path = reports.get("final")
    if not isinstance(raw_path, str) or not raw_path:
        return {}
    direct = Path(raw_path)
    if direct.is_file():
        return _load_json(direct)
    if "evaluations/" in raw_path:
        rel = raw_path.split("evaluations/", 1)[1]
        local = run_dir / "evaluations" / rel
        if local.is_file():
            return _load_json(local)
    return {}


def _first_present(values: list[Any]) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _extract_formal_score(
    run_dir: Path, result: dict[str, Any], run_json: dict[str, Any]
) -> dict[str, Any]:
    final_eval = result.get("final_evaluation")
    if not isinstance(final_eval, dict):
        final_eval = {}
    final_report = _resolve_final_report(run_dir, final_eval)
    final_summary = final_report.get("summary")
    if not isinstance(final_summary, dict):
        final_summary = {}
    mcts_report = result.get("mcts_report")
    if not isinstance(mcts_report, dict):
        mcts_report = {}
    perf_hist = result.get("performance_history")
    if not isinstance(perf_hist, dict):
        perf_hist = {}

    return {
        "final_passed": _first_present([
            result.get("final_passed"),
            final_eval.get("final_passed"),
            final_report.get("final_passed"),
        ]),
        "passed_cases": _first_present([
            final_report.get("passed_cases"),
            final_eval.get("passed_cases"),
            final_summary.get("passed_cases"),
            result.get("passed_cases"),
        ]),
        "total_cases": _first_present([
            final_report.get("total_cases"),
            final_eval.get("total_cases"),
            final_summary.get("total_cases"),
            result.get("total_cases"),
        ]),
        "best_speedup": _first_present([
            result.get("best_speedup"),
            mcts_report.get("best_speedup"),
            perf_hist.get("best_speedup"),
            run_json.get("best_speedup"),
        ]),
        "score": _first_present([
            result.get("score"),
            final_eval.get("score"),
            final_report.get("overall_score"),
            final_summary.get("overall_score"),
        ]),
        "stop_reason": _first_present([
            result.get("stop_reason"),
            mcts_report.get("stop_reason"),
            run_json.get("stop_reason"),
        ]),
        "wall_time_seconds": _first_present([
            result.get("wall_time_seconds"),
            mcts_report.get("elapsed_seconds"),
            run_json.get("wall_clock_seconds"),
        ]),
    }


def summarize_run(run_dir: Path) -> dict[str, Any]:
    """Extract separated behavior/timing breakdown and formal score metrics for one run."""
    run_dir = run_dir.resolve()
    result = _load_json(run_dir / "result.json")
    run_json = _load_json(run_dir / "run.json")
    planning_batches = result.get("planning_batches")
    if not isinstance(planning_batches, dict):
        planning_batches = {}

    planner_calls = _summarize_planner_calls(run_dir, planning_batches)
    programmer_candidates = _summarize_programmer_candidates(run_dir)

    planner_walls = [c["wall_s"] for c in planner_calls if c["wall_s"] is not None]
    prog_tots = [c["tot_s"] for c in programmer_candidates if c["tot_s"] is not None]
    prog_sdks = [c["sdk_cmds"] for c in programmer_candidates]

    mcts_report = result.get("mcts_report")
    if not isinstance(mcts_report, dict):
        mcts_report = {}
    run_report = run_json.get("report")
    if not isinstance(run_report, dict):
        run_report = {}
    nodes = result.get("nodes")
    total_nodes = _first_present([
        mcts_report.get("total_nodes"),
        run_report.get("total_nodes"),
        result.get("total_nodes"),
        len(nodes) if isinstance(nodes, dict) else None,
    ])

    aggregates = {
        "planner_call_count": len(planner_calls),
        "planner_wall_s_median": statistics.median(planner_walls) if planner_walls else None,
        "planner_wall_s_total": sum(planner_walls),
        "planner_fail_count": sum(1 for c in planner_calls if c["status"] == "ERR"),
        "planner_fallback_count": sum(
            1 for b in planning_batches.values() if isinstance(b, dict) and b.get("fallback")
        ),
        "programmer_call_count": len(programmer_candidates),
        "programmer_tot_s_median": statistics.median(prog_tots) if prog_tots else None,
        "programmer_tot_s_total": sum(prog_tots),
        "cont_total_s": sum(c["cont_s"] for c in programmer_candidates),
        "timeout_count": sum(1 for c in programmer_candidates if c["status"] == "timed_out"),
        "salvaged_count": sum(1 for c in programmer_candidates if c["salvaged"]),
        "sdk_cmds_median": statistics.median(prog_sdks) if prog_sdks else None,
        "total_nodes": total_nodes,
    }

    final_eval = result.get("final_evaluation")
    operator = _first_present([
        result.get("operator"),
        final_eval.get("operator") if isinstance(final_eval, dict) else None,
        run_json.get("operator"),
    ])

    return {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "operator": operator,
        "behavior": {
            "planner_calls": planner_calls,
            "programmer_candidates": programmer_candidates,
            "aggregates": aggregates,
        },
        "formal_score": _extract_formal_score(run_dir, result, run_json),
    }


def _fmt_s(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}s"


def _fmt_num(value: float | None, decimals: int = 3) -> str:
    return "-" if value is None else f"{value:.{decimals}f}"


def _render_table(headers: list[str], rows: list[list[str]], right_align: set[int]) -> list[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def fmt_row(cells: list[str]) -> str:
        parts = [
            cell.rjust(widths[idx]) if idx in right_align else cell.ljust(widths[idx])
            for idx, cell in enumerate(cells)
        ]
        return "  ".join(parts)

    lines = [fmt_row(headers), fmt_row(["-" * w for w in widths])]
    lines.extend(fmt_row(row) for row in rows)
    return lines


def format_run_report(summary: dict[str, Any]) -> str:
    """Format one run summary as human-readable tables with separated behavior and score."""
    behavior = summary["behavior"]
    agg = behavior["aggregates"]
    formal = summary["formal_score"]
    op_label = f" ({summary['operator']})" if summary.get("operator") else ""
    out: list[str] = [f"=== Run: {summary['run_name']}{op_label} ==="]

    out.append("[Behavior / Timing Breakdown]")
    out.append("Planner calls:")
    p_rows = [
        [
            p["session_id"],
            p["status"],
            _fmt_s(p["wall_s"]),
            str(p["cmds"]),
            str(p["sdk_cmds"]),
            str(p["reconn"]),
            "yes" if p["fallback"] else "no",
            p["parent_node_id"] or "-",
        ]
        for p in behavior["planner_calls"]
    ]
    if p_rows:
        out.extend(
            _render_table(
                ["session_id", "status", "wall_s", "cmds", "sdk_cmds", "reconn", "fallback", "parent"],
                p_rows,
                {2, 3, 4, 5},
            )
        )
    else:
        out.append("  (none)")

    out.append("Programmer candidates:")
    c_rows = [
        [
            c["candidate_id"],
            c["mode"] or "-",
            c["status"],
            c["delivery_status"],
            _fmt_s(c["tot_s"]),
            _fmt_s(c["main_s"]),
            _fmt_s(c["cont_s"]),
            f"{c['compile_n']}/{_fmt_s(c['compile_live_s'])}/{c['compile_cached_n']}c",
            f"{c['smoke_n']}/{_fmt_s(c['smoke_s'])}",
            f"{c['probe_n']}/{_fmt_s(c['probe_s'])}",
            _fmt_s(c["llm_bash_s"]),
            str(c["sdk_cmds"]),
            str(c["reconn"]),
            "yes" if c["salvaged"] else "no",
        ]
        for c in behavior["programmer_candidates"]
    ]
    if c_rows:
        out.extend(
            _render_table(
                [
                    "candidate", "mode", "status", "delivery", "tot_s", "main_s", "cont_s",
                    "comp(n/live/cached)", "smoke(n/s)", "probe(n/s)", "llm_bash_s",
                    "sdk_cmds", "reconn", "salvaged",
                ],
                c_rows,
                {4, 5, 6, 7, 8, 9, 10, 11, 12},
            )
        )
    else:
        out.append("  (none)")

    out.append(
        "Aggregates: "
        f"planner_calls={agg['planner_call_count']} "
        f"planner_wall_med={_fmt_s(agg['planner_wall_s_median'])} "
        f"planner_wall_tot={_fmt_s(agg['planner_wall_s_total'])} "
        f"planner_fail={agg['planner_fail_count']} "
        f"planner_fallback_batches={agg['planner_fallback_count']} | "
        f"prog_calls={agg['programmer_call_count']} "
        f"prog_tot_med={_fmt_s(agg['programmer_tot_s_median'])} "
        f"prog_tot_sum={_fmt_s(agg['programmer_tot_s_total'])} "
        f"cont_sum={_fmt_s(agg['cont_total_s'])} "
        f"timeouts={agg['timeout_count']} "
        f"salvaged={agg['salvaged_count']} "
        f"sdk_cmds_med={_fmt_num(agg['sdk_cmds_median'], 1)} "
        f"total_nodes={agg['total_nodes'] if agg['total_nodes'] is not None else '-'}"
    )

    out.append("[Formal Score Metrics]")
    cases_str = (
        f"{formal['passed_cases']}/{formal['total_cases']}"
        if formal["passed_cases"] is not None and formal["total_cases"] is not None
        else "-"
    )
    out.append(
        f"final_passed={formal['final_passed']} "
        f"cases={cases_str} "
        f"best_speedup={_fmt_num(formal['best_speedup'], 4)} "
        f"score={_fmt_num(formal['score'], 2)} "
        f"stop_reason={formal['stop_reason']} "
        f"wall_time_seconds={_fmt_s(formal['wall_time_seconds'])}"
    )
    return "\n".join(out)


def _discover_run_dirs(run_dirs: list[Path], runs_roots: list[Path]) -> list[Path]:
    discovered: list[Path] = []
    seen: set[Path] = set()
    markers = ("result.json", "run.json", "sessions", "planning_workspaces", "planner_workspaces", "workspaces")

    for rdir in run_dirs:
        resolved = rdir.resolve()
        if resolved not in seen:
            seen.add(resolved)
            discovered.append(resolved)

    for root in runs_roots:
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            if any((child / marker).exists() for marker in markers):
                resolved = child.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    discovered.append(resolved)
    return discovered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", type=Path, default=[], help="Run directory path (repeatable).")
    parser.add_argument("--runs-root", action="append", type=Path, default=[], help="Parent directory containing run subdirectories.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)

    run_dirs = _discover_run_dirs(args.run_dir, args.runs_root)
    if not run_dirs:
        parser.error("provide at least one --run-dir or --runs-root with run directories")

    summaries = [summarize_run(run_dir) for run_dir in run_dirs]
    if args.as_json:
        print(json.dumps({"runs": summaries}, ensure_ascii=False, indent=2))
    else:
        print("\n\n".join(format_run_report(summary) for summary in summaries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
