"""Read raw profiler artifacts into per-case normalized summaries.

Inputs are the official evaluation reports, the collected ``kernel_details.csv``
and ``trace_view.json`` files, and the materialized ``cann_final_eval_*.json``
reports; the output is the per-case payload the analysis entry point returns.
"""

from __future__ import annotations

import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any, Iterable, Sequence

from .catalog import CannBenchTask
from .profiler_limits import (
    MAX_CASES,
    MAX_CSV_ROWS,
    MAX_KERNELS,
    MAX_PROFILE_FILE_BYTES,
    MAX_PROFILE_PARSE_BYTES,
    MAX_TRACE_EVENTS,
    RUN_ID_RE,
    _case_number,
    _load_json,
    _validate_run_id,
    normalize_case_ids,
)
from .report_contract import positive_correctness_problems
from .profiler_metrics import (
    _PIPE_METRICS,
    _RUNTIME_METRIC_NAMES,
    _canonical_memory_metrics,
    _canonical_metrics,
    _csv_float,
    _diagnose,
    _metric,
    _normalize_header,
    _percentile,
    _unavailable,
)

_CACHE_KERNEL_RE = re.compile(r"CannBench(?:CacheClean|Warmup)|cache[_ ]?clean", re.IGNORECASE)


def _final_report(run_dir: Path) -> tuple[Path, dict[str, Any]] | None:
    candidates: list[tuple[int, str, Path, dict[str, Any]]] = []
    for path in run_dir.rglob("cann_final_eval_*.json"):
        payload = _load_json(path)
        if payload and payload.get("result_stage") == "final":
            try:
                mtime = path.stat().st_mtime_ns
            except OSError:
                continue
            candidates.append((mtime, path.name, path, payload))
    if not candidates:
        return None
    _, _, path, payload = max(candidates)
    return path, payload


def _operator_payload(payload: dict[str, Any], task: CannBenchTask) -> dict[str, Any] | None:
    keys = {task.name.lower(), task.slug.lower(), task.function_name.lower()}
    for item in payload.get("operators") or []:
        if not isinstance(item, dict):
            continue
        values = {str(item.get(key) or "").lower() for key in ("operator", "rel_path")}
        values |= {value.rsplit("/", 1)[-1] for value in values}
        if values & keys:
            return item
    operators = [item for item in payload.get("operators") or [] if isinstance(item, dict)]
    return operators[0] if len(operators) == 1 else None


def _successful_cases(payload: dict[str, Any], task: CannBenchTask) -> list[dict[str, Any]]:
    operator = _operator_payload(payload, task)
    result = []
    for case in (operator or {}).get("cases") or []:
        if not isinstance(case, dict) or case.get("status") != "success":
            continue
        accuracy = case.get("accuracy")
        if isinstance(accuracy, dict) and accuracy.get("passed") is False:
            continue
        if _case_number(case.get("case_id")) is None:
            continue
        result.append(case)
    return result


def _official_run_succeeded(payload: dict[str, Any], task: CannBenchTask) -> bool:
    operator = _operator_payload(payload, task)
    if operator is None or payload.get("contains_performance") is not True:
        return False
    total = int(operator.get("total_cases") or payload.get("total_cases") or 0)
    passed = int(operator.get("passed_cases") or payload.get("passed_cases") or 0)
    failed = int(operator.get("failed_cases") or payload.get("failed_cases") or 0)
    if total <= 0 or failed != 0 or passed != total:
        return False
    if operator.get("compilation_error") or operator.get("subprocess_failure_reason"):
        return False
    return not positive_correctness_problems(payload, task)


def _resolve_evaluation_run(
    evaluation_root: Path,
    run_id: str,
    task: CannBenchTask,
) -> tuple[Path, Path, dict[str, Any]] | None:
    _validate_run_id(run_id)
    runs_root = evaluation_root / "runs"
    if run_id == "latest":
        candidates = sorted(
            (path for path in runs_root.iterdir() if path.is_dir() and RUN_ID_RE.fullmatch(path.name)),
            key=lambda path: path.name,
            reverse=True,
        ) if runs_root.is_dir() else []
    else:
        candidates = [runs_root / run_id]
    for run_dir in candidates:
        if not run_dir.is_dir():
            continue
        report = _final_report(run_dir)
        if report is None:
            continue
        report_path, payload = report
        if _official_run_succeeded(payload, task):
            return run_dir, report_path, payload
    return None


def _resolve_profile_run(profile_root: Path, run_id: str) -> tuple[Path, dict[str, Any]] | None:
    _validate_run_id(run_id)
    runs_root = profile_root / "runs"
    if run_id == "latest":
        candidates = sorted(
            (path for path in runs_root.iterdir() if path.is_dir() and RUN_ID_RE.fullmatch(path.name)),
            key=lambda path: path.name,
            reverse=True,
        ) if runs_root.is_dir() else []
    else:
        candidates = [runs_root / run_id]
    for run_dir in candidates:
        manifest = _load_json(run_dir / "profile_manifest.json")
        if manifest:
            return run_dir, manifest
    return None


def _select_cases(cases: list[dict[str, Any]], case_ids: Sequence[int | str] | None) -> list[dict[str, Any]]:
    requested = normalize_case_ids(case_ids)
    by_number = {_case_number(case.get("case_id")): case for case in cases}
    if requested is not None:
        return [by_number[number] for number in requested if number in by_number]
    return sorted(cases, key=lambda case: _csv_float(case.get("elapsed_us")) or -1.0, reverse=True)[:MAX_CASES]


def _official_metrics(case: dict[str, Any]) -> dict[str, Any]:
    source = "official_final_report"
    return {
        "elapsed_us": _metric(_csv_float(case.get("elapsed_us")), source=source, unit="us", scope="case", additive=False),
        "baseline_perf_us": _metric(_csv_float(case.get("baseline_perf_us")), source=source, unit="us", scope="case", additive=False),
        "hardware_lower_bound_us": _metric(_csv_float(case.get("t_hw_us")), source=source, unit="us", scope="case", additive=False),
        "speedup": _metric(_csv_float(case.get("speedup")), source=source, unit="ratio", scope="case", additive=False),
        "performance_score": _metric(_csv_float(case.get("perf_score")), source=source, unit="score", scope="case", additive=False),
    }


def _unavailable_hardware_metrics(reason: str) -> dict[str, Any]:
    return {
        name: _unavailable(
            source="kernel_details.csv",
            unit="percent" if name.endswith("pct") else "raw",
            scope="case_kernel",
            additive=False,
            reason=reason,
        )
        for name in _RUNTIME_METRIC_NAMES
    }


def _official_kernels(case: dict[str, Any]) -> list[dict[str, Any]]:
    raw = ((case.get("op_times") or {}).get("device_kernels") or {})
    values = [(str(name), value) for name, raw_value in raw.items() if (value := _csv_float(raw_value)) is not None]
    total = sum(value for _, value in values)
    kernels = []
    for name, value in sorted(values, key=lambda item: item[1], reverse=True)[:MAX_KERNELS]:
        share = value / total * 100 if total > 0 else None
        kernels.append(
            {
                "name": name,
                "source": "official_final_report.op_times.device_kernels",
                "launch_count": _unavailable(
                    source="official_final_report",
                    unit="count",
                    scope="case_kernel",
                    additive=True,
                    reason="official reports contain an aggregate kernel duration, not launch samples",
                ),
                "duration_us": {
                    "p50": _metric(value, source="official_final_report", unit="us", scope="case_kernel", additive=True),
                    "p90": _unavailable(source="official_final_report", unit="us", scope="case_kernel", additive=True, reason="launch samples are unavailable"),
                    "p99": _unavailable(source="official_final_report", unit="us", scope="case_kernel", additive=True, reason="launch samples are unavailable"),
                },
                "cv_pct": _unavailable(source="official_final_report", unit="percent", scope="case_kernel", additive=False, reason="launch samples are unavailable"),
                "serial_share_pct": _metric(
                    share,
                    source="official_final_report.op_times.device_kernels",
                    unit="percent",
                    scope="case_serial_kernel_sum",
                    additive=True,
                ),
                "share_semantics": "share of the sum of per-kernel aggregate durations; not a multi-stream critical-path share",
                "stream_ids": [],
                "task_ids": [],
                "hardware_metrics": _unavailable_hardware_metrics(
                    "official aggregate reports do not contain PipeUtilization or MemoryAccess counters"
                ),
                "raw_hardware_metrics": {},
            }
        )
    return kernels


def _find_column(headers: Iterable[str], aliases: Iterable[str]) -> str | None:
    normalized = {_normalize_header(header): header for header in headers}
    for alias in aliases:
        if _normalize_header(alias) in normalized:
            return normalized[_normalize_header(alias)]
    return None


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]], str | None]:
    try:
        if path.stat().st_size > MAX_PROFILE_FILE_BYTES:
            return [], [], f"{path.name} exceeds the {MAX_PROFILE_FILE_BYTES}-byte parser budget"
        with path.open(newline="", encoding="utf-8-sig", errors="replace") as stream:
            reader = csv.DictReader(stream)
            headers = list(reader.fieldnames or [])
            rows: list[dict[str, str]] = []
            for index, row in enumerate(reader):
                if index >= MAX_CSV_ROWS:
                    return [], [], f"{path.name} exceeds the {MAX_CSV_ROWS}-row parser budget"
                rows.append(dict(row))
            return headers, rows, None
    except OSError as exc:
        return [], [], f"could not read {path.name}: {exc}"


def _kernel_csv_candidates(case_profile_dir: Path) -> list[Path]:
    candidates = []
    for path in case_profile_dir.rglob("kernel_details.csv"):
        try:
            candidates.append((path.stat().st_mtime_ns, str(path), path))
        except OSError:
            continue
    return [item[2] for item in sorted(candidates)]


def _extract_kernel_samples(
    paths: Sequence[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Path], list[str]]:
    samples: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    used: list[Path] = []
    errors: list[str] = []
    parsed_bytes = 0
    for path in paths:
        try:
            size = path.stat().st_size
        except OSError as exc:
            errors.append(f"could not stat {path.name}: {exc}")
            continue
        if parsed_bytes + size > MAX_PROFILE_PARSE_BYTES:
            errors.append(f"profile CSV inputs exceed the {MAX_PROFILE_PARSE_BYTES}-byte total parser budget")
            break
        parsed_bytes += size
        headers, rows, error = _read_csv(path)
        if error:
            errors.append(error)
        if not headers:
            continue
        name_col = _find_column(headers, ("Name", "Kernel Name", "OP Type", "Type"))
        duration_col = _find_column(headers, ("Duration(us)", "Duration (us)", "duration_us", "Task Duration(us)"))
        start_col = _find_column(headers, ("Start Time(us)", "Start Time (us)", "start_time_us"))
        stream_col = _find_column(headers, ("Stream ID", "StreamId", "stream_id"))
        task_col = _find_column(headers, ("Task ID", "TaskId", "task_id"))
        if not name_col or not duration_col:
            continue
        used.append(path)
        for row in rows:
            name = str(row.get(name_col) or "").strip()
            duration = _csv_float(row.get(duration_col))
            if not name or duration is None or duration < 0 or _CACHE_KERNEL_RE.search(name):
                continue
            sample = {
                "name": name,
                "duration_us": duration,
                "start_us": _csv_float(row.get(start_col)) if start_col else None,
                "stream_id": str(row.get(stream_col) or "").strip() if stream_col else "",
                "task_id": str(row.get(task_col) or "").strip() if task_col else "",
            }
            samples.append(sample)
            metric_rows.append({_normalize_header(key): value for key, value in row.items() if key})
    return samples, metric_rows, used, errors


def _interval_union(samples: Sequence[dict[str, Any]]) -> tuple[float | None, float | None, float | None, float | None]:
    intervals = sorted(
        (float(item["start_us"]), float(item["start_us"]) + float(item["duration_us"]))
        for item in samples
        if item.get("start_us") is not None and item.get("duration_us") is not None
    )
    if not intervals:
        return None, None, None, None
    merged: list[list[float]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    busy = sum(end - start for start, end in merged)
    span = max(end for _, end in intervals) - min(start for start, _ in intervals)
    kernel_sum = sum(end - start for start, end in intervals)
    return busy, span, max(span - busy, 0.0), max(kernel_sum - busy, 0.0)


def _infer_repeated_steps(
    samples: Sequence[dict[str, Any]], expected_steps: int | None = None
) -> list[list[dict[str, Any]]] | None:
    if expected_steps is None or expected_steps < 2:
        return None
    if len(samples) < expected_steps or any(item.get("start_us") is None for item in samples):
        return None
    ordered = sorted(samples, key=lambda item: float(item["start_us"]))
    names = [str(item["name"]) for item in ordered]
    for width in range(1, len(names) // 2 + 1):
        if len(names) % width:
            continue
        pattern = names[:width]
        step_count = len(names) // width
        if step_count != expected_steps:
            continue
        if all(names[index * width : (index + 1) * width] == pattern for index in range(step_count)):
            return [ordered[index * width : (index + 1) * width] for index in range(step_count)]
    return None


def _kernel_summary(samples: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], float | None]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for sample in samples:
        grouped.setdefault(str(sample["name"]), []).append(sample)
    medians = {name: statistics.median([row["duration_us"] for row in rows]) for name, rows in grouped.items()}
    median_sum = sum(medians.values())
    kernels = []
    for name, rows in sorted(grouped.items(), key=lambda item: medians[item[0]], reverse=True)[:MAX_KERNELS]:
        durations = [float(row["duration_us"]) for row in rows]
        mean = statistics.fmean(durations)
        cv = statistics.pstdev(durations) / mean * 100 if len(durations) > 1 and mean else None
        share = medians[name] / median_sum * 100 if median_sum else None
        kernels.append(
            {
                "name": name,
                "source": "kernel_details.csv",
                "launch_count": _metric(len(rows), source="kernel_details.csv", unit="count", scope="case_kernel", additive=True),
                "duration_us": {
                    "p50": _metric(_percentile(durations, 0.50), source="kernel_details.csv", unit="us", scope="case_kernel_launches", additive=True),
                    "p90": _metric(_percentile(durations, 0.90), source="kernel_details.csv", unit="us", scope="case_kernel_launches", additive=True),
                    "p99": _metric(_percentile(durations, 0.99), source="kernel_details.csv", unit="us", scope="case_kernel_launches", additive=True),
                },
                "cv_pct": _metric(
                    cv,
                    source="kernel_details.csv",
                    unit="percent",
                    scope="case_kernel_launches",
                    additive=False,
                    reason="at least two launch samples are required",
                ),
                "serial_share_pct": _metric(
                    share,
                    source="kernel_details.csv",
                    unit="percent",
                    scope="case_serial_kernel_median_sum",
                    additive=True,
                ),
                "share_semantics": "share of the sum of per-kernel median launch durations; not a multi-stream critical-path share",
                "stream_ids": sorted({row["stream_id"] for row in rows if row.get("stream_id")})[:16],
                "task_ids": sorted({row["task_id"] for row in rows if row.get("task_id")})[:16],
                "hardware_metrics": _unavailable_hardware_metrics(
                    "canonical hardware metrics were not present in this legacy/raw parser path"
                ),
                "raw_hardware_metrics": {},
            }
        )

    steps = _infer_repeated_steps(samples)
    if steps:
        step_values = [_interval_union(step) for step in steps]
        busy = statistics.median([value[0] for value in step_values if value[0] is not None])
        span = statistics.median([value[1] for value in step_values if value[1] is not None])
        gap = statistics.median([value[2] for value in step_values if value[2] is not None])
        overlap = statistics.median([value[3] for value in step_values if value[3] is not None])
        kernel_sum = statistics.median(
            [sum(float(item["duration_us"]) for item in step) for step in steps]
        )
        timeline_reason = None
    else:
        busy = span = gap = overlap = None
        kernel_sum = median_sum if median_sum else None
        timeline_reason = (
            "a repeated per-step kernel sequence could not be inferred; whole-run gaps include cache-clean/profiler work"
        )
    timeline = {
        "step_count": _metric(len(steps) if steps else None, source="kernel_details.csv", unit="count", scope="case", additive=False, reason=timeline_reason or "step inference unavailable"),
        "kernel_sum_us": _metric(kernel_sum, source="kernel_details.csv", unit="us", scope="case_representative_step", additive=True),
        "device_busy_union_us": _metric(busy, source="kernel_details.csv", unit="us", scope="case_representative_step_interval_union", additive=False, reason=timeline_reason),
        "device_span_us": _metric(span, source="kernel_details.csv", unit="us", scope="case_representative_step", additive=False, reason=timeline_reason),
        "kernel_gap_us": _metric(gap, source="kernel_details.csv", unit="us", scope="case_representative_step", additive=False, reason=timeline_reason),
        "kernel_overlap_us": _metric(overlap, source="kernel_details.csv", unit="us", scope="case_representative_step", additive=False, reason=timeline_reason),
        "host_wrapper_span_us": _unavailable(source="trace_view.json", unit="us", scope="case_host_wrapper", additive=False, reason="an explicit cannbench_profile_wrapper trace event was not found"),
        "launch_to_device_us": _unavailable(source="trace_view.json", unit="us", scope="case", additive=False, reason="host/device correlation data was not found"),
        "host_device_overlap_us": _unavailable(source="trace_view.json", unit="us", scope="case", additive=False, reason="host wrapper timestamps were not found"),
    }
    return kernels, timeline, median_sum if median_sum else None


def _trace_events(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    try:
        if path.stat().st_size > MAX_PROFILE_FILE_BYTES:
            return [], f"{path.name} exceeds the {MAX_PROFILE_FILE_BYTES}-byte parser budget"
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError) as exc:
        return [], f"could not parse {path.name}: {exc}"
    if isinstance(payload, dict):
        payload = payload.get("traceEvents") or payload.get("events") or []
    if not isinstance(payload, list):
        return [], f"{path.name} contains no trace event list"
    if len(payload) > MAX_TRACE_EVENTS:
        return [], f"{path.name} exceeds the {MAX_TRACE_EVENTS}-event parser budget"
    return [item for item in payload if isinstance(item, dict)], None


def _augment_timeline_from_trace(timeline: dict[str, Any], profile_dir: Path) -> list[str]:
    errors: list[str] = []
    parsed_bytes = 0
    for path in sorted(profile_dir.rglob("trace_view.json")):
        try:
            size = path.stat().st_size
        except OSError as exc:
            errors.append(f"could not stat {path.name}: {exc}")
            continue
        if parsed_bytes + size > MAX_PROFILE_PARSE_BYTES:
            errors.append(f"profile trace inputs exceed the {MAX_PROFILE_PARSE_BYTES}-byte total parser budget")
            break
        parsed_bytes += size
        wrappers = []
        events, error = _trace_events(path)
        if error:
            errors.append(error)
            continue
        for event in events:
            name = str(event.get("name") or "")
            duration = _csv_float(event.get("dur"))
            timestamp = _csv_float(event.get("ts"))
            if duration is None or timestamp is None:
                continue
            if "cannbench_profile_wrapper" in name.lower() or "profilerstep#" in name.lower():
                wrappers.append((timestamp, timestamp + duration))
        if wrappers:
            start = min(value[0] for value in wrappers)
            end = max(value[1] for value in wrappers)
            timeline["host_wrapper_span_us"] = _metric(
                end - start,
                source="trace_view.json",
                unit="us",
                scope="case_host_wrapper",
                additive=False,
            )
            busy = timeline["device_busy_union_us"].get("value")
            if busy is not None:
                timeline["host_device_overlap_us"] = _metric(
                    min(float(busy), end - start),
                    source="trace_view.json+kernel_details.csv",
                    unit="us",
                    scope="case",
                    additive=False,
                )
            return errors
    return errors


def _profile_pass_dir(profile_run_dir: Path | None, case_number: int, pass_name: str) -> Path | None:
    if profile_run_dir is None:
        return None
    candidates = (
        profile_run_dir / "raw" / f"case_{case_number}" / pass_name,
        profile_run_dir / "cases" / str(case_number) / pass_name,
    )
    return next((candidate for candidate in candidates if candidate.is_dir()), None)


def _profile_case(
    case: dict[str, Any],
    *,
    profile_run_dir: Path | None,
    evaluation_profile_dir: Path | None = None,
) -> tuple[dict[str, Any], list[str], list[Path]]:
    number = _case_number(case.get("case_id"))
    if number is None:
        raise ValueError(f"invalid case_id for profile parsing: {case.get('case_id')!r}")
    pipe_dir = _profile_pass_dir(profile_run_dir, number, "pipe")
    memory_dir = _profile_pass_dir(profile_run_dir, number, "memory")
    generic_dir = _profile_pass_dir(profile_run_dir, number, "profile") or evaluation_profile_dir

    pipe_paths = _kernel_csv_candidates(pipe_dir) if pipe_dir else []
    memory_paths = _kernel_csv_candidates(memory_dir) if memory_dir else []
    generic_paths = _kernel_csv_candidates(generic_dir) if generic_dir else []
    budget_errors: list[str] = []
    try:
        combined_bytes = sum(path.stat().st_size for path in set(pipe_paths + memory_paths + generic_paths))
    except OSError as exc:
        combined_bytes = MAX_PROFILE_PARSE_BYTES + 1
        budget_errors.append(f"could not size profile CSV inputs: {exc}")
    if combined_bytes > MAX_PROFILE_PARSE_BYTES:
        budget_errors.append(
            f"profile CSV inputs exceed the {MAX_PROFILE_PARSE_BYTES}-byte total parser budget"
        )
        pipe_paths = memory_paths = generic_paths = []
    timeline_paths = pipe_paths or generic_paths or memory_paths
    samples, rows, used, parse_errors = _extract_kernel_samples(timeline_paths)
    memory_samples, memory_rows, memory_used, memory_parse_errors = _extract_kernel_samples(memory_paths)
    if not samples and memory_samples:
        samples, rows, used = memory_samples, memory_rows, memory_used

    reasons: list[str] = budget_errors + list(parse_errors) + list(memory_parse_errors)
    if samples:
        kernels, timeline, profile_kernel_us = _kernel_summary(samples)
        if pipe_dir:
            reasons.extend(_augment_timeline_from_trace(timeline, pipe_dir))
    else:
        kernels = _official_kernels(case)
        profile_kernel_us = None
        reason = "kernel_details.csv was not found for this run/case"
        timeline = {
            name: _unavailable(source="kernel_details.csv", unit="us", scope="case", additive=False, reason=reason)
            for name in (
                "step_count",
                "kernel_sum_us",
                "device_busy_union_us",
                "device_span_us",
                "kernel_gap_us",
                "kernel_overlap_us",
                "host_wrapper_span_us",
                "launch_to_device_us",
                "host_device_overlap_us",
            )
        }
        timeline["step_count"] = _unavailable(
            source="kernel_details.csv", unit="count", scope="case", additive=False, reason=reason
        )
        reasons.append(reason)

    pipe_reason = "PipeUtilization columns are absent (expected for AiCoreNone/legacy Level1 data)"
    memory_reason = "MemoryAccess columns are absent (expected when the MemoryAccess pass was not collected)"
    pipeline = _canonical_metrics(rows, _PIPE_METRICS, source="PipeUtilization kernel_details.csv", unavailable_reason=pipe_reason)
    memory = _canonical_memory_metrics(memory_rows, source="MemoryAccess kernel_details.csv", unavailable_reason=memory_reason)
    if not all(metric["available"] for name, metric in pipeline.items() if name != "cube_core_utilization_pct"):
        reasons.append(pipe_reason)
    if not any(metric["available"] for metric in memory.values()):
        reasons.append(memory_reason)

    official_elapsed = _csv_float(case.get("elapsed_us"))
    delta_pct = (
        abs(profile_kernel_us - official_elapsed) / official_elapsed * 100
        if profile_kernel_us is not None and official_elapsed and official_elapsed > 0
        else None
    )
    available_cvs = [kernel["cv_pct"]["value"] for kernel in kernels if kernel["cv_pct"].get("available")]
    max_cv = max(available_cvs) if available_cvs else None
    stability_status = "stable" if max_cv is not None and max_cv <= 5 else "unstable" if max_cv is not None else "insufficient_data"
    perturbation_status = "acceptable" if delta_pct is not None and delta_pct <= 10 else "perturbed" if delta_pct is not None else "unknown"

    proxies = {
        "copy_in": {"metric": pipeline["mte2_activity_pct"], "interpretation": "MTE2 activity proxy; not an exclusive CopyIn duration"},
        "compute": {
            "metric": max(
                (pipeline[name] for name in ("vector_activity_pct", "cube_activity_pct", "scalar_activity_pct")),
                key=lambda metric: metric.get("value") if metric.get("value") is not None else -1,
            ),
            "interpretation": "maximum compute-pipe activity proxy; activities may overlap",
        },
        "copy_out": {"metric": pipeline["mte3_activity_pct"], "interpretation": "MTE3 activity proxy; not an exclusive CopyOut duration"},
    }

    diagnosis = _diagnose(timeline, pipeline, memory)
    result = {
        "case_id": str(case.get("case_id")),
        "case_number": number,
        "status": "partial" if reasons else "ok",
        "official": _official_metrics(case),
        "kernels": kernels,
        "kernels_truncated": max(0, len({sample["name"] for sample in samples}) - MAX_KERNELS),
        "timeline": timeline,
        "pipeline": pipeline,
        "memory": memory,
        "stage_proxies": proxies,
        "stability": {
            "status": stability_status,
            "max_kernel_cv_pct": _metric(max_cv, source="kernel_details.csv", unit="percent", scope="case", additive=False, reason="at least two launch samples are required"),
            "threshold_pct": 5.0,
        },
        "profiler_perturbation": {
            "status": perturbation_status,
            "difference_pct": _metric(
                delta_pct,
                source="official_final_report+kernel_details.csv",
                unit="percent",
                scope="case",
                additive=False,
                reason="both official and profiler kernel times are required",
            ),
            "threshold_pct": 10.0,
        },
        "diagnosis": diagnosis,
        "partial_reasons": sorted(set(reasons)),
    }
    return result, reasons, sorted(set(used + memory_used), key=str)


def resolve_official_report(evaluation_root: Path, run_id: str, task) -> tuple | None:
    """Public wrapper: resolve one completed official evaluation report."""
    return _resolve_evaluation_run(evaluation_root, run_id, task)


def ranked_successful_cases(payload: dict, task) -> list[dict[str, Any]]:
    """Correctness-passed cases ranked by latency relative to the baseline.

    Worst relative-to-baseline case first; ties keep the lower case number.
    Unknown timings are dropped because they cannot support a sampling estimate.
    """
    ranked = []
    for case in _successful_cases(payload, task):
        number = _case_number(case.get("case_id"))
        elapsed = _csv_float(case.get("elapsed_us"))
        if number is None or elapsed is None:
            continue
        baseline = _csv_float(case.get("baseline_perf_us"))
        ranked.append({
            "case_number": number,
            "elapsed_us": elapsed,
            "baseline_perf_us": baseline,
            "latency_ratio": elapsed / baseline if baseline and baseline > 0 else None,
        })
    return sorted(ranked, key=lambda row: (
        -(row["latency_ratio"] if row["latency_ratio"] is not None else row["elapsed_us"]),
        row["case_number"],
    ))
