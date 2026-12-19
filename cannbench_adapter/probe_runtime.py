"""Fixed public-case inputs, official output checks and bounded NPU timings."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time


MEASUREMENT_VERSION = 4
TIMING_SCOPE = "kernel_details.total_kernel_us"
DEFAULT_WARMUP = 3
DEFAULT_REPEAT = 5
PROFILER_LEVEL = "Level1"


def _csv_text(row, *keys):
    for key in keys:
        val = row.get(key)
        if isinstance(val, str):
            text = val.strip()
            if text:
                return text
    return None


def _csv_num(row, *keys):
    for key in keys:
        raw = row.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        text = str(raw).strip()
        if not text:
            continue
        try:
            val = float(text)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val):
            return int(val) if val.is_integer() else val
    return None


def _parse_kernel_csv(rows, repeat, is_warmup_kernel, warmup_names):
    """Single-pass parse of kernel_details.csv for coverage and per-kernel stats."""
    steps = []
    malformed = 0
    launches = Counter()
    cores = defaultdict(list)
    block_dims = defaultdict(list)
    mix_block_dims = defaultdict(list)
    wait_times = defaultdict(list)

    for row in rows:
        kind = (row.get("Type") or "").strip()
        name = (row.get("Name") or kind).strip()
        if is_warmup_kernel(kind, (row.get("Input Shapes") or "").strip()):
            steps.append(0)
            continue
        if name in warmup_names:
            continue
        if not steps:
            continue
        try:
            duration = float(row.get("Duration(us)"))
        except (ValueError, TypeError):
            duration = 0.0
        if not name or not math.isfinite(duration) or duration <= 0:
            malformed += 1
            continue
        steps[-1] += 1
        launches[name] += 1
        core = _csv_text(row, "Accelerator Core", "Accelerator Core Type")
        if core is not None:
            cores[name].append(core)
        bdim = _csv_num(row, "Block Dim", "Block Num")
        if bdim is not None:
            block_dims[name].append(bdim)
        mbdim = _csv_num(row, "Mix Block Dim", "Mix Block Num")
        if mbdim is not None:
            mix_block_dims[name].append(mbdim)
        wait = _csv_num(row, "Wait Time(us)", "Wait Time (us)")
        if wait is not None and wait >= 0:
            wait_times[name].append(float(wait))

    complete = len(steps) == repeat and all(steps) and not malformed
    coverage = {
        "complete": bool(complete),
        "expected_steps": repeat,
        "observed_steps": len(steps),
        "target_launches_per_step": steps,
        "malformed_target_rows": malformed,
        "basis": "official cache-clear kernel delimiters; Task ID is not a step",
    }
    kernel_stats = {}
    for name, count in launches.items():
        core_vals = cores[name]
        bdim_vals = block_dims[name]
        mbdim_vals = mix_block_dims[name]
        wait_vals = wait_times[name]
        kernel_stats[name] = {
            "accelerator_core": Counter(core_vals).most_common(1)[0][0] if core_vals else None,
            "block_dim": max(bdim_vals) if bdim_vals else None,
            "mix_block_dim": max(mbdim_vals) if mbdim_vals else None,
            "launches_per_step": round(count / repeat, 4) if repeat and repeat > 0 else None,
            "median_wait_us": round(float(statistics.median(wait_vals)), 4) if wait_vals else None,
        }
    return coverage, kernel_stats


def _sample_coverage(rows, repeat, is_warmup_kernel, warmup_names):
    """Validate capture completeness, never compute or replace the official score.

    The official default uses cache-clear kernels as measurement-step separators.
    Per-launch Task IDs are not step IDs; no fallback guesses are admitted here.
    """
    coverage, _ = _parse_kernel_csv(rows, repeat, is_warmup_kernel, warmup_names)
    return coverage


def _performance_evidence(verdict, coverage, kernel_stats=None):
    perf = getattr(verdict, "perf_result", None)
    metadata = dict(getattr(perf, "metadata", None) or {})
    elapsed = getattr(perf, "elapsed_us", None)
    kernels = (getattr(perf, "op_times", None) or {}).get("device_kernels") or {}
    valid = (bool(verdict.success) and perf is not None and not getattr(perf, "error_msg", None)
             and metadata.get("elapsed_us_source") == TIMING_SCOPE
             and type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed > 0
             and bool(kernels) and coverage.get("complete") is True
             and metadata.get("security_status") != "failed"
             and metadata.get("score_eligible") is not False)
    resolved_stats = (
        dict(kernel_stats) if kernel_stats is not None
        else dict(coverage.get("kernel_stats") or {})
    )
    return {"metrics_valid": bool(valid), "elapsed_us": elapsed if valid else None,
            "timing_source": metadata.get("elapsed_us_source"),
            "device_kernel_us": kernels, "sampling_coverage": coverage,
            "kernel_stats": resolved_stats,
            "performance_error": getattr(perf, "error_msg", None),
            "security_status": metadata.get("security_status", "not_audited"),
            "score_eligible": False}


def _logical_device(requested, visible_count):
    # The probe child runs with ASCEND_RT_VISIBLE_DEVICES set to the physical
    # card, so torch sees a single-card view renumbered to npu:0. Passing the
    # physical id here fails device initialization with 107001 (F745).
    return 0 if visible_count == 1 else int(requested)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--operator", required=True)
    args = parser.parse_args()
    source = args.submission.resolve()
    request = json.loads((source / ".probe-request.json").read_text())
    report = Path(request["reports_dir"])
    # Candidate Python sources must not shadow the installed checked wheel.
    sys.path[:] = [p for p in sys.path if p and not Path(p).resolve().is_relative_to(source)]
    os.chdir(report)
    started = time.monotonic()
    timings = {}
    from kernel_eval import staged_eval as harness
    from kernel_eval.eval.evaluator import Evaluator
    from kernel_eval.utils.path_resolver import resolve_task_dir
    from kernel_eval.profiler.runtime import _result_summary
    from kernel_eval.base.perf_strategy import _is_warmup_kernel, extract_warmup_names_from_csv
    import torch
    import torch_npu  # noqa: F401

    timings["imports_seconds"] = time.monotonic() - started
    wheel = source / "dist" / request["wheel"]["name"]
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != request["wheel"]["sha256"]:
        raise ValueError("checked wheel identity changed")
    logical_device = _logical_device(request["device"], torch.npu.device_count())
    opts = harness.create_parser().parse_args([
        "--task-dir", request["task_dir"], "--operator", args.operator,
        "--source-dir", str(source), "--device-id", str(logical_device),
        "--reports-dir", str(report), "--no-iterative-compile",
        "--warmup", str(request["warmup"]), "--repeat", str(request["repeat"]),
        "--profiler-level", PROFILER_LEVEL,
        "--processes-per-card", "1", "--eval-seed", "0",
    ])
    root, prefix = resolve_task_dir(opts.task_dir, harness.get_project_root())
    cfg = harness._make_config(opts, root, enable_profiler=True)
    install_started = time.monotonic()
    matched = harness._install_or_scan(opts, cfg)
    timings["install_seconds"] = time.monotonic() - install_started
    paths = harness._operator_rel_paths(matched, root, selected=None)
    cases = {harness._case_num(c): c for c in harness._load_cases(opts, root, paths, filter_prefix=prefix)}
    if any(i not in cases for i in request["case_ids"]):
        raise ValueError("official loader did not resolve every requested case")
    evaluator = Evaluator(cfg, bench_name="cann")
    outputs = []
    measurement_started = time.monotonic()
    partial_path = report / "probe-partial.json"

    def write_partial(current, started):
        # The parent reads this after a timeout: completed medians plus the
        # in-flight case's start give a real lower bound instead of nothing.
        payload = {"cases": outputs, "current_case": current,
                   "current_case_started": started, "measurement_started": measurement_started,
                   "requested_cases": [cases[i].get_case_id_str() for i in request["case_ids"]]}
        temp = partial_path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False))
        temp.replace(partial_path)

    try:
        fn = evaluator.load_ai_operator(args.operator)
        for case_id in request["case_ids"]:
            write_partial(current=cases[case_id].get_case_id_str(), started=time.monotonic())
            verdict = evaluator.evaluate_case(cases[case_id], ai_op_func=fn)
            case = cases[case_id]
            rel_path, number = evaluator.perf_evaluator._parse_case_id(case.get_case_id_str())
            prof_dir = Path(evaluator.perf_evaluator.prof_data_dir) / rel_path / number
            prof_files = evaluator.perf_evaluator._locate_prof_files(str(prof_dir))
            csv_path = prof_files.csv_path
            coverage = {"complete": False, "expected_steps": request["repeat"],
                        "reason": "kernel_details.csv missing"}
            kernel_stats = {}
            if csv_path and Path(csv_path).is_file():
                warmup_names = extract_warmup_names_from_csv(csv_path)
                with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
                    coverage, kernel_stats = _parse_kernel_csv(
                        csv.DictReader(stream), request["repeat"],
                        _is_warmup_kernel, warmup_names,
                    )
            evidence = _performance_evidence(verdict, coverage, kernel_stats=kernel_stats)
            outputs.append({
                "case_id": case.get_case_id_str(), "case_number": case_id,
                "input_shapes": case.input_shapes, "dtypes": [str(x) for x in case.dtypes],
                "attrs": case.attrs, "correctness": _result_summary(verdict),
                "profiler_csv": csv_path, **evidence,
            })
            write_partial(current=None, started=None)
    finally:
        evaluator.shutdown()
    timings["validation_and_measurement_seconds"] = time.monotonic() - measurement_started
    result = {
        "status": ("passed" if all(c["metrics_valid"] for c in outputs) else
                   "measurement_failed" if all(c["correctness"]["success"] for c in outputs)
                   else "validation_failed"),
        "candidate_validation": "passed" if all(c["correctness"]["success"] for c in outputs) else "failed",
        "metrics_valid": all(c["metrics_valid"] for c in outputs), "cases": outputs,
        "eval_seed": 0, "warmup": request["warmup"], "repeat": request["repeat"],
        "timing_scope": TIMING_SCOPE, "profiler_level": PROFILER_LEVEL,
        "aggregation": "official KernelDetailsStrategy; sum of per-kernel per-step medians",
        "sampling_matches_official": (request["warmup"], request["repeat"]) == (DEFAULT_WARMUP, DEFAULT_REPEAT),
        "comparison_note": "Same timing metric as the formal evaluator; compare only matching case, device, runtime and sampling. Partial cases remain advisory, not a full-suite score.",
        "unit": "us", "elapsed_seconds": time.monotonic() - started,
        "wheel_sha256": request["wheel"]["sha256"], "advisory_only": True,
        "security_status": "failed" if any(c["security_status"] == "failed" for c in outputs) else "not_audited",
        "score_eligible": False,
        "sampling_plan": request.get("sampling_plan"),
        "measurement_version": MEASUREMENT_VERSION, "synchronization": "official_profiler_runtime",
        "phase_timings": timings,
    }
    (report / "probe-result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
