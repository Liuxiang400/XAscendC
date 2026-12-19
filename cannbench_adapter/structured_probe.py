"""Measure the current checked wheel on exact public cases, without rebuilding."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import uuid

from .bounded_process import run_bounded
from .feedback_limits import MAX_PROBE_CASES
from .catalog import task_artifact_hash
from .isolated_runtime import IsolatedRuntimeError
from .fsutil import atomic_write_json, read_json, sha256_file
from .probe import BUDGET_FILE, check_and_consume_budget, refund_budget
from .profiler_transport import _device_lock, device_work_lock_path
from .runtime_guard import guarded_command
from .smoke_pipeline import reusable_wheel
from .sampling import plan_sampling
from .report_contract import case_number
from .probe_runtime import MEASUREMENT_VERSION, TIMING_SCOPE


def timeout_lower_bound(partial, now):
    """Lower bound for the case the child was still running when the deadline hit."""
    current = partial.get("current_case")
    started_at = partial.get("current_case_started")
    if not isinstance(current, str) or not isinstance(started_at, (int, float)):
        return None
    # Same CLOCK_MONOTONIC domain as the child. This includes validation,
    # profiler collection/export and repeats, not one kernel's latency.
    elapsed = now - float(started_at)
    if elapsed <= 0:
        return None
    return {"case_id": current, "lower_bound_us": int(elapsed * 1_000_000),
            "timing_scope": "case_validation_and_profiler_wall",
            "basis": "case was still running; includes validation and profiler overhead, not a kernel-latency lower bound"}


def run_probe(runner, case_ids, timeout, warmup, repeat):
    base = runner._static_result()
    base.update(measurement_version=MEASUREMENT_VERSION, timing_scope=TIMING_SCOPE)
    if not base["static_validation"].get("valid"):
        return {**base, "status": "static_invalid", "metrics_valid": False}
    if not runner.profile.host_mode:
        return {"status": "unavailable", "error": "structured probe currently requires the host runtime"}
    try:
        if not isinstance(case_ids, list) or not 1 <= len(case_ids) <= MAX_PROBE_CASES:
            raise ValueError(f"request 1 to {MAX_PROBE_CASES} explicit public case_ids")
        selected = runner._select_cases(case_ids)
        if not 0 <= warmup <= 10 or not 1 <= repeat <= 20:
            raise ValueError("warmup must be 0..10 and repeat 1..20")
    except (TypeError, ValueError) as exc:
        return {"status": "invalid_request", "error": str(exc), "metrics_valid": False}
    wheel = reusable_wheel(runner, base)
    if wheel is None:
        return {"status": "compile_required", "error": "run compile_check on the current source first", "metrics_valid": False}
    previous = []
    for path in sorted((runner._root() / "probe-runs").glob("*/probe-result.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        observed = read_json(path) or {}
        if (observed.get("source_sha256") == base["source_sha256"] and observed.get("runtime") == base["runtime"]
                and observed.get("measurement_version") == MEASUREMENT_VERSION
                and observed.get("timing_scope") == TIMING_SCOPE and observed.get("metrics_valid") is True):
            previous = [{"case_id": row.get("case_id"), "elapsed_us": row.get("elapsed_us")}
                        for row in observed.get("cases", [])]
            break
    feedback = read_json(runner.workspace / "task/feedback_summary.json") or {}
    estimates = {case_number(row.get("case_id")): row.get("elapsed_us")
                 for row in previous or feedback.get("case_matrix", [])}
    identity = {"kind": "current_probe" if previous else "historical_parent_estimate",
                "source_tree_sha256": base["source_sha256"] if previous else (feedback.get("parent") or {}).get("source_tree_sha256")}
    sampling = plan_sampling([estimates.get(case) for case in selected], timeout=timeout,
                             warmup=warmup, active=repeat, estimate_identity=identity)
    if previous and sampling["fits_estimate"] is False:
        return {**base, "status": "sampling_budget_insufficient", "metrics_valid": False,
                "sampling_plan": sampling, "error": "Even one measured call per case exceeds the probe budget estimate."}
    warmup, repeat = sampling["warmup"], sampling["active"]
    base["sampling_plan"] = sampling
    lock = device_work_lock_path(runner.device)
    with _device_lock(lock) as acquired:
        if not acquired:
            return {"status": "device_busy", "metrics_valid": False}
        consumed = []
        for budget in [runner.report_root.parent / BUDGET_FILE, runner.workspace / BUDGET_FILE]:
            record = read_json(budget) or {}
            cap = int(record.get("max_total") or 0)
            allowed, message = check_and_consume_budget(budget, cap)
            if not allowed:
                for used in consumed:
                    refund_budget(used)
                return {"status": "budget_exhausted", "error": message, "metrics_valid": False}
            consumed.append(budget)
        base["probe_budget"] = {
            label: {"used": (record := read_json(path) or {}).get("used", 0),
                    "limit": record.get("max_total", 0),
                    "remaining": (max(0, int(record["max_total"]) - int(record.get("used") or 0))
                                  if int(record.get("max_total") or 0) > 0 else None)}
            for label, path in zip(("run", "session"), consumed)
        }
        base["probe_budget"]["note"] = "Reserve the last remaining session call for the final source after performance edits."
        started = time.monotonic()
        reports = runner._root() / "probe-runs" / uuid.uuid4().hex
        reports.mkdir(parents=True)
        try:
            with tempfile.TemporaryDirectory(prefix="cb-probe-") as temp:
                snapshot = runner._snapshot(Path(temp))
                runner._begin_trial(snapshot, "probe_perf", {
                    "case_ids": selected, "warmup": warmup, "repeat": repeat,
                    "timeout_seconds": timeout, "sampling_plan": sampling,
                    "measurement_version": MEASUREMENT_VERSION, "timing_scope": TIMING_SCOPE,
                }, base["source_sha256"])
                dist = snapshot / "dist"
                if dist.exists():
                    shutil.rmtree(dist)
                dist.mkdir()
                shutil.copy2(wheel, dist / wheel.name)
                script = snapshot / ".cannbench_probe.py"
                shutil.copy2(Path(__file__).with_name("probe_runtime.py"), script)
                atomic_write_json(snapshot / ".probe-request.json", {
                    "case_ids": selected, "device": str(runner.device),
                    "task_dir": str(runner.profile.lock_path.parent / "tasks"),
                    "reports_dir": str(reports), "warmup": warmup, "repeat": repeat,
                    "wheel": {"name": wheel.name, "sha256": sha256_file(wheel)},
                    "sampling_plan": sampling,
                })
                command, env = guarded_command(runner._smoke_command(snapshot, script), profile=runner.profile,
                    writable=[Path(temp), reports], environment={**os.environ, "ASCEND_RT_VISIBLE_DEVICES": str(runner.device)})
                preparation_seconds = time.monotonic() - started
                runner._mark_trial_execution(command)
                process = run_bounded(command, cwd=runner.profile.repository, env=env,
                    timeout=max(.01, timeout - (time.monotonic() - started)))
        except subprocess.TimeoutExpired:
            partial = read_json(reports / "probe-partial.json") or {}
            completed = [row for row in partial.get("cases") or [] if row.get("metrics_valid")]
            return {**base, "status": "timeout", "metrics_valid": False, "reports_dir": str(reports),
                    "completed_cases": completed,
                    "slow_lower_bound": timeout_lower_bound(partial, time.monotonic()),
                    "elapsed_seconds": time.monotonic() - started}
        except (OSError, ValueError, IsolatedRuntimeError) as exc:
            return {**base, "status": "infrastructure_error", "error": str(exc), "metrics_valid": False}
        (reports / "stdout.log").write_text(process.stdout)
        (reports / "stderr.log").write_text(process.stderr)
        result = read_json(reports / "probe-result.json")
        if result is None or process.returncode != 0:
            return {**base, "status": "probe_error", "returncode": process.returncode,
                    "metrics_valid": False, "reports_dir": str(reports),
                    "diagnostic_tail": (process.stderr or process.stdout)[-3000:]}
        result.update(tool="probe_perf", source_sha256=base["source_sha256"], runtime=base["runtime"],
                      probe_budget=base["probe_budget"],
                      task_sha256=task_artifact_hash(runner.task.path), reports_dir=str(reports),
                      sampling_plan=sampling, build_reused=True, returncode=process.returncode,
                      elapsed_seconds=time.monotonic() - started,
                      source_matches_current=runner.source_digest == base["source_sha256"])
        result.setdefault("phase_timings", {})["preparation_seconds"] = preparation_seconds
        atomic_write_json(reports / "probe-result.json", result)
        return result
