"""Profiler entry points: analyze a run's profile, or collect a new one."""

from __future__ import annotations

import re
import os
import subprocess
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from .catalog import CannBenchTask, task_artifact_hash
from .sampling import PROFILE_ACTIVE, PROFILE_TIMEOUT, PROFILE_WARMUP, SAMPLING_VERSION, plan_sampling
from .config import CannBenchProfile, RUNTIME_HOST
from .packaging import source_hash
from .isolated_runtime import runtime_settings, cached_runtime_fingerprint, IsolatedRuntimeError
from .runtime_guard import guarded_command
from .bounded_process import remaining_timeout, run_bounded
from .profiler_limits import (
    MAX_CASES,
    MAX_KERNELS,
    MAX_METRICS_PER_KERNEL,
    RUN_ID_RE,
    SCHEMA_VERSION,
    _case_number,
    _load_json,
    _new_run_id,
    _sha256_file,
    _validate_label,
    _validate_run_id,
    _write_json,
    normalize_case_ids,
)
from .profiler_parse import (
    _profile_case,
    _resolve_evaluation_run,
    _resolve_profile_run,
    _select_cases,
    _successful_cases,
)
from .profiler_metrics import _apply_confidence, _merge_runtime_case
from .profiler_transport import (
    _device_lock,
    _find_completed_profile,
    device_work_lock_path,
    _validate_runtime_outputs,
    build_profiler_command,
    probe_profiler_transport,
    invalidate_profiler_probe,
)

def _base_result(status: str, task: CannBenchTask, condition: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "operator": task.name,
        "operator_slug": task.slug,
        "condition": condition,
        "cases": [],
        "partial_reasons": [],
        "reports": {},
    }


def analyze_cannbench_profile(
    *,
    task: CannBenchTask,
    evaluation_root: Path,
    profile_root: Path,
    condition: str,
    run_type: str = "evaluation",
    run_id: str = "latest",
    case_ids: Sequence[int | str] | None = None,
) -> dict[str, Any]:
    _validate_label(condition, "condition")
    if run_type not in ("evaluation", "profile"):
        raise ValueError("run_type must be 'evaluation' or 'profile'")
    _validate_run_id(run_id)
    normalize_case_ids(case_ids)

    profile_run_dir: Path | None = None
    profile_manifest: dict[str, Any] | None = None
    if run_type == "profile":
        resolved_profile = _resolve_profile_run(profile_root, run_id)
        if resolved_profile is None:
            result = _base_result("run_not_found", task, condition)
            result["run_type"] = run_type
            result["requested_run_id"] = run_id
            return result
        profile_run_dir, profile_manifest = resolved_profile
        source_run_id = str(profile_manifest.get("source_run_id") or "")
        if not RUN_ID_RE.fullmatch(source_run_id):
            result = _base_result("profile_incomplete", task, condition)
            result.update({"run_type": run_type, "profile_run_id": profile_run_dir.name})
            result["partial_reasons"] = ["profile manifest has no valid source_run_id"]
            return result
        resolved = _resolve_evaluation_run(evaluation_root, source_run_id, task)
    else:
        resolved = _resolve_evaluation_run(evaluation_root, run_id, task)

    if resolved is None:
        result = _base_result("run_not_found", task, condition)
        result.update({"run_type": run_type, "requested_run_id": run_id})
        return result

    evaluation_run_dir, final_path, payload = resolved
    selected = _select_cases(_successful_cases(payload, task), case_ids)
    if case_ids is not None and len(selected) != len(normalize_case_ids(case_ids) or []):
        found = {_case_number(case.get("case_id")) for case in selected}
        missing = [value for value in normalize_case_ids(case_ids) or [] if value not in found]
        result = _base_result("failed", task, condition)
        result.update(
            {
                "run_type": run_type,
                "evaluation_run_id": evaluation_run_dir.name,
                "error": "requested cases are not correctness-passed cases in the source run",
                "missing_case_ids": missing,
            }
        )
        return result

    cases = []
    reasons: list[str] = []
    raw_files: list[Path] = []
    for case in selected:
        number = _case_number(case.get("case_id"))
        evaluation_profile_dir = (
            evaluation_run_dir / "prof_data" / task.rel_path / str(number)
            if number is not None
            else None
        )
        if evaluation_profile_dir is not None and not evaluation_profile_dir.is_dir():
            evaluation_profile_dir = None
        profiled, case_reasons, used = _profile_case(
            case,
            profile_run_dir=profile_run_dir,
            evaluation_profile_dir=evaluation_profile_dir,
        )
        _apply_confidence(profiled)
        cases.append(profiled)
        reasons.extend(f"case {profiled['case_number']}: {reason}" for reason in case_reasons)
        raw_files.extend(used)

    status = "partial" if reasons else "ok"
    result = _base_result(status, task, condition)
    result.update(
        {
            "run_type": run_type,
            "evaluation_run_id": evaluation_run_dir.name,
            "profile_run_id": profile_run_dir.name if profile_run_dir else None,
            "source_run_id": evaluation_run_dir.name,
            "selection": "requested" if case_ids is not None else "slowest_correctness_passed",
            "cases": cases,
            "partial_reasons": sorted(set(reasons)),
            "reports": {
                "official_final_json": str(final_path),
                "profile_run_dir": str(profile_run_dir) if profile_run_dir else None,
            },
            "raw_profile_files": [str(path) for path in sorted(set(raw_files), key=str)],
            "tasks_version": payload.get("tasks_version"),
            "framework_version": payload.get("framework_version"),
            "device": payload.get("device"),
        }
    )
    if profile_manifest:
        runtime_summary = _load_json(profile_run_dir / "profile_summary.json") if profile_run_dir else None
        result["provenance"] = profile_manifest.get("provenance")
        result["artifacts"] = profile_manifest.get("artifacts")
        result["raw_bytes"] = profile_manifest.get("raw_bytes")
        if runtime_summary:
            result["stage_wall_seconds"] = runtime_summary.get("stages") or runtime_summary.get("times")
            result["runtime_warnings"] = runtime_summary.get("warnings") or []
            runtime_cases = {
                _case_number(item.get("case_num") or item.get("case_id")): item
                for item in runtime_summary.get("cases") or []
                if isinstance(item, dict)
            }
            for item in result["cases"]:
                runtime_case = runtime_cases.get(item["case_number"])
                if runtime_case:
                    _merge_runtime_case(item, runtime_case)
                    item["collection"] = {
                        "status": runtime_case.get("status"),
                        "correctness": runtime_case.get("correctness"),
                        "post_profile_correctness": runtime_case.get("post_profile_correctness"),
                        "correctness_elapsed_s": runtime_case.get("correctness_elapsed_s"),
                        "collect_elapsed_s": runtime_case.get("collect_elapsed_s"),
                    }
            runtime_status = str(runtime_summary.get("status") or profile_manifest.get("status") or "partial")
            if runtime_status == "ok" and all(item.get("status") == "ok" for item in result["cases"]):
                result["status"] = "ok"
                result["partial_reasons"] = []
            elif runtime_status == "failed":
                result["status"] = "failed"
            else:
                result["status"] = "partial"
    return result


def _dedup_key(
    *,
    source_run_id: str,
    source_sha256: str,
    wheel_sha256: str,
    case_ids: Sequence[int],
    profiler_image: str,
    device: int | str,
    task_sha256: str,
    sampling_plan=None,
) -> dict[str, Any]:
    return {
        "source_run_id": source_run_id,
        "source_sha256": source_sha256,
        "wheel_sha256": wheel_sha256,
        "case_ids": list(case_ids),
        "profiler_image": profiler_image,
        "physical_device": str(device),
        "task_sha256": task_sha256,
        "profiler_schema_version": SCHEMA_VERSION,
        "sampling_version": SAMPLING_VERSION,
        "warmup_steps": (sampling_plan or {}).get("warmup", PROFILE_WARMUP),
        "active_steps": (sampling_plan or {}).get("active", PROFILE_ACTIVE),
        "passes": ["PipeUtilization", "MemoryAccess"],
    }


def _write_markdown(path: Path, result: dict[str, Any]) -> None:
    lines = [
        f"# CANN Bench profile: {result.get('operator')}",
        "",
        f"- Status: `{result.get('status')}`",
        f"- Source evaluation: `{result.get('source_run_id')}`",
        f"- Profile run: `{result.get('profile_run_id')}`",
        "",
    ]
    for case in result.get("cases") or []:
        elapsed = (case.get("official") or {}).get("elapsed_us", {}).get("value")
        lines.extend(
            [
                f"## Case {case.get('case_number')}",
                "",
                f"Official elapsed: {elapsed if elapsed is not None else 'unavailable'} us  ",
                f"Diagnosis: `{case.get('diagnosis', {}).get('bottleneck', 'unknown')}` "
                f"({case.get('diagnosis', {}).get('confidence', 'unknown')} confidence)",
                "",
                "| Kernel | p50 (us) | Serial share | CV |",
                "|---|---:|---:|---:|",
            ]
        )
        for kernel in case.get("kernels") or []:
            p50 = kernel.get("duration_us", {}).get("p50", {}).get("value")
            share = kernel.get("serial_share_pct", {}).get("value")
            cv = kernel.get("cv_pct", {}).get("value")
            lines.append(f"| {kernel.get('name')} | {p50} | {share}% | {cv if cv is not None else 'N/A'} |")
        lines.extend(["", "> Serial share is not a multi-stream critical-path share.", ""])
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _source_match(workspace: Path | None, source_manifest: dict[str, Any] | None) -> dict[str, Any]:
    recorded_hash = str((source_manifest or {}).get("source_tree_sha256") or "") or None
    submission = workspace / "submission" if workspace else None
    if submission is None or not submission.is_dir():
        return {"matched": False, "reason": "workspace submission is unavailable", "current_source_sha256": None, "recorded_source_sha256": recorded_hash}
    try:
        current_hash = source_hash(submission)
    except (OSError, ValueError) as exc:
        return {"matched": False, "reason": f"workspace source fingerprint failed: {exc}", "current_source_sha256": None, "recorded_source_sha256": recorded_hash}
    if not recorded_hash:
        return {"matched": False, "reason": "source evaluation manifest has no source_tree_sha256", "current_source_sha256": current_hash, "recorded_source_sha256": None}
    return {
        "matched": current_hash == recorded_hash,
        "reason": None if current_hash == recorded_hash else "workspace submission changed after the source evaluation",
        "current_source_sha256": current_hash,
        "recorded_source_sha256": recorded_hash,
    }


def _official_task_match(
    profile: CannBenchProfile,
    task: CannBenchTask,
    evaluation_manifest: dict[str, Any],
) -> dict[str, Any]:
    recorded_hash = str(evaluation_manifest.get("task_sha256") or "") or None
    recorded_rel_path = str(evaluation_manifest.get("task_rel_path") or "") or None
    base = {
        "current_task_sha256": None,
        "recorded_task_sha256": recorded_hash,
        "task_rel_path": task.rel_path,
    }
    if recorded_rel_path != task.rel_path:
        return {
            **base,
            "matched": False,
            "error_code": "task_artifact_missing",
            "reason": "evaluation manifest has no matching official task identity",
        }
    if recorded_hash is None or re.fullmatch(r"[0-9a-f]{64}", recorded_hash) is None:
        return {
            **base,
            "matched": False,
            "error_code": "task_artifact_missing",
            "reason": "evaluation manifest has no authoritative task_sha256",
        }
    try:
        current_hash = task_artifact_hash(task.path)
    except (OSError, ValueError) as exc:
        return {
            **base,
            "matched": False,
            "error_code": "task_artifact_missing",
            "reason": f"official repository task fingerprint failed: {exc}",
        }
    return {
        **base,
        "matched": current_hash == recorded_hash,
        "error_code": None if current_hash == recorded_hash else "task_mismatch",
        "reason": None if current_hash == recorded_hash else "official repository task changed after the source evaluation",
        "current_task_sha256": current_hash,
    }


def _source_wheel(source_run_dir: Path, manifest: dict[str, Any]) -> Path:
    """Resolve only evaluator-owned wheel locations, without changing evidence.

    Split-stage evaluation records the reused wheel as an absolute handoff
    path (or an earlier compile run's build/dist fallback). These locations
    belong to the same candidate report root as the source performance run.
    Content identity is still verified by the caller before any execution.
    """
    recorded = Path(str(manifest.get("wheel") or ""))
    if ".." in recorded.parts or recorded.suffix != ".whl":
        raise ValueError("evaluation manifest has no trusted source wheel path")
    run_root = source_run_dir.resolve()
    candidate_root = run_root.parent.parent
    if recorded.is_absolute():
        try:
            relative = recorded.resolve().relative_to(candidate_root)
        except ValueError as exc:
            raise ValueError("source wheel is outside its candidate report root") from exc
        parts = relative.parts
        handoff = (len(parts) == 4 and parts[0] == "measurement"
                   and re.fullmatch(r"attempt-\d{4,}", parts[1]) is not None
                   and parts[2] == "handoff")
        compile_fallback = (len(parts) == 5 and parts[0] == "runs"
                            and RUN_ID_RE.fullmatch(parts[1]) is not None
                            and parts[2:4] == ("build", "dist"))
        if not (handoff or compile_fallback):
            raise ValueError("source wheel is not a staged handoff or compile artifact")
        wheel = recorded
        trusted_root = candidate_root
    else:
        if len(recorded.parts) != 3 or recorded.parts[:2] != ("build", "dist"):
            raise ValueError("evaluation manifest has no trusted build/dist wheel")
        wheel = source_run_dir / recorded
        trusted_root = run_root
    try:
        wheel.resolve().relative_to(trusted_root)
    except ValueError as exc:
        raise ValueError("source wheel symlink escapes its evaluation artifact root") from exc
    return wheel


def collect_cannbench_profile(
    *,
    profile: CannBenchProfile,
    task: CannBenchTask,
    evaluation_root: Path,
    profile_root: Path,
    workspace: Path | None,
    condition: str,
    source_run_id: str = "latest",
    case_ids: Sequence[int | str] | None = None,
    device: int | str = 0,
    profiler_image: str,
    execute: bool = False,
    collection_budgets: Sequence[tuple[Path, int]] = (),
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    call_started = time.monotonic()
    phase_timings = {}
    effective_timeout = float(PROFILE_TIMEOUT)
    if deadline_monotonic is not None:
        remaining = float(deadline_monotonic) - time.monotonic()
        if remaining <= 0:
            result = _base_result("budget_exhausted", task, condition)
            result["error"] = "task budget expired before profile collection"
            result["phase_timings"] = {"total_seconds": 0.0}
            return result
        effective_timeout = min(effective_timeout, remaining)
    collection_deadline = call_started + effective_timeout

    def measured_result(result, cache_hit=False):
        if "sampling_plan" in phase_timings:
            result["sampling_plan"] = phase_timings["sampling_plan"]
        result["phase_timings"] = {**phase_timings,
            "total_seconds": time.monotonic() - call_started, "cache_hit": cache_hit}
        return result

    def deadline_result():
        status = ("budget_exhausted" if deadline_monotonic is not None
                  and time.monotonic() >= deadline_monotonic else "timeout")
        return measured_result({**_base_result(status, task, condition),
                                "error": "profile deadline expired before the next stage"})

    _validate_label(condition, "condition")
    _validate_run_id(source_run_id)
    normalize_case_ids(case_ids)
    resolved = _resolve_evaluation_run(evaluation_root, source_run_id, task)
    if resolved is None:
        result = _base_result("run_not_found", task, condition)
        result["requested_source_run_id"] = source_run_id
        return result
    source_run_dir, final_path, payload = resolved
    selected = _select_cases(_successful_cases(payload, task), case_ids)
    requested = normalize_case_ids(case_ids)
    if requested is not None and len(selected) != len(requested):
        found = {_case_number(case.get("case_id")) for case in selected}
        result = _base_result("failed", task, condition)
        result.update(
            {
                "source_run_id": source_run_dir.name,
                "error": "requested cases are not correctness-passed cases in the source run",
                "missing_case_ids": [value for value in requested if value not in found],
            }
        )
        return result

    evaluation_manifest = _load_json(source_run_dir / "evaluation_manifest.json")
    if not evaluation_manifest or not evaluation_manifest.get("completed"):
        result = _base_result("source_artifact_missing", task, condition)
        result.update(
            {
                "source_run_id": source_run_dir.name,
                "error": "the immutable source evaluation manifest is missing or incomplete; rerun the formal evaluator",
            }
        )
        return result
    if str(evaluation_manifest.get("evaluation_run_id") or "") != source_run_dir.name:
        result = _base_result("source_artifact_missing", task, condition)
        result.update({"source_run_id": source_run_dir.name, "error": "evaluation manifest run identity mismatch"})
        return result
    try:
        wheel = _source_wheel(source_run_dir, evaluation_manifest)
    except ValueError as exc:
        result = _base_result("source_artifact_missing", task, condition)
        result.update({"source_run_id": source_run_dir.name, "error": str(exc)})
        return result
    expected_wheel_sha256 = str(evaluation_manifest.get("wheel_sha256") or "")
    if not wheel.is_file() or len(expected_wheel_sha256) != 64 or _sha256_file(wheel) != expected_wheel_sha256:
        result = _base_result("source_artifact_missing", task, condition)
        result.update({"source_run_id": source_run_dir.name, "error": "source wheel is missing or its checksum does not match the evaluation manifest"})
        return result

    task_match = _official_task_match(profile, task, evaluation_manifest)
    if not task_match["matched"]:
        error_code = str(task_match["error_code"])
        result = _base_result("failed" if error_code == "task_mismatch" else "source_artifact_missing", task, condition)
        result.update(
            {
                "source_run_id": source_run_dir.name,
                "error_code": error_code,
                "error": f"{task_match['reason']}; run the formal evaluator before collecting a profile",
                "task_match": task_match,
            }
        )
        return result
    recorded_task_sha256 = str(task_match["recorded_task_sha256"])

    match = _source_match(workspace, evaluation_manifest)
    if not match["matched"]:
        result = _base_result("failed", task, condition)
        result.update(
            {
                "source_run_id": source_run_dir.name,
                "error_code": "source_mismatch",
                "error": f"{match['reason']}; run the formal evaluator before collecting a profile",
                "source_match": match,
            }
        )
        return result
    selected_numbers = [_case_number(case.get("case_id")) for case in selected]
    if any(number is None for number in selected_numbers):
        raise ValueError("selected profile cases must have numeric case_id values")
    normalized_numbers = [int(number) for number in selected_numbers if number is not None]
    sampling_plan = plan_sampling([case.get("elapsed_us") for case in selected],
        timeout=effective_timeout, warmup=PROFILE_WARMUP, active=PROFILE_ACTIVE,
        passes=2, validation_calls=2, reserve_seconds=90,
        estimate_identity={"source_run_id": source_run_dir.name, "source_tree_sha256": evaluation_manifest["source_tree_sha256"]})
    phase_timings["sampling_plan"] = sampling_plan
    if sampling_plan["fits_estimate"] is False:
        return measured_result({**_base_result("sampling_budget_insufficient", task, condition),
            "error": "Even one active call per pass exceeds the diagnostic budget estimate; choose a smaller case."})
    dedup_key = _dedup_key(
        source_run_id=source_run_dir.name,
        source_sha256=str(evaluation_manifest["source_tree_sha256"]),
        wheel_sha256=expected_wheel_sha256,
        case_ids=normalized_numbers,
        profiler_image=profiler_image,
        device=device,
        task_sha256=recorded_task_sha256,
        sampling_plan=sampling_plan,
    )
    isolated = runtime_settings() is not None
    phase_timings["input_verification_seconds"] = time.monotonic() - call_started
    if time.monotonic() >= collection_deadline:
        return deadline_result()
    identity_started = time.monotonic()
    if isolated:
        try:
            dedup_key["runtime_fingerprint"] = cached_runtime_fingerprint(runtime_settings(), profile)
        except IsolatedRuntimeError as exc:
            result = _base_result("runtime_unavailable", task, condition)
            result["runtime_unavailable_reason"] = str(exc)
            return result
    phase_timings["runtime_identity_seconds"] = time.monotonic() - identity_started
    probe_identity = f"{dedup_key['runtime_fingerprint']}:{device}" if isolated else None

    def cached_result() -> dict[str, Any] | None:
        cached_started = time.monotonic()
        existing_id = _find_completed_profile(profile_root, dedup_key)
        if existing_id is None:
            return None
        cached = analyze_cannbench_profile(
            task=task,
            evaluation_root=evaluation_root,
            profile_root=profile_root,
            condition=condition,
            run_type="profile",
            run_id=existing_id,
            case_ids=normalized_numbers,
        )
        if cached["status"] in ("run_not_found", "profile_incomplete", "failed"):
            return None
        cached["cached_profile_status"] = cached["status"]
        cached["status"] = "already_collected"
        cached["already_collected"] = True
        cached["source_match"] = match
        cached["task_match"] = task_match
        phase_timings["cache_read_seconds"] = time.monotonic() - cached_started
        return measured_result(cached, cache_hit=True)

    cached = cached_result()
    if cached is not None:
        return cached
    if not execute:
        result = _base_result("runtime_unavailable", task, condition)
        result.update(
            {
                "source_run_id": source_run_dir.name,
                "runtime_unavailable_reason": "collection is disabled: the internal collector was created with execute=False",
                "selected_case_ids": [_case_number(case.get("case_id")) for case in selected],
            }
        )
        return result

    probe_started = time.monotonic()
    runtime = probe_profiler_transport(profile.effective_profiler_transport, profiler_image, profile=profile,
                                      cache_identity=probe_identity, deadline_monotonic=collection_deadline)
    phase_timings["probe_seconds"] = time.monotonic() - probe_started
    phase_timings["probe_cached"] = runtime.get("probe_cached", False)
    if time.monotonic() >= collection_deadline or runtime.get("status") == "budget_exhausted":
        return deadline_result()
    if not runtime["available"]:
        result = _base_result("runtime_unavailable", task, condition)
        result.update({"source_run_id": source_run_dir.name, "runtime_unavailable_reason": runtime["reason"]})
        return result

    lock_path = device_work_lock_path(device)
    with _device_lock(lock_path) as acquired:
        if not acquired:
            result = _base_result("device_busy", task, condition)
            result.update({"source_run_id": source_run_dir.name, "device": str(device)})
            return result

        cached = cached_result()
        if cached is not None:
            return cached
        if time.monotonic() >= collection_deadline:
            return deadline_result()

        # Cache hits are free. Charge only new device work, and persist caps
        # independently of LLM invocations so restart cannot reset usage.
        consumed = []
        try:
            for budget_path, cap in collection_budgets:
                record = _load_json(budget_path) if budget_path.exists() else {"used": 0}
                used = (record or {}).get("used")
                if type(used) is not int or used < 0 or type(cap) is not int or cap < 0:
                    raise ValueError("invalid diagnostic collection budget")
                if cap and used >= cap:
                    for path, previous in consumed:
                        _write_json(path, previous)
                    return {**_base_result("budget_exhausted", task, condition),
                            "error": f"diagnostic collection budget exhausted ({used}/{cap})"}
                _write_json(budget_path, {"used": used + 1, "max_total": cap})
                consumed.append((budget_path, record))
        except (OSError, ValueError) as exc:
            for path, previous in consumed:
                _write_json(path, previous)
            return {**_base_result("infrastructure_error", task, condition), "error": str(exc)}

        profile_run_id = _new_run_id()
        run_dir = profile_root / "runs" / profile_run_id
        # Native exporters also use paths beneath the disposable runtime.
        # Keep execution shallow; archive only finished diagnostic artifacts.
        temporary = tempfile.TemporaryDirectory(prefix="cb-prof-", dir="/tmp") if profile.effective_profiler_transport == RUNTIME_HOST else None
        work_dir = Path(temporary.name) if temporary is not None else run_dir
        command = build_profiler_command(
            runtime=profile.effective_profiler_transport,
            docker=runtime["docker"],
            image=profiler_image,
            wheel=wheel,
            source_dir=(workspace / "submission"),
            source_report=final_path,
            source_run_id=source_run_dir.name,
            source_sha256=str(evaluation_manifest["source_tree_sha256"]),
            wheel_sha256=expected_wheel_sha256,
            task_sha256=recorded_task_sha256,
            tasks_root=task.tasks_root,
            output_dir=work_dir,
            task=task,
            case_numbers=normalized_numbers,
            device=device,
            sampling_plan=sampling_plan,
        )
        run_dir.mkdir(parents=True, exist_ok=False)
        adapter_manifest = {
            "schema_version": SCHEMA_VERSION,
            "profile_run_id": profile_run_id,
            **dedup_key,
            "operator": task.name,
            "condition": condition,
            "device": str(device),
            "status": "running",
            "sampling_plan": sampling_plan,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _write_json(run_dir / "adapter_manifest.json", adapter_manifest)
        started_total = time.monotonic()
        timed_out = False
        try:
            guard_started = time.monotonic()
            remaining_timeout(PROFILE_TIMEOUT, collection_deadline, command="prepare profile collection")
            if isolated:
                native_locks = lock_path.parent / "native-profiler"
                native_locks.mkdir(parents=True, exist_ok=True)
                command += ["--lock-dir", str(native_locks.resolve())]
                command, environment = guarded_command(command, profile=profile, writable=[work_dir, native_locks],
                    readable=[wheel, final_path, workspace / "submission"],
                    environment={**os.environ, "ASCEND_RT_VISIBLE_DEVICES": str(device)},
                    deadline_monotonic=collection_deadline)
                phase_timings["installation_layer_seconds"] = time.monotonic() - guard_started
                execution_started = time.monotonic()
                process = run_bounded(command, cwd=work_dir, env=environment,
                    timeout=remaining_timeout(PROFILE_TIMEOUT, collection_deadline, command=command))
            else:
                execution_started = time.monotonic()
                timeout = remaining_timeout(PROFILE_TIMEOUT, collection_deadline, command=command)
                if deadline_monotonic is None:
                    process = subprocess.run(command, cwd=profile.repository, text=True, capture_output=True, timeout=timeout)
                else:
                    process = run_bounded(command, cwd=profile.repository, env=None, timeout=timeout)
            phase_timings["execution_seconds"] = time.monotonic() - execution_started
            returncode = process.returncode
            stdout = process.stdout[-12000:]
            stderr = process.stderr[-12000:]
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            returncode = None
            stdout = (exc.stdout or "")[-12000:] if isinstance(exc.stdout, str) else ""
            stderr = (exc.stderr or "")[-12000:] if isinstance(exc.stderr, str) else ""
        except OSError as exc:
            returncode = None
            stdout = ""
            stderr = f"{type(exc).__name__}: {exc}"[-12000:]
        finally:
            if temporary is not None:
                archive_started = time.monotonic()
                try:
                    for artifact in work_dir.iterdir():
                        if not artifact.name.startswith(".runtime-"):
                            shutil.move(str(artifact), run_dir / artifact.name)
                finally:
                    temporary.cleanup()
                phase_timings["archive_seconds"] = time.monotonic() - archive_started
        elapsed = time.monotonic() - started_total
        if returncode != 0 and isolated:
            invalidate_profiler_probe(probe_identity)
        _write_json(
            run_dir / "adapter_execution.json",
            {
                "command": command,
                "returncode": returncode,
                "elapsed_seconds": elapsed,
                "stdout": stdout,
                "stderr": stderr,
                "timed_out": timed_out,
                "source_run_id": source_run_dir.name,
                "source_match": match,
                "task_match": task_match,
                "profiler_image": profiler_image,
                "phase_timings": phase_timings,
            },
        )

        runtime_manifest = _load_json(run_dir / "profile_manifest.json")
        runtime_summary = _load_json(run_dir / "profile_summary.json")
        if runtime_manifest is None or runtime_summary is None:
            timeout_status = ("budget_exhausted" if timed_out and deadline_monotonic is not None
                              and time.monotonic() >= deadline_monotonic else "timeout")
            adapter_manifest.update(
                {
                    "status": timeout_status if timed_out else "profile_incomplete",
                    "returncode": returncode,
                    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            )
            _write_json(run_dir / "adapter_manifest.json", adapter_manifest)
            result = _base_result(timeout_status if timed_out else "profile_incomplete", task, condition)
            result.update(
                {
                    "source_run_id": source_run_dir.name,
                    "profile_run_id": profile_run_id,
                    "source_match": match,
                    "returncode": returncode,
                    "error": "profiler runtime did not produce both profile_manifest.json and profile_summary.json",
                    "reports": {"profile_run_dir": str(run_dir), "adapter_execution": str(run_dir / "adapter_execution.json")},
                }
            )
            return result

        runtime_status = str(runtime_summary.get("status") or runtime_manifest.get("status") or "profile_incomplete")
        startup_error = (runtime_summary.get("error") if returncode not in (None, 0)
                         and runtime_status == "failed" and not runtime_summary.get("source_run_id") else None)
        validation_errors = _validate_runtime_outputs(
            runtime_manifest,
            runtime_summary,
            source_run_id=source_run_dir.name,
            task=task,
            case_ids=normalized_numbers,
            source_sha256=str(evaluation_manifest["source_tree_sha256"]),
            wheel_sha256=expected_wheel_sha256,
            task_sha256=recorded_task_sha256,
            sampling_plan=sampling_plan,
        )
        if validation_errors or startup_error:
            adapter_manifest.update(
                {
                    "status": "profile_incomplete",
                    "returncode": returncode,
                    "validation_errors": validation_errors,
                    "runtime_error": startup_error,
                    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            )
            _write_json(run_dir / "adapter_manifest.json", adapter_manifest)
            result = _base_result("profile_incomplete", task, condition)
            result.update(
                {
                    "source_run_id": source_run_dir.name,
                    "profile_run_id": profile_run_id,
                    "source_match": match,
                    "returncode": returncode,
                    "error": startup_error or "; ".join(validation_errors),
                    "reports": {
                        "profile_run_dir": str(run_dir),
                        "profile_manifest_json": str(run_dir / "profile_manifest.json"),
                        "profile_summary_json": str(run_dir / "profile_summary.json"),
                        "adapter_execution": str(run_dir / "adapter_execution.json"),
                    },
                }
            )
            return result
        if runtime_status not in ("ok", "partial"):
            adapter_manifest.update(
                {
                    "status": runtime_status,
                    "returncode": returncode,
                    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            )
            _write_json(run_dir / "adapter_manifest.json", adapter_manifest)
            result = _base_result(runtime_status, task, condition)
            result.update(
                {
                    "source_run_id": source_run_dir.name,
                    "profile_run_id": profile_run_id,
                    "source_match": match,
                    "returncode": returncode,
                    "error": str(runtime_summary.get("error") or runtime_manifest.get("error") or runtime_status),
                    "reports": {
                        "profile_run_dir": str(run_dir),
                        "profile_manifest_json": str(run_dir / "profile_manifest.json"),
                        "profile_summary_json": str(run_dir / "profile_summary.json"),
                        "adapter_execution": str(run_dir / "adapter_execution.json"),
                    },
                }
            )
            return result

        analysis_started = time.monotonic()
        analyzed = analyze_cannbench_profile(
            task=task,
            evaluation_root=evaluation_root,
            profile_root=profile_root,
            condition=condition,
            run_type="profile",
            run_id=profile_run_id,
            case_ids=normalized_numbers,
        )
        if timed_out:
            analyzed["status"] = "timeout"
        elif runtime_status == "partial" or returncode != 0 or analyzed["status"] != "ok":
            analyzed["status"] = "partial"
        analyzed["runtime_status"] = runtime_status
        analyzed["adapter_elapsed_seconds"] = elapsed
        analyzed["returncode"] = returncode
        analyzed["source_match"] = match
        analyzed["task_match"] = task_match
        phase_timings["analysis_seconds"] = time.monotonic() - analysis_started
        measured_result(analyzed)
        analyzed["reports"].update(
            {
                "profile_manifest_json": str(run_dir / "profile_manifest.json"),
                "profile_summary_json": str(run_dir / "profile_summary.json"),
                "profile_report_md": str(run_dir / "profile_report.md"),
                "adapter_execution": str(run_dir / "adapter_execution.json"),
                "normalized_profile_summary_json": str(run_dir / "normalized_profile_summary.json"),
                "normalized_profile_report_md": str(run_dir / "normalized_profile_report.md"),
            }
        )
        _write_json(run_dir / "normalized_profile_summary.json", analyzed)
        _write_markdown(run_dir / "normalized_profile_report.md", analyzed)
        adapter_manifest.update(
            {
                "status": "partial" if analyzed["status"] == "partial" else "ok" if analyzed["status"] == "ok" else analyzed["status"],
                "returncode": returncode,
                "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "normalized_summary": "normalized_profile_summary.json",
            }
        )
        _write_json(run_dir / "adapter_manifest.json", adapter_manifest)
        return analyzed


__all__ = [
    "MAX_CASES",
    "MAX_KERNELS",
    "MAX_METRICS_PER_KERNEL",
    "PROFILE_ACTIVE",
    "PROFILE_WARMUP",
    "analyze_cannbench_profile",
    "build_profiler_command",
    "collect_cannbench_profile",
    "normalize_case_ids",
    "probe_profiler_transport",
]
