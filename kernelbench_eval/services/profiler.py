#!/usr/bin/env python3
"""Classic (non-CannBench) profiler MCP tool service.

Part of the LLM4AscendC subset stack used by the Kernel-bench controller.
CannBench sessions use ``tool_services/cannbench_profiler.py`` instead.

Non-scoring profiler sidecar for legacy six-part AscendC evaluations.  The
service consumes only an immutable build snapshot published by
``kernelbench_eval.services.evaluator`` after quick correctness succeeds.  It never
rebuilds a submission and never participates in the score-bearing evaluator.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.fsutil import (
    sha256_file as _sha256_file,
    write_json as _write_json,
)
from cannbench_adapter.profiler_metrics import _apply_confidence, _diagnose
from cannbench_adapter.profiler_parse import _profile_case
from kernelbench_eval.configuration import load_suite

SCHEMA_VERSION = 1
MAX_CASES = 3
PROFILE_WARMUP = 10
PROFILE_ACTIVE = 30
RUN_ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$")
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_run_id() -> str:
    return f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def normalize_case_ids(case_ids: Sequence[int] | None) -> list[int] | None:
    if case_ids is None:
        return None
    if isinstance(case_ids, (str, bytes)) or not isinstance(case_ids, Sequence):
        raise ValueError("case_ids must be an array")
    if not case_ids:
        raise ValueError("case_ids must not be empty when provided")
    if len(case_ids) > MAX_CASES:
        raise ValueError(f"case_ids accepts at most {MAX_CASES} entries")
    normalized: list[int] = []
    for value in case_ids:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("case_ids entries must be positive integers")
        if value in normalized:
            raise ValueError("case_ids entries must be unique")
        normalized.append(value)
    return normalized


def _validate_name(value: str, field: str) -> None:
    if not value or not SAFE_NAME_RE.fullmatch(value):
        raise ValueError(f"{field} contains unsupported characters")


def _validate_id(value: str, field: str) -> None:
    if value != "latest" and not RUN_ID_RE.fullmatch(value):
        raise ValueError(f"{field} must be 'latest' or a generated run id")


def _profile_root(root: Path, op: str) -> Path:
    return root / "artifacts" / "profiles" / "legacy" / op


def _metric(value: float | int | None, *, source: str, unit: str, scope: str, additive: bool, reason: str | None = None) -> dict[str, Any]:
    result = {
        "available": value is not None,
        "value": round(float(value), 6) if value is not None else None,
        "source": source,
        "unit": unit,
        "scope": scope,
        "additive": additive,
    }
    if value is None:
        result["reason"] = reason or "metric is unavailable"
    return result


def _unavailable(*, source: str, unit: str, scope: str, reason: str) -> dict[str, Any]:
    return _metric(None, source=source, unit=unit, scope=scope, additive=False, reason=reason)


def _verify_build(build_root: Path, manifest: dict[str, Any], workspace: Path, op: str) -> tuple[bool, str | None]:
    """Check the source and critical runtime files before starting NPU work."""

    identity = manifest.get("identity") if isinstance(manifest.get("identity"), dict) else {}
    if manifest.get("status") != "ready" or manifest.get("operator") != op:
        return False, "build manifest is not a ready snapshot for this operator"
    source = build_root / "operator.txt"
    eval_manifest = build_root / "eval_manifest.yaml"
    current = workspace / "submission" / "operator.txt"
    if not source.is_file() or not eval_manifest.is_file() or not current.is_file():
        return False, "snapshot source, evaluation manifest, or current submission is missing"
    try:
        if _sha256_file(source) != identity.get("operator_txt_sha256"):
            return False, "snapshot operator.txt does not match its manifest digest"
        if _sha256_file(current) != identity.get("operator_txt_sha256"):
            return False, "current submission hash differs from the successful immutable build"
        if _sha256_file(eval_manifest) != identity.get("eval_manifest_sha256"):
            return False, "snapshot evaluation manifest does not match its manifest digest"
    except OSError as exc:
        return False, f"could not hash build identity inputs: {type(exc).__name__}: {exc}"
    artifacts = manifest.get("artifacts") if isinstance(manifest.get("artifacts"), dict) else {}
    relative_build = artifacts.get("build_dir")
    if not isinstance(relative_build, str):
        return False, "build manifest has no runtime build directory"
    runtime_build = (build_root / relative_build).resolve()
    try:
        runtime_build.relative_to(build_root.resolve())
    except ValueError:
        return False, "runtime build directory escapes the immutable snapshot"
    digest = hashlib.sha256()
    entries = artifacts.get("critical_files") or []
    if not isinstance(entries, list) or not entries:
        return False, "build manifest has no critical artifact inventory"
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not isinstance(entry.get("sha256"), str):
            return False, "build manifest has an invalid critical artifact entry"
        candidate = (runtime_build / entry["path"]).resolve()
        try:
            candidate.relative_to(runtime_build)
        except ValueError:
            return False, "critical artifact path escapes the runtime build"
        if not candidate.is_file():
            return False, f"critical artifact is missing: {entry['path']}"
        try:
            actual = _sha256_file(candidate)
        except OSError as exc:
            return False, f"could not hash critical artifact {entry['path']}: {exc}"
        if actual != entry["sha256"]:
            return False, f"critical artifact hash differs: {entry['path']}"
        digest.update(entry["path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(actual.encode("ascii"))
        digest.update(b"\n")
    if digest.hexdigest() != identity.get("build_artifact_sha256"):
        return False, "runtime build artifact digest differs from the successful immutable build"
    return True, None


def _resolve_build(root: Path, workspace: Path, op: str, build_id: str) -> tuple[Path, dict[str, Any]] | tuple[None, dict[str, Any]]:
    _validate_name(op, "operator")
    _validate_id(build_id, "build_id")
    builds = _profile_root(root, op) / "builds"
    if build_id == "latest":
        candidates = sorted(
            (path for path in builds.iterdir() if path.is_dir() and RUN_ID_RE.fullmatch(path.name)),
            key=lambda path: path.name,
            reverse=True,
        ) if builds.is_dir() else []
    else:
        candidates = [builds / build_id]
    invalid: list[str] = []
    for candidate in candidates:
        manifest = _load_json(candidate / "build_manifest.json")
        if manifest is None:
            continue
        valid, reason = _verify_build(candidate, manifest, workspace, op)
        if valid:
            return candidate, manifest
        invalid.append(reason or f"invalid build {candidate.name}")
        if build_id != "latest":
            break
    return None, {
        "status": "source_not_evaluated",
        "operator": op,
        "error": invalid[0] if invalid else "no successful immutable build was found for the current submission",
        "build_id": build_id,
    }


def _select_cases(manifest: dict[str, Any], case_ids: Sequence[int] | None) -> tuple[list[dict[str, Any]], list[int]]:
    requested = normalize_case_ids(case_ids)
    available = [item for item in manifest.get("correctness_passed_cases") or [] if isinstance(item, dict)]
    by_number = {
        item.get("case_number"): item for item in available
        if isinstance(item.get("case_number"), int) and item.get("case_number") > 0
    }
    if requested is not None:
        return [by_number[value] for value in requested if value in by_number], [value for value in requested if value not in by_number]
    ordered = sorted(
        by_number.values(), key=lambda item: float(item.get("gen_time_us") or -1), reverse=True
    )
    return ordered[:MAX_CASES], []


@contextlib.contextmanager
def _device_lock(root: Path, device: int) -> Iterator[bool]:
    locks = root / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    path = locks / f"legacy-profile-device-{device}.lock"
    try:
        import fcntl

        with path.open("a+") as stream:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            try:
                yield True
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        return
    except ImportError:
        pass
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        yield False
        return
    try:
        os.close(descriptor)
        yield True
    finally:
        with contextlib.suppress(OSError):
            path.unlink()


def _matching_completed_run(runs_root: Path, key: dict[str, Any]) -> str | None:
    if not runs_root.is_dir():
        return None
    for run_dir in sorted(runs_root.iterdir(), key=lambda path: path.name, reverse=True):
        manifest = _load_json(run_dir / "profile_manifest.json") if run_dir.is_dir() else None
        if not manifest or manifest.get("status") not in {"ok", "partial"}:
            continue
        if manifest.get("dedup_key") == key and (run_dir / "profile_summary.json").is_file():
            return run_dir.name
    return None


def _worker_environment(config: dict, runtime_env: dict[str, Any]) -> dict[str, str]:
    from kernelbench_eval.services.environment import build_eval_subprocess_env

    environment = build_eval_subprocess_env(config)
    environment.update({str(key): str(value) for key, value in runtime_env.items() if value is not None})
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    evaluation_root = ROOT / config["evaluation_root"]
    current = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join(value for value in (str(evaluation_root), current) if value)
    return environment


def _run_worker(
    *,
    config: dict,
    build_root: Path,
    build_manifest: dict[str, Any],
    run_dir: Path,
    op: str,
    device: int,
    cases: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    suite = config
    evaluation_root = ROOT / suite["evaluation_root"]
    artifacts = build_manifest["artifacts"]
    build_dir = build_root / artifacts["build_dir"]
    payload = {
        "mode": "profile",
        "name": op,
        "device": int(device),
        "so_dir": str(build_dir / "pybind"),
        "model_path": str(build_dir / "model_impl.py"),
        "manifest_path": str(build_root / "eval_manifest.yaml"),
        "utility_dir": str(evaluation_root / "vendor"),
        "profile_dir": str(run_dir / "raw"),
        "case_ids": [item["case_number"] for item in cases],
    }
    payload_path = run_dir / "worker_payload.json"
    _write_json(payload_path, payload)
    python = os.environ.get("ASCENDC_EVAL_PYTHON") or suite.get("eval_python") or sys.executable
    environment = _worker_environment(config, artifacts.get("runtime_env") or {})
    command = [str(python), "-m", "eval_core.worker", str(payload_path)]
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command, cwd=evaluation_root, text=True, capture_output=True,
            timeout=1800, env=environment,
        )
        returncode = completed.returncode
        stdout, stderr = completed.stdout[-12000:], completed.stderr[-12000:]
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        returncode, timed_out = None, True
        stdout = (exc.stdout or "")[-12000:] if isinstance(exc.stdout, str) else ""
        stderr = (exc.stderr or "")[-12000:] if isinstance(exc.stderr, str) else ""
    except OSError as exc:
        returncode, timed_out, stdout, stderr = None, False, "", f"{type(exc).__name__}: {exc}"
    execution = {
        "command": command,
        "returncode": returncode,
        "timed_out": timed_out,
        "elapsed_s": round(time.monotonic() - started, 6),
        "stdout": stdout,
        "stderr": stderr,
    }
    marker = "EVAL_OP_PROFILE_RESULT="
    parsed = None
    for line in reversed(stdout.splitlines()):
        if line.startswith(marker):
            try:
                value = json.loads(line[len(marker):])
                parsed = value if isinstance(value, dict) else None
            except json.JSONDecodeError:
                pass
            break
    return parsed, execution


def _mask_unavailable_memory_metrics(parsed: dict[str, Any], reason: str) -> None:
    """Do not promote incidental CSV columns from an unsupported pass."""

    memory = parsed.get("memory")
    if isinstance(memory, dict):
        for metric in memory.values():
            if isinstance(metric, dict):
                metric["available"] = False
                metric["value"] = None
                metric["reason"] = reason

    # Keep the source files as forensic raw evidence, but remove the values
    # from normalized kernel metrics so downstream reports cannot mistake them
    # for a supported MemoryAccess result.
    for kernel in parsed.get("kernels") or []:
        if not isinstance(kernel, dict):
            continue
        hardware = kernel.get("hardware_metrics")
        if isinstance(hardware, dict):
            for name in (
                "memory_bandwidth_utilization_pct",
                "gm_read_bandwidth",
                "gm_write_bandwidth",
            ):
                metric = hardware.get(name)
                if isinstance(metric, dict):
                    metric["available"] = False
                    metric["value"] = None
                    metric["reason"] = reason
        raw_metrics = kernel.get("raw_hardware_metrics")
        if isinstance(raw_metrics, dict):
            for name in tuple(raw_metrics):
                if str(name).startswith("memory::"):
                    raw_metrics.pop(name, None)

    # The shared diagnosis may otherwise retain a conclusion calculated from
    # MemoryAccess fields before this capability gate was applied.
    parsed["diagnosis"] = _diagnose(
        parsed.get("timeline") or {},
        parsed.get("pipeline") or {},
        parsed.get("memory") or {},
    )


def _case_summary(runtime_case: dict[str, Any], run_dir: Path) -> tuple[dict[str, Any], list[str], list[str]]:
    number = int(runtime_case["case_number"])
    end_to_end = runtime_case.get("end_to_end") if isinstance(runtime_case.get("end_to_end"), dict) else {}
    source_case = {"case_id": f"case_{number}", "elapsed_us": end_to_end.get("p50_us")}
    parsed, parser_reasons, raw_paths = _profile_case(
        source_case, profile_run_dir=run_dir
    )
    passes = runtime_case.get("passes") if isinstance(runtime_case.get("passes"), dict) else {}
    reasons = list(parser_reasons)
    for name, metric in (("pipe", "PipeUtilization"), ("memory", "MemoryAccess")):
        value = passes.get(name) if isinstance(passes.get(name), dict) else None
        if not value or value.get("status") != "ok":
            detail = (value or {}).get("error") or (value or {}).get("status") or "not collected"
            reasons.append(f"{metric} pass is unavailable: {detail}")
    memory_pass = passes.get("memory") if isinstance(passes.get("memory"), dict) else None
    if not memory_pass or memory_pass.get("status") != "ok":
        detail = (memory_pass or {}).get("error") or (memory_pass or {}).get("status") or "not collected"
        _mask_unavailable_memory_metrics(parsed, f"MemoryAccess pass is unavailable: {detail}")
    _apply_confidence(parsed)
    parsed.pop("official", None)
    parsed.pop("profiler_perturbation", None)
    post = runtime_case.get("post_profile_correctness") or {}
    if post.get("passed") is not True:
        reasons.append("post-profile correctness did not pass")
    device_span = ((parsed.get("timeline") or {}).get("device_span_us") or {}).get("value")
    p50 = end_to_end.get("p50_us")
    residual = max(float(p50) - float(device_span), 0.0) if p50 is not None and device_span is not None else None
    parsed.update(
        {
            "source_case_id": runtime_case.get("case_id"),
            "collection": {
                "status": runtime_case.get("status"),
                "correctness": runtime_case.get("correctness"),
                "post_profile_correctness": post,
                "passes": passes,
            },
            "end_to_end": {
                "model_forward_p50_us": _metric(p50, source="profile_worker", unit="us", scope="model_forward", additive=False),
                "model_forward_p90_us": _metric(end_to_end.get("p90_us"), source="profile_worker", unit="us", scope="model_forward", additive=False),
                "npu_kernel_span_us": _metric(device_span, source="PipeUtilization kernel_details.csv", unit="us", scope="representative_step", additive=False, reason="profile output lacks a per-step device timeline"),
                "nonadditive_host_framework_residual_us": _metric(residual, source="model_forward-kernel_span", unit="us", scope="model_forward", additive=False, reason="both full forward and device span are required"),
                "host_tiling_us": _unavailable(source="torch_npu profiler", unit="us", scope="host", reason="the six-part ABI does not expose host tiling as a stable independent span"),
                "pybind_launch_us": _unavailable(source="torch_npu profiler", unit="us", scope="host", reason="the six-part ABI does not expose pybind/launch glue as a stable independent span"),
                "semantics": "The residual includes Python dispatch, pybind/host launch, possible host tiling, synchronization, and overlap; it is not an additive attribution.",
            },
        }
    )
    parsed["status"] = "failed" if post.get("passed") is not True else "partial" if reasons else "ok"
    parsed["partial_reasons"] = sorted(set(reasons))
    return parsed, reasons, [str(path) for path in raw_paths]


def _profile_summary(
    *,
    op: str,
    run_id: str,
    build_id: str,
    build_manifest: dict[str, Any],
    runtime: dict[str, Any] | None,
    execution: dict[str, Any],
    selected: list[dict[str, Any]],
    run_dir: Path,
) -> dict[str, Any]:
    if runtime is None:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "failed",
            "operator": op,
            "profile_run_id": run_id,
            "source_build_id": build_id,
            "identity": build_manifest.get("identity"),
            "selected_case_ids": [item["case_number"] for item in selected],
            "cases": [],
            "partial_reasons": ["profile worker did not emit a valid result"],
            "execution": execution,
        }
    runtime_cases = {
        item.get("case_number"): item for item in runtime.get("cases") or []
        if isinstance(item, dict) and isinstance(item.get("case_number"), int)
    }
    cases, reasons, raw_files = [], [], []
    for selected_case in selected:
        number = selected_case["case_number"]
        runtime_case = runtime_cases.get(number)
        if runtime_case is None:
            reasons.append(f"case {number}: profile worker did not return this selected case")
            continue
        normalized, case_reasons, used = _case_summary(runtime_case, run_dir)
        cases.append(normalized)
        reasons.extend(f"case {number}: {reason}" for reason in case_reasons)
        raw_files.extend(used)
    statuses = {item.get("status") for item in cases}
    status = "failed" if not cases or statuses == {"failed"} else "partial" if reasons or "partial" in statuses or "failed" in statuses else "ok"
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "operator": op,
        "profile_run_id": run_id,
        "source_build_id": build_id,
        "identity": build_manifest.get("identity"),
        "selected_case_ids": [item["case_number"] for item in selected],
        "profile_configuration": runtime.get("profile_configuration"),
        "cases": cases,
        "partial_reasons": sorted(set(reasons)),
        "raw_profile_files": sorted(set(raw_files)),
        "execution": {key: execution.get(key) for key in ("returncode", "timed_out", "elapsed_s")},
    }


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        f"# Six-part diagnostic profile: {summary.get('operator', 'unknown')}",
        "",
        f"- Status: `{summary.get('status')}`",
        f"- Profile run: `{summary.get('profile_run_id')}`",
        f"- Immutable build: `{summary.get('source_build_id')}`",
        "- Pipe activities are non-additive activity proxies; do not sum them as time shares.",
    ]
    for case in summary.get("cases") or []:
        timing = case.get("end_to_end") or {}
        p50 = (timing.get("model_forward_p50_us") or {}).get("value")
        lines.extend(["", f"## Case {case.get('case_number')}: `{case.get('status')}`", f"- Model forward P50: `{p50}` us"])
        for reason in case.get("partial_reasons") or []:
            lines.append(f"- Partial: {reason}")
    if summary.get("partial_reasons"):
        lines.extend(["", "## Partial reasons"])
        lines.extend(f"- {reason}" for reason in summary["partial_reasons"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_operator_profile(*, root: Path, op: str, run_id: str = "latest") -> dict[str, Any]:
    """Read a profile report only.  This function never starts NPU work."""

    _validate_name(op, "operator")
    _validate_id(run_id, "run_id")
    runs = _profile_root(root, op) / "runs"
    candidates = sorted(
        (path for path in runs.iterdir() if path.is_dir() and RUN_ID_RE.fullmatch(path.name)),
        key=lambda path: path.name,
        reverse=True,
    ) if run_id == "latest" and runs.is_dir() else [runs / run_id]
    for candidate in candidates:
        summary = _load_json(candidate / "profile_summary.json")
        manifest = _load_json(candidate / "profile_manifest.json")
        if summary and manifest:
            result = dict(summary)
            result["reports"] = {
                "profile_run_dir": str(candidate),
                "profile_manifest_json": str(candidate / "profile_manifest.json"),
                "profile_summary_json": str(candidate / "profile_summary.json"),
                "profile_report_md": str(candidate / "profile_report.md"),
            }
            result["provenance"] = manifest.get("provenance")
            return result
    return {"schema_version": SCHEMA_VERSION, "status": "run_not_found", "operator": op, "requested_run_id": run_id, "cases": [], "reports": {}}


def collect_operator_profile(
    *,
    root: Path,
    workspace: Path,
    op: str,
    device: int,
    config_path: Path | None = None,
    build_id: str = "latest",
    case_ids: Sequence[int] | None = None,
    execute: bool = False,
    condition: str | None = None,
) -> dict[str, Any]:
    _validate_name(op, "operator")
    normalize_case_ids(case_ids)
    if condition is not None:
        _validate_name(condition, "condition")
    build_root, build_or_error = _resolve_build(root, workspace, op, build_id)
    if build_root is None:
        return build_or_error
    build_manifest = build_or_error
    selected, missing = _select_cases(build_manifest, case_ids)
    if missing or not selected:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "source_not_evaluated",
            "operator": op,
            "source_build_id": build_manifest.get("build_id"),
            "error": "requested cases are not correctness-passed cases in the immutable build" if missing else "the immutable build contains no correctness-passed cases",
            "missing_case_ids": missing,
        }
    toolchain = (build_manifest.get("identity") or {}).get("toolchain") or {}
    if int(toolchain.get("device", device)) != int(device):
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "toolchain_mismatch",
            "operator": op,
            "error": "collector device differs from the device recorded by the immutable successful build",
            "expected_device": toolchain.get("device"),
            "requested_device": device,
        }
    config = load_suite(config_path)
    expected_cann = str(toolchain.get("cann_version") or "")
    if expected_cann and expected_cann != str(config["hardware"].get("cann_version") or ""):
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "toolchain_mismatch",
            "operator": op,
            "error": "configured CANN version differs from the immutable successful build",
            "expected_cann_version": expected_cann,
            "configured_cann_version": config["hardware"].get("cann_version"),
        }
    profile_root = _profile_root(root, op)
    runs = profile_root / "runs"
    dedup_key = {
        "immutable_identity_sha256": (build_manifest.get("identity") or {}).get("immutable_identity_sha256"),
        "case_ids": [item["case_number"] for item in selected],
        "device": int(device),
        "warmup_steps": PROFILE_WARMUP,
        "active_steps": PROFILE_ACTIVE,
        "passes": ["PipeUtilization", "MemoryAccess"],
    }
    existing = _matching_completed_run(runs, dedup_key)
    if existing:
        cached = analyze_operator_profile(root=root, op=op, run_id=existing)
        cached["cached_profile_status"] = cached.get("status")
        cached["status"] = "already_collected"
        cached["already_collected"] = True
        return cached
    if not execute:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "runtime_unavailable",
            "operator": op,
            "source_build_id": build_manifest.get("build_id"),
            "selected_case_ids": dedup_key["case_ids"],
            "runtime_unavailable_reason": "collection is disabled because the profiler MCP server was not started with --execute",
        }
    with _device_lock(root / "artifacts" / "profiles", int(device)) as acquired:
        if not acquired:
            return {"schema_version": SCHEMA_VERSION, "status": "device_busy", "operator": op, "device": int(device)}
        existing = _matching_completed_run(runs, dedup_key)
        if existing:
            cached = analyze_operator_profile(root=root, op=op, run_id=existing)
            cached["cached_profile_status"] = cached.get("status")
            cached["status"] = "already_collected"
            cached["already_collected"] = True
            return cached
        run_id = _new_run_id()
        run_dir = runs / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": "running",
            "profile_run_id": run_id,
            "created_at": _now(),
            "dedup_key": dedup_key,
            "provenance": {
                "source_build_id": build_manifest.get("build_id"),
                "source_build_path": str(build_root),
                "source_build_manifest": str(build_root / "build_manifest.json"),
                "operator_txt_sha256": (build_manifest.get("identity") or {}).get("operator_txt_sha256"),
                "eval_manifest_sha256": (build_manifest.get("identity") or {}).get("eval_manifest_sha256"),
                "build_artifact_sha256": (build_manifest.get("identity") or {}).get("build_artifact_sha256"),
                "toolchain": toolchain,
                "condition": condition,
            },
        }
        _write_json(run_dir / "profile_manifest.json", manifest)
        runtime, execution = _run_worker(
            config=config, build_root=build_root, build_manifest=build_manifest,
            run_dir=run_dir, op=op, device=device, cases=selected,
        )
        _write_json(run_dir / "worker_execution.json", execution)
        summary = _profile_summary(
            op=op, run_id=run_id, build_id=str(build_manifest.get("build_id")),
            build_manifest=build_manifest, runtime=runtime, execution=execution,
            selected=selected, run_dir=run_dir,
        )
        _write_json(run_dir / "profile_summary.json", summary)
        _write_markdown(run_dir / "profile_report.md", summary)
        from kernelbench_eval.eval_core.profile_runtime import profile_output_inventory

        manifest.update({
            "status": summary["status"],
            "completed_at": _now(),
            "raw_output": profile_output_inventory(run_dir / "raw"),
            "worker_execution": "worker_execution.json",
            "profile_summary": "profile_summary.json",
        })
        _write_json(run_dir / "profile_manifest.json", manifest)
        result = dict(summary)
        result["reports"] = {
            "profile_run_dir": str(run_dir),
            "profile_manifest_json": str(run_dir / "profile_manifest.json"),
            "profile_summary_json": str(run_dir / "profile_summary.json"),
            "profile_report_md": str(run_dir / "profile_report.md"),
            "worker_execution": str(run_dir / "worker_execution.json"),
        }
        result["provenance"] = manifest["provenance"]
        return result


def _tools() -> list[dict[str, Any]]:
    case_ids = {"type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 1, "maxItems": 3, "uniqueItems": True}
    return [
        {
            "name": "analyze_operator_profile",
            "description": "Read an existing non-scoring six-part profiler report. It never starts NPU work.",
            "inputSchema": {"type": "object", "additionalProperties": False, "properties": {"run_id": {"type": "string", "pattern": "^(latest|[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8})$", "default": "latest"}}},
        },
        {
            "name": "collect_operator_profile",
            "description": "Collect PipeUtilization and MemoryAccess diagnostics from the latest matching correctness-passed immutable six-part build; never changes official scoring.",
            "inputSchema": {"type": "object", "additionalProperties": False, "properties": {"build_id": {"type": "string", "pattern": "^(latest|[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8})$", "default": "latest"}, "case_ids": case_ids}},
        },
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Six-part AscendC diagnostic profiler sidecar")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--op", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--condition", default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--mcp", action="store_true")
    parser.add_argument("--action", choices=("analyze", "collect"), default="analyze")
    parser.add_argument("--run-id", default="latest")
    parser.add_argument("--build-id", default="latest")
    parser.add_argument("--case-id", type=int, action="append", dest="case_ids")
    args = parser.parse_args()

    def handler(name: str, values: dict[str, Any]) -> dict[str, Any]:
        if name == "analyze_operator_profile":
            return analyze_operator_profile(root=ROOT, op=args.op, run_id=values.get("run_id", "latest"))
        if name == "collect_operator_profile":
            return collect_operator_profile(
                root=ROOT, workspace=args.workspace, op=args.op, device=args.device,
                config_path=args.config, build_id=values.get("build_id", "latest"),
                case_ids=values.get("case_ids"), execute=args.execute, condition=args.condition,
            )
        raise KeyError(f"unknown tool: {name}")

    if args.mcp:
        from tool_services.stdio_mcp import StdioMCP

        StdioMCP("ascendc-legacy-profiler", _tools(), handler).run()
        return 0
    if args.action == "collect":
        value = handler("collect_operator_profile", {"build_id": args.build_id, "case_ids": args.case_ids})
    else:
        value = handler("analyze_operator_profile", {"run_id": args.run_id})
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
