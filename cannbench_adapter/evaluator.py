from __future__ import annotations

from .fsutil import (
    atomic_write_json as _atomic_write_json,
    sha256_file as _sha256_file,
    utc_now as _utc_now,
)

import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import uuid
import yaml
from pathlib import Path
from typing import Any

from .runtime_identity import runtime_identity
from .runtime_guard import guarded_command
from .bounded_process import run_bounded
from .catalog import CannBenchCatalog, CannBenchTask, task_artifact_hash
from .config import CannBenchProfile, resolve_launcher
from .correctness import case_counts, extract_correctness_evidence, verdict_report
from .packaging import source_hash, validate_source
from .performance_history import extract_official_performance, parse_stdout_case_timings
from .profiler_transport import device_work_lock_path, wait_device_lock
from .report_contract import candidate_import_compile_error, case_number

# Formal scoring needs durations. Use the official Level1 default; detailed
# hardware diagnostics belong to the optimizer's on-demand collection.
PROFILER_LEVEL = "Level1"
CUMMIN_CORRECTNESS_CONTRACT = "cummin-indices-v1"

# Bounded performance gate: a slow candidate is stopped after one representative
# case instead of burning the full staged-evaluation timeout.  The gate itself
# is a probe, never a formal correctness/performance result.
GATE_MEASUREMENT = "official_staged_eval"
GATE_BASELINE_RATIO = 50.0
GATE_ABS_THRESHOLD_REASON = "gate_threshold"
GATE_BASELINE_REASON = "gate_baseline_ratio"

# Cause vocabulary for the adapter's ``performance_status``/``timeout_stage``.
# These are evidence causes, not controller node states: a candidate only ever
# gets CORRECT_PERF_PARTIAL (never a fabricated failure) when correctness is
# complete and performance is absent.
PERF_EXTREMELY_SLOW = "extremely_slow"
PERF_SAMPLING_TIMEOUT = "sampling_timeout"
PERF_INCOMPLETE = "performance_incomplete"
PERF_SECURITY_REVIEW = "security_review_required"
PERF_SECURITY_VIOLATION = "security_violation"
PERF_BUDGET_EXHAUSTED = "evaluation_budget_exhausted"
STAGE_INITIALIZATION_TIMEOUT = "initialization_timeout"
STAGE_COMPILE_TIMEOUT = "compile_timeout"
STAGE_CORRECTNESS_TIMEOUT = "correctness_timeout"
PERF_PREPARATION_TIMEOUT = "preparation_timeout"

# Causes for which re-measuring the same source is meaningful.  The controller
# consumes these through the mapped EvaluationResult details.
MEASUREMENT_RETRYABLE_STATUSES = frozenset(
    {
        PERF_SAMPLING_TIMEOUT,
        PERF_INCOMPLETE,
        PERF_BUDGET_EXHAUSTED,
        PERF_PREPARATION_TIMEOUT,
        STAGE_INITIALIZATION_TIMEOUT,
        STAGE_COMPILE_TIMEOUT,
        STAGE_CORRECTNESS_TIMEOUT,
    }
)


def _task_dir_argument(profile: CannBenchProfile, task: CannBenchTask) -> list[str]:
    """``--task-dir`` the harness evaluates against.

    The container backends see the locked task tree at the in-repo path
    ``tasks`` (mounted read-only at /opt/cann-bench/tasks), while the host
    backend runs directly against the lock's absolute tasks root.
    """
    return ["--task-dir", str(task.tasks_root) if profile.host_mode else "tasks"]


def _profile_seconds(profile: Any, name: str, default: float) -> float:
    """Tolerant accessor for optional budget knobs on real/fake profiles."""
    try:
        return float(getattr(profile, name, default))
    except (TypeError, ValueError):
        return float(default)


def build_staged_command(
    profile: CannBenchProfile,
    task: CannBenchTask,
    source_root: Path,
    reports_dir: Path,
) -> list[str]:
    return [
        "python", "-m", "kernel_eval.staged_eval",
        "--bench-name", "cann",
        "--source-dir", str(source_root),
        *_task_dir_argument(profile, task),
        "--selected-operators", task.name,
        "--device", "npu",
        "--reports-dir", str(reports_dir),
        "--no-iterative-compile",
        # Match the official duration-only scoring pass. Detailed counters
        # belong to on-demand diagnostics.
        "--profiler-level", PROFILER_LEVEL,
    ]


def build_launcher_command(
    profile: CannBenchProfile,
    task: CannBenchTask,
    snapshot: Path,
    *,
    case_id: int | None = None,
    case_ids: list[int] | None = None,
    warmup: int | None = None,
    repeat: int | None = None,
    no_perf: bool = False,
    stage: str | None = None,
    handoff_dir: Path | None = None,
    wheel: Path | None = None,
    correctness_timeout: float | None = None,
    performance_timeout: float | None = None,
    no_merge: bool = False,
    stage_progress: Path | None = None,
) -> list[str]:
    """Build the official docker/eval launcher command.

    The inner ``kernel_eval.staged_eval`` accepts ``--selected-operators``,
    while the public ``scripts/run_evaluation.sh`` wrapper accepts
    ``--operator`` and enables staged evaluation by default.  Both bundled
    wrappers forward the phase flags (``--case-id``/``--warmup``/``--repeat``/
    ``--no-perf``) to the harness, so the bounded performance gate and the
    correctness-only rerun are separate official invocations.

    The split-stage flags (``--stage``/``--handoff-dir``/``--wheel``/
    ``--correctness-timeout-per-case``/``--performance-timeout-per-case``/
    ``--case-ids``/``--no-merge``/``--stage-progress``) are forwarded to the
    staged harness; the legacy ``--timeout-per-process`` value stays the
    harness TaskUnit fallback and is passed explicitly so the inner budget
    never silently falls back to a harness default.

    On the Slurm cluster the plain ``run.sh`` (plain ``docker run``) cannot
    reach the NPU devices; ``ASCEND_EXP_EVAL_LAUNCHER`` overrides it with the
    cluster wrapper, which translates to ``sudo slurm-docker-run`` and
    inherits the job's device cgroup.
    """
    launcher = resolve_launcher(profile)
    command = [
        "bash",
        launcher,
        str(snapshot),
        "--staged",
        "--operator",
        task.name,
        # Keep the duration measurement method in sync with build_staged_command.
        "--profiler-level",
        PROFILER_LEVEL,
        # The wrapper forwards --task-dir to staged_eval as well; only the
        # resolved value differs between the container and host backends.
        *_task_dir_argument(profile, task),
    ]
    if no_perf:
        command.append("--no-perf")
    if case_id is not None:
        command += ["--case-id", str(case_id)]
    if case_ids:
        command.append("--case-ids")
        command += [str(int(case)) for case in case_ids]
    if warmup is not None:
        command += ["--warmup", str(warmup)]
    if repeat is not None:
        command += ["--repeat", str(repeat)]
    if stage is not None:
        command += ["--stage", str(stage)]
    if handoff_dir is not None:
        command += ["--handoff-dir", str(handoff_dir)]
    if wheel is not None:
        command += ["--wheel", str(wheel)]
    # The staged harness declares these as int seconds; a float string such as
    # "300.0" is rejected by argparse before any evaluation starts.
    if correctness_timeout is not None:
        command += [
            "--correctness-timeout-per-case",
            str(int(round(float(correctness_timeout)))),
        ]
    if performance_timeout is not None:
        command += [
            "--performance-timeout-per-case",
            str(int(round(float(performance_timeout)))),
        ]
    if no_merge:
        command.append("--no-merge")
    if stage_progress is not None:
        command += ["--stage-progress", str(stage_progress)]
    # The public wrapper maps this to the harness TaskUnit per-operator
    # timeout; pass the performance budget as the explicit fallback so the
    # inner deadline never silently uses the harness default (300s).
    command += [
        "--timeout-per-process",
        str(int(performance_timeout or _profile_seconds(profile, "performance_process_timeout_seconds", 300.0))),
    ]
    return command


def _cann_home() -> Path:
    for name in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_INSTALL_PATH"):
        value = os.environ.get(name)
        if value:
            return Path(value)
    return Path("/usr/local/Ascend/ascend-toolkit/latest")


def probe_host_runtime(profile: CannBenchProfile) -> dict[str, Any]:
    """Host-direct equivalent of :func:`probe_runtime` (no container runtime).

    The Slurm/docker path resolves the NPU devices through the cluster
    wrapper; a bare container has neither, so the launcher runs the same
    ``kernel_eval.staged_eval`` stages directly against the host toolkit.
    """
    launcher = resolve_launcher(profile)
    if not Path(launcher).is_file():
        return {
            "available": False,
            "reason": (
                "host evaluation launcher is missing: "
                f"{launcher}; set ASCEND_EXP_EVAL_LAUNCHER to scripts/host_eval_launcher.sh"
            ),
        }
    # The teaching scaffold and the isolated evaluation harness are distinct
    # roots. Probe the same runtime that guarded_command will actually use.
    from .isolated_runtime import runtime_settings, python_path, IsolatedRuntimeError

    try:
        settings = runtime_settings()
        harness = Path(settings["evaluation_harness_root"]) if settings else profile.repository
        python = str(python_path(settings["evaluation_runtime_root"])) if settings else (
            os.environ.get("ASCEND_EXP_EVAL_PYTHON") or "python3"
        )
    except (IsolatedRuntimeError, OSError, ValueError, KeyError) as exc:
        return {"available": False, "reason": f"invalid evaluation runtime: {exc}"}
    runner = harness / "scripts" / "run_evaluation.sh"
    if not runner.is_file():
        return {"available": False, "reason": f"cann-bench harness runner is missing: {runner}"}
    cann_home = _cann_home()
    if not cann_home.is_dir():
        return {"available": False, "reason": f"CANN toolkit home is missing: {cann_home}"}
    missing = [tool for tool in ("cmake", "g++", "bash") if shutil.which(tool) is None]
    if missing:
        return {
            "available": False,
            "reason": "host evaluation tools missing from PATH: " + ", ".join(missing),
        }
    msopgen = shutil.which("msopgen") or (
        str(cann_home / "bin" / "msopgen") if (cann_home / "bin" / "msopgen").is_file() else None
    )
    if msopgen is None:
        return {
            "available": False,
            "reason": f"msopgen is missing from PATH and {cann_home / 'bin'}",
        }
    if shutil.which(python) is None and not Path(python).is_file():
        return {
            "available": False,
            "reason": f"evaluation python is missing: {python}",
        }
    return {
        "available": True,
        "reason": None,
        "backend": profile.runtime_backend,
        "launcher": launcher,
        "cann_home": str(cann_home),
        "python": python,
    }


def probe_runtime(profile: CannBenchProfile) -> dict[str, Any]:
    if profile.host_mode:
        return probe_host_runtime(profile)
    docker = shutil.which("docker")
    if docker is None:
        return {"available": False, "reason": "docker executable is not available"}
    try:
        info = subprocess.run([docker, "info"], text=True, capture_output=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "reason": f"docker daemon probe failed: {exc}"}
    if info.returncode:
        detail = (info.stderr or info.stdout).strip().splitlines()
        return {"available": False, "reason": detail[-1] if detail else "docker daemon is unavailable"}
    image = subprocess.run(
        [docker, "image", "inspect", profile.docker_image],
        text=True,
        capture_output=True,
        timeout=15,
    )
    if image.returncode:
        return {
            "available": False,
            "reason": f"pinned official evaluator image is missing: {profile.docker_image}",
        }
    run_script = profile.repository / "docker" / "eval" / "run.sh"
    if not run_script.is_file():
        return {"available": False, "reason": f"official docker launcher is missing: {run_script}"}
    launcher_text = run_script.read_text(encoding="utf-8", errors="replace")
    if "/opt/cann-bench/tasks:ro" not in launcher_text:
        return {
            "available": False,
            "reason": (
                "official docker launcher must mount the host tasks directory read-only at "
                "/opt/cann-bench/tasks; update docker/eval/run.sh before evaluation"
            ),
        }
    return {"available": True, "reason": None, "docker": docker, "image": profile.docker_image}


def _base_result(status: str, validation: dict[str, Any], task: CannBenchTask) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": status,
        "operator": task.name,
        "function_name": task.function_name,
        "static_validation": validation,
        "official_evaluation_completed": False,
        "compile_success": None,
        "correctness_passed": None,
        "performance_completed": None,
        "final_passed": None,
        "score": None,
        "overall_score": None,
        "reports": {},
    }


def runtime_unavailable_result(
    task: CannBenchTask,
    validation: dict[str, Any],
    reason: str,
    command: list[str],
) -> dict[str, Any]:
    result = _base_result("runtime_unavailable", validation, task)
    result.update({"runtime_unavailable_reason": reason, "official_staged_command": command})
    return result


def _device_busy_verdict(
    task: CannBenchTask,
    validation: dict[str, Any],
    waited_seconds: float,
    device: int | str,
    staged_command: list[str],
) -> dict[str, Any]:
    result = runtime_unavailable_result(
        task,
        validation,
        f"device {device} stayed busy for {waited_seconds:.0f}s, so no evaluation was started",
        staged_command,
    )
    result.update(retryable=True, failure_kind="device_busy")
    return result


def _new_run_id() -> str:
    return f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"


# Official full-performance sampling method (unchanged; part of the evidence
# identity that a reused correctness/wheel pair must match).
FULL_PERFORMANCE_WARMUP = 3
FULL_PERFORMANCE_REPEAT = 5
TERMINATION_RESERVE_MIN_SECONDS = 5.0
REUSE_STATE_FILE = "measurement_state.json"
REUSE_STATE_SCHEMA_VERSION = 2


class _CandidateBudget:
    """One monotonic deadline for the whole candidate evaluation flow.

    Every phase, device-lock wait, retry and cleanup draws on the same
    remaining budget.  Each phase leaves ``termination_reserve_seconds``
    untouched so the adapter can always kill/drain the launcher process group
    inside the deadline.
    """

    def __init__(self, total_seconds: float, reserve_seconds: float) -> None:
        total = max(0.0, float(total_seconds))
        reserve = max(0.0, min(float(reserve_seconds), total))
        self.total_seconds = total
        self.reserve_seconds = reserve
        self._started = time.monotonic()
        self._deadline = self._started + total

    def elapsed(self) -> float:
        return time.monotonic() - self._started

    def remaining(self) -> float:
        return max(0.0, self._deadline - time.monotonic())

    def phase_budget(self, cap: float | None = None) -> float:
        usable = self.remaining() - self.reserve_seconds
        if cap is not None:
            usable = min(usable, float(cap))
        return max(0.0, usable)

    def exhausted(self) -> bool:
        return self.phase_budget() <= 0.0


def _termination_reserve(profile: CannBenchProfile) -> float:
    return max(
        TERMINATION_RESERVE_MIN_SECONDS,
        _profile_seconds(profile, "termination_reserve_seconds", 15.0),
    )


def _read_stage_progress(path: Path | None) -> dict[str, Any]:
    """Trusted harness stage progress (atomic JSON); missing/unreadable -> {}."""
    if path is None:
        return {}
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _stage_record(
    *,
    stage: str,
    attempt: int,
    configured_budget_seconds: float,
    effective_budget_seconds: float,
    inner_process_timeout_seconds: float | None,
    started_at: str,
    finished_at: str,
    elapsed_seconds: float,
    timed_out: bool,
    returncode: int,
    run_dir: Path,
    manifest: dict[str, Any],
    stage_progress: dict[str, Any],
) -> dict[str, Any]:
    return {
        "stage": stage,
        "attempt": attempt,
        "configured_budget_seconds": round(float(configured_budget_seconds), 3),
        "effective_budget_seconds": round(float(effective_budget_seconds), 3),
        "inner_process_timeout_seconds": (
            None if inner_process_timeout_seconds is None
            else round(float(inner_process_timeout_seconds), 3)
        ),
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_seconds": round(float(elapsed_seconds), 3),
        "deadline_triggered": bool(timed_out),
        "timeout_kind": "outer_deadline" if timed_out else "",
        "harness_stage": str(stage_progress.get("stage") or ""),
        "returncode": int(returncode),
        "run_id": str(manifest.get("evaluation_run_id") or ""),
        "run_dir": str(run_dir),
        "report_paths": _stage_report_paths(run_dir),
        "source_tree_sha256": manifest.get("source_tree_sha256"),
        "wheel_sha256": manifest.get("wheel_sha256"),
        "task_sha256": manifest.get("task_sha256"),
        "runtime_fingerprint": (manifest.get("runtime") or {}).get("fingerprint"),
    }


def _stage_report_paths(run_dir: Path) -> dict[str, str]:
    try:
        stages = _load_reports(run_dir)
    except OSError:
        return {}
    return {name: str(value[0]) for name, value in stages.items()}


def _read_handoff(handoff_dir: Path, name: str) -> dict[str, Any]:
    path = Path(handoff_dir) / name
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_reuse_state(
    report_dir: Path,
    *,
    operator: str,
    profile: CannBenchProfile,
    device: int | str,
    source_tree_sha256: str,
    task_sha256: str | None,
    wheel_path: Path,
    wheel_sha256: str,
    correctness_phase: dict[str, Any],
    correctness_report_path: str,
    attempt: int,
) -> dict[str, Any]:
    """Persist the verified compile+correctness artifacts for later retries.

    The state is only reused after an identity check in
    :func:`_load_reuse_state`; a rejected state is simply ignored.
    """
    state = {
        "schema_version": REUSE_STATE_SCHEMA_VERSION,
        "operator": operator,
        "profiler_level": PROFILER_LEVEL,
        "performance_warmup": FULL_PERFORMANCE_WARMUP,
        "performance_repeat": FULL_PERFORMANCE_REPEAT,
        "device": str(device),
        "source_tree_sha256": source_tree_sha256,
        "task_sha256": task_sha256,
        "wheel_path": str(wheel_path),
        "wheel_sha256": wheel_sha256,
        "correctness": {
            "run_id": correctness_phase["execution_id"],
            "run_dir": str(correctness_phase["run_dir"]),
            "manifest": str(correctness_phase["manifest_path"]),
            "report_path": correctness_report_path,
        },
        "attempt": int(attempt),
        "updated_at": _utc_now(),
    }
    _atomic_write_json(Path(report_dir) / REUSE_STATE_FILE, state)
    return state


def _write_compile_state(
    report_dir: Path,
    *,
    operator: str,
    device: int | str,
    source_tree_sha256: str,
    task_sha256: str | None,
    wheel_path: Path,
    wheel_sha256: str,
    attempt: int,
) -> dict[str, Any]:
    """Persist the verified wheel before correctness runs.

    A correctness-stage timeout/retry can then reuse the build instead of
    rebuilding, while the loader still requires the full identity check.
    """
    state = {
        "schema_version": REUSE_STATE_SCHEMA_VERSION,
        "operator": operator,
        "profiler_level": PROFILER_LEVEL,
        "performance_warmup": FULL_PERFORMANCE_WARMUP,
        "performance_repeat": FULL_PERFORMANCE_REPEAT,
        "device": str(device),
        "source_tree_sha256": source_tree_sha256,
        "task_sha256": task_sha256,
        "wheel_path": str(wheel_path),
        "wheel_sha256": wheel_sha256,
        "correctness": {},
        "attempt": int(attempt),
        "updated_at": _utc_now(),
    }
    _atomic_write_json(Path(report_dir) / REUSE_STATE_FILE, state)
    return state


def _load_reuse_state(
    report_dir: Path,
    *,
    operator: str,
    profile: CannBenchProfile,
    device: int | str,
    source_tree_sha256: str,
    task_sha256: str | None,
) -> tuple[dict[str, Any] | None, str]:
    """Return ``(state, "")`` when the wheel+correctness pair is reusable.

    Every field that binds the evidence to the evaluated candidate and method
    is verified: source tree, task, wheel content, operator, profiler level,
    full-performance warmup/repeat, device runtime identity, and the official
    correctness report/manifest chain.
    """
    path = Path(report_dir) / REUSE_STATE_FILE
    if not path.is_file():
        return None, ""
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None, "reuse state unreadable"
    if not isinstance(state, dict):
        return None, "reuse state malformed"
    if int(state.get("schema_version") or 0) != REUSE_STATE_SCHEMA_VERSION:
        return None, "reuse state schema changed"
    if str(state.get("operator") or "") != operator:
        return None, "operator changed"
    if str(state.get("profiler_level") or "") != PROFILER_LEVEL:
        return None, "profiler level changed"
    if int(state.get("performance_warmup") or -1) != FULL_PERFORMANCE_WARMUP:
        return None, "full-performance warmup changed"
    if int(state.get("performance_repeat") or -1) != FULL_PERFORMANCE_REPEAT:
        return None, "full-performance repeat changed"
    if str(state.get("device") or "") != str(device):
        return None, "device changed"
    if str(state.get("source_tree_sha256") or "") != source_tree_sha256:
        return None, "source tree changed"
    if task_sha256 is not None and str(state.get("task_sha256") or "") != task_sha256:
        return None, "task changed"
    wheel_path = Path(str(state.get("wheel_path") or ""))
    wheel_sha = str(state.get("wheel_sha256") or "")
    if not wheel_path.is_file() or not wheel_sha:
        return None, "reused wheel missing"
    try:
        if _sha256_file(wheel_path) != wheel_sha:
            return None, "reused wheel content changed"
    except OSError:
        return None, "reused wheel unreadable"
    correctness = state.get("correctness") or {}
    if not isinstance(correctness, dict) or not correctness:
        # Compile-only state: the wheel is reusable, correctness must rerun.
        return state, ""
    report_path = Path(str(correctness.get("report_path") or ""))
    run_dir = Path(str(correctness.get("run_dir") or ""))
    manifest_path = Path(str(correctness.get("manifest") or ""))
    if not report_path.is_file() or not run_dir.is_dir() or not manifest_path.is_file():
        return None, "reused correctness evidence missing"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None, "reused correctness evidence unreadable"
    if not isinstance(manifest, dict) or not isinstance(report, dict):
        return None, "reused correctness evidence malformed"
    if str(manifest.get("source_tree_sha256") or "") != source_tree_sha256:
        return None, "reused correctness source identity mismatch"
    if str(manifest.get("wheel_sha256") or "") != wheel_sha:
        return None, "reused correctness wheel identity mismatch"
    if task_sha256 is not None and str(manifest.get("task_sha256") or "") != task_sha256:
        return None, "reused correctness task identity mismatch"
    if report.get("result_stage") != "correctness":
        return None, "reused correctness report stage mismatch"
    current_runtime = runtime_identity(profile, device).get("fingerprint")
    if current_runtime and str(manifest.get("runtime", {}).get("fingerprint") or "") != str(current_runtime):
        return None, "runtime identity changed"
    return state, ""


def _measurement_attempt(report_dir: Path) -> int:
    """Monotonic adapter-side measurement attempt counter for this source."""
    state_path = Path(report_dir) / REUSE_STATE_FILE
    attempts = 0
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        attempts = int(state.get("attempt") or 0)
    except (OSError, ValueError, UnicodeDecodeError):
        attempts = 0
    return attempts + 1


def _manifest_skeleton(
    profile: CannBenchProfile,
    task: CannBenchTask,
    execution_id: str,
    device: int | str,
) -> dict[str, Any]:
    """Identity record shared by the full evaluation and every phased run."""
    return {
        "schema_version": 1,
        "benchmark_version": profile.version,
        "evaluation_run_id": execution_id,
        "operator": task.name,
        "operator_slug": task.slug,
        "runtime": runtime_identity(profile, device),
        "source_pre_snapshot_sha256": None,
        "source_tree_sha256": None,
        "task_rel_path": task.rel_path,
        "task_pre_sha256": None,
        "task_post_sha256": None,
        "task_sha256": None,
        "official_image": profile.docker_image,
        "device": str(device),
        "created_at": _utc_now(),
        "completed": False,
        "profiler_level": PROFILER_LEVEL,
        "status": "running",
        "wheel": None,
        "wheel_sha256": None,
    }


def _task_pre_identity(task: CannBenchTask) -> tuple[str | None, str | None]:
    """Fingerprint the official task before a run; provenance never vetoes it."""
    try:
        # Hash the lock's task tree (task.path), not the checkout copy: the
        # manifest hash must equal what the profiler compares against later.
        return task_artifact_hash(task.path), None
    except (OSError, ValueError) as exc:
        # Formal evaluation still owns the verdict. Missing task provenance only
        # prevents a later profiler run from claiming it used the same task.
        return None, f"official task pre-run fingerprint failed: {exc}"


def _apply_task_post_identity(task: CannBenchTask, manifest: dict[str, Any]) -> None:
    try:
        task_post_sha256 = task_artifact_hash(task.path)
    except (OSError, ValueError) as exc:
        task_post_sha256 = None
        manifest["task_hash_error"] = f"official task post-run fingerprint failed: {exc}"
    manifest["task_post_sha256"] = task_post_sha256
    task_pre_sha256 = manifest.get("task_pre_sha256")
    if task_pre_sha256 is not None and task_pre_sha256 == task_post_sha256:
        manifest["task_sha256"] = task_pre_sha256
        manifest.pop("task_hash_error", None)
    elif task_pre_sha256 is not None and task_post_sha256 is not None:
        manifest["task_hash_error"] = "official task changed during formal evaluation"


def _record_official_wheel(manifest: dict[str, Any], execution_dir: Path) -> None:
    wheels = sorted((execution_dir / "build" / "dist").glob("*.whl"))
    if len(wheels) == 1:
        wheel = wheels[0]
        manifest["wheel"] = wheel.relative_to(execution_dir).as_posix()
        manifest["wheel_sha256"] = _sha256_file(wheel)
    elif wheels:
        manifest["wheel_error"] = f"expected one wheel under build/dist, found {len(wheels)}"
    else:
        manifest["wheel_error"] = "no wheel found under build/dist"


def _execute_launcher_run(
    profile: CannBenchProfile,
    command: list[str],
    execution_dir: Path,
    *,
    writable: list[Path],
    budget: float,
    device: int | str,
    staged_command: list[str] | None = None,
) -> dict[str, Any]:
    """Run one official launcher invocation inside its isolated run directory.

    Holds the shared per-device lock for the whole staged run so no formal
    timing is measured under another run's kernels.  The wait draws on this
    invocation's own budget and a still-busy device is infrastructure, never
    candidate evidence.  Logs are kept complete: a trailing "no wheel" must
    not hide the first error.
    """
    environment = os.environ.copy()
    environment["IMAGE"] = profile.docker_image
    environment["REPORTS"] = str(execution_dir.resolve())
    environment["ASCEND_RT_VISIBLE_DEVICES"] = str(device)
    command, environment = guarded_command(
        command, profile=profile, writable=writable, environment=environment
    )
    lock_started = time.monotonic()
    with wait_device_lock(device_work_lock_path(device), budget) as acquired:
        if not acquired:
            return {
                "device_busy": True,
                "waited_seconds": time.monotonic() - lock_started,
                "command": command,
                "process": None,
                "elapsed_seconds": 0.0,
                "timed_out": False,
            }
        started = time.time()
        timed_out = False
        try:
            process = run_bounded(
                command,
                cwd=profile.repository,
                env=environment,
                timeout=max(.01, budget - (time.monotonic() - lock_started)),
            )
        except subprocess.TimeoutExpired as exc:
            timed_out = True

            def text(value):
                return value.decode(errors="replace") if isinstance(value, bytes) else (value or "")

            process = subprocess.CompletedProcess(
                command,
                124,
                text(exc.stdout),
                text(exc.stderr) + "\n[adapter] evaluation process group timed out\n",
            )
        elapsed_seconds = time.time() - started
    (execution_dir / "stdout.log").write_text(process.stdout, errors="replace")
    (execution_dir / "stderr.log").write_text(process.stderr, errors="replace")
    execution = {
        "command": command,
        "returncode": process.returncode,
        "elapsed_seconds": elapsed_seconds,
        "stdout": process.stdout[-12000:],
        "stderr": process.stderr[-12000:],
        "timed_out": timed_out,
    }
    if staged_command is not None:
        execution["official_staged_command"] = staged_command
    (execution_dir / "adapter_execution.json").write_text(
        json.dumps(execution, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "device_busy": False,
        "waited_seconds": 0.0,
        "command": command,
        "process": process,
        "elapsed_seconds": elapsed_seconds,
        "timed_out": timed_out,
    }


def _load_reports(report_dir: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    stages: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in report_dir.rglob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        stage = payload.get("result_stage")
        if stage not in ("compile_failed", "correctness", "performance", "final"):
            continue
        current = stages.get(stage)
        if current is None or (path.stat().st_mtime_ns, path.name) > (
            current[0].stat().st_mtime_ns,
            current[0].name,
        ):
            stages[stage] = (path, payload)
    return stages


def parse_official_reports(
    report_dir: Path, task: CannBenchTask, *, security_review: Path | None = None,
) -> dict[str, Any]:
    stages = _load_reports(report_dir)
    validation = {"valid": True, "errors": [], "warnings": [], "file_count": None}
    result = _base_result("official_report_incomplete", validation, task)
    result["reports"] = reports = {stage: str(value[0]) for stage, value in stages.items()}
    if "compile_failed" in stages and "final" not in stages:
        result.update(status="official_compile_failed", compile_success=False,
                      performance_completed=False, final_passed=False)
        result["compilation_error"] = next((op["compilation_error"] for op in
                                            stages["compile_failed"][1].get("operators", [])
                                            if op.get("compilation_error")), None)
        return result
    report_path = verdict_report(reports)
    if report_path is None:
        import_error = candidate_import_compile_error(report_dir)
        if import_error is not None:
            result.update(status="official_compile_failed", compile_success=False,
                          performance_completed=False, final_passed=False,
                          compilation_error=import_error)
        return result
    payload = next(payload for path, payload in stages.values() if str(path) == report_path)
    operators = payload.get("operators") or []
    matching = [op for op in operators if str(op.get("operator", "")).lower()
                in {task.name.lower(), task.slug.lower(), task.function_name.lower()}]
    if len(matching) != 1:
        result["incomplete_output_checks"] = ["missing or ambiguous operator report"]
        return result
    operator = matching[0]
    from .security import report_security, reviewed_security
    result.update(reviewed_security(report_security(operator), Path(report_path), security_review))
    compile_success = (False if operator.get("compilation_error") else
                       None if operator.get("subprocess_failure_reason") else True)
    evidence = extract_correctness_evidence(payload, max_cases=0)
    total_cases = evidence["total_cases"]
    passed_cases = evidence["passed_cases"]
    failed_cases = evidence["failed_cases"]
    observed = case_counts(operator.get("cases") or [])
    correctness_passed = None
    incomplete_checks = []
    if observed["failed_cases"] or (not observed["total_cases"] and total_cases > 0 and failed_cases > 0):
        correctness_passed = False
    elif total_cases > 0 and failed_cases == 0 and passed_cases == total_cases:
        from .report_contract import positive_correctness_problems
        incomplete_checks = positive_correctness_problems(payload, task)
        if not incomplete_checks:
            correctness_passed = True
    completed = "final" in stages
    result.update(
        status="evaluated" if correctness_passed is not None else "official_report_incomplete",
        official_evaluation_completed=completed,
        compile_success=compile_success,
        correctness_passed=correctness_passed,
        performance_completed=False,
        final_passed=False,
        score=payload.get("overall_score"),
        overall_score=payload.get("overall_score"),
        tasks_version=payload.get("tasks_version"),
        framework_version=payload.get("framework_version"),
        verdict_stage=payload.get("result_stage"),
        compilation_error=operator.get("compilation_error"),
        subprocess_failure_reason=operator.get("subprocess_failure_reason"),
        **{key: evidence[key] for key in ("total_cases", "passed_cases", "failed_cases",
                                          "cascade_cases", "skipped_cases", "not_run_cases", "unknown_cases")},
    )
    if task.slug.lower() == "cummin":
        result["correctness_contract"] = CUMMIN_CORRECTNESS_CONTRACT
    if incomplete_checks:
        result.update(score=None, overall_score=None, incomplete_output_checks=incomplete_checks)
    if completed and payload.get("contains_performance") is True:
        from .performance_history import extract_official_performance, comparable_performance_problem
        performance = extract_official_performance(result)
        problem = comparable_performance_problem(performance, task.case_count)
        timing_problem = comparable_performance_problem(
            {**performance, "score_eligible": True}, task.case_count,
        )
        result["timing_completed"] = timing_problem is None
        result["performance_completed"] = problem is None and result.get("score_eligible") is not False
        if problem:
            result["performance_problem"] = problem
    result["final_passed"] = bool(completed and compile_success and correctness_passed
                                  and result["performance_completed"])
    if result.get("score_eligible") is False:
        result.update(
            performance_status=(PERF_SECURITY_VIOLATION if result["security_status"] == "failed"
                                else PERF_SECURITY_REVIEW),
            status=("security_violation" if result["security_status"] == "failed"
                    else "correct_perf_partial" if correctness_passed is True else result["status"]),
            measurement_retryable=False,
            timeout_stage="",
            final_passed=False,
        )
        result["performance_completed"] = False
    for suffix in (".md", ".html"):
        companion = Path(report_path).with_suffix(suffix)
        if companion.is_file():
            reports[suffix[1:]] = str(companion)
    return result


def evaluate_submission(
    profile: CannBenchProfile,
    catalog: CannBenchCatalog,
    operator: str,
    source_root: Path,
    report_dir: Path,
    *,
    execute: bool = False,
    device: int | str = 0,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    task = catalog.get(operator)
    validation = validate_source(source_root, task)
    staged_command = build_staged_command(profile, task, source_root, report_dir)
    if not validation["valid"]:
        result = _base_result("static_invalid", validation, task)
        result["final_passed"] = False
        result["official_staged_command"] = staged_command
        return result

    runtime = probe_runtime(profile)
    if not runtime["available"]:
        return runtime_unavailable_result(task, validation, runtime["reason"], staged_command)
    if not execute:
        result = _base_result("runtime_ready", validation, task)
        result["official_staged_command"] = staged_command
        result["runtime"] = runtime
        return result

    from .isolated_runtime import runtime_settings, IsolatedRuntimeError, runtime_fingerprint
    report_dir.mkdir(parents=True, exist_ok=True)
    if runtime_settings() is not None:
        try:
            runtime_fingerprint(runtime_settings(), profile)
        except (IsolatedRuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
            result = runtime_unavailable_result(task, validation, str(exc), staged_command)
            result.update(retryable=False, failure_kind="runtime_identity")
            return result
    execution_id = _new_run_id()
    execution_dir = report_dir / "runs" / execution_id
    execution_dir.mkdir(parents=True, exist_ok=False)
    evaluation_manifest_path = execution_dir / "evaluation_manifest.json"
    task_pre_sha256, task_hash_error = _task_pre_identity(task)
    evaluation_manifest: dict[str, Any] = _manifest_skeleton(profile, task, execution_id, device)
    evaluation_manifest["source_pre_snapshot_sha256"] = source_hash(source_root)
    evaluation_manifest["task_pre_sha256"] = task_pre_sha256
    if task_hash_error:
        evaluation_manifest["task_hash_error"] = task_hash_error
    _atomic_write_json(evaluation_manifest_path, evaluation_manifest)
    with tempfile.TemporaryDirectory(prefix=f"cannbench-{task.slug}-") as temp_name:
        snapshot = Path(temp_name) / "submission"
        shutil.copytree(source_root, snapshot)
        # The wheel is built from this immutable copy, so this digest (not a
        # pre-copy view of the live workspace) is the authoritative provenance.
        evaluation_manifest["source_tree_sha256"] = source_hash(snapshot)
        _atomic_write_json(evaluation_manifest_path, evaluation_manifest)
        stage_progress_path = execution_dir / "stage_progress.json"
        command = build_launcher_command(
            profile,
            task,
            snapshot,
            correctness_timeout=_profile_seconds(profile, "correctness_process_timeout_seconds", 300.0),
            performance_timeout=_profile_seconds(profile, "performance_process_timeout_seconds", 300.0),
            stage_progress=stage_progress_path,
        )
        # Two concurrent experiments in one checkout share the physical device.
        # Hold its lock for the whole staged run so no formal timing is measured
        # under another run's kernels; the wait draws on this evaluation's own
        # budget and a still-busy device is infrastructure, never candidate
        # evidence.
        budget = float(timeout_seconds if timeout_seconds is not None
                       else profile.evaluation_timeout_seconds)
        started_at = _utc_now()
        execution = _execute_launcher_run(
            profile,
            command,
            execution_dir,
            writable=[Path(temp_name), execution_dir],
            budget=budget,
            device=device,
            staged_command=staged_command,
        )
        finished_at = _utc_now()
        if execution["device_busy"]:
            evaluation_manifest.update(status="device_busy", completed=False,
                                       device_lock=str(device_work_lock_path(device)))
            _atomic_write_json(evaluation_manifest_path, evaluation_manifest)
            return _device_busy_verdict(
                task, validation, execution["waited_seconds"], device, staged_command
            )
        process = execution["process"]
        command = execution["command"]

    _apply_task_post_identity(task, evaluation_manifest)
    _atomic_write_json(evaluation_manifest_path, evaluation_manifest)

    result = parse_official_reports(execution_dir, task)
    if process.returncode in {125, 126, 127} and not result["reports"]:
        result = runtime_unavailable_result(task, validation, (process.stderr or process.stdout)[-2000:], command)
    if result.get("status") == "runtime_unavailable":
        result.update(retryable=False, failure_kind="runtime_initialization")
    if execution.get("timed_out") and result.get("final_passed") is not True:
        # A killed single-invocation run may still have produced partial
        # evidence.  Never present a timeout as measured slowness: classify the
        # stage from trusted report files, keep complete correctness as the
        # partial contract, and make the cause retryable.
        timeout_status, timeout_stage = _run_timeout_cause(execution_dir)
        result["timeout_stage"] = timeout_stage
        result["measurement_retryable"] = True
        if result.get("correctness_passed") is True:
            result.update(
                status="correct_perf_partial",
                performance_status=timeout_status,
                performance_completed=False,
                final_passed=False,
            )
        else:
            result.update(
                retryable=True,
                failure_kind=(
                    timeout_status
                    if timeout_stage != "performance"
                    else PERF_SAMPLING_TIMEOUT
                ),
            )
    result["static_validation"] = validation
    result["official_staged_command"] = staged_command
    result["evaluation_device"] = str(device)
    result["evaluation_run_id"] = execution_id
    result["evaluation_run_dir"] = str(execution_dir)
    result["adapter_execution"] = str(execution_dir / "adapter_execution.json")
    _record_official_wheel(evaluation_manifest, execution_dir)
    stage_progress = _read_stage_progress(stage_progress_path)
    stage_record = _stage_record(
        stage="all",
        attempt=1,
        configured_budget_seconds=budget,
        effective_budget_seconds=budget,
        inner_process_timeout_seconds=_profile_seconds(profile, "performance_process_timeout_seconds", 300.0),
        started_at=started_at,
        finished_at=finished_at,
        elapsed_seconds=execution["elapsed_seconds"],
        timed_out=bool(execution.get("timed_out")),
        returncode=process.returncode,
        run_dir=execution_dir,
        manifest=evaluation_manifest,
        stage_progress=stage_progress,
    )
    if execution.get("timed_out") and stage_progress.get("stage"):
        stage_record["harness_stage"] = str(stage_progress.get("stage") or "")
        stage_record["timeout_kind"] = "harness_stage"
    result["evaluation_stages"] = [stage_record]
    result["measurement_attempt"] = 1
    evaluation_manifest["stages"] = [stage_record]
    evaluation_manifest.update(
        {
            "completed": True,
            "status": result.get("status"),
            "final_passed": result.get("final_passed"),
            "performance_status": result.get("performance_status"),
            "timeout_stage": result.get("timeout_stage"),
            "timed_out": bool(execution.get("timed_out")),
            "returncode": process.returncode,
            "completed_at": _utc_now(),
        }
    )
    _atomic_write_json(evaluation_manifest_path, evaluation_manifest)
    result["evaluation_manifest"] = str(evaluation_manifest_path)
    return result


def _positive_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _shape_elements(shape: Any) -> float:
    """Element count of one case input shape, or 0 when it cannot be read."""
    if isinstance(shape, dict):
        return sum(_shape_elements(value) for value in shape.values())
    if isinstance(shape, (list, tuple)):
        if not shape:
            return 0.0
        if all(isinstance(dim, int) and not isinstance(dim, bool) for dim in shape):
            product = 1.0
            for dim in shape:
                product *= max(int(dim), 0)
            return product
        return sum(_shape_elements(item) for item in shape)
    return 0.0


def _auto_gate_case(task: CannBenchTask) -> int:
    """Largest estimated case in the task's cases.yaml; case 1 if unreadable."""
    try:
        payload = yaml.safe_load((task.path / "cases.yaml").read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return 1
    cases = payload.get("cases") if isinstance(payload, dict) else payload
    if not isinstance(cases, list):
        return 1
    best_case, best_cost = 1, 0.0
    for index, case in enumerate(cases, start=1):
        if not isinstance(case, dict):
            continue
        candidate = case.get("case_id", index)
        try:
            candidate = int(candidate)
        except (TypeError, ValueError):
            candidate = index
        cost = _shape_elements(case.get("input_shape"))
        if cost > best_cost:
            best_case, best_cost = candidate, cost
    return best_case


def _select_gate_case(profile: CannBenchProfile, task: CannBenchTask) -> int:
    if profile.performance_gate_case is not None:
        return int(profile.performance_gate_case)
    return _auto_gate_case(task)


def _catalog_case_baseline_us(
    catalog: CannBenchCatalog, task: CannBenchTask, number: int
) -> float | None:
    """Official per-case baseline from the locked metadata, when available."""
    try:
        entries = catalog.metadata.get(task.level, {}).get(task.slug) or {}
    except (AttributeError, TypeError):
        return None
    if not isinstance(entries, dict):
        return None
    entry = entries.get(str(number))
    if not isinstance(entry, dict):
        return None
    return _positive_float(entry.get("baseline_perf_us"))


def _gate_performance_cases(run_dir: Path, task: CannBenchTask) -> dict[str, Any] | None:
    """Official gate timing from the stage report the gate actually wrote.

    A ``--no-merge`` gate writes a ``performance``-stage report (not a
    ``final`` one).  The payload shape is the same, so feed it through the
    existing official parser as the report under test; only when no official
    report exists does the adapter fall back to stdout post-hoc timing.
    """
    stages = _load_reports(run_dir)
    for stage in ("final", "performance"):
        if stage in stages:
            return extract_official_performance(
                {"operator": task.name, "reports": {"final": str(stages[stage][0])}}
            )
    return None


def _select_stdout_timing(
    timings: dict[str, dict[str, Any]], gate_case: int, expected_cases: int
) -> dict[str, Any] | None:
    if not timings:
        return None
    rows = list(timings.values())
    for row in rows:
        if row["case_number"] == gate_case:
            return row
    # ``--case-id`` filters the harness case list, so the printed progress can
    # be renumbered (e.g. ``[1/1]``) while the identity is still the gate case.
    if len(rows) == 1 and rows[0]["total_cases"] != expected_cases:
        return rows[0]
    return None


def _gate_observation(
    gate_phase: dict[str, Any],
    task: CannBenchTask,
    gate_case: int,
    catalog: CannBenchCatalog,
) -> dict[str, Any] | None:
    """Per-case gate evidence: official perf report first, stdout post hoc second."""
    run_dir = gate_phase["run_dir"]
    performance = _gate_performance_cases(run_dir, task)
    if performance:
        for row in performance.get("cases", []):
            if case_number(row.get("case_id")) != gate_case:
                continue
            elapsed_us = _positive_float(row.get("elapsed_us"))
            if elapsed_us is None:
                continue
            baseline_us = _positive_float(row.get("baseline_perf_us"))
            if baseline_us is None:
                baseline_us = _catalog_case_baseline_us(catalog, task, gate_case)
            return {
                "case_id": row.get("case_id"),
                "case_number": gate_case,
                "elapsed_us": elapsed_us,
                "baseline_perf_us": baseline_us,
                "reason": "",
                "measurement": "official_perf_report",
            }
    try:
        stdout = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        stdout = ""
    row = _select_stdout_timing(
        parse_stdout_case_timings(stdout), gate_case, max(int(task.case_count or 0), 1)
    )
    if row is None:
        return None
    return {
        "case_id": row["case_id"],
        "case_number": row["case_number"],
        "elapsed_us": row["elapsed_us"],
        "baseline_perf_us": _catalog_case_baseline_us(catalog, task, gate_case),
        "reason": "",
        "measurement": "stdout_log_posthoc",
    }


def _gate_slow(
    elapsed_us: float, threshold_us: float, baseline_us: float | None
) -> tuple[bool, str]:
    """Slow when the absolute threshold OR the 50x baseline ratio is exceeded."""
    if elapsed_us > threshold_us:
        return True, GATE_ABS_THRESHOLD_REASON
    if baseline_us is not None and elapsed_us / baseline_us > GATE_BASELINE_RATIO:
        return True, GATE_BASELINE_REASON
    return False, ""


def _execute_phase(
    profile: CannBenchProfile,
    task: CannBenchTask,
    snapshot: Path,
    report_dir: Path,
    *,
    command: list[str],
    kind: str,
    budget: float,
    device: int | str,
    configured_budget: float | None = None,
    inner_process_timeout: float | None = None,
    stage_progress: Path | None = None,
    wheel: Path | None = None,
    wheel_sha256: str | None = None,
    attempt: int = 1,
) -> dict[str, Any]:
    """One independent launcher invocation with its own snapshot, run dir, manifest.

    Each invocation is exactly one stage, so timeout attribution does not parse
    stdout: the adapter knows the stage by construction and the harness's
    trusted ``--stage-progress`` file names the phase it entered.
    """
    execution_id = _new_run_id()
    execution_dir = report_dir / "runs" / execution_id
    execution_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = execution_dir / "evaluation_manifest.json"
    task_pre_sha256, task_hash_error = _task_pre_identity(task)
    source_sha256 = source_hash(snapshot)
    manifest = _manifest_skeleton(profile, task, execution_id, device)
    manifest.update(
        {
            "run_kind": kind,
            "attempt": int(attempt),
            "source_pre_snapshot_sha256": source_sha256,
            "source_tree_sha256": source_sha256,
            "task_pre_sha256": task_pre_sha256,
            "configured_budget_seconds": None if configured_budget is None else round(float(configured_budget), 3),
            "effective_budget_seconds": round(float(budget), 3),
            "inner_process_timeout_seconds": (
                None if inner_process_timeout is None else round(float(inner_process_timeout), 3)
            ),
            "stage_progress_path": None if stage_progress is None else str(stage_progress),
        }
    )
    if wheel is not None:
        manifest["wheel"] = str(wheel)
        manifest["wheel_sha256"] = wheel_sha256
    if task_hash_error:
        manifest["task_hash_error"] = task_hash_error
    _atomic_write_json(manifest_path, manifest)
    started_at = _utc_now()
    execution = _execute_launcher_run(
        profile,
        command,
        execution_dir,
        # The split-stage launcher reads the reused wheel and writes the
        # handoff artifacts under the candidate report dir; the execution dir
        # holds this phase's own reports.
        writable=[snapshot.parent, execution_dir, Path(report_dir)],
        budget=budget,
        device=device,
    )
    finished_at = _utc_now()
    progress = _read_stage_progress(stage_progress)
    timed_out = bool(execution["timed_out"])
    if timed_out and progress and not progress.get("finished_at"):
        # The harness entered a stage and was killed before it finished: use the
        # trusted stage identity for attribution.
        timed_out_stage = str(progress.get("stage") or "")
    else:
        timed_out_stage = ""
    phase = {
        "run_kind": kind,
        "execution_id": execution_id,
        "run_dir": execution_dir,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "timed_out": timed_out,
        "elapsed_seconds": execution["elapsed_seconds"],
        "device_busy": bool(execution["device_busy"]),
        "waited_seconds": execution["waited_seconds"],
        "process": execution["process"],
        "configured_budget_seconds": float(configured_budget if configured_budget is not None else budget),
        "effective_budget_seconds": float(budget),
        "inner_process_timeout_seconds": inner_process_timeout,
        "stage_progress": progress,
        "timed_out_stage": timed_out_stage,
        "started_at": started_at,
        "finished_at": finished_at,
    }
    if phase["device_busy"]:
        manifest.update(status="device_busy", completed=False, timed_out=False)
        _atomic_write_json(manifest_path, manifest)
        phase["stage_record"] = _stage_record(
            stage=kind,
            attempt=attempt,
            configured_budget_seconds=phase["configured_budget_seconds"],
            effective_budget_seconds=phase["effective_budget_seconds"],
            inner_process_timeout_seconds=inner_process_timeout,
            started_at=started_at,
            finished_at=finished_at,
            elapsed_seconds=execution["elapsed_seconds"],
            timed_out=False,
            returncode=124,
            run_dir=execution_dir,
            manifest=manifest,
            stage_progress=progress,
        )
        return phase
    _apply_task_post_identity(task, manifest)
    _record_official_wheel(manifest, execution_dir)
    if wheel is not None and wheel_sha256:
        manifest["wheel"] = str(wheel)
        manifest["wheel_sha256"] = wheel_sha256
    manifest.update(
        {
            "completed": True,
            "status": "completed",
            "returncode": execution["process"].returncode,
            "timed_out": timed_out,
            "timed_out_stage": timed_out_stage,
            "elapsed_seconds": phase["elapsed_seconds"],
            "completed_at": _utc_now(),
        }
    )
    _atomic_write_json(manifest_path, manifest)
    record = _stage_record(
        stage=kind,
        attempt=attempt,
        configured_budget_seconds=phase["configured_budget_seconds"],
        effective_budget_seconds=phase["effective_budget_seconds"],
        inner_process_timeout_seconds=inner_process_timeout,
        started_at=started_at,
        finished_at=finished_at,
        elapsed_seconds=execution["elapsed_seconds"],
        timed_out=timed_out,
        returncode=execution["process"].returncode,
        run_dir=execution_dir,
        manifest=manifest,
        stage_progress=progress,
    )
    if timed_out_stage:
        record["harness_stage"] = timed_out_stage
        record["timeout_kind"] = "harness_stage"
    manifest["stages"] = [record]
    _atomic_write_json(manifest_path, manifest)
    phase["stage_record"] = record
    return phase


def _with_run_identity(
    result: dict[str, Any], phase: dict[str, Any], device: int | str
) -> dict[str, Any]:
    result.update(
        evaluation_device=str(device),
        evaluation_run_id=phase["execution_id"],
        evaluation_run_dir=str(phase["run_dir"]),
        evaluation_manifest=str(phase["manifest_path"]),
        adapter_execution=str(phase["run_dir"] / "adapter_execution.json"),
    )
    return result


def _run_timeout_cause(run_dir: Path) -> tuple[str, str]:
    """``(performance_status, timeout_stage)`` from trusted harness artifacts.

    Official staged reports are written when a stage completes; their presence
    is trusted evidence of how far the launcher got.  Stdout text is never
    parsed for stage attribution.  The split-stage flow invokes one stage per
    launcher call, so this is only the legacy multi-stage fallback.
    """
    stages = _load_reports(run_dir)
    if "final" in stages or "performance" in stages:
        return PERF_SAMPLING_TIMEOUT, "performance"
    if "correctness" in stages:
        # Correctness completed, so the process was killed during performance.
        return PERF_SAMPLING_TIMEOUT, "performance"
    if "compile_failed" in stages:
        return STAGE_COMPILE_TIMEOUT, "compile"
    return PERF_PREPARATION_TIMEOUT, "preparation"


def _gate_timeout_cause(gate_phase: dict[str, Any]) -> tuple[str, str]:
    return _run_timeout_cause(gate_phase["run_dir"])


def _classify_gate(
    profile: CannBenchProfile,
    gate_phase: dict[str, Any],
    observation: dict[str, Any] | None,
    *,
    stages_isolated: bool = False,
) -> dict[str, Any]:
    """Classify the gate from measured evidence, never from the fact of a timeout.

    * a valid per-case timing is measured evidence: over the absolute threshold
      or the baseline ratio -> ``extremely_slow``, otherwise the gate is fast;
    * a timeout without any valid timing is ``sampling_timeout`` (or the exact
      timed-out stage); it never asserts that the algorithm is slow.

    ``stages_isolated`` means this launcher call ran only the gate's performance
    stage, so any timeout is a performance-sampling timeout by construction.
    """
    timed_out = bool(gate_phase["timed_out"])
    if observation is not None:
        slow, reason = _gate_slow(
            observation["elapsed_us"],
            profile.performance_gate_threshold_us,
            observation.get("baseline_perf_us"),
        )
        return {
            "decisive": True,
            "measured": True,
            "slow": slow,
            "reason": reason,
            "performance_status": PERF_EXTREMELY_SLOW if slow else "",
            "timeout_stage": "performance" if timed_out else "",
        }
    if timed_out:
        if stages_isolated:
            return {
                "decisive": False,
                "measured": False,
                "slow": False,
                "reason": "",
                "performance_status": PERF_SAMPLING_TIMEOUT,
                "timeout_stage": str(gate_phase.get("timed_out_stage") or "performance"),
            }
        performance_status, timeout_stage = _gate_timeout_cause(gate_phase)
        return {
            "decisive": False,
            "measured": False,
            "slow": False,
            "reason": "",
            "performance_status": performance_status,
            "timeout_stage": timeout_stage,
        }
    return {
        "decisive": False,
        "measured": False,
        "slow": False,
        "reason": "",
        "performance_status": "",
        "timeout_stage": "",
    }


def _gate_evidence(
    profile: CannBenchProfile,
    gate_phase: dict[str, Any],
    gate_case: int,
    observation: dict[str, Any] | None,
    baseline_us: float | None,
    classification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    classification = classification or {}
    return {
        "gate_case": gate_case,
        "gate_threshold_us": float(profile.performance_gate_threshold_us),
        "gate_baseline_ratio": GATE_BASELINE_RATIO,
        "gate_baseline_us": baseline_us,
        "gate_observed_elapsed_us": (
            None if observation is None else observation["elapsed_us"]
        ),
        "gate_timed_out": bool(gate_phase["timed_out"]),
        "gate_timeout_stage": str(classification.get("timeout_stage") or ""),
        "gate_measurement": (
            None if observation is None else observation["measurement"]
        ),
        "gate_run_id": gate_phase["execution_id"],
        "gate_run_dir": str(gate_phase["run_dir"]),
        "gate_manifest": str(gate_phase["manifest_path"]),
        "measurement": GATE_MEASUREMENT,
    }


def _slow_observation(
    gate_phase: dict[str, Any],
    gate_case: int,
    observation: dict[str, Any] | None,
    baseline_us: float | None,
    reason: str,
    correctness_phase: dict[str, Any] | None = None,
    timeout_stage: str = "",
) -> dict[str, Any]:
    observation = observation or {}
    payload = {
        "kind": "performance_gate",
        "gate_case": gate_case,
        "reason": reason,
        "timed_out": bool(gate_phase["timed_out"]),
        "timeout_stage": timeout_stage,
        "elapsed_us": observation.get("elapsed_us"),
        "baseline_perf_us": baseline_us,
        "measurement": observation.get("measurement"),
        "gate_run_id": gate_phase["execution_id"],
        "gate_manifest": str(gate_phase["manifest_path"]),
    }
    if correctness_phase is not None:
        payload["correctness_run_id"] = correctness_phase["execution_id"]
        payload["correctness_manifest"] = str(correctness_phase["manifest_path"])
    return payload


def _partial_result(
    task: CannBenchTask,
    validation: dict[str, Any],
    correctness_result: dict[str, Any],
    correctness_phase: dict[str, Any],
    gate_evidence: dict[str, Any],
    *,
    observed_cases: list[dict[str, Any]],
    performance_status: str,
    timeout_stage: str = "",
    device: int | str,
) -> dict[str, Any]:
    result = _base_result("correct_perf_partial", validation, task)
    report_path = (correctness_result.get("reports") or {}).get("correctness")
    result.update(
        official_evaluation_completed=False,
        compile_success=correctness_result.get("compile_success"),
        correctness_passed=True,
        performance_completed=False,
        final_passed=False,
        passed_cases=correctness_result.get("passed_cases"),
        total_cases=correctness_result.get("total_cases"),
        failed_cases=correctness_result.get("failed_cases", 0),
        performance_status=performance_status,
        timeout_stage=timeout_stage,
        # Measurement-unknown causes are retryable on the same source; the
        # controller decides the bounded retry, not the adapter.
        measurement_retryable=performance_status in MEASUREMENT_RETRYABLE_STATUSES,
        observed_cases=observed_cases,
        reports={"correctness": report_path, "final": None},
        partial_evidence=dict(gate_evidence),
    )
    for key in ("cascade_cases", "skipped_cases", "not_run_cases", "unknown_cases"):
        if key in correctness_result:
            result[key] = correctness_result[key]
    evidence = result["partial_evidence"]
    evidence.update(
        correctness_run_id=correctness_phase["execution_id"],
        correctness_run_dir=str(correctness_phase["run_dir"]),
        correctness_manifest=str(correctness_phase["manifest_path"]),
        source_tree_sha256=correctness_phase["manifest"].get("source_tree_sha256"),
        wheel_sha256=correctness_phase["manifest"].get("wheel_sha256"),
    )
    return _with_run_identity(result, correctness_phase, device)


def _correctness_phase_from_reuse(
    state: dict[str, Any],
    profile: CannBenchProfile,
    task: CannBenchTask,
    device: int | str,
) -> dict[str, Any]:
    correctness = state.get("correctness") or {}
    run_dir = Path(str(correctness.get("run_dir") or ""))
    manifest_path = Path(str(correctness.get("manifest") or ""))
    manifest: dict[str, Any] = {}
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            manifest = payload
    except (OSError, ValueError, UnicodeDecodeError):
        manifest = {}
    return {
        "run_kind": "correctness",
        "execution_id": str(correctness.get("run_id") or ""),
        "run_dir": run_dir,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "timed_out": False,
        "elapsed_seconds": float(correctness.get("elapsed_seconds") or 0.0),
        "device_busy": False,
        "waited_seconds": 0.0,
        "process": None,
        "stage_progress": {},
        "timed_out_stage": "",
        "started_at": str(correctness.get("started_at") or ""),
        "finished_at": str(correctness.get("finished_at") or ""),
        "configured_budget_seconds": 0.0,
        "effective_budget_seconds": 0.0,
        "inner_process_timeout_seconds": None,
    }


def _stamp_result_evidence(
    result: dict[str, Any],
    *,
    stages: list[dict[str, Any]],
    attempt: int,
    reuse_info: dict[str, Any],
    timeout_stage: str = "",
    evidence_ref: str = "",
) -> dict[str, Any]:
    result["evaluation_stages"] = list(stages)
    result["measurement_attempt"] = int(attempt)
    result["reuse"] = dict(reuse_info)
    if timeout_stage:
        result["timeout_stage"] = timeout_stage
    if evidence_ref:
        result["evidence_ref"] = str(evidence_ref)
    return result


def _infra_with_optional_correctness(
    task: CannBenchTask,
    validation: dict[str, Any],
    reason: str,
    *,
    failure_kind: str,
    retryable: bool,
    correctness_result: dict[str, Any] | None,
    correctness_phase: dict[str, Any] | None,
    stages: list[dict[str, Any]],
    attempt: int,
    reuse_info: dict[str, Any],
    timeout_stage: str = "",
    device: int | str = 0,
    staged_command: list[str] | None = None,
) -> dict[str, Any]:
    """Infrastructure/inconclusive result that preserves completed correctness.

    Confirmed infrastructure faults create no candidate node or reward; the
    correctness report identity and coverage stay attached as evidence.
    """
    result = _base_result("runtime_unavailable", validation, task)
    result.update(
        {
            "runtime_unavailable_reason": reason,
            "failure_kind": failure_kind,
            "retryable": bool(retryable),
            "measurement_retryable": True,
            "timeout_stage": timeout_stage,
            "evaluation_device": str(device),
        }
    )
    if staged_command:
        result["official_staged_command"] = staged_command
    if correctness_result is not None:
        report_path = (correctness_result.get("reports") or {}).get("correctness")
        result.update(
            correctness_passed=True,
            passed_cases=correctness_result.get("passed_cases"),
            total_cases=correctness_result.get("total_cases"),
            reports={"correctness": report_path, "final": None},
        )
    if correctness_phase is not None:
        _with_run_identity(result, correctness_phase, device)
    _stamp_result_evidence(
        result, stages=stages, attempt=attempt, reuse_info=reuse_info,
        timeout_stage=timeout_stage,
    )
    return result


def _partial_measurement_rows(
    run_dir: Path, task: CannBenchTask
) -> list[dict[str, Any]]:
    """Valid per-case timings that a partial/aborted performance run did emit.

    These rows are partial evidence only: they never feed an aggregate speedup.
    """
    try:
        performance = _gate_performance_cases(Path(run_dir), task) or {}
    except (OSError, ValueError, TypeError):
        return []
    rows: list[dict[str, Any]] = []
    for case in performance.get("cases") or []:
        if not isinstance(case, dict):
            continue
        elapsed = _positive_float(case.get("elapsed_us"))
        if elapsed is None:
            continue
        rows.append(
            {
                "case_id": case.get("case_id"),
                "case_number": case_number(case.get("case_id")),
                "elapsed_us": elapsed,
                "baseline_perf_us": _positive_float(case.get("baseline_perf_us")),
                "status": case.get("status"),
                "measurement": "official_perf_report_partial",
                "cross_invocation": False,
            }
        )
    return rows


def evaluate_submission_staged(
    profile: CannBenchProfile,
    catalog: CannBenchCatalog,
    operator: str,
    source_root: Path,
    report_dir: Path,
    *,
    execute: bool = False,
    device: int | str = 0,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Evaluate one submission through the split staged flow.

    With the gate disabled this is exactly :func:`evaluate_submission`.  With
    the gate enabled one candidate runs under ONE monotonic deadline:

    1. compile once (reusing a verified wheel from an earlier attempt);
    2. full official correctness (reusing verified correctness evidence);
    3. optional single-case performance gate: a measured over-threshold timing
       is ``extremely_slow``; a timeout without timing is ``sampling_timeout``;
    4. full performance pass + merge: the only path that produces an aggregate
       speedup, with the unchanged official formula.

    Every launcher invocation is exactly one stage and gets its own immutable
    snapshot, run directory, manifest and trusted stage-progress record, so
    timeout attribution never parses stdout.  A reused wheel/correctness pair
    is only accepted after a source/task/wheel/method/runtime identity check.
    """
    if not profile.performance_gate_enabled or not execute:
        return evaluate_submission(
            profile,
            catalog,
            operator,
            source_root,
            report_dir,
            execute=execute,
            device=device,
            timeout_seconds=timeout_seconds,
        )
    task = catalog.get(operator)
    # Runtime readiness and identity checks come from the same preflight the
    # full evaluation performs; an unusable submission/runtime keeps the exact
    # existing verdict instead of being reported as a slow candidate.
    preflight = evaluate_submission(
        profile,
        catalog,
        operator,
        source_root,
        report_dir,
        execute=False,
        device=device,
        timeout_seconds=timeout_seconds,
    )
    if preflight.get("status") != "runtime_ready":
        return preflight
    validation = preflight["static_validation"]
    staged_command = preflight["official_staged_command"]
    total_budget = float(
        timeout_seconds if timeout_seconds is not None
        else profile.evaluation_timeout_seconds
    )
    budget = _CandidateBudget(total_budget, _termination_reserve(profile))
    from .isolated_runtime import runtime_settings, IsolatedRuntimeError, runtime_fingerprint

    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    if runtime_settings() is not None:
        try:
            runtime_fingerprint(runtime_settings(), profile)
        except (IsolatedRuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
            result = runtime_unavailable_result(task, validation, str(exc), staged_command)
            result.update(retryable=False, failure_kind="runtime_identity")
            return result
    gate_case = _select_gate_case(profile, task)
    attempt = _measurement_attempt(report_dir)
    measurement_dir = report_dir / "measurement" / f"attempt-{attempt:04d}"
    measurement_dir.mkdir(parents=True, exist_ok=True)
    handoff_dir = measurement_dir / "handoff"
    handoff_dir.mkdir(parents=True, exist_ok=True)
    stages: list[dict[str, Any]] = []
    reuse_info: dict[str, Any] = {
        "compile": False,
        "correctness": False,
        "rejected_reason": "",
    }
    source_tree_sha: str | None = None
    task_sha: str | None = None

    with tempfile.TemporaryDirectory(prefix=f"cannbench-{task.slug}-split-") as temp_name:
        temp = Path(temp_name)
        source_copy = temp / "source"
        shutil.copytree(source_root, source_copy)
        source_tree_sha = source_hash(source_copy)
        task_sha, task_hash_error = _task_pre_identity(task)
        state, rejected = _load_reuse_state(
            report_dir,
            operator=operator,
            profile=profile,
            device=device,
            source_tree_sha256=source_tree_sha,
            task_sha256=task_sha,
        )
        if rejected:
            reuse_info["rejected_reason"] = rejected
        wheel_path: Path | None = None
        wheel_sha: str | None = None
        correctness_phase: dict[str, Any] | None = None
        correctness_result: dict[str, Any] | None = None
        if state is not None:
            candidate_wheel = Path(str(state.get("wheel_path") or ""))
            candidate_sha = str(state.get("wheel_sha256") or "")
            wheel_path, wheel_sha = candidate_wheel, candidate_sha
            reuse_info["compile"] = True
            if state.get("correctness"):
                candidate_phase = _correctness_phase_from_reuse(
                    state, profile, task, device
                )
                candidate_result = parse_official_reports(
                    candidate_phase["run_dir"], task
                )
                if (
                    candidate_result.get("correctness_passed") is True
                    and (candidate_result.get("reports") or {}).get("correctness")
                ):
                    correctness_phase, correctness_result = candidate_phase, candidate_result
                    reuse_info["correctness"] = True
                else:
                    reuse_info["rejected_reason"] = (
                        "reused correctness report is not a complete pass; "
                        "the wheel is still reused"
                    )

        if correctness_result is None:
            if not reuse_info["compile"]:
                if budget.exhausted():
                    return _infra_with_optional_correctness(
                        task, validation,
                        "candidate evaluation budget exhausted before compiling",
                        failure_kind=PERF_BUDGET_EXHAUSTED, retryable=True,
                        correctness_result=None, correctness_phase=None,
                        stages=stages, attempt=attempt, reuse_info=reuse_info,
                        timeout_stage="budget", device=device,
                        staged_command=staged_command,
                    )
                compile_snapshot = temp / "compile" / "submission"
                compile_snapshot.parent.mkdir(parents=True)
                shutil.copytree(source_copy, compile_snapshot)
                compile_progress = measurement_dir / "compile_stage.json"
                compile_command = build_launcher_command(
                    profile, task, compile_snapshot,
                    stage="compile", handoff_dir=handoff_dir,
                    stage_progress=compile_progress,
                )
                compile_phase = _execute_phase(
                    profile, task, compile_snapshot, report_dir,
                    command=compile_command, kind="compile",
                    budget=budget.phase_budget(),
                    configured_budget=total_budget,
                    inner_process_timeout=None,
                    stage_progress=compile_progress,
                    attempt=attempt,
                    device=device,
                )
                stages.append(compile_phase["stage_record"])
                if compile_phase["device_busy"]:
                    return _infra_with_optional_correctness(
                        task, validation,
                        f"device {device} stayed busy during compilation",
                        failure_kind="device_busy", retryable=True,
                        correctness_result=None, correctness_phase=None,
                        stages=stages, attempt=attempt, reuse_info=reuse_info,
                        timeout_stage="compile", device=device,
                        staged_command=staged_command,
                    )
                if compile_phase["timed_out"]:
                    return _infra_with_optional_correctness(
                        task, validation,
                        "compilation stage hit the candidate evaluation deadline",
                        failure_kind=STAGE_COMPILE_TIMEOUT, retryable=True,
                        correctness_result=None, correctness_phase=None,
                        stages=stages, attempt=attempt, reuse_info=reuse_info,
                        timeout_stage="compile", device=device,
                        staged_command=staged_command,
                    )
                compile_handoff = _read_handoff(handoff_dir, "compile.json")
                compile_ok = bool(
                    compile_handoff.get("compile_ok")
                    if "compile_ok" in compile_handoff
                    else compile_handoff.get("returncode") == 0
                )
                raw_wheel = str(compile_handoff.get("wheel_path") or "")
                if raw_wheel and Path(raw_wheel).is_file():
                    wheel_path = Path(raw_wheel)
                    wheel_sha = _sha256_file(wheel_path)
                else:
                    wheels = sorted((compile_phase["run_dir"] / "build" / "dist").glob("*.whl"))
                    if len(wheels) == 1:
                        wheel_path = wheels[0]
                        wheel_sha = _sha256_file(wheel_path)
                if not compile_ok or wheel_path is None or wheel_sha is None:
                    result = _base_result("official_compile_failed", validation, task)
                    result.update(
                        official_evaluation_completed=False,
                        compile_success=False,
                        compilation_error=str(
                            compile_handoff.get("compile_error")
                            or compile_handoff.get("error")
                            or ""
                        ),
                        performance_completed=False,
                        final_passed=False,
                        reports={"compile_failed": (compile_phase["stage_record"].get("report_paths") or {}).get("compile_failed")},
                        official_staged_command=staged_command,
                        evaluation_device=str(device),
                    )
                    _stamp_result_evidence(
                        result, stages=stages, attempt=attempt, reuse_info=reuse_info,
                        timeout_stage="compile",
                    )
                    return result

                _write_compile_state(
                    report_dir,
                    operator=operator,
                    device=device,
                    source_tree_sha256=source_tree_sha,
                    task_sha256=task_sha,
                    wheel_path=wheel_path,
                    wheel_sha256=wheel_sha,
                    attempt=attempt,
                )
            if budget.exhausted():
                return _infra_with_optional_correctness(
                    task, validation,
                    "candidate evaluation budget exhausted before the correctness stage",
                    failure_kind=PERF_BUDGET_EXHAUSTED, retryable=True,
                    correctness_result=None, correctness_phase=None,
                    stages=stages, attempt=attempt, reuse_info=reuse_info,
                    timeout_stage="correctness", device=device,
                    staged_command=staged_command,
                )
            correctness_snapshot = temp / "correctness" / "submission"
            correctness_snapshot.parent.mkdir(parents=True)
            shutil.copytree(source_copy, correctness_snapshot)
            correctness_progress = measurement_dir / "correctness_stage.json"
            correctness_command = build_launcher_command(
                profile, task, correctness_snapshot,
                stage="correctness", handoff_dir=handoff_dir,
                wheel=wheel_path,
                correctness_timeout=_profile_seconds(profile, "correctness_process_timeout_seconds", 300.0),
                stage_progress=correctness_progress,
            )
            correctness_phase = _execute_phase(
                profile, task, correctness_snapshot, report_dir,
                command=correctness_command, kind="correctness",
                budget=budget.phase_budget(),
                configured_budget=_profile_seconds(profile, "correctness_process_timeout_seconds", 300.0),
                inner_process_timeout=_profile_seconds(profile, "correctness_process_timeout_seconds", 300.0),
                stage_progress=correctness_progress,
                wheel=wheel_path, wheel_sha256=wheel_sha,
                attempt=attempt,
                device=device,
            )
            stages.append(correctness_phase["stage_record"])
            if correctness_phase["device_busy"]:
                return _infra_with_optional_correctness(
                    task, validation,
                    f"device {device} stayed busy during the correctness stage",
                    failure_kind="device_busy", retryable=True,
                    correctness_result=None, correctness_phase=None,
                    stages=stages, attempt=attempt, reuse_info=reuse_info,
                    timeout_stage="correctness", device=device,
                    staged_command=staged_command,
                )
            if correctness_phase["timed_out"]:
                return _infra_with_optional_correctness(
                    task, validation,
                    "correctness stage hit the candidate evaluation deadline",
                    failure_kind=STAGE_CORRECTNESS_TIMEOUT, retryable=True,
                    correctness_result=None, correctness_phase=None,
                    stages=stages, attempt=attempt, reuse_info=reuse_info,
                    timeout_stage="correctness", device=device,
                    staged_command=staged_command,
                )
            correctness_result = parse_official_reports(correctness_phase["run_dir"], task)
            if correctness_result.get("correctness_passed") is not True:
                result = _with_run_identity(
                    {**correctness_result, "static_validation": validation},
                    correctness_phase,
                    device,
                )
                _stamp_result_evidence(
                    result, stages=stages, attempt=attempt, reuse_info=reuse_info,
                    timeout_stage="correctness",
                )
                return result
            correctness_report = (correctness_result.get("reports") or {}).get("correctness")
            _write_reuse_state(
                report_dir,
                operator=operator,
                profile=profile,
                device=device,
                source_tree_sha256=source_tree_sha,
                task_sha256=task_sha,
                wheel_path=wheel_path,
                wheel_sha256=wheel_sha,
                correctness_phase=correctness_phase,
                correctness_report_path=str(correctness_report or ""),
                attempt=attempt,
            )

        if correctness_phase is None or correctness_result is None:
            raise RuntimeError("staged correctness evidence was not established")
        correctness_evidence = {
            "correctness_run_id": correctness_phase["execution_id"],
            "correctness_run_dir": str(correctness_phase["run_dir"]),
            "correctness_manifest": str(correctness_phase["manifest_path"]),
        }

        # Performance gate only: compile and correctness stay outside its budget.
        gate_phase: dict[str, Any] | None = None
        observation: dict[str, Any] | None = None
        classification: dict[str, Any] | None = None
        baseline_us: float | None = None
        if profile.performance_gate_enabled:
            gate_budget = budget.phase_budget(cap=profile.performance_gate_timeout_seconds)
            if gate_budget <= 0:
                evidence = {
                    "kind": "evaluation_budget",
                    "gate_case": gate_case,
                    "measurement": GATE_MEASUREMENT,
                    "stages": list(stages),
                    **correctness_evidence,
                }
                result = _partial_result(
                    task, validation, correctness_result, correctness_phase, evidence,
                    observed_cases=[],
                    performance_status=PERF_BUDGET_EXHAUSTED,
                    timeout_stage="budget", device=device,
                )
                _stamp_result_evidence(
                    result, stages=stages, attempt=attempt, reuse_info=reuse_info,
                    timeout_stage="budget",
                )
                return result
            gate_snapshot = temp / "gate" / "submission"
            gate_snapshot.parent.mkdir(parents=True)
            shutil.copytree(source_copy, gate_snapshot)
            gate_progress = measurement_dir / "gate_stage.json"
            gate_command = build_launcher_command(
                profile, task, gate_snapshot,
                stage="performance", handoff_dir=handoff_dir,
                wheel=wheel_path, case_id=gate_case,
                warmup=profile.performance_gate_warmup,
                repeat=profile.performance_gate_repeat,
                performance_timeout=_profile_seconds(profile, "performance_process_timeout_seconds", 300.0),
                no_merge=True, stage_progress=gate_progress,
            )
            gate_phase = _execute_phase(
                profile, task, gate_snapshot, report_dir,
                command=gate_command, kind="performance_gate",
                budget=gate_budget,
                configured_budget=profile.performance_gate_timeout_seconds,
                inner_process_timeout=_profile_seconds(profile, "performance_process_timeout_seconds", 300.0),
                stage_progress=gate_progress,
                wheel=wheel_path, wheel_sha256=wheel_sha,
                attempt=attempt, device=device,
            )
            stages.append(gate_phase["stage_record"])
            if gate_phase["device_busy"]:
                return _infra_with_optional_correctness(
                    task, validation,
                    f"device {device} stayed busy during the performance gate",
                    failure_kind="device_busy", retryable=True,
                    correctness_result=correctness_result,
                    correctness_phase=correctness_phase,
                    stages=stages, attempt=attempt, reuse_info=reuse_info,
                    timeout_stage="performance", device=device,
                    staged_command=staged_command,
                )
            observation = _gate_observation(gate_phase, task, gate_case, catalog)
            baseline_us = (
                observation["baseline_perf_us"]
                if observation is not None
                else _catalog_case_baseline_us(catalog, task, gate_case)
            )
            classification = _classify_gate(
                profile, gate_phase, observation, stages_isolated=True
            )
            gate_evidence = _gate_evidence(
                profile, gate_phase, gate_case, observation, baseline_us, classification
            )
            gate_evidence.update(correctness_evidence)
            if classification["slow"]:
                if observation is not None:
                    observation["reason"] = classification["reason"]
                result = _partial_result(
                    task, validation, correctness_result, correctness_phase, gate_evidence,
                    observed_cases=[observation] if observation is not None else [],
                    performance_status=PERF_EXTREMELY_SLOW,
                    # timeout_stage is only for a fired deadline; a measured
                    # slow case is evidence, not a timeout.
                    timeout_stage=classification["timeout_stage"],
                    device=device,
                )
                _stamp_result_evidence(
                    result, stages=stages, attempt=attempt, reuse_info=reuse_info,
                    timeout_stage=classification["timeout_stage"],
                )
                gate_security = parse_official_reports(gate_phase["run_dir"], task)
                if gate_security.get("score_eligible") is False:
                    for key in ("security_status", "security_evidence", "security_review", "score_eligible", "score", "overall_score"):
                        if key in gate_security:
                            result[key] = gate_security[key]
                    result["performance_status"] = gate_security["performance_status"]
                    result["measurement_retryable"] = False
                return result
            if gate_phase["timed_out"] and not classification["decisive"]:
                result = _partial_result(
                    task, validation, correctness_result, correctness_phase, gate_evidence,
                    observed_cases=[],
                    performance_status=classification["performance_status"],
                    timeout_stage=classification["timeout_stage"] or "performance",
                    device=device,
                )
                _stamp_result_evidence(
                    result, stages=stages, attempt=attempt, reuse_info=reuse_info,
                    timeout_stage=classification["timeout_stage"] or "performance",
                )
                return result
            # A fast/decisive gate or a broken gauge evidence chain falls
            # through to the formal performance pass.

        if budget.exhausted():
            evidence = {
                "kind": "evaluation_budget",
                "gate_case": gate_case,
                "measurement": GATE_MEASUREMENT,
                "stages": list(stages),
                **correctness_evidence,
            }
            result = _partial_result(
                task, validation, correctness_result, correctness_phase, evidence,
                observed_cases=[],
                performance_status=PERF_BUDGET_EXHAUSTED,
                timeout_stage="budget", device=device,
            )
            _stamp_result_evidence(
                result, stages=stages, attempt=attempt, reuse_info=reuse_info,
                timeout_stage="budget",
            )
            return result

        performance_snapshot = temp / "performance" / "submission"
        performance_snapshot.parent.mkdir(parents=True)
        shutil.copytree(source_copy, performance_snapshot)
        performance_progress = measurement_dir / "performance_stage.json"
        performance_command = build_launcher_command(
            profile, task, performance_snapshot,
            stage="performance", handoff_dir=handoff_dir,
            wheel=wheel_path,
            performance_timeout=_profile_seconds(profile, "performance_process_timeout_seconds", 300.0),
            stage_progress=performance_progress,
        )
        performance_phase = _execute_phase(
            profile, task, performance_snapshot, report_dir,
            command=performance_command, kind="performance",
            budget=budget.phase_budget(),
            configured_budget=_profile_seconds(profile, "performance_process_timeout_seconds", 300.0),
            inner_process_timeout=_profile_seconds(profile, "performance_process_timeout_seconds", 300.0),
            stage_progress=performance_progress,
            wheel=wheel_path, wheel_sha256=wheel_sha,
            attempt=attempt, device=device,
        )
        stages.append(performance_phase["stage_record"])
        if performance_phase["device_busy"]:
            return _infra_with_optional_correctness(
                task, validation,
                f"device {device} stayed busy during the performance stage",
                failure_kind="device_busy", retryable=True,
                correctness_result=correctness_result,
                correctness_phase=correctness_phase,
                stages=stages, attempt=attempt, reuse_info=reuse_info,
                timeout_stage="performance", device=device,
                staged_command=staged_command,
            )
        performance_result = parse_official_reports(performance_phase["run_dir"], task)
        if performance_result.get("score_eligible") is False:
            performance_result["observed_cases"] = _partial_measurement_rows(performance_phase["run_dir"], task)
        elif performance_phase["timed_out"] or performance_result.get("performance_completed") is not True:
            performance_status = (
                PERF_SAMPLING_TIMEOUT
                if performance_phase["timed_out"]
                else PERF_INCOMPLETE
            )
            observed = _partial_measurement_rows(performance_phase["run_dir"], task)
            evidence = {
                "kind": "performance_stage",
                "gate_case": gate_case,
                "measurement": GATE_MEASUREMENT,
                "performance_run_id": performance_phase["execution_id"],
                "performance_manifest": str(performance_phase["manifest_path"]),
                "stages": list(stages),
                **correctness_evidence,
            }
            result = _partial_result(
                task, validation, correctness_result, correctness_phase, evidence,
                observed_cases=observed,
                performance_status=performance_status,
                timeout_stage="performance",
                device=device,
            )
            _stamp_result_evidence(
                result, stages=stages, attempt=attempt, reuse_info=reuse_info,
                timeout_stage="performance",
                evidence_ref=str(performance_phase["run_dir"]),
            )
            return result

        result = performance_result
        result["static_validation"] = validation
        result["official_staged_command"] = staged_command
        result.update(
            evaluation_device=str(device),
            evaluation_run_id=performance_phase["execution_id"],
            evaluation_run_dir=str(performance_phase["run_dir"]),
            evaluation_manifest=str(performance_phase["manifest_path"]),
            adapter_execution=str(performance_phase["run_dir"] / "adapter_execution.json"),
        )
        _stamp_result_evidence(
            result, stages=stages, attempt=attempt, reuse_info=reuse_info,
            evidence_ref=str(performance_phase["run_dir"]),
        )
        return result


def extract_failure_digest(
    result: dict[str, Any],
    *,
    max_cases: int = 8,
    cap_chars: int = 2400,
) -> str:
    """Render the official verdict's failed cases as compact text.

    The report already contains per-case evidence (case_id, failure_type,
    per-output mismatch counts, max_abs_diff vs threshold, and the
    checker's own error message).  Without this digest that evidence never
    reaches the repair agent: the DEBUG feedback used to be a single
    "correctness failed" line, so repairs guessed instead of measuring.
    Fail-open: any missing/malformed report yields "".
    """
    try:
        report_path = verdict_report(result.get("reports") or {})
        if not report_path:
            return ""
        payload = json.loads(Path(report_path).read_text(encoding="utf-8"))
        from .correctness import render_correctness_feedback
        evidence = extract_correctness_evidence(payload, failed_only=True, max_cases=max_cases)
        if not evidence.get("cases"):
            return ""
        return render_correctness_feedback(evidence, cap_chars=cap_chars)
    except Exception:
        return ""


def extract_failure_evidence(
    result: dict[str, Any], *, max_cases: int = 16
) -> dict[str, Any]:
    """Return structured failed-case evidence from an adapter result.

    This is intentionally separate from ``extract_failure_digest``: the text
    digest is useful in a repair prompt, while the bounded JSON evidence is
    useful to agent tools, event logs, and downstream diagnostics.  It never
    exposes raw tensors or values.
    """
    try:
        report_path = verdict_report(result.get("reports") or {})
        if not report_path:
            return {}
        return extract_correctness_evidence(
            report_path, failed_only=True, max_cases=max_cases
        )
    except Exception:
        return {}
