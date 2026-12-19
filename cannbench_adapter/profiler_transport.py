"""Launch the diagnostic profiler and validate what it produced.

Three transports share one command contract: the pinned container image via
``docker`` / the Slurm container wrapper, or the pinned profiler package run
directly against the host CANN toolkit.  The transport is chosen by
:attr:`cannbench_adapter.config.CannBenchProfile.profiler_transport`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from .catalog import CannBenchTask
from .bounded_process import remaining_timeout
from .config import RUNTIME_DOCKER, RUNTIME_HOST, RUNTIME_SLURM
from .profiler_limits import (
    MAX_CASES,
    RUN_ID_RE,
    _case_number,
    _load_json,
    _sha256_file,
)


def _host_profiler_launcher() -> Path:
    configured = os.environ.get("ASCEND_EXP_PROFILER_LAUNCHER")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[1] / "scripts" / "host_profiler_launcher.sh"


_successful_probes = {}


def _probe_cache_key(runtime, image, identity):
    launcher = _host_profiler_launcher() if runtime == RUNTIME_HOST else None
    metadata = None
    if launcher is not None and launcher.is_file():
        st = launcher.stat()
        metadata = [str(launcher.resolve()), st.st_size, st.st_mtime_ns, st.st_ctime_ns,
                    _sha256_file(launcher)]
    environment = {key: os.environ.get(key, '') for key in (
        'ASCEND_RT_VISIBLE_DEVICES', 'ASCEND_EXP_EVAL_PYTHON', 'ASCEND_EXP_PROFILER_PYTHON',
        'ASCEND_EXP_CANN_BENCH_REPO', 'ASCEND_OPP_PATH', 'ASCEND_HOME_PATH', 'LD_LIBRARY_PATH', 'PATH')}
    return json.dumps([identity, runtime, image, metadata, environment], sort_keys=True)


def invalidate_profiler_probe(cache_identity):
    for key in list(_successful_probes):
        if json.loads(key)[0] == cache_identity:
            _successful_probes.pop(key)


def probe_profiler_transport(runtime: str, image: str, *, profile=None, cache_identity=None,
                             deadline_monotonic=None) -> dict[str, Any]:
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        return {"available": False, "status": "budget_exhausted",
                "reason": "profile deadline expired before transport probe"}
    key = _probe_cache_key(runtime, image, cache_identity) if cache_identity is not None else None
    if key in _successful_probes:
        return {**_successful_probes[key], 'probe_cached': True}
    try:
        result = _probe_profiler_transport_uncached(
            runtime, image, profile=profile, deadline_monotonic=deadline_monotonic)
    except subprocess.TimeoutExpired as exc:
        result = {"available": False, "reason": f"profiler transport probe timed out: {exc}"}
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        result.update(available=False, status="budget_exhausted",
                      reason="profile deadline expired during transport probe")
    if key is not None and result.get('available'):
        _successful_probes[key] = dict(result)
    return {**result, 'probe_cached': False} if key is not None else result


def _run_probe(command, *, timeout, deadline_monotonic, cwd=None, env=None):
    timeout = remaining_timeout(timeout, deadline_monotonic, command=command)
    if deadline_monotonic is not None:
        from .bounded_process import run_bounded
        return run_bounded(command, cwd=cwd, env=env, timeout=timeout)
    return subprocess.run(command, cwd=cwd, env=env, text=True, capture_output=True, timeout=timeout)


def _probe_profiler_transport_uncached(runtime: str, image: str, *, profile=None,
                                      deadline_monotonic=None) -> dict[str, Any]:
    if runtime == RUNTIME_SLURM:
        return _probe_profiler_transport_slurm(image, deadline_monotonic=deadline_monotonic)
    if runtime == RUNTIME_HOST:
        launcher = _host_profiler_launcher()
        if not launcher.is_file() or not os.access(launcher, os.X_OK):
            return {
                "available": False,
                "reason": f"host profiler launcher is unavailable: {launcher}",
                "runtime_kind": RUNTIME_HOST,
                "launcher": str(launcher),
            }
        try:
            from .isolated_runtime import runtime_settings
            if profile is not None and runtime_settings() is not None:
                from .runtime_guard import guarded_command
                from .bounded_process import run_bounded
                with tempfile.TemporaryDirectory(prefix="isolated-profiler-probe-") as temp:
                    cmd, env = guarded_command([str(launcher), "--probe"],
                                               profile=profile, writable=[Path(temp)],
                                               deadline_monotonic=deadline_monotonic)
                    completed = run_bounded(cmd, cwd=temp, env=env,
                        timeout=remaining_timeout(90, deadline_monotonic, command=cmd))
            else:
                completed = _run_probe([str(launcher), "--probe"], timeout=90,
                                       deadline_monotonic=deadline_monotonic)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {
                "available": False,
                "reason": f"host profiler probe failed: {exc}",
                "runtime_kind": RUNTIME_HOST,
                "launcher": str(launcher),
            }
        if completed.returncode:
            detail = (completed.stderr or completed.stdout).strip().splitlines()
            return {
                "available": False,
                "reason": detail[-1] if detail else "host profiler probe failed",
                "runtime_kind": RUNTIME_HOST,
                "launcher": str(launcher),
            }
        return {
            "available": True,
            "reason": None,
            "runtime_kind": RUNTIME_HOST,
            "launcher": str(launcher),
            "docker": str(launcher),
            "image": image,
        }
    docker = shutil.which("docker")
    if docker is None:
        return {
            "available": False,
            "reason": "docker executable is not available",
            "runtime_kind": RUNTIME_DOCKER,
        }
    try:
        info = _run_probe([docker, "info"], timeout=15, deadline_monotonic=deadline_monotonic)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "available": False,
            "reason": f"docker daemon probe failed: {exc}",
            "runtime_kind": RUNTIME_DOCKER,
        }
    if info.returncode:
        detail = (info.stderr or info.stdout).strip().splitlines()
        return {
            "available": False,
            "reason": detail[-1] if detail else "docker daemon is unavailable",
            "runtime_kind": RUNTIME_DOCKER,
        }
    inspect = _run_probe([docker, "image", "inspect", image], timeout=15,
                         deadline_monotonic=deadline_monotonic)
    if inspect.returncode:
        return {
            "available": False,
            "reason": f"pinned profiler image is missing: {image}",
            "runtime_kind": RUNTIME_DOCKER,
        }
    return {
        "available": True,
        "reason": None,
        "docker": docker,
        "image": image,
        "runtime_kind": RUNTIME_DOCKER,
    }


def _probe_profiler_transport_slurm(image: str, *, deadline_monotonic=None) -> dict[str, Any]:
    """Probe the Slurm-cluster container wrapper (`sudo -n slurm-docker-run`).

    Mirrors the docker probe: a real one-shot container run replaces
    `image inspect`, which the wrapper does not expose.  NPU devices are
    derived from the Slurm device cgroup, so no --device/--privileged flags
    are needed (or supported).
    """
    sudo = shutil.which("sudo")
    wrapper = shutil.which("slurm-docker-run")
    if not sudo or not wrapper:
        return {
            "available": False,
            "reason": "slurm-docker-run or sudo is not available",
            "runtime_kind": "slurm",
            "docker": wrapper or "slurm-docker-run",
        }
    probe = [sudo, "-n", wrapper, "--pull", "never", "--entrypoint", "/bin/true", image]
    try:
        completed = _run_probe(probe, timeout=60, deadline_monotonic=deadline_monotonic)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "available": False,
            "reason": f"slurm-docker-run probe failed: {exc}",
            "runtime_kind": "slurm",
            "docker": wrapper,
        }
    if completed.returncode:
        detail = (completed.stderr or completed.stdout).strip().splitlines()
        return {
            "available": False,
            "reason": detail[-1] if detail else "slurm-docker-run image probe failed",
            "runtime_kind": "slurm",
            "docker": wrapper,
        }
    return {
        "available": True,
        "reason": None,
        "runtime_kind": "slurm",
        "docker": wrapper,
    }


def build_profiler_command(
    *,
    runtime: str,
    docker,
    image,
    wheel,
    source_dir,
    source_report,
    source_run_id,
    source_sha256,
    wheel_sha256,
    task_sha256,
    tasks_root,
    output_dir,
    task,
    case_numbers,
    device,
    sampling_plan=None,
):
    if not case_numbers or len(case_numbers) > MAX_CASES or any(number <= 0 for number in case_numbers):
        raise ValueError(f"case_numbers must contain one to {MAX_CASES} positive integers")
    wheel_container_path = f"/wheel/{wheel.name}"
    tail = _profiler_container_tail(
        wheel_container_path=wheel_container_path,
        task=task,
        case_numbers=case_numbers,
        source_run_id=source_run_id,
        source_sha256=source_sha256,
        wheel_sha256=wheel_sha256,
        task_sha256=task_sha256,
    )
    sampling_args = (["--warmup-steps", str(sampling_plan["warmup"]),
                      "--active-steps", str(sampling_plan["active"])] if sampling_plan else [])
    tail += sampling_args
    driver_libs = "/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64"
    if runtime == RUNTIME_HOST:
        return [
            str(_host_profiler_launcher()),
            "--wheel",
            str(wheel.resolve()),
            "--operator",
            task.name,
            "--case-ids",
            *[str(number) for number in case_numbers],
            "--output-dir",
            str(output_dir.resolve()),
            "--task-dir",
            str(tasks_root.resolve()),
            "--device-id",
            str(device),
            "--source-run-id",
            source_run_id,
            "--source-report",
            str(source_report.resolve()),
            "--expected-wheel-sha256",
            wheel_sha256,
            "--expected-task-sha256",
            task_sha256,
            "--source-dir",
            str(source_dir.resolve()),
            "--expected-source-sha256",
            source_sha256,
        ] + sampling_args
    if runtime == RUNTIME_SLURM:
        # Cluster wrapper: no --privileged/--device/--rm/-v support.  NPU
        # devices come from the Slurm device cgroup; binds use --mount.
        # Do NOT forward the host-side ASCEND_RT_VISIBLE_DEVICES here: the
        # wrapper remaps allocated physical NPUs to container-local
        # /dev/davinci0..N-1 and derives the env itself (kernel_eval.profiler
        # is started with --device-id 0, matching the container-local view).
        command = [
            "sudo", "-n", shutil.which("slurm-docker-run"),
            "--pull", "missing",
            "--shm-size", "16g",
            "--mount", f"{wheel.resolve()}:{wheel_container_path}:ro",
            "--mount", f"{source_dir.resolve()}:/source/submission:ro",
            "--mount", f"{source_report.resolve()}:/source/final.json:ro",
            "--mount", f"{tasks_root.resolve()}:/opt/cann-bench/tasks:ro",
            "--mount", f"{output_dir.resolve()}:/reports:rw",
            "--env", f"LD_LIBRARY_PATH={driver_libs}",
        ]
    else:
        command = [
            docker,
            "run",
            "--rm",
            "--privileged",
            "--ipc=host",
            "--device",
            "/dev/davinci_manager",
            "--device",
            "/dev/devmm_svm",
            "--device",
            "/dev/hisi_hdc",
            "-v",
            "/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro",
            "-v",
            "/usr/local/dcmi:/usr/local/dcmi:ro",
            "-v",
            "/usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro",
            "-v",
            "/etc/ascend_install.info:/etc/ascend_install.info:ro",
            "-v",
            f"{wheel.resolve()}:{wheel_container_path}:ro",
            "-v",
            f"{source_dir.resolve()}:/source/submission:ro",
            "-v",
            f"{source_report.resolve()}:/source/final.json:ro",
            "-v",
            f"{tasks_root.resolve()}:/opt/cann-bench/tasks:ro",
            "-v",
            f"{output_dir.resolve()}:/reports",
            "-e",
            f"LD_LIBRARY_PATH={driver_libs}",
            "-e",
            f"ASCEND_RT_VISIBLE_DEVICES={device}",
        ]
    command += [image, *tail]
    return command


def _profiler_container_tail(
    *,
    wheel_container_path,
    task,
    case_numbers,
    source_run_id,
    source_sha256,
    wheel_sha256,
    task_sha256,
) -> list:
    return [
        "python",
        "-m",
        "kernel_eval.profiler",
        "--wheel",
        wheel_container_path,
        "--operator",
        task.name,
        "--case-ids",
        *[str(number) for number in case_numbers],
        "--output-dir",
        "/reports",
        "--task-dir",
        "/opt/cann-bench/tasks",
        "--device-id",
        "0",
        "--source-run-id",
        source_run_id,
        "--source-report",
        "/source/final.json",
        "--expected-wheel-sha256",
        wheel_sha256,
        "--expected-task-sha256",
        task_sha256,
        "--source-dir",
        "/source/submission",
        "--expected-source-sha256",
        source_sha256,
    ]


@contextmanager
def _device_lock(path: Path) -> Iterator[bool]:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+", encoding="utf-8")
    acquired = False
    try:
        try:
            import fcntl  # type: ignore

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except ImportError:  # pragma: no cover - Windows-only fallback
            import msvcrt  # type: ignore

            stream.seek(0)
            if path.stat().st_size == 0:
                stream.write("0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            acquired = True
        except (BlockingIOError, OSError):
            acquired = False
        if acquired:
            stream.seek(0)
            stream.truncate()
            stream.write(json.dumps({"pid": os.getpid(), "acquired_at": time.time()}))
            stream.flush()
        yield acquired
    finally:
        if acquired:
            try:
                try:
                    import fcntl  # type: ignore

                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                except ImportError:  # pragma: no cover - Windows-only fallback
                    import msvcrt  # type: ignore

                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        stream.close()


def device_work_lock_path(device: int | str) -> Path:
    """Shared per-device lock for NPU work started from this checkout.

    Formal evaluation, host smoke, probes and profiler collection all resolve
    the same file, so two experiments running concurrently in one checkout
    cannot touch the device at the same time.
    """
    return (Path(__file__).resolve().parents[1] / "artifacts" / "cannbench"
            / "locks" / f"cannbench-profiler-device-{device}.lock")


@contextmanager
def wait_device_lock(path: Path, timeout_seconds: float, *, interval: float = 5.0,
                     clock=time.monotonic, sleep=time.sleep) -> Iterator[bool]:
    """Hold the device lock, waiting up to ``timeout_seconds``; yield False if busy.

    Diagnostics keep the fail-fast ``_device_lock``: they are bounded and
    optional. Formal evaluation owns the authoritative verdict, so it waits
    instead of turning a short overlap into infrastructure noise.
    """
    deadline = clock() + max(0.0, float(timeout_seconds))
    while True:
        with _device_lock(Path(path)) as acquired:
            if acquired:
                yield True
                return
        remaining = deadline - clock()
        if remaining <= 0:
            yield False
            return
        sleep(min(max(float(interval), 0.01), remaining))


def _find_completed_profile(profile_root: Path, key: dict[str, Any]) -> str | None:
    runs_root = profile_root / "runs"
    if not runs_root.is_dir():
        return None
    for run_dir in sorted(runs_root.iterdir(), key=lambda path: path.name, reverse=True):
        if not run_dir.is_dir() or not RUN_ID_RE.fullmatch(run_dir.name):
            continue
        manifest = _load_json(run_dir / "adapter_manifest.json")
        if not manifest or manifest.get("status") not in ("ok", "partial"):
            continue
        if any(manifest.get(name) != value for name, value in key.items()):
            continue
        if not (run_dir / "profile_manifest.json").is_file() or not (run_dir / "profile_summary.json").is_file():
            continue
        return run_dir.name
    return None


def _validate_runtime_outputs(
    manifest: dict[str, Any],
    summary: dict[str, Any],
    *,
    source_run_id: str,
    task: CannBenchTask,
    case_ids: Sequence[int],
    source_sha256: str,
    wheel_sha256: str,
    task_sha256: str,
    sampling_plan=None,
) -> list[str]:
    errors: list[str] = []
    for label, payload in (("manifest", manifest), ("summary", summary)):
        if str(payload.get("source_run_id") or "") != source_run_id:
            errors.append(f"runtime {label} source_run_id mismatch")
        if str(payload.get("operator") or "").lower() not in {
            task.name.lower(),
            task.slug.lower(),
            task.function_name.lower(),
        }:
            errors.append(f"runtime {label} operator mismatch")
    if sampling_plan is not None and (summary.get("status") or manifest.get("status")) in {"ok", "partial"}:
        for label, payload in (("manifest", manifest), ("summary", summary)):
            provenance = payload.get("provenance") or {}
            if (provenance.get("warmup_steps"), provenance.get("active_steps")) != (sampling_plan["warmup"], sampling_plan["active"]):
                errors.append(f"runtime {label} sampling counts mismatch")
    manifest_cases = [_case_number(value) for value in manifest.get("case_ids") or []]
    if manifest_cases != list(case_ids):
        errors.append("runtime manifest case_ids mismatch")
    summary_cases = [
        _case_number(item.get("case_num") or item.get("case_id"))
        for item in summary.get("cases") or []
        if isinstance(item, dict)
    ]
    if summary_cases != list(case_ids):
        errors.append("runtime summary cases mismatch")

    runtime_status = str(summary.get("status") or manifest.get("status") or "profile_incomplete")
    if runtime_status in ("ok", "partial"):
        artifacts = manifest.get("artifacts") if isinstance(manifest.get("artifacts"), dict) else {}
        for name, expected in (
            ("wheel", wheel_sha256),
            ("source", source_sha256),
            ("task", task_sha256),
        ):
            artifact = artifacts.get(name) if isinstance(artifacts.get(name), dict) else {}
            if artifact.get("verified") is not True:
                errors.append(f"runtime {name} artifact was not verified")
            if str(artifact.get("sha256") or "") != expected:
                errors.append(f"runtime {name} artifact checksum mismatch")
            if str(artifact.get("expected_sha256") or "") != expected:
                errors.append(f"runtime {name} expected checksum mismatch")
    return errors
