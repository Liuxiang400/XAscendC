"""Cheap, bounded agent-facing feedback tools for CANN Bench.

These tools are advisory. The controller's full official evaluation remains
the only source of search reward and final correctness/performance verdicts.
The runner is deliberately independent of the search-memory subsystem.
"""

from __future__ import annotations

from .fsutil import (
    read_json as _read_json,
    write_json as _write_json,
)

import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

from .catalog import CannBenchCatalog, CannBenchTask, yaml
from .config import CannBenchProfile, resolve_launcher
from .compile_check import RESULT_PREFIX
from .feedback_summary import error_lines
from .packaging import source_hash, validate_source
from .runtime_identity import runtime_identity
from .runtime_guard import guarded_command
from .isolated_runtime import IsolatedRuntimeError
from .bounded_process import run_bounded
from .feedback_limits import DEFAULT_SMOKE_CASES, MAX_SMOKE_CASES
from .probe import (
    BUDGET_FILE,
    LAUNCH_ERROR_CODES,
    PROBE_SCRIPT,
    provision_probe_channel,
)


FEEDBACK_SCHEMA_VERSION = 11
COMPILE_CHECK_VERSION = 3
DEFAULT_COMMAND_TIMEOUT = 900


def _tail(value: str, cap: int = 8000) -> str:
    return str(value or "")[-cap:]


def _compile_result_marker(stdout: str, stderr: str) -> dict[str, Any] | None:
    for stream in (stdout, stderr):
        for line in reversed(str(stream or "").splitlines()):
            if not line.startswith(RESULT_PREFIX):
                continue
            try:
                payload = json.loads(line[len(RESULT_PREFIX) :])
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                return payload
    return None


def _budget_cap(path: Path) -> int:
    """The max_total recorded in a probe budget file, 0 when there is none."""
    payload = _read_json(path) or {}
    try:
        return max(0, int(payload.get("max_total")))
    except (TypeError, ValueError):
        return 0


def _smoke_case_ids(task: CannBenchTask, limit: int = DEFAULT_SMOKE_CASES) -> list[int]:
    """Select deterministic public edge cases without exposing golden values."""
    if yaml is None:
        return list(range(min(limit, task.case_count)))
    payload = yaml.safe_load((task.path / "cases.yaml").read_text(encoding="utf-8"))
    cases = payload.get("cases") if isinstance(payload, dict) else payload
    ids = []
    for case in cases or []:
        if not isinstance(case, Mapping):
            continue
        try:
            ids.append(int(case.get("case_id")))
        except (TypeError, ValueError):
            continue
    if not ids:
        return list(range(min(limit, task.case_count)))
    positions = [0, len(ids) // 2, len(ids) - 1]
    selected: list[int] = []
    for position in positions:
        if len(selected) >= limit:
            break
        value = ids[position]
        if value not in selected:
            selected.append(value)
    return selected


def sanitize_smoke_result(value):
    if isinstance(value, dict):
        return {k: sanitize_smoke_result(v) for k, v in value.items()
                if k not in {"accuracy", "stdout_tail", "stderr_tail", "stdout", "stderr"}}
    if isinstance(value, list):
        return [sanitize_smoke_result(v) for v in value]
    return value


class AgentFeedbackRunner:
    """Run bounded checks against one fixed candidate workspace."""

    def __init__(
        self,
        *,
        profile: CannBenchProfile,
        catalog: CannBenchCatalog,
        operator: str,
        workspace: Path,
        report_root: Path,
        device: int | str = 0,
        command_timeout: int = DEFAULT_COMMAND_TIMEOUT,
        probe_timeout: int = 300,
    ) -> None:
        self.profile = profile
        self.catalog = catalog
        self.task = catalog.get(operator)
        self.workspace = Path(workspace).resolve()
        self.submission = self.workspace / "submission"
        self.report_root = Path(report_root).resolve()
        self.device = device
        self.command_timeout = max(30, int(command_timeout))
        self.probe_timeout = max(10, min(int(probe_timeout), 600))

    @property
    def source_digest(self) -> str:
        return source_hash(self.submission)

    def _root(self) -> Path:
        return self.report_root / "agent_feedback" / self.source_digest[:16]

    def _static_result(self) -> dict[str, Any]:
        validation = validate_source(self.submission, self.task)
        return {
            "schema_version": FEEDBACK_SCHEMA_VERSION,
            "compile_check_version": COMPILE_CHECK_VERSION,
            "operator": self.task.name,
            "source_sha256": self.source_digest,
            "static_validation": validation,
            "runtime": runtime_identity(self.profile, self.device),
        }

    def _snapshot(self, directory: Path) -> Path:
        snapshot = directory / "submission"
        shutil.copytree(self.submission, snapshot)
        return snapshot

    def _compile_command(self, snapshot: Path, check_script: Path) -> list[str]:
        operator = str(
            getattr(self.task, "function_name", "")
            or getattr(self.task, "name", "")
        )
        return self._check_command(snapshot, check_script, operator, "--compile")

    def _smoke_command(self, snapshot: Path, script: Path, reports: Path | None = None) -> list[str]:
        # The official case loader filters by catalog name, not Python function.
        return self._check_command(
            snapshot, script, self.task.name, "--smoke", reports=reports
        )

    def _check_command(
        self, snapshot: Path, check_script: Path, operator: str, mode: str,
        reports: Path | None = None,
    ) -> list[str]:
        script_name = shlex.quote(Path(check_script).name)
        operator_arg = shlex.quote(operator)
        if self.profile.host_mode:
            return [
                "bash",
                resolve_launcher(self.profile),
                mode,
                str(snapshot),
                str(check_script),
                operator,
            ]
        configured = os.environ.get("ASCEND_EXP_COMPILE_LAUNCHER", "")
        launcher = shlex.split(configured) if configured else [
            "sudo",
            "-n",
            "slurm-docker-run",
        ]
        # The image entrypoint prepends the CANN toolkit libs torch_npu needs; its
        # escape hatch only matches a bare "bash", so an absolute path would be
        # treated as the submission source directory instead.
        command = launcher + [
            "--pull",
            "missing",
            "--shm-size",
            "8g",
            "--mount",
            f"{snapshot}:/submission:rw",
        ]
        if reports is not None:
            command += ["--mount", f"{reports}:/reports:rw"]
        return command + [
            "--env",
            "LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64",
            self.profile.docker_image,
            "bash",
            "-c",
            f"python3 -u /submission/{script_name} --submission /submission --operator {operator_arg}",
        ]

    def _begin_trial(self, snapshot, tool, request, expected_tree=None):
        recorder = getattr(self, "trial_recorder", None)
        if recorder is not None:
            request = {**request, **getattr(self, "_trial_job_ref", {}),
                       "tool_contract": {"feedback_schema_version": FEEDBACK_SCHEMA_VERSION,
                                         "compile_check_version": COMPILE_CHECK_VERSION},
                       "agent_claim": _read_json(self.workspace / "change_intent.json") or {},
                       "agent_claim_is_observation": False}
            recorder.begin(snapshot, tool, request, runtime_identity(self.profile, self.device), expected_tree)

    def _mark_trial_execution(self, command):
        recorder = getattr(self, "trial_recorder", None)
        if recorder is not None:
            recorder.launch(command)

    def _trial_call(self, function, *args, **kwargs):
        recorder = getattr(self, "trial_recorder", None)
        try:
            result = function(*args, **kwargs)
        except BaseException as exc:
            if recorder is not None:
                category = {"SmokeBudgetExpired": "budget_exhausted", "SmokeCancelled": "cancelled"}.get(type(exc).__name__, "interrupted")
                self._trial_last = recorder.finish({"status": category, "error": f"{type(exc).__name__}: {exc}"})
            raise
        if result.get("tool") == "smoke_evaluate":
            result = sanitize_smoke_result(result)
        return recorder.finish(result) if recorder is not None else result

    def compile_check(self):
        result = self._trial_call(self._compile_check)
        if result.get("trial_id") and result.get("status") in {"passed", "compile_error"}:
            _write_json(self._root() / "compile.json", result)
        return result

    def _compile_check(self) -> dict[str, Any]:
        """Build, install, import and register the current candidate wheel."""
        base = self._static_result()
        if not base["static_validation"].get("valid"):
            return {
                **base,
                "tool": "compile_check",
                "status": "static_invalid",
                "phase": "static_validation",
            }
        cache = self._root() / "compile.json"
        cached = _read_json(cache)
        if (
            cached is not None
            and cached.get("schema_version") == FEEDBACK_SCHEMA_VERSION
            and cached.get("compile_check_version") == COMPILE_CHECK_VERSION
            and cached.get("source_sha256") == self.source_digest
            and cached.get("runtime") == base.get("runtime")
            and cached.get("status") not in {"timeout", "infrastructure_error", "no_evidence"}
        ):
            cached["cached"] = True
            return cached

        started = time.time()
        log_path = self._root() / "compile.log"
        try:
            with tempfile.TemporaryDirectory(prefix="cannbench-compile-") as temp:
                snapshot = self._snapshot(Path(temp))
                self._begin_trial(snapshot, "compile_check", {}, base["source_sha256"])
                check_script = snapshot / ".cannbench_compile_check.py"
                check_script.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(
                    Path(__file__).with_name("compile_check.py"),
                    check_script,
                )
                command = self._compile_command(snapshot, check_script)
                command, environment = guarded_command(command, profile=self.profile, writable=[Path(temp), self._root()],
                                                       environment={**os.environ, "ASCEND_RT_VISIBLE_DEVICES": str(self.device),
                             "ASCEND_EXP_EVAL_LAUNCHER": resolve_launcher(self.profile)})
                self._mark_trial_execution(command)
                process = run_bounded(
                    command,
                    cwd=self.profile.repository,
                    env=environment,
                    timeout=self.command_timeout,
                )
                # Preserve the checked wheel before the disposable snapshot disappears.
                built = _compile_result_marker(process.stdout, process.stderr) or {}
                wheel = Path(built.get("wheel") or "")
                if built.get("status") == "passed" and wheel.is_file():
                    artifact = self._root() / "build" / wheel.name
                    artifact.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(wheel, artifact)
                    built["wheel"] = str(artifact)
                    process.stdout += "\n" + RESULT_PREFIX + json.dumps(built)

        except subprocess.TimeoutExpired as exc:
            result = {
                **base,
                "tool": "compile_check",
                "status": "timeout",
                "compile_check_version": COMPILE_CHECK_VERSION,
                "phase": "unknown",
                "elapsed_seconds": time.time() - started,
                "stdout_tail": _tail(exc.stdout or ""),
                "stderr_tail": _tail(exc.stderr or ""),
            }
            _write_json(cache, result)
            return result
        except (OSError, ValueError, IsolatedRuntimeError) as exc:
            return {
                **base,
                "tool": "compile_check",
                "status": "infrastructure_error",
                "error": f"compile launcher failed: {exc}",
                "exception_chain": traceback.format_exc(),
                "compile_check_version": COMPILE_CHECK_VERSION,
                "phase": "launch",
            }

        combined = "\n".join((process.stdout or "", process.stderr or ""))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(combined, encoding="utf-8", errors="replace")
        marker = _compile_result_marker(process.stdout, process.stderr)
        launch_failure = process.returncode in LAUNCH_ERROR_CODES and marker is None
        marker_status = str((marker or {}).get("status") or "")
        if marker is not None and marker_status == "passed" and process.returncode == 0:
            status = "passed"
        elif marker is not None:
            status = "compile_error"
        elif launch_failure:
            status = "infrastructure_error"
        elif process.returncode == 0:
            status = "infrastructure_error"
        else:
            # A non-launch failure without a marker is retained as a build
            # failure for compatibility with old wrappers; the new shared
            # checker always emits a phase marker.
            status = "compile_error"
        phase = str((marker or {}).get("phase") or ("launch" if launch_failure else "build"))
        primary_errors = error_lines(combined)
        result = {
            **base,
            "tool": "compile_check",
            "compile_check_version": COMPILE_CHECK_VERSION,
            "status": status,
            "phase": phase,
            **({"primary_errors": primary_errors,
                "primary_errors_note": (
                    "Real compiler/loader diagnostics, listed before the raw tail. "
                    "A trailing `ERR99999 UNKNOWN application exception` is build-wrapper "
                    "noise emitted after these lines; read `primary_errors` first."
                )} if primary_errors else {}),
            "returncode": process.returncode,
            "elapsed_seconds": time.time() - started,
            "log_path": str(log_path),
            "diagnostic_tail": _tail(combined, 24000),
            "stdout_tail": _tail(process.stdout, 12000),
            "stderr_tail": _tail(process.stderr, 12000),
            "command": command,
            "cached": False,
        }
        if marker is not None:
            for key in (
                "error",
                "exception_chain",
                "wheel",
                "wheel_sha256",
                "package_path",
                "extension_path",
                "operator",
                "python_entry",
                "torch_registration",
            ):
                if marker.get(key) is not None:
                    result[key] = marker[key]
        if launch_failure:
            # A launcher-contract failure says nothing about the candidate, and
            # caching it would keep replaying a false verdict for this source.
            result["error"] = (
                f"container launch failed (rc={process.returncode}); "
                "not cached -- retry after the runtime is fixed"
            )
            return result
        if status == "infrastructure_error":
            result["error"] = (
                result.get("error")
                or "compile checker produced no result marker; "
                "not cached because the check contract was not executed"
            )
            return result
        _write_json(cache, result)
        return result

    def _runtime_preflight(self, timeout=180):
        environment = os.environ.copy()
        environment["ASCEND_RT_VISIBLE_DEVICES"] = str(self.device)
        try:
            with tempfile.TemporaryDirectory(prefix="feedback-preflight-") as temp:
                command, environment = guarded_command(
                    ["bash", resolve_launcher(self.profile), "--preflight"],
                    profile=self.profile, writable=[Path(temp)], environment=environment,
                )
                result = run_bounded(command, cwd=self.profile.repository,
                                     env=environment, timeout=timeout)
            return {"status": "ready" if result.returncode == 0 else "failed",
                    "returncode": result.returncode, "diagnostics": _tail(result.stderr or result.stdout)}
        except (IsolatedRuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
            return {"status": "failed", "diagnostics": str(exc)}

    def case_plan(self):
        intent = _read_json(self.workspace / "change_intent.json") or {}
        regressions = _read_json(self.workspace / "feedback_cases.json") or {}
        return {"target_case_ids": intent.get("case_ids") or [],
                "regression_case_ids": regressions.get("case_ids") or [],
                "default_case_ids": _smoke_case_ids(self.task)}

    def _select_cases(self, requested):
        plan = self.case_plan()
        # Explicit requests are exact. Hints never enlarge a requested batch.
        selected = (list(requested) if requested is not None else
                    list(dict.fromkeys(plan["target_case_ids"] + plan["regression_case_ids"]
                                       + plan["default_case_ids"]))[:DEFAULT_SMOKE_CASES])
        if not selected or len(selected) > MAX_SMOKE_CASES:
            raise ValueError(f"request 1 to {MAX_SMOKE_CASES} cases per smoke batch")
        if len(set(selected)) != len(selected):
            raise ValueError("case_ids must be unique")
        if requested is not None or plan["target_case_ids"] or plan["regression_case_ids"]:
            if yaml is None:
                raise ValueError("PyYAML is required to validate requested case IDs")
            payload = yaml.safe_load((self.task.path / "cases.yaml").read_text())
            rows = payload.get("cases", []) if isinstance(payload, dict) else payload
            allowed = {int(r["case_id"]) for r in rows}
            if any(type(i) is not int or i not in allowed for i in selected):
                raise ValueError("case_ids must reference public task cases")
        return selected

    def cached_smoke(self, selected):
        if not self.profile.host_mode:
            return None
        paths = [self._root() / 'smoke-cases' / f'{i}.json' for i in selected]
        if not all(p.is_file() for p in paths):
            return None
        from .smoke_pipeline import cached_cases, finish
        started = time.monotonic()
        base = self._static_result()
        cases = cached_cases(self, selected, base)
        if cases is not None:
            return finish(base, selected, cases, selected, 'complete', started, cached=True)
        return None

    def smoke_evaluate(self, case_ids=None, *, total_timeout=None, progress=None):
        def publish(value):
            value = sanitize_smoke_result(value)
            recorder = getattr(self, "trial_recorder", None)
            if recorder is not None:
                recorder.observe(value)
            if progress:
                progress(value)
        result = self._trial_call(self._smoke_evaluate, case_ids, total_timeout=total_timeout, progress=publish)
        if result.get("trial_id") and result.get("status") in {"passed", "failed"}:
            _write_json(self._root() / "smoke.json", result)
        return sanitize_smoke_result(result)

    def _smoke_evaluate(self, case_ids: list[int] | None = None, *,
                       total_timeout: float | None = None, progress=None) -> dict[str, Any]:
        """Run the selected cases in one official eval-child, host or container."""
        from .smoke_pipeline import evaluate_batch
        if self.profile.host_mode:
            from .profiler_transport import _device_lock, device_work_lock_path
            lock = device_work_lock_path(self.device)
            with _device_lock(lock) as acquired:
                if not acquired:
                    return {**self._static_result(), "tool": "smoke_evaluate",
                            "status": "infrastructure_error", "failure_kind": "device_busy",
                            "error": "diagnostic/probe device work is still running", "cases": []}
                return evaluate_batch(self, case_ids, total_timeout, progress)
        return evaluate_batch(self, case_ids, total_timeout, progress)

    def _probe_script(self) -> Path | None:
        """Path to a runnable ``run_probe.sh``, re-rendering a stale one.

        The generated script used to embed the whole docker command, so a
        workspace provisioned by a controller that predates a launcher fix
        keeps the broken launch for the rest of the run -- this process is
        fresh per candidate and must not execute code the controller froze.
        Every input the current stub needs is derivable from this runner, so
        a render without the ``--launch`` delegation is replaced, not run.
        """
        script = self.workspace / PROBE_SCRIPT
        try:
            rendered = script.read_text(encoding="utf-8")
        except OSError:
            return None
        if "--launch" in rendered:
            return script
        run_budget = self.report_root.parent / BUDGET_FILE
        session_budget = self.workspace / BUDGET_FILE
        if not run_budget.is_file() or not session_budget.is_file():
            return script  # not provisioned the way this runner expects
        run_cap = _budget_cap(run_budget)
        session_cap = _budget_cap(session_budget)
        provision_probe_channel(
            self.workspace,
            image=self.profile.docker_image,
            repo_root=Path(__file__).resolve().parents[1],
            budget_path=run_budget,
            session_budget_path=session_budget,
            max_total=run_cap,
            max_per_session=session_cap,
        )
        return script

    def probe_perf(self, *, case_ids=None, warmup=3, repeat=5) -> dict[str, Any]:
        """Fixed-input advisory measurement; only optimize workspaces allow it."""
        script = self._probe_script()
        if script is None or not script.is_file():
            return {"tool": "probe_perf", "status": "unavailable",
                    "error": "probe_perf is only provisioned for optimize candidates"}
        from .structured_probe import run_probe
        return self._trial_call(run_probe, self, case_ids, self.probe_timeout, warmup, repeat)


__all__ = ["AgentFeedbackRunner", "FEEDBACK_SCHEMA_VERSION"]
