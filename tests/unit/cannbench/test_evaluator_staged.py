"""Staged evaluation: bounded performance gate + partial performance evidence.

All launcher invocations are replaced by an in-process fake that writes the
same report JSONs the official harness writes, so these tests are deterministic,
device-free and do not require docker.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import yaml

from cannbench_adapter.catalog import CannBenchCatalog
from cannbench_adapter.config import HOST_RUNTIME_BACKEND, load_profile
from cannbench_adapter.evaluator import (
    build_launcher_command,
    evaluate_submission_staged,
)
from cannbench_adapter.locking import _tree_hash
from cannbench_adapter.performance_history import parse_stdout_case_timings
from cannbench_adapter.workspace import prepare_workspace

from tests.support.cannbench_adapter import (
    complete_source,
    make_locked_catalog,
    make_profile,
    make_scaffold,
)

ROOT = Path(__file__).resolve().parents[3]
OPERATOR = "Op00"
TASK_SLUG = "op_00"
# Increasing element counts: the auto gate case must be the last one.
SHAPES = [[[8, 8]], [[16, 16]], [[32, 32]], [[64, 64]]]
BASELINES = [10.0, 20.0, 40.0, 80.0]


def _rewrite_cases(lock_path: Path, case_count: int = 4) -> None:
    """Give the fixture task several public cases with realistic shapes."""
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    tasks_root = lock_path.parent / lock["tasks_dir"]
    task_dir = tasks_root / "level1" / TASK_SLUG
    cases = [
        {
            "operator": OPERATOR,
            "case_id": index,
            "input_shape": SHAPES[index - 1],
            "dtype": ["float16"],
            "attrs": {},
            "value_range": [[-1, 1]],
        }
        for index in range(1, case_count + 1)
    ]
    (task_dir / "cases.yaml").write_text(
        yaml.safe_dump({"cases": cases}), encoding="utf-8"
    )
    metadata_path = tasks_root / "metadata" / f"{lock['hardware']}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["level1"][TASK_SLUG] = {
        str(index): {"baseline_perf_us": BASELINES[index - 1], "t_hw_us": 1.0}
        for index in range(1, case_count + 1)
    }
    metadata_path.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
    lock["tasks_tree_sha256"] = _tree_hash(tasks_root)
    lock["metadata_sha256"] = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    lock["case_count"] = case_count
    lock_path.write_text(json.dumps(lock), encoding="utf-8")


class StagedFixture:
    def __init__(
        self,
        root: Path,
        *,
        gate_enabled: bool = True,
        threshold_us: float = 1_000.0,
        gate_timeout_seconds: float = 120.0,
        gate_case: int | None = None,
        warmup: int = 1,
        repeat: int = 1,
    ) -> None:
        lock_path, _ = make_locked_catalog(root / "locked", 1)
        _rewrite_cases(lock_path)
        scaffold = make_scaffold(root)
        profile = make_profile(root, scaffold.parents[1], 1)
        self.profile = replace(
            profile,
            runtime_backend=HOST_RUNTIME_BACKEND,
            performance_gate_enabled=gate_enabled,
            performance_gate_threshold_us=threshold_us,
            performance_gate_timeout_seconds=gate_timeout_seconds,
            performance_gate_warmup=warmup,
            performance_gate_repeat=repeat,
            performance_gate_case=gate_case,
        )
        self.catalog = CannBenchCatalog(lock_path, expected_count=1)
        self.workspace = root / "workspace"
        self.task = prepare_workspace(
            self.profile, self.catalog, OPERATOR, self.workspace
        )
        complete_source(self.workspace / "submission", self.task.slug)
        self.source = self.workspace / "submission"
        self.reports = root / "reports"
        self.root = root


def _completed(command, returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(command, returncode, stdout, stderr)


def _case_id(task, number: int) -> str:
    return f"{task.rel_path}_{number}"


def _perf_case(task, number: int, elapsed_us: float, baseline_us: float | None) -> dict:
    case = {
        "case_id": _case_id(task, number),
        "status": "success",
        "accuracy": {"passed": True},
        "elapsed_us": elapsed_us,
        "speedup": (baseline_us / elapsed_us) if baseline_us else 1.0,
    }
    if baseline_us is not None:
        case["baseline_perf_us"] = baseline_us
    return case


def _operator_payload(operator: str, cases: list[dict]) -> dict:
    return {
        "operator": operator,
        "compilation_error": None,
        "subprocess_failure_reason": None,
        "cases": cases,
    }


def _write_stage_report(
    report_dir: Path,
    task,
    *,
    stage: str,
    cases: list[dict],
    contains_performance: bool,
) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "result_stage": stage,
        "contains_performance": contains_performance,
        "overall_score": 50.0 if contains_performance else None,
        "total_cases": len(cases),
        "passed_cases": sum(1 for case in cases if case.get("status") == "success"),
        "failed_cases": sum(
            1 for case in cases if case.get("status") != "success"
        ),
        "operators": [_operator_payload(task.name, cases)],
    }
    path = report_dir / f"cann_{stage}_eval_fixture.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_gate_report(
    report_dir: Path,
    task,
    *,
    case_number: int,
    elapsed_us: float,
    baseline_us: float | None = None,
    stage: str = "final",
) -> Path:
    case = _perf_case(task, case_number, elapsed_us, baseline_us)
    return _write_stage_report(
        report_dir, task, stage=stage, cases=[case], contains_performance=True
    )


def _write_correctness_report(report_dir: Path, task) -> Path:
    cases = [
        {
            "case_id": _case_id(task, number),
            "status": "success",
            "accuracy": {"passed": True},
        }
        for number in range(1, task.case_count + 1)
    ]
    return _write_stage_report(
        report_dir, task, stage="correctness", cases=cases, contains_performance=False
    )


def _write_full_report(report_dir: Path, task) -> Path:
    cases = [
        _perf_case(task, number, BASELINES[number - 1] / 2.0, BASELINES[number - 1])
        for number in range(1, task.case_count + 1)
    ]
    return _write_stage_report(
        report_dir, task, stage="final", cases=cases, contains_performance=True
    )


def _write_wheel(report_dir: Path, name: str = "cann_bench-1.0.0-fixture.whl") -> Path:
    wheel_dir = report_dir / "build" / "dist"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    wheel = wheel_dir / name
    wheel.write_bytes(b"fixture-wheel-bytes")
    return wheel


def _unexpected(*_args, **_kwargs):
    raise AssertionError("this launcher invocation was not expected")


def _arg(command: list[str], flag: str) -> str | None:
    try:
        index = command.index(flag)
    except ValueError:
        return None
    return command[index + 1] if index + 1 < len(command) else None


def _handoff_dir(command: list[str]) -> Path:
    value = _arg(command, "--handoff-dir")
    assert value, "--handoff-dir must be forwarded to the split launcher"
    path = Path(value)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _wheel_bytes() -> bytes:
    return b"fixture-wheel-bytes"


def _write_compile_handoff(reports: Path, command: list[str]) -> Path:
    handoff = _handoff_dir(command)
    wheel_dir = handoff / "wheel"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    wheel = wheel_dir / "cann_bench-1.0.0-fixture.whl"
    wheel.write_bytes(_wheel_bytes())
    payload = {
        "stage": "compile",
        "returncode": 0,
        "compile_ok": True,
        "source_dir": str(reports),
        "wheel_path": str(wheel),
        "wheel_sha256": hashlib.sha256(_wheel_bytes()).hexdigest(),
    }
    (handoff / "compile.json").write_text(json.dumps(payload), encoding="utf-8")
    # Mirror the official launcher's build/dist artifact location.
    dist = reports / "build" / "dist"
    dist.mkdir(parents=True, exist_ok=True)
    (dist / wheel.name).write_bytes(_wheel_bytes())
    return wheel


def _join_handoff(command: list[str]) -> Path:
    return _handoff_dir(command)


def _write_correctness_handoff(reports: Path, command: list[str], task) -> Path:
    report = _write_correctness_report(reports, task)
    handoff = _join_handoff(command)
    payload = {
        "stage": "correctness",
        "returncode": 0,
        "correctness_report_path": str(report),
        "case_count": task.case_count,
    }
    (handoff / "correctness.json").write_text(json.dumps(payload), encoding="utf-8")
    return report


def _write_performance_handoff(
    reports: Path,
    command: list[str],
    *,
    report_path: Path,
    merged: bool,
    final_report_path: Path | None,
    case_timings: list[dict],
) -> None:
    handoff = _join_handoff(command)
    payload = {
        "stage": "performance",
        "returncode": 0,
        "merged": merged,
        "performance_report_path": str(report_path),
        "final_report_path": None if final_report_path is None else str(final_report_path),
        "case_count": len(case_timings),
        "case_timings": case_timings,
    }
    (handoff / "performance.json").write_text(json.dumps(payload), encoding="utf-8")


def _compile_handler(wheel: bool = True):
    def handler(command, reports, timeout):
        if not wheel:
            return _completed(command, returncode=1, stderr="build failed\n")
        _write_compile_handoff(reports, command)
        return _completed(command)

    return handler


def _correctness_stage_handler(task, *, with_wheel: bool = False):
    def handler(command, reports, timeout):
        _write_correctness_handoff(reports, command, task)
        if with_wheel:
            _write_wheel(reports)
        return _completed(command)

    return handler


def _gate_timings(task, case_number: int, elapsed_us: float) -> list[dict]:
    return [
        {
            "operator": task.name,
            "rel_path": task.rel_path,
            "case_id": _case_id(task, case_number),
            "case_num": case_number,
            "success": True,
            "failure_type": None,
            "elapsed_us": elapsed_us,
            "baseline_perf_us": BASELINES[case_number - 1],
            "speedup": BASELINES[case_number - 1] / elapsed_us,
        }
    ]


def _gate_handler(
    task, elapsed_us: float, *, case_number: int = 4, stage: str = "final"
):
    def handler(command, reports, timeout):
        path = _write_gate_report(
            reports, task, case_number=case_number, elapsed_us=elapsed_us, stage=stage
        )
        _write_performance_handoff(
            reports,
            command,
            report_path=path,
            merged=False,
            final_report_path=None,
            case_timings=_gate_timings(task, case_number, elapsed_us),
        )
        return _completed(command)

    return handler


def _full_performance_handler(task, *, elapsed_factor: float = 2.0):
    def handler(command, reports, timeout):
        report = _write_full_report(reports, task) if elapsed_factor == 2.0 else _write_stage_report(
            reports,
            task,
            stage="final",
            cases=[
                _perf_case(
                    task, number,
                    BASELINES[number - 1] / elapsed_factor,
                    BASELINES[number - 1],
                )
                for number in range(1, task.case_count + 1)
            ],
            contains_performance=True,
        )
        timings = [
            {
                "operator": task.name,
                "rel_path": task.rel_path,
                "case_id": _case_id(task, number),
                "case_num": number,
                "success": True,
                "failure_type": None,
                "elapsed_us": BASELINES[number - 1] / elapsed_factor,
                "baseline_perf_us": BASELINES[number - 1],
                "speedup": elapsed_factor,
            }
            for number in range(1, task.case_count + 1)
        ]
        _write_performance_handoff(
            reports,
            command,
            report_path=report,
            merged=True,
            final_report_path=report,
            case_timings=timings,
        )
        return _completed(command)

    return handler


def _incomplete_performance_handler(task, measured_cases: int = 2):
    def handler(command, reports, timeout):
        cases = [
            _perf_case(
                task, number, BASELINES[number - 1] / 2.0, BASELINES[number - 1]
            )
            for number in range(1, measured_cases + 1)
        ]
        report = _write_stage_report(
            reports, task, stage="final", cases=cases, contains_performance=True
        )
        _write_performance_handoff(
            reports,
            command,
            report_path=report,
            merged=True,
            final_report_path=report,
            case_timings=[
                {
                    "operator": task.name,
                    "rel_path": task.rel_path,
                    "case_id": _case_id(task, number),
                    "case_num": number,
                    "success": True,
                    "failure_type": None,
                    "elapsed_us": BASELINES[number - 1] / 2.0,
                    "baseline_perf_us": BASELINES[number - 1],
                    "speedup": 2.0,
                }
                for number in range(1, measured_cases + 1)
            ],
        )
        return _completed(command)

    return handler


class FakeLauncher:
    """Dispatch one launcher call to its stage stand-in."""

    def __init__(
        self,
        task,
        *,
        compile=None,
        correctness=None,
        gate=None,
        performance=None,
        full=None,
    ) -> None:
        self.task = task
        self.calls: list[dict] = []
        self.handlers = {
            "compile": compile or _unexpected,
            "correctness": correctness or _unexpected,
            "gate": gate or _unexpected,
            "performance": performance or _unexpected,
            "full": full or _unexpected,
        }

    @staticmethod
    def _kind(command: list[str]) -> str:
        stage = _arg(command, "--stage")
        if stage == "compile":
            return "compile"
        if stage == "correctness":
            return "correctness"
        if stage == "performance":
            return "gate" if "--case-id" in command else "performance"
        if "--no-perf" in command:
            return "correctness"
        if "--case-id" in command:
            return "gate"
        return "full"

    def __call__(self, command, *, cwd, env, timeout):
        reports = Path(env["REPORTS"])
        kind = self._kind(command)
        self.calls.append(
            {
                "kind": kind,
                "command": list(command),
                "reports": reports,
                "timeout": timeout,
                "device": env.get("ASCEND_RT_VISIBLE_DEVICES"),
            }
        )
        return self.handlers[kind](command, reports, timeout)

    def kinds(self) -> list[str]:
        return [call["kind"] for call in self.calls]

    def kinds_timeouts(self) -> list[float]:
        return [call["timeout"] for call in self.calls]

    def call(self, kind: str) -> dict:
        return next(call for call in self.calls if call["kind"] == kind)


@contextlib.contextmanager
def offline_evaluation(root: Path, fake: FakeLauncher):
    with mock.patch.dict(os.environ):
        os.environ.pop("ASCEND_EXP_EXPERIMENT_POLICY", None)
        with (
            mock.patch(
                "cannbench_adapter.evaluator.probe_runtime",
                return_value={"available": True, "reason": None},
            ),
            mock.patch(
                "cannbench_adapter.evaluator.run_bounded", side_effect=fake
            ),
            mock.patch(
                "cannbench_adapter.evaluator.device_work_lock_path",
                return_value=root / "device.lock",
            ),
        ):
            yield


def _load_manifest(phase_dir: Path) -> dict:
    return json.loads((phase_dir / "evaluation_manifest.json").read_text())


class PerformanceGateConfigTests(unittest.TestCase):
    def _load(self, root: Path, runtime: dict):
        config = {
            "cannbench": {
                "benchmark": {
                    "slug": "official-tasks",
                    "version": "1.1.2",
                    "expected_operators": 53,
                    "expected_cases": 1060,
                    "release_api": "https://example.invalid/api",
                    "reference_url": "https://example.invalid/ref",
                },
                "hardware": "910b2",
                "repository": "../cann-bench",
                "state_root": "cannbench_state",
                "scaffold": "examples/direct_launch_example",
                "packaging": {"max_zip_bytes": 1024},
                "runtime": {"backend": "host_staged_eval", "docker_image": "eval:1", **runtime},
            }
        }
        path = root / "experiment.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return load_profile(path)

    def test_gate_settings_parse_defaults_and_explicit_values(self):
        with self.subTest(case="disabled_safe_defaults"):
            with tempfile.TemporaryDirectory() as temp:
                profile = self._load(Path(temp), {})
            self.assertFalse(profile.performance_gate_enabled)
            self.assertEqual(profile.performance_gate_threshold_us, 1_000_000.0)
            self.assertEqual(profile.performance_gate_timeout_seconds, 120.0)
            self.assertEqual(profile.performance_gate_warmup, 1)
            self.assertEqual(profile.performance_gate_repeat, 1)
            self.assertIsNone(profile.performance_gate_case)
        with self.subTest(case="explicit_runtime_section"):
            with tempfile.TemporaryDirectory() as temp:
                profile = self._load(
                    Path(temp),
                    {
                        "performance_gate_enabled": True,
                        "performance_gate_threshold_us": 500_000,
                        "performance_gate_timeout_seconds": 30,
                        "performance_gate_warmup": 2,
                        "performance_gate_repeat": 3,
                        "performance_gate_case": 4,
                    },
                )
            self.assertTrue(profile.performance_gate_enabled)
            self.assertEqual(profile.performance_gate_threshold_us, 500_000.0)
            self.assertEqual(profile.performance_gate_timeout_seconds, 30.0)
            self.assertEqual(profile.performance_gate_warmup, 2)
            self.assertEqual(profile.performance_gate_repeat, 3)
            self.assertEqual(profile.performance_gate_case, 4)

    def test_invalid_gate_settings_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                self._load(Path(temp), {"performance_gate_threshold_us": 0})
            with self.assertRaises(ValueError):
                self._load(Path(temp), {"performance_gate_repeat": 0})
            with self.assertRaises(ValueError):
                self._load(Path(temp), {"performance_gate_case": 0})

    def test_layer_budgets_are_parsed_and_validated(self):
        with tempfile.TemporaryDirectory() as temp:
            profile = self._load(
                Path(temp),
                {
                    "evaluation_timeout_seconds": 3600,
                    "correctness_process_timeout_seconds": 300,
                    "performance_process_timeout_seconds": 900,
                    "termination_reserve_seconds": 20,
                },
            )
            self.assertEqual(profile.evaluation_timeout_seconds, 3600.0)
            self.assertEqual(profile.correctness_process_timeout_seconds, 300.0)
            self.assertEqual(profile.performance_process_timeout_seconds, 900.0)
            self.assertEqual(profile.termination_reserve_seconds, 20.0)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                self._load(Path(temp), {"correctness_process_timeout_seconds": 0})
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                self._load(Path(temp), {"performance_process_timeout_seconds": -1})
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                self._load(
                    Path(temp),
                    {
                        "evaluation_timeout_seconds": 10,
                        "termination_reserve_seconds": 20,
                    },
                )


class LauncherCommandTests(unittest.TestCase):
    def test_gate_flags_are_forwarded_to_the_public_wrapper(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 1)
            scaffold = make_scaffold(root)
            profile = replace(
                make_profile(root, scaffold.parents[1], 1),
                runtime_backend=HOST_RUNTIME_BACKEND,
            )
            task = CannBenchCatalog(lock, expected_count=1).get("Op00")
            snapshot = root / "snapshot"

            gate = build_launcher_command(
                profile, task, snapshot, case_id=4, warmup=1, repeat=1
            )
            self.assertEqual(
                gate[gate.index("--case-id"): gate.index("--case-id") + 2],
                ["--case-id", "4"],
            )
            self.assertEqual(
                gate[gate.index("--warmup"): gate.index("--warmup") + 2],
                ["--warmup", "1"],
            )
            self.assertEqual(
                gate[gate.index("--repeat"): gate.index("--repeat") + 2],
                ["--repeat", "1"],
            )
            self.assertNotIn("--no-perf", gate)

            correctness = build_launcher_command(
                profile, task, snapshot, no_perf=True
            )
            self.assertIn("--no-perf", correctness)
            self.assertNotIn("--case-id", correctness)

            plain = build_launcher_command(profile, task, snapshot)
            for flag in ("--case-id", "--warmup", "--repeat", "--no-perf"):
                self.assertNotIn(flag, plain)

    def test_per_case_timeout_flags_are_integer_seconds(self):
        # The staged harness parses these flags as int; "300.0"/"900.0" would be
        # rejected by argparse before any stage runs (caught by the real chain).
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 1)
            scaffold = make_scaffold(root)
            profile = replace(
                make_profile(root, scaffold.parents[1], 1),
                runtime_backend=HOST_RUNTIME_BACKEND,
            )
            task = CannBenchCatalog(lock, expected_count=1).get("Op00")
            command = build_launcher_command(
                profile,
                task,
                root / "snapshot",
                stage="correctness",
                correctness_timeout=300.0,
                performance_timeout=900.0,
            )
            self.assertEqual(_arg(command, "--correctness-timeout-per-case"), "300")
            self.assertEqual(_arg(command, "--performance-timeout-per-case"), "900")
            self.assertEqual(_arg(command, "--timeout-per-process"), "900")


class StagedEvaluationTests(unittest.TestCase):
    def _stage(self, fixture, fake, *, timeout_seconds=600.0):
        with offline_evaluation(fixture.root, fake):
            return evaluate_submission_staged(
                fixture.profile,
                fixture.catalog,
                OPERATOR,
                fixture.source,
                fixture.reports,
                execute=True,
                timeout_seconds=timeout_seconds,
            )

    def _success_launcher(self, fixture):
        return FakeLauncher(
            fixture.task,
            compile=_compile_handler(),
            correctness=_correctness_stage_handler(fixture.task),
            gate=_gate_handler(fixture.task, elapsed_us=500.0),
            performance=_full_performance_handler(fixture.task),
        )

    def test_split_flow_compiles_once_runs_correctness_then_gate_then_perf(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)
            fake = self._success_launcher(fixture)
            result = self._stage(fixture, fake)

            self.assertEqual(
                fake.kinds(), ["compile", "correctness", "gate", "performance"]
            )
            compile_command = fake.call("compile")["command"]
            self.assertEqual(_arg(compile_command, "--stage"), "compile")
            self.assertIn("--handoff-dir", compile_command)
            correctness_command = fake.call("correctness")["command"]
            self.assertEqual(_arg(correctness_command, "--stage"), "correctness")
            self.assertIn("--wheel", correctness_command)
            # The harness flags are int seconds; a float string is rejected by
            # argparse before any evaluation starts.
            self.assertEqual(
                _arg(correctness_command, "--correctness-timeout-per-case"), "300"
            )
            self.assertEqual(
                _arg(correctness_command, "--timeout-per-process"), "300"
            )
            gate_command = fake.call("gate")["command"]
            self.assertEqual(
                gate_command[gate_command.index("--case-id"): gate_command.index("--case-id") + 2],
                ["--case-id", "4"],
            )
            self.assertIn("--no-merge", gate_command)
            self.assertEqual(
                _arg(gate_command, "--performance-timeout-per-case"), "300"
            )
            self.assertNotIn("--no-perf", gate_command)
            performance_command = fake.call("performance")["command"]
            self.assertNotIn("--case-id", performance_command)
            self.assertEqual(
                _arg(performance_command, "--performance-timeout-per-case"), "300"
            )
            self.assertNotIn("--no-merge", performance_command)

            self.assertIs(result["final_passed"], True)
            self.assertIs(result["performance_completed"], True)
            self.assertGreater(result["score"], 0.0)
            self.assertEqual(result["measurement_attempt"], 1)
            self.assertEqual(
                [row["stage"] for row in result["evaluation_stages"]],
                ["compile", "correctness", "performance_gate", "performance"],
            )
            for row in result["evaluation_stages"]:
                for key in (
                    "attempt",
                    "configured_budget_seconds",
                    "effective_budget_seconds",
                    "started_at",
                    "finished_at",
                    "elapsed_seconds",
                    "deadline_triggered",
                    "timeout_kind",
                    "returncode",
                    "run_id",
                    "source_tree_sha256",
                    "task_sha256",
                ):
                    self.assertIn(key, row)
                self.assertFalse(row["deadline_triggered"])
            self.assertEqual(result["reuse"]["compile"], False)
            self.assertEqual(result["reuse"]["correctness"], False)
            # Each phase's manifest carries its own stage record and identity.
            for row in result["evaluation_stages"]:
                manifest = _load_manifest(Path(row["run_dir"]))
                self.assertEqual(manifest["run_kind"], row["stage"])
                self.assertEqual(manifest["stages"][0]["run_id"], row["run_id"])

    def test_second_attempt_reuses_wheel_and_correctness(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)
            first = self._success_launcher(fixture)
            self._stage(fixture, first)
            second = FakeLauncher(
                fixture.task,
                gate=_gate_handler(fixture.task, elapsed_us=500.0),
                performance=_full_performance_handler(fixture.task),
            )
            result = self._stage(fixture, second)

            # Compile and correctness are reused: the second attempt starts at
            # the gate with the verified wheel.
            self.assertEqual(second.kinds(), ["gate", "performance"])
            gate_command = second.call("gate")["command"]
            self.assertIn("--wheel", gate_command)
            self.assertEqual(result["measurement_attempt"], 2)
            self.assertEqual(result["reuse"]["compile"], True)
            self.assertEqual(result["reuse"]["correctness"], True)
            self.assertIs(result["final_passed"], True)
            self.assertEqual(len(result["evaluation_stages"]), 2)

    def test_correctness_timeout_retry_reuses_the_verified_wheel(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)

            def correctness_timeout(command, reports, timeout):
                raise subprocess.TimeoutExpired(command, timeout)

            first = FakeLauncher(
                fixture.task,
                compile=_compile_handler(),
                correctness=correctness_timeout,
            )
            failed = self._stage(fixture, first)
            self.assertEqual(failed["status"], "runtime_unavailable")
            self.assertEqual(failed["failure_kind"], "correctness_timeout")
            self.assertEqual(first.kinds(), ["compile", "correctness"])

            second = FakeLauncher(
                fixture.task,
                correctness=_correctness_stage_handler(fixture.task),
                gate=_gate_handler(fixture.task, elapsed_us=500.0),
                performance=_full_performance_handler(fixture.task),
            )
            result = self._stage(fixture, second)
            # The retry does not rebuild: one compile happened in total.
            self.assertEqual(second.kinds(), ["correctness", "gate", "performance"])
            self.assertEqual(result["reuse"]["compile"], True)
            self.assertEqual(result["reuse"]["correctness"], False)
            self.assertIs(result["final_passed"], True)

    def test_measured_slow_gate_uses_the_official_performance_stage_report(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)
            fake = FakeLauncher(
                fixture.task,
                compile=_compile_handler(),
                correctness=_correctness_stage_handler(fixture.task),
                # A --no-merge gate writes a performance-stage report, not a
                # final one; the official parser must still read it.
                gate=_gate_handler(
                    fixture.task, elapsed_us=47_619_145.52, stage="performance"
                ),
            )
            result = self._stage(fixture, fake)

            observed = result["observed_cases"]
            self.assertEqual(len(observed), 1)
            self.assertEqual(observed[0]["elapsed_us"], 47_619_145.52)
            self.assertEqual(observed[0]["measurement"], "official_perf_report")
            self.assertEqual(observed[0]["reason"], "gate_threshold")
            self.assertEqual(result["performance_status"], "extremely_slow")
            # A measured slow case is not a timeout: no fired-stage label.
            self.assertEqual(result["timeout_stage"], "")

    def test_measured_slow_gate_is_extremely_slow_with_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)
            fake = FakeLauncher(
                fixture.task,
                compile=_compile_handler(),
                correctness=_correctness_stage_handler(fixture.task),
                gate=_gate_handler(fixture.task, elapsed_us=5_000.0),
            )
            result = self._stage(fixture, fake)

            self.assertEqual(fake.kinds(), ["compile", "correctness", "gate"])
            self.assertEqual(result["status"], "correct_perf_partial")
            self.assertIs(result["correctness_passed"], True)
            self.assertEqual(result["performance_status"], "extremely_slow")
            self.assertIs(result["measurement_retryable"], False)
            self.assertIsNone(result.get("speedup_vs_official_baseline"))
            observed = result["observed_cases"]
            self.assertEqual(len(observed), 1)
            self.assertEqual(observed[0]["case_number"], 4)
            self.assertEqual(observed[0]["elapsed_us"], 5_000.0)
            self.assertEqual(observed[0]["reason"], "gate_threshold")
            self.assertIs(result["partial_evidence"]["gate_timed_out"], False)
            self.assertEqual(result["passed_cases"], 4)
            self.assertEqual(result["total_cases"], 4)
            # The measured slow case is evidence, but never a formal score.
            self.assertIsNone(result.get("overall_score"))

    def test_gate_timeout_without_timing_is_sampling_timeout(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)

            def gate(command, reports, timeout):
                raise subprocess.TimeoutExpired(command, timeout)

            fake = FakeLauncher(
                fixture.task,
                compile=_compile_handler(),
                correctness=_correctness_stage_handler(fixture.task),
                gate=gate,
            )
            result = self._stage(fixture, fake)

            self.assertEqual(fake.kinds(), ["compile", "correctness", "gate"])
            self.assertEqual(result["status"], "correct_perf_partial")
            self.assertEqual(result["performance_status"], "sampling_timeout")
            self.assertEqual(result["timeout_stage"], "performance")
            self.assertIs(result["measurement_retryable"], True)
            self.assertEqual(result["observed_cases"], [])
            self.assertIsNone(result.get("speedup_vs_official_baseline"))
            gate_record = result["evaluation_stages"][-1]
            self.assertIs(gate_record["deadline_triggered"], True)

    def test_gate_timeout_with_post_hoc_timing_is_measured_slow(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)
            stdout = (
                "[1/1] level1/op_00_4: ✅ (耗时: N/A, 加速比: N/A, float16: ✅)\n"
                "[1/1] level1/op_00_4: ✅ (耗时: 1500000.00μs, 加速比: 0.00x)\n"
            )

            def gate(command, reports, timeout):
                raise subprocess.TimeoutExpired(command, timeout, output=stdout)

            fake = FakeLauncher(
                fixture.task,
                compile=_compile_handler(),
                correctness=_correctness_stage_handler(fixture.task),
                gate=gate,
            )
            result = self._stage(fixture, fake)

            observed = result["observed_cases"]
            self.assertEqual(len(observed), 1)
            self.assertEqual(observed[0]["elapsed_us"], 1_500_000.0)
            self.assertEqual(observed[0]["measurement"], "stdout_log_posthoc")
            self.assertEqual(observed[0]["reason"], "gate_threshold")
            self.assertEqual(result["performance_status"], "extremely_slow")
            self.assertEqual(result["timeout_stage"], "performance")

    def test_gate_timeout_with_fast_post_hoc_timing_falls_through(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)
            stdout = "[1/1] level1/op_00_4: ✅ (耗时: 500.00μs, 加速比: 0.16x)\n"

            def gate(command, reports, timeout):
                raise subprocess.TimeoutExpired(command, timeout, output=stdout)

            fake = FakeLauncher(
                fixture.task,
                compile=_compile_handler(),
                correctness=_correctness_stage_handler(fixture.task),
                gate=gate,
                performance=_full_performance_handler(fixture.task),
            )
            result = self._stage(fixture, fake)

            self.assertEqual(
                fake.kinds(), ["compile", "correctness", "gate", "performance"]
            )
            self.assertIs(result["final_passed"], True)
            self.assertNotIn("performance_status", result)

    def test_full_performance_timeout_is_unknown_not_slow(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)

            def performance(command, reports, timeout):
                raise subprocess.TimeoutExpired(command, timeout)

            fake = FakeLauncher(
                fixture.task,
                compile=_compile_handler(),
                correctness=_correctness_stage_handler(fixture.task),
                gate=_gate_handler(fixture.task, elapsed_us=500.0),
                performance=performance,
            )
            result = self._stage(fixture, fake)

            self.assertEqual(result["status"], "correct_perf_partial")
            self.assertEqual(result["performance_status"], "sampling_timeout")
            self.assertIs(result["measurement_retryable"], True)
            self.assertIsNone(result.get("speedup_vs_official_baseline"))
            self.assertIsNone(result.get("overall_score"))
            self.assertEqual(result["observed_cases"], [])

    def test_incomplete_performance_coverage_never_produces_speedup(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)
            fake = FakeLauncher(
                fixture.task,
                compile=_compile_handler(),
                correctness=_correctness_stage_handler(fixture.task),
                gate=_gate_handler(fixture.task, elapsed_us=500.0),
                performance=_incomplete_performance_handler(fixture.task, measured_cases=2),
            )
            result = self._stage(fixture, fake)

            self.assertEqual(result["status"], "correct_perf_partial")
            self.assertEqual(result["performance_status"], "performance_incomplete")
            self.assertIsNone(result.get("speedup_vs_official_baseline"))
            self.assertIsNone(result.get("overall_score"))
            self.assertIs(result["measurement_retryable"], True)
            self.assertEqual(
                [row["case_number"] for row in result["observed_cases"]], [1, 2]
            )
            self.assertIs(result["final_passed"], False)

    def test_compile_stage_timeout_is_infrastructure(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)

            def compile_stage(command, reports, timeout):
                raise subprocess.TimeoutExpired(command, timeout)

            fake = FakeLauncher(fixture.task, compile=compile_stage)
            result = self._stage(fixture, fake)

            self.assertEqual(result["status"], "runtime_unavailable")
            self.assertEqual(result["failure_kind"], "compile_timeout")
            self.assertIs(result["retryable"], True)
            self.assertIs(result["measurement_retryable"], True)
            self.assertEqual(result["timeout_stage"], "compile")
            self.assertIsNone(result["correctness_passed"])
            self.assertEqual(len(result["evaluation_stages"]), 1)
            self.assertEqual(result["evaluation_stages"][0]["stage"], "compile")

    def test_correctness_stage_timeout_is_infrastructure(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)

            def correctness_stage(command, reports, timeout):
                raise subprocess.TimeoutExpired(command, timeout)

            fake = FakeLauncher(
                fixture.task,
                compile=_compile_handler(),
                correctness=correctness_stage,
            )
            result = self._stage(fixture, fake)

            self.assertEqual(result["status"], "runtime_unavailable")
            self.assertEqual(result["failure_kind"], "correctness_timeout")
            self.assertIs(result["retryable"], True)
            self.assertEqual(result["timeout_stage"], "correctness")
            self.assertIsNone(result["correctness_passed"])
            self.assertEqual(
                [row["stage"] for row in result["evaluation_stages"]],
                ["compile", "correctness"],
            )

    def test_missing_compile_handoff_is_a_compile_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)
            fake = FakeLauncher(fixture.task, compile=_compile_handler(wheel=False))
            result = self._stage(fixture, fake)

            self.assertEqual(result["status"], "official_compile_failed")
            self.assertIs(result["compile_success"], False)
            self.assertIs(result["final_passed"], False)
            self.assertIsNone(result["correctness_passed"])
            self.assertEqual(fake.kinds(), ["compile"])

    def test_correctness_scan_interfaces_undefined_symbol_is_compile_failure(self):
        from control_plane.adapters.cannbench_evidence import map_adapter_result
        from control_plane.contracts.evidence import COMPILE_ERROR

        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)
            symbol = "_ZN12_GLOBAL__N_111coordinatorEjPvS0_Ph10TopKTilingii"
            so_path = "/opt/eval/python/lib/python3.11/site-packages/cann_bench/_C.abi3.so"

            def correctness_stage(command, reports, timeout):
                return _completed(
                    command,
                    returncode=1,
                    stdout=f"[WARN] cann_bench 导入失败: {so_path}: undefined symbol: {symbol}\n",
                    stderr=(
                        "Traceback (most recent call last):\n"
                        '  File "/opt/cann-bench/src/kernel_eval/data/package_manager.py", line 620, in scan_interfaces\n'
                        "    raise ImportError(...)\n"
                        f"ImportError: 无法导入 cann_bench 模块: {so_path}: undefined symbol: {symbol}，且 torch.ops.cann_bench 中无算子\n"
                    ),
                )

            fake = FakeLauncher(
                fixture.task,
                compile=_compile_handler(),
                correctness=correctness_stage,
            )
            result = self._stage(fixture, fake)

            self.assertEqual(fake.kinds(), ["compile", "correctness"])
            self.assertEqual(result["status"], "official_compile_failed")
            self.assertIs(result["compile_success"], False)
            self.assertIs(result["performance_completed"], False)
            self.assertIs(result["final_passed"], False)
            self.assertIsNone(result["correctness_passed"])
            self.assertIn("undefined symbol", result["compilation_error"])
            self.assertIn(symbol, result["compilation_error"])

            mapped = map_adapter_result(result)
            self.assertEqual(mapped.status, COMPILE_ERROR)
            self.assertIs(mapped.infrastructure, False)
            self.assertIn("undefined symbol", mapped.message)
            self.assertIn(symbol, mapped.details["compilation_error"])

    def test_correctness_infra_crash_without_reports_stays_incomplete(self):
        from control_plane.adapters.cannbench_evidence import map_adapter_result
        from control_plane.contracts.evidence import INFRASTRUCTURE_ERROR

        for label, stderr_text in (
            ("missing_torch", "ModuleNotFoundError: No module named 'torch'\n"),
            ("device_err99999", "[ERROR] ERR99999 device init failed\n"),
            ("empty_crash", ""),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temp:
                fixture = StagedFixture(Path(temp), threshold_us=1_000.0)

                def correctness_stage(command, reports, timeout, text=stderr_text):
                    return _completed(command, returncode=1, stdout="", stderr=text)

                fake = FakeLauncher(
                    fixture.task,
                    compile=_compile_handler(),
                    correctness=correctness_stage,
                )
                result = self._stage(fixture, fake)

                self.assertEqual(fake.kinds(), ["compile", "correctness"])
                self.assertEqual(result["status"], "official_report_incomplete")
                self.assertIsNone(result["compile_success"])
                mapped = map_adapter_result(result)
                self.assertEqual(mapped.status, INFRASTRUCTURE_ERROR)
                self.assertIs(mapped.infrastructure, True)

    def test_failed_correctness_stops_before_gate_and_performance(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)

            def correctness_stage(command, reports, timeout):
                cases = [
                    {
                        "case_id": _case_id(fixture.task, number),
                        "status": "success" if number < 3 else "failed",
                        "accuracy": {"passed": number < 3},
                    }
                    for number in range(1, fixture.task.case_count + 1)
                ]
                _write_stage_report(
                    reports,
                    fixture.task,
                    stage="correctness",
                    cases=cases,
                    contains_performance=False,
                )
                return _completed(command, returncode=2)

            fake = FakeLauncher(
                fixture.task,
                compile=_compile_handler(),
                correctness=correctness_stage,
            )
            result = self._stage(fixture, fake)

            self.assertEqual(fake.kinds(), ["compile", "correctness"])
            self.assertIs(result["correctness_passed"], False)
            self.assertNotIn("performance_status", result)
            self.assertEqual(result["passed_cases"], 2)
            self.assertEqual(result["total_cases"], 4)

    def test_baseline_ratio_triggers_slow_without_absolute_threshold(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1e12)
            fake = FakeLauncher(
                fixture.task,
                compile=_compile_handler(),
                correctness=_correctness_stage_handler(fixture.task),
                gate=_gate_handler(fixture.task, elapsed_us=5_000.0),
            )
            result = self._stage(fixture, fake)

            observed = result["observed_cases"]
            self.assertEqual(observed[0]["reason"], "gate_baseline_ratio")
            # The gate report carries no baseline, so the locked metadata (case
            # 4 -> 80 us) is the baseline source.
            self.assertEqual(observed[0]["baseline_perf_us"], BASELINES[3])
            self.assertEqual(result["performance_status"], "extremely_slow")

    def test_explicit_gate_case_overrides_shape_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0, gate_case=2)
            fake = FakeLauncher(
                fixture.task,
                compile=_compile_handler(),
                correctness=_correctness_stage_handler(fixture.task),
                gate=_gate_handler(
                    fixture.task, elapsed_us=5_000.0, case_number=2
                ),
            )
            result = self._stage(fixture, fake)

            command = fake.call("gate")["command"]
            self.assertEqual(
                command[command.index("--case-id"): command.index("--case-id") + 2],
                ["--case-id", "2"],
            )
            self.assertEqual(result["partial_evidence"]["gate_case"], 2)
            self.assertEqual(result["observed_cases"][0]["case_number"], 2)

    def test_outer_budget_caps_the_gate_and_performance_timeouts(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), threshold_us=1_000.0)
            fake = self._success_launcher(fixture)
            self._stage(fixture, fake, timeout_seconds=600.0)

            for call in fake.calls:
                self.assertLessEqual(call["timeout"], 600.0)
            self.assertLessEqual(fake.call("gate")["timeout"], 120.0)
            self.assertLessEqual(
                fake.call("performance")["timeout"], 600.0
            )

    def test_inner_process_timeouts_are_forwarded_in_legacy_full_path(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), gate_enabled=False)

            def full(command, reports, timeout):
                _write_full_report(reports, fixture.task)
                _write_wheel(reports)
                return _completed(command)

            fake = FakeLauncher(fixture.task, full=full)
            with offline_evaluation(Path(temp), fake):
                result = evaluate_submission_staged(
                    fixture.profile,
                    fixture.catalog,
                    OPERATOR,
                    fixture.source,
                    fixture.reports,
                    execute=True,
                )

            self.assertEqual(fake.kinds(), ["full"])
            command = fake.call("full")["command"]
            self.assertEqual(
                _arg(command, "--correctness-timeout-per-case"), "300"
            )
            self.assertEqual(
                _arg(command, "--performance-timeout-per-case"), "300"
            )
            self.assertEqual(_arg(command, "--timeout-per-process"), "300")
            self.assertIs(result["final_passed"], True)

    def test_busy_device_during_compile_is_infrastructure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture = StagedFixture(root, threshold_us=1_000.0)

            def unexpected(*_args, **_kwargs):
                raise AssertionError("no launcher may start while the device is busy")

            @contextlib.contextmanager
            def not_acquired(*_args, **_kwargs):
                yield False

            fake = FakeLauncher(fixture.task, compile=unexpected)
            with offline_evaluation(root, fake):
                with mock.patch(
                    "cannbench_adapter.evaluator.wait_device_lock",
                    side_effect=not_acquired,
                ):
                    result = evaluate_submission_staged(
                        fixture.profile,
                        fixture.catalog,
                        OPERATOR,
                        fixture.source,
                        fixture.reports,
                        execute=True,
                        timeout_seconds=600.0,
                    )
            self.assertEqual(result["status"], "runtime_unavailable")
            self.assertEqual(result["failure_kind"], "device_busy")
            self.assertIs(result["retryable"], True)
            self.assertIsNone(result["correctness_passed"])
            self.assertEqual(fake.calls, [])

    def test_gate_disabled_keeps_the_single_evaluation_path(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = StagedFixture(Path(temp), gate_enabled=False)

            def full(command, reports, timeout):
                _write_full_report(reports, fixture.task)
                _write_wheel(reports)
                return _completed(command)

            fake = FakeLauncher(fixture.task, full=full)
            with offline_evaluation(Path(temp), fake):
                preflight = evaluate_submission_staged(
                    fixture.profile,
                    fixture.catalog,
                    OPERATOR,
                    fixture.source,
                    fixture.reports,
                    execute=False,
                )
                self.assertEqual(fake.calls, [])
                self.assertEqual(preflight["status"], "runtime_ready")

                result = evaluate_submission_staged(
                    fixture.profile,
                    fixture.catalog,
                    OPERATOR,
                    fixture.source,
                    fixture.reports,
                    execute=True,
                )

            self.assertEqual(fake.kinds(), ["full"])
            self.assertIs(result["final_passed"], True)
            self.assertNotIn("partial_evidence", result)
            self.assertEqual(len(result["evaluation_stages"]), 1)
            self.assertIs(result["evaluation_stages"][0]["deadline_triggered"], False)


class CandidateBudgetTests(unittest.TestCase):
    def test_phase_budget_draws_from_one_deadline_and_keeps_reserve(self):
        from cannbench_adapter.evaluator import _CandidateBudget

        budget = _CandidateBudget(total_seconds=100.0, reserve_seconds=15.0)
        first = budget.phase_budget(cap=60.0)
        self.assertLessEqual(first, 60.0)
        second = budget.phase_budget()
        self.assertLessEqual(second, 85.0)
        self.assertGreaterEqual(second, first - 1.0)
        self.assertFalse(budget.exhausted())

    def test_exhausted_budget_returns_zero(self):
        from cannbench_adapter.evaluator import _CandidateBudget

        budget = _CandidateBudget(total_seconds=0.01, reserve_seconds=0.01)
        self.assertEqual(budget.phase_budget(), 0.0)
        self.assertTrue(budget.exhausted())


class ReuseIdentityTests(unittest.TestCase):
    def test_identity_check_rejects_source_wheel_and_method_changes(self):
        from cannbench_adapter.evaluator import (
            REUSE_STATE_FILE,
            _load_reuse_state,
        )

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture = StagedFixture(root, threshold_us=1_000.0)
            fake = StagedEvaluationTests()
            launcher = FakeLauncher(
                fixture.task,
                compile=_compile_handler(),
                correctness=_correctness_stage_handler(fixture.task),
                gate=_gate_handler(fixture.task, elapsed_us=500.0),
                performance=_full_performance_handler(fixture.task),
            )
            fake._stage(fixture, launcher)
            state_path = fixture.reports / REUSE_STATE_FILE
            state = json.loads(state_path.read_text(encoding="utf-8"))
            task_sha = state["task_sha256"]
            good, reason = _load_reuse_state(
                fixture.reports,
                operator=OPERATOR,
                profile=fixture.profile,
                device=0,
                source_tree_sha256=state["source_tree_sha256"],
                task_sha256=task_sha,
            )
            self.assertIsNotNone(good, reason)

            changed_source, reason = _load_reuse_state(
                fixture.reports,
                operator=OPERATOR,
                profile=fixture.profile,
                device=0,
                source_tree_sha256="0" * 64,
                task_sha256=task_sha,
            )
            self.assertIsNone(changed_source)
            self.assertIn("source tree changed", reason)

            tampered = dict(state)
            tampered["performance_repeat"] = 3
            state_path.write_text(json.dumps(tampered), encoding="utf-8")
            changed_method, reason = _load_reuse_state(
                fixture.reports,
                operator=OPERATOR,
                profile=fixture.profile,
                device=0,
                source_tree_sha256=state["source_tree_sha256"],
                task_sha256=task_sha,
            )
            self.assertIsNone(changed_method)
            self.assertIn("repeat changed", reason)
            state_path.write_text(json.dumps(state), encoding="utf-8")

            changed_device, reason = _load_reuse_state(
                fixture.reports,
                operator=OPERATOR,
                profile=fixture.profile,
                device=1,
                source_tree_sha256=state["source_tree_sha256"],
                task_sha256=task_sha,
            )
            self.assertIsNone(changed_device)
            self.assertIn("device changed", reason)


class StdoutTimingParserTests(unittest.TestCase):
    def test_stdout_timing_parser_recovery_rules(self):
        with self.subTest(case="timed_lines_recovered_unfinished_ignored"):
            stdout = (
                "[1/20] level2/cummin_1: ✅ (耗时: N/A, 加速比: N/A, float16: ✅)\n"
                "[1/20] level2/cummin_1: ✅ (耗时: 576.69μs, 加速比: 0.02x, float16: ✅)\n"
                "[2/20] level2/cummin_2: ✅ (耗时: 1007668.15μs, 加速比: 0.00x, float32: ✅)\n"
                "执行耗时: 296.88s\n"
            )
            timings = parse_stdout_case_timings(stdout)
            self.assertEqual(
                {case["case_number"]: case["elapsed_us"] for case in timings.values()},
                {1: 576.69, 2: 1007668.15},
            )
            self.assertEqual(timings["level2/cummin_2"]["index"], 2)
            self.assertEqual(timings["level2/cummin_2"]["total_cases"], 20)
        with self.subTest(case="repeated_line_keeps_last_measurement"):
            stdout = (
                "[1/4] level1/op_00_1: ✅ (耗时: 100.00μs, 加速比: 1.00x)\n"
                "[1/4] level1/op_00_1: ✅ (耗时: 200.00μs, 加速比: 0.50x)\n"
            )
            timings = parse_stdout_case_timings(stdout)
            self.assertEqual(len(timings), 1)
            self.assertEqual(timings["level1/op_00_1"]["elapsed_us"], 200.0)
        with self.subTest(case="filtered_progress_without_case_id_keeps_index"):
            timings = parse_stdout_case_timings(
                "[1/1] ✅ (耗时: 1500000.00μs, 加速比: 0.00x)\n"
            )
            self.assertEqual(len(timings), 1)
            row = timings["case_1"]
            self.assertEqual(row["case_number"], 1)
            self.assertEqual(row["total_cases"], 1)
            self.assertEqual(row["elapsed_us"], 1_500_000.0)
        with self.subTest(case="lines_without_measurement_ignored"):
            stdout = (
                "[4/4] level1/op_00_4: ❌ precision mismatch\n"
                "[4/4] level1/op_00_4: ✅ (耗时: N/A, 加速比: N/A)\n"
            )
            self.assertEqual(parse_stdout_case_timings(stdout), {})


class HostLauncherForwardingTests(unittest.TestCase):
    """The bundled host wrapper must forward the phase flags it does not parse."""

    def test_phase_flags_reach_the_public_run_evaluation_script(self):
        if shutil.which("bash") is None:
            self.skipTest("bash is required to exercise the launcher wrapper")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            harness = root / "harness"
            (harness / "src" / "kernel_eval").mkdir(parents=True)
            (harness / "scripts").mkdir()
            recorded_args = root / "recorded_args.txt"
            recorder = harness / "scripts" / "run_evaluation.sh"
            recorder.write_text(
                "#!/usr/bin/env bash\n"
                'printf \'%s\\n\' "$@" > "${RECORD_FILE}"\n'
                "exit 0\n",
                encoding="utf-8",
            )
            # The wrapper imports the evaluation interpreter and bounds it with
            # `timeout`; both are stubbed so no device or CANN toolkit is needed.
            bin_dir = root / "bin"
            bin_dir.mkdir()
            for name in ("python3", "timeout"):
                stub = bin_dir / name
                stub.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                stub.chmod(0o755)
            submission = root / "submission"
            submission.mkdir()
            (submission / "build.sh").write_text("#!/bin/bash\n", encoding="utf-8")
            environment = {
                **os.environ,
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                "ASCEND_EXP_EVAL_PYTHON": str(bin_dir / "python3"),
                "ASCEND_EXP_CANN_BENCH_REPO": str(harness),
                "REPORTS": str(root / "reports"),
                "ASCEND_RT_VISIBLE_DEVICES": "0",
                "RECORD_FILE": str(recorded_args),
            }
            command = [
                "bash",
                str(ROOT / "scripts" / "host_eval_launcher.sh"),
                str(submission),
                "--staged",
                "--operator",
                "Op00",
                "--profiler-level",
                "Level1",
                "--no-perf",
                "--case-id",
                "4",
                "--warmup",
                "1",
                "--repeat",
                "1",
            ]
            completed = subprocess.run(
                command,
                cwd=str(root),
                env=environment,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            recorded = recorded_args.read_text(encoding="utf-8").splitlines()
            self.assertEqual(Path(recorded[0]).resolve(), submission.resolve())
            self.assertIn("--reports-dir", recorded)
            for flag, value in (
                ("--no-perf", None),
                ("--case-id", "4"),
                ("--warmup", "1"),
                ("--repeat", "1"),
            ):
                self.assertIn(flag, recorded)
                if value is not None:
                    self.assertEqual(recorded[recorded.index(flag) + 1], value)


if __name__ == "__main__":
    unittest.main()
