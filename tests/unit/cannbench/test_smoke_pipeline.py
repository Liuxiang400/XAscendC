"""Native smoke batch contracts, artifact identity and recoverable reads."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cannbench_adapter.smoke_pipeline import evaluate_batch, reusable_wheel
from cannbench_adapter.smoke_runtime import run
from cannbench_adapter.smoke_jobs import SmokeJobs
from tests.support.smoke_repair import JobRunner
from cannbench_adapter.fsutil import atomic_write_json


class NativeRunner:
    def _mark_trial_execution(self, *args):
        pass

    def _begin_trial(self, *args):
        pass

    command_timeout = 900
    device = 0

    def __init__(self, root):
        self.root = root
        self.profile = SimpleNamespace(
            repository=root, lock_path=root / "lock.json", host_mode=True
        )
        self.workspace = root / "workspace"
        (self.workspace / "submission").mkdir(parents=True)
        (self.workspace / "submission/kernel.cpp").write_text("fixed source")

    def _root(self):
        return self.root / "reports"

    def _static_result(self):
        return {
            "source_sha256": "fixed",
            "runtime": {"fingerprint": "runtime"},
            "static_validation": {"valid": True},
        }

    def _select_cases(self, requested):
        return requested

    def _snapshot(self, temp):
        shutil.copytree(self.workspace / "submission", temp / "submission")
        return temp / "submission"

    def _smoke_command(self, snapshot, script):
        return ["check", str(snapshot), str(script)]


def payload(ids):
    return {
        "result_stage": "correctness",
        "operators": [
            {
                "operator": "Cummin",
                "cases": [
                    {
                        "case_id": i,
                        "status": "success",
                        "accuracy": {"output_results": []},
                    }
                    for i in ids
                ],
            }
        ],
    }


class SmokePipelineTests(unittest.TestCase):
    def test_one_launch_for_two_exact_cases_and_reuse_case_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = NativeRunner(Path(temp))
            calls = []
            hints = []

            def launcher(command, **kwargs):
                request = json.loads(
                    (Path(command[1]) / ".smoke-request.json").read_text()
                )
                calls.append(request)
                report = Path(request["reports_dir"])
                atomic_write_json(
                    report / "cann_correctness.json", payload(request["case_ids"])
                )
                atomic_write_json(
                    report / "progress.json",
                    {
                        "phase": "complete",
                        "completed_case_ids": request["case_ids"],
                        "phase_timings": {"build_seconds": 2},
                    },
                )
                return subprocess.CompletedProcess(command, 0, "", "")

            with (
                patch(
                    "cannbench_adapter.smoke_pipeline.guarded_command",
                    side_effect=lambda c, **k: (c, {}),
                ),
                patch(
                    "cannbench_adapter.smoke_pipeline.run_bounded", side_effect=launcher
                ),
            ):
                result = evaluate_batch(runner, [1, 8], 900, hints.append)
                cached = evaluate_batch(runner, [8], 900, hints.append)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["case_ids"], [1, 8])
            self.assertEqual(result["passed_cases"], 2)
            self.assertEqual(result["phase_timings"]["build_seconds"], 2)
            self.assertTrue(cached["cached"])
            self.assertEqual(cached["case_ids"], [8])
            self.assertEqual(result["status"], "passed")

    def test_cached_job_returns_verdict_without_spawning_worker(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = JobRunner(Path(temp))
            runner.cached_smoke = lambda selected: {
                "status": "passed",
                "source_sha256": runner.source_digest,
                "case_ids": selected,
                "cases": [{"passed": True}],
                "cached": True,
            }
            jobs = SmokeJobs(runner, lambda w, d: [])
            with patch("cannbench_adapter.smoke_jobs.subprocess.Popen") as launch:
                result = jobs.start([1])
            launch.assert_not_called()
            self.assertEqual(result["status"], "passed")
            self.assertTrue(jobs.result(result["job_id"])["source_matches_current"])

    def test_timeout_retains_completed_report_and_phase_and_logs(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = NativeRunner(Path(temp))

            def launcher(command, **kwargs):
                req = json.loads((Path(command[1]) / ".smoke-request.json").read_text())
                r = Path(req["reports_dir"])
                atomic_write_json(r / "cann_correctness.json", payload([1]))
                atomic_write_json(
                    r / "progress.json",
                    {
                        "phase": "correctness",
                        "completed_case_ids": [1],
                        "active_case_id": 8,
                    },
                )
                raise subprocess.TimeoutExpired(
                    command, kwargs["timeout"], output="last phase", stderr="diagnostic"
                )

            with (
                patch(
                    "cannbench_adapter.smoke_pipeline.guarded_command",
                    side_effect=lambda c, **k: (c, {}),
                ),
                patch(
                    "cannbench_adapter.smoke_pipeline.run_bounded", side_effect=launcher
                ),
            ):
                result = evaluate_batch(runner, [1, 8], 90, None)
            self.assertEqual(result["status"], "budget_exhausted")
            self.assertEqual(result["passed_cases"], 1)
            self.assertEqual(result["not_run_case_ids"], [8])
            self.assertEqual(result["phase"], "correctness")
            self.assertNotIn("stdout_tail", result)
            self.assertEqual(
                Path(result["diagnostic_refs"]["stdout"]).read_text(), "last phase"
            )
            self.assertEqual(
                Path(result["diagnostic_refs"]["stderr"]).read_text(), "diagnostic"
            )

    def test_wheel_requires_exact_source_runtime_and_content(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = NativeRunner(Path(temp))
            r = runner._root()
            r.mkdir()
            wheel = r / "candidate.whl"
            wheel.write_bytes(b"built artifact")
            record = {
                **runner._static_result(),
                "status": "built",
                "wheel": str(wheel),
                "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
            }
            atomic_write_json(r / "smoke-build.json", record)
            self.assertEqual(reusable_wheel(runner, runner._static_result()), wheel)
            wheel.write_bytes(b"changed")
            self.assertIsNone(reusable_wheel(runner, runner._static_result()))
            record["source_sha256"] = "older"
            atomic_write_json(r / "smoke-build.json", record)
            self.assertIsNone(reusable_wheel(runner, runner._static_result()))

    def test_existing_unreadable_job_is_not_unknown_and_keeps_partial(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runner = JobRunner(root)
            jobs = SmokeJobs(runner, lambda w, d: [])
            jid = "a" * 32
            directory = jobs.root / jid
            directory.mkdir(parents=True)
            atomic_write_json(
                directory / "request.json",
                {"job_id": jid, "source_sha256": runner.source_digest},
            )
            atomic_write_json(directory / "owner.json", {"pid": os.getpid()})
            (directory / "result.json").write_text("broken json")
            jobs.last_results[jid] = {"job_id": jid, "cases": [{"passed": True}]}
            result = jobs.result(jid)
            self.assertEqual(result["status"], "running")
            self.assertEqual(result["cases"], [{"passed": True}])
            self.assertIn("JSONDecodeError", result["result_read_error"])
            self.assertTrue((directory / "read-errors.jsonl").exists())
            self.assertEqual(jobs.active()["status"], "running")
            with patch("cannbench_adapter.smoke_jobs.subprocess.Popen") as launch:
                reused = jobs.start([1])
            launch.assert_not_called()
            self.assertEqual(reused["job_id"], jid)
            self.assertEqual(jobs.result("b" * 32)["status"], "invalid_request")


class RuntimeBatchTests(unittest.TestCase):
    def fake_harness(self, source, report):
        calls = {"build": 0, "install": 0, "cases": [], "evaluate_calls": 0}
        parser = argparse.ArgumentParser()
        for name in (
            "task-dir",
            "operator",
            "source-dir",
            "device-id",
            "reports-dir",
            "processes-per-card",
            "eval-seed",
        ):
            parser.add_argument("--" + name)
        parser.add_argument("--no-perf", action="store_true")
        parser.add_argument("--no-iterative-compile", action="store_true")

        def build(args, root):
            calls["build"] += 1
            (source / "dist").mkdir(exist_ok=True)
            (source / "dist/candidate.whl").write_bytes(b"wheel")
            return 0

        def install(args, cfg):
            calls["install"] += 1
            return ["Cummin"]

        def evaluate(args, cfg, cases, **kwargs):
            calls["evaluate_calls"] += 1
            calls["cases"] += cases
            return cases

        def save(args, cfg, results, **kwargs):
            atomic_write_json(report / "cann_correctness.json", payload(results))

        h = SimpleNamespace(
            create_parser=lambda: parser,
            get_project_root=lambda: str(source),
            _compile=build,
            _make_config=lambda *a, **k: None,
            _install_or_scan=install,
            _operator_rel_paths=lambda *a, **k: [],
            _load_cases=lambda *a, **k: [1, 8, 20],
            _case_num=lambda c: c,
            _evaluate_cases=evaluate,
            _save_report=save,
        )
        return h, calls

    def test_build_install_once_and_only_requested_cases(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "submission"
            source.mkdir()
            report = Path(temp) / "reports"
            report.mkdir()
            atomic_write_json(
                source / ".smoke-request.json",
                {
                    "case_ids": [8, 1],
                    "task_dir": str(source),
                    "device": "0",
                    "reports_dir": str(report),
                },
            )
            h, calls = self.fake_harness(source, report)
            torch = SimpleNamespace(
                npu=SimpleNamespace(
                    set_device=lambda i: None, synchronize=lambda: None
                ),
                empty=lambda *a, **k: None,
            )
            modules = {
                "kernel_eval": SimpleNamespace(staged_eval=h),
                "kernel_eval.utils.path_resolver": SimpleNamespace(
                    resolve_task_dir=lambda *a: (str(source), "")
                ),
                "torch": torch,
                "torch_npu": SimpleNamespace(),
            }
            with patch.dict("sys.modules", modules):
                self.assertEqual(run(source, "Cummin"), 0)
            self.assertEqual(calls, {"build": 1, "install": 1, "cases": [8, 1],
                                     "evaluate_calls": 1})
            state = json.loads((report / "progress.json").read_text())
            self.assertEqual(state["completed_case_ids"], [8, 1])
            self.assertEqual(state["phase"], "complete")
            self.assertTrue((report / "build/candidate.whl").exists())


class RecoveredCodexTurnTests(unittest.TestCase):
    def test_terminal_event_controls_reconnect_and_final_failure(self):
        from substrate.trace import parse_codex_stream

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.jsonl"
            recover = [
                {"type": "error", "message": "Reconnecting... timeout"},
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "SUMMARY: implemented"},
                },
                {
                    "type": "turn.completed",
                    "usage": {"input_tokens": 1, "output_tokens": 2},
                },
            ]
            path.write_text("\n".join(json.dumps(x) for x in recover))
            result = parse_codex_stream(path)
            self.assertFalse(result["claude_is_error"])
            self.assertEqual(result["terminal_reason"], "completed")
            self.assertNotIn("Reconnecting", result["claude_result"])
            self.assertIn("SUMMARY:", result["claude_result"])
            for events in (
                recover
                + [
                    {
                        "type": "turn.failed",
                        "error": {"message": "final failure", "status": 503},
                    }
                ],
                recover[:1],
            ):
                path.write_text("\n".join(json.dumps(x) for x in events))
                result = parse_codex_stream(path)
                self.assertTrue(result["claude_is_error"])
                self.assertEqual(result["terminal_reason"], "api_error")


class WholeJobBudgetTests(unittest.TestCase):
    def test_budget_interrupts_preparation_or_blocked_launcher_and_reaps_children(self):
        import sys

        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            atomic_write_json(
                directory / "request.json",
                {
                    "job_id": "c" * 32,
                    "source_sha256": "fixed",
                    "service_pid": os.getpid(),
                    "case_ids": [1],
                    "timeout_seconds": 0.3,
                },
            )
            atomic_write_json(
                directory / "result.json", {"status": "running", "cases": []}
            )
            code = """import os,sys,time,pathlib
from cannbench_adapter.smoke_jobs import run_smoke_job
from cannbench_adapter.bounded_process import run_bounded
class Runner:
 command_timeout=300
 source_digest='fixed'
 def smoke_evaluate(self,*args,**kwargs):
  directory=pathlib.Path(sys.argv[1])
  code='import os,time,pathlib; pathlib.Path('+repr(str(directory/'child.pid'))+').write_text(str(os.getpid()));time.sleep(100)'
  run_bounded([sys.executable,'-c',code],cwd=directory,env=os.environ.copy(),timeout=300)
run_smoke_job(Runner(),sys.argv[1])
"""
            process = subprocess.run(
                [sys.executable, "-c", code, str(directory)],
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            result = json.loads((directory / "result.json").read_text())
            self.assertEqual(result["status"], "budget_exhausted")
            self.assertEqual(result["not_run_case_ids"], [1])
            self.assertLess(result["elapsed_seconds"], 2)
            if (directory / "child.pid").exists():
                with self.assertRaises(ProcessLookupError):
                    os.kill(int((directory / "child.pid").read_text()), 0)


class WheelImportPathTests(unittest.TestCase):
    def test_source_stub_cannot_shadow_installed_wheel_or_child_cwd(self):
        import sys
        from cannbench_adapter.smoke_runtime import prepare_import_path

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            report = root / "reports"
            report.mkdir()
            original = Path.cwd()
            try:
                with patch.object(
                    sys, "path", [str(source), "", str(root / "site-packages")]
                ):
                    prepare_import_path(source, report)
                    self.assertEqual(sys.path, [str(root / "site-packages")])
                    self.assertEqual(Path.cwd(), report.resolve())
            finally:
                os.chdir(original)
