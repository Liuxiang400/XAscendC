"""Integration regressions found during pre-commit review."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from tests.support.feedback_tools import _StubRunner
from cannbench_adapter.candidate_comparison import compare_reports
from cannbench_adapter.bounded_process import run_bounded
from control_plane.context.workspace import pack_submission_tree
from control_plane.services.evaluation import EvaluationService
from control_plane.experiment_policy import prepare_experiment
from control_plane.persistence.lifecycle import run_lifecycle
from control_plane.persistence.run_store import RunStore


class ReviewRegressions(unittest.TestCase):
    def test_later_launcher_failure_is_not_cached_as_wrong_kernel(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = _StubRunner(Path(temp))
            runner.task = SimpleNamespace(name="Cummin", case_count=20)
            with (
                patch(
                    "cannbench_adapter.agent_feedback._smoke_case_ids",
                    return_value=[1, 13],
                ),
                patch(
                    "cannbench_adapter.smoke_pipeline.run_bounded",
                    return_value=subprocess.CompletedProcess(
                        [], 125, "", "launcher unavailable"
                    ),
                ),
                patch.dict(
                    os.environ, {"ASCEND_EXP_COMPILE_LAUNCHER": "/launcher"}
                ),
            ):
                result = runner.smoke_evaluate()
            self.assertEqual(result["status"], "infrastructure_error")
            self.assertFalse((runner._root() / "smoke.json").exists())

    def test_missing_environment_does_not_prove_comparability(self):
        self.assertFalse(compare_reports({}, {})["environment_equal"])

    def test_missing_parent_report_preserves_official_verdict(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "submission").mkdir()
            (root / "submission/k.cpp").write_text("kernel")
            evaluator = EvaluationService(
                "Cummin", None, None, 0, root / "reports"
            )
            evaluator.raw_results["parent"] = {
                "reports": {"performance": str(root / "missing.json")}
            }
            final = root / "final.json"
            final.write_text(
                json.dumps(
                    {
                        "operators": [
                            {
                                "operator": "Cummin",
                                "cases": [
                                    {
                                        "case_id": "1",
                                        "status": "success",
                                        "accuracy": {"passed": True},
                                        "elapsed_us": 10,
                                        "baseline_perf_us": 20,
                                    }
                                ],
                            }
                        ]
                    }
                )
            )
            official = {
                "status": "evaluated",
                "compile_success": True,
                "correctness_passed": True,
                "operator": "Cummin",
                "reports": {
                    "performance": str(root / "also-missing.json"),
                    "final": str(final),
                },
            }
            submission = SimpleNamespace(
                source_sha256="a" * 64,
                source=pack_submission_tree(root),
                parent_source_sha256="parent",
            )
            with patch(
                "control_plane.services.evaluation.evaluate_submission_staged",
                return_value=official,
            ):
                result = evaluator.evaluate(submission)
            self.assertEqual(result.status, "SUCCESS")
            self.assertIn("parent_comparison_error", evaluator.raw_results["a" * 64])

    def test_manifest_and_memory_filter_share_empty_default(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(os.environ, {}, clear=False),
        ):
            config = {
                "experiment": {
                    "isolation_launcher": "/wrapper",
                    "evaluation_runtime_root": "/venv",
                    "evaluation_harness_root": "/harness",
                }
            }
            prepare_experiment(config, Path(temp))
            self.assertEqual(
                (
                    config["experiment"]["memory_ids"],
                    json.loads((Path(temp) / "experiment.json").read_text())[
                        "memory_ids"
                    ],
                ),
                ([], []),
            )

    def test_run_lock_rejects_second_owner(self):
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            with run_lifecycle(store):
                with self.assertRaises(RuntimeError):
                    with run_lifecycle(store):
                        self.fail("second owner entered")

    def test_timeout_kills_descendant_holding_stdout(self):
        if os.name == "nt":
            self.skipTest("POSIX process group regression")
        code = 'import subprocess,sys,time; subprocess.Popen([sys.executable,"-c","import time; time.sleep(30)"]);time.sleep(30)'
        with self.assertRaises(subprocess.TimeoutExpired):
            run_bounded(
                [sys.executable, "-c", code],
                cwd=Path.cwd(),
                env=os.environ,
                timeout=0.2,
            )

    @unittest.skipUnless(sys.platform == "linux", "Linux evaluator descendant cleanup")
    def test_timeout_kills_detached_session_descendant(self):
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp) / "child.pid"
            child = f'import os,time,pathlib;pathlib.Path({str(marker)!r}).write_text(str(os.getpid()));time.sleep(3);print("survived",flush=True)'
            code = f'import subprocess,sys,time;subprocess.Popen([sys.executable,"-c",{child!r}],start_new_session=True);time.sleep(20)'
            start = time.monotonic()
            with self.assertRaises(subprocess.TimeoutExpired) as caught:
                run_bounded(
                    [sys.executable, "-c", code], cwd=temp, env=os.environ, timeout=0.3
                )
            self.assertLess(time.monotonic() - start, 2)
            self.assertNotIn("survived", caught.exception.stdout or "")
            self.assertTrue(marker.exists())
            stat = Path("/proc") / marker.read_text() / "stat"
            try:
                state = stat.read_text().rsplit(")", 1)[1].split()[0]
            except (FileNotFoundError, ProcessLookupError):
                # Reaping may remove /proc/<pid>/stat even after it was opened.
                # A vanished child and an unreaped zombie both prove cleanup.
                return
            self.assertEqual(state, "Z")

    def test_isolated_runtime_uses_declared_python_not_inherited_python(self):
        from cannbench_adapter.runtime_guard import guarded_command

        with tempfile.TemporaryDirectory() as temp:
            from tests.support.runtime_release import environment

            base = Path(temp)
            venv, harness = environment(base)
            policy = base / "policy.json"
            policy.write_text(
                json.dumps(
                    {
                        "isolated": True,
                        "isolation_launcher": __file__,
                        "evaluation_runtime_root": str(venv),
                        "evaluation_harness_root": str(harness),
                    }
                )
            )
            _, env = guarded_command(
                ["true"],
                profile=SimpleNamespace(host_mode=True, repository=base),
                writable=[base / "work"],
                environment={
                    "ASCEND_EXP_EXPERIMENT_POLICY": str(policy),
                    "ASCEND_EXP_EVAL_PYTHON": "/shared/python",
                },
            )
            self.assertTrue(
                Path(env["ASCEND_EXP_EVAL_PYTHON"]).is_relative_to(
                    (base / "work").resolve()
                )
            )
            self.assertNotEqual(env["ASCEND_EXP_EVAL_PYTHON"], "/shared/python")

    def test_isolated_home_preserves_auth_without_base_config(self):
        from substrate.codex import _prepare_codex_home

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base"
            base.mkdir()
            (base / "auth.json").write_text('{"test":true}')
            session = root / "session"
            session.mkdir()
            mcp = session / "mcp.json"
            mcp.write_text("{}")
            home = _prepare_codex_home(
                {
                    "agent": {"codex_home": str(base)},
                    "experiment": {"isolation_launcher": "/wrapper"},
                },
                mcp,
            )
            self.assertEqual((home / "auth.json").read_text(), '{"test":true}')
