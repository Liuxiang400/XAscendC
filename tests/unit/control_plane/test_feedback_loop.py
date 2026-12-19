"""Regression gates from the September Cummin trajectory audit."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from cannbench_adapter.correctness import (
    extract_correctness_evidence,
    render_correctness_feedback,
)
from cannbench_adapter.candidate_comparison import compare_reports
from control_plane.persistence.run_store import RunStore
from control_plane.persistence.lifecycle import run_lifecycle
from tests.support.feedback_tools import _StubRunner


class FeedbackRegressionTests(unittest.TestCase):
    def test_correctness_counts_preserve_cascade_and_filtered_semantics(self):
        with self.subTest("zero pass does not count cascade as passed"):
            report = {
                "total_cases": 20,
                "passed_cases": 0,
                "failed_cases": 3,
                "operators": [
                    {
                        "cases": [
                            dict(status="failed", failure_type="compile_runtime_error")
                            for _ in range(3)
                        ]
                        + [
                            dict(status="cascade", failure_type="cascade_device")
                            for _ in range(17)
                        ]
                    }
                ],
            }
            evidence = extract_correctness_evidence(report, failed_only=True, max_cases=2)
            self.assertEqual(
                (
                    evidence["passed_cases"],
                    evidence["failed_cases"],
                    evidence["cascade_cases"],
                ),
                (0, 3, 17),
            )
            self.assertEqual(evidence["not_run_cases"], 0)

        with self.subTest("filtered cases do not change total counts"):
            evidence = extract_correctness_evidence(
                {"operators": [{"cases": [{"status": "success"}, {"status": "failed"}]}]},
                failed_only=True,
            )
            self.assertEqual(
                (
                    evidence["total_cases"],
                    evidence["passed_cases"],
                    evidence["failed_cases"],
                ),
                (2, 1, 1),
            )

    def test_skipped_indices_not_exact_match(self):
        evidence = extract_correctness_evidence(
            {
                "operators": [
                    {
                        "cases": [
                            {
                                "status": "failed",
                                "error_msg": "int64[indices]: ✅ (exact match)",
                                "accuracy": {
                                    "output_results": [
                                        {
                                            "name": "indices",
                                            "dtype": "int64",
                                            "passed": True,
                                            "error_msg": "(跳过对比)",
                                            "total_count": 0,
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                ]
            }
        )
        rendered = render_correctness_feedback(evidence)
        self.assertNotIn("exact match", rendered)
        self.assertIn("comparison skipped", rendered)

    def test_smoke_stops_on_first_init_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = _StubRunner(Path(tmp))
            runner.task = SimpleNamespace(name="Cummin", case_count=20)
            with (
                patch(
                    "cannbench_adapter.agent_feedback._smoke_case_ids",
                    return_value=[1, 11, 20],
                ),
                patch.dict(os.environ, {"ASCEND_EXP_COMPILE_LAUNCHER": "/tmp/launcher"}),
                patch(
                    "cannbench_adapter.smoke_pipeline.run_bounded",
                    return_value=subprocess.CompletedProcess(
                        [], 1, "", "aclInit, error code is 507008"
                    ),
                ) as run,
            ):
                result = runner.smoke_evaluate()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(result["status"], "infrastructure_error")
            self.assertEqual(result["not_run_case_ids"], [1, 11, 20])

    def test_explicit_cases_are_exact_and_omitted_batch_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            runner = _StubRunner(path)
            runner.workspace = path
            runner.task = SimpleNamespace(path=path, name="Cummin", case_count=20)
            (path / "cases.yaml").write_text(
                "cases:\n" + "".join(f"  - case_id: {i}\n" for i in range(1, 21))
            )
            (path / "feedback_cases.json").write_text('{"case_ids":[8,17]}')
            (path / "change_intent.json").write_text('{"case_ids":[13]}')
            self.assertEqual(runner._select_cases([19]), [19])
            self.assertEqual(runner._select_cases(None), [13, 8, 17])
            with self.assertRaises(ValueError):
                runner._select_cases([99])


class ExperimentBoundaryTests(unittest.TestCase):
    def test_every_role_keeps_the_isolation_policy(self):
        from substrate.registry import role_backend

        config = {
            "agent": {"backend": "codex"},
            "experiment": {"isolation_launcher": "/wrapper"},
        }
        # Programmer and planner are the only LLM roles; the removed profiler
        # role is not resolved by the assembly at all.
        for role in ("programmer", "planner"):
            with self.subTest(role=role):
                _, resolved = role_backend(config, role)
                self.assertEqual(resolved["experiment"], config["experiment"])


class RunFailureTests(unittest.TestCase):
    def test_enospc_retains_resume_cursor_and_releases_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(tmp)
            store.ensure_run_meta({})
            store.write_checkpoint({"event_sequence": 3})
            with self.assertRaises(OSError):
                with run_lifecycle(store):
                    raise OSError(28, "No space left on device")
            self.assertEqual(store.load_run_meta()["status"], "interrupted")
            self.assertEqual(store.load_checkpoint()["event_sequence"], 3)
            self.assertFalse((Path(tmp) / ".running.json").exists())

    def test_checkpoint_enospc_replays_committed_event_exactly_once(self):
        from tests.support.mcts_checkpoint import (
            build_mcts_controller,
            tree_digest,
            report_tuple,
        )

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = build_mcts_controller(root / "reference")
            expected = reference.run_search()
            controller = build_mcts_controller(root / "crash")
            original = controller.store.write_checkpoint

            def fail_once(payload):
                if payload["event_sequence"] == 2:
                    raise OSError(28, "injected checkpoint ENOSPC")
                original(payload)

            with patch.object(
                controller.store, "write_checkpoint", side_effect=fail_once
            ):
                with self.assertRaises(OSError):
                    controller.run_search()
            self.assertEqual(controller.store.load_run_meta()["status"], "interrupted")
            resumed = build_mcts_controller(root / "crash")
            actual = resumed.run_search()
            self.assertEqual(tree_digest(reference.tree), tree_digest(resumed.tree))
            self.assertEqual(report_tuple(expected), report_tuple(actual))


class ComparisonTests(unittest.TestCase):
    @staticmethod
    def report(a, b):
        return {
            "operators": [
                {
                    "cases": [
                        {"case_id": "13", "status": "success", "elapsed_us": a},
                        {"case_id": "4", "status": "success", "elapsed_us": b},
                    ]
                }
            ]
        }

    def test_local_win_and_global_regression_both_survive(self):
        result = compare_reports(self.report(611.75, 1315.33), self.report(56, 2613.77))
        rows = {r["case_id"]: r for r in result["cases"]}
        self.assertLess(rows["13"]["latency_ratio"], 0.1)
        self.assertTrue(rows["4"]["regression"])


class EarlySmokePromptTests(unittest.TestCase):
    def test_initial_and_debug_prompts_require_early_compact_compile_and_smoke(self):
        from control_plane.context.candidate_prompts import make_prompt_builder
        from control_plane.contracts.candidate import DEBUG, INITIAL, OPTIMIZE

        task = SimpleNamespace(function_name="cummin", slug="cummin")
        builder = make_prompt_builder(task, probe_note="Feedback tools enabled.")

        for mode in (INITIAL, DEBUG):
            with self.subTest(mode=mode):
                request = SimpleNamespace(
                    generation_mode=mode,
                    extra={},
                    parent_status="INCORRECT" if mode == DEBUG else "",
                    feedback="case 1 failed" if mode == DEBUG else "",
                    memory_excerpt="",
                )
                prompt = builder(request, "Cummin")
                self.assertIn("first 15 to 20 tool calls", prompt)
                self.assertIn("compile_check", prompt)
                self.assertIn("1 targeted `smoke_evaluate` case", prompt)
                self.assertIn("never PyTorch/ATen fallbacks or scalar stubs", prompt)
                self.assertIn("secondary fast-path specializations", prompt)
                self.assertIn("verification_checkpoint", prompt)

        opt_request = SimpleNamespace(
            generation_mode=OPTIMIZE,
            extra={},
            parent_status="SUCCESS",
            feedback="",
            memory_excerpt="",
        )
        opt_prompt = builder(opt_request, "Cummin")
        self.assertNotIn("first 15 to 20 tool calls", opt_prompt)
