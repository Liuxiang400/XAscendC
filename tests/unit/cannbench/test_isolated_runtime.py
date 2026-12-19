"""Disposable installation layers and fresh runtime boundaries."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

from tests.support.runtime_release import environment
from cannbench_adapter.isolated_runtime import (
    IsolatedRuntimeError,
    installation_layer,
    tree_stamp,
)
from tests.support.runtime_environment import audit_runtime
from cannbench_adapter.runtime_guard import guarded_command
from control_plane.adapters.cannbench_evidence import map_adapter_result
from control_plane.controllers.mcts.controller import MctsController
from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.persistence.run_store import RunStore
from tests.support.mcts_fakes.fake_programmer import FakeProgrammer
from tests.support.mcts_fakes.fake_evaluator import FakeEvaluator
from control_plane.contracts.evidence import EvaluationResult

ROOT = Path(__file__).resolve().parents[3]


class FreshRuntimeTests(unittest.TestCase):
    def test_installation_layer_obeys_shared_deadline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary = root / "base/bin/python3"
            binary.parent.mkdir(parents=True)
            binary.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(2)\n")
            binary.chmod(0o755)
            started = time.monotonic()
            with self.assertRaises(subprocess.TimeoutExpired):
                installation_layer(root / "base", root, deadline_monotonic=started + .1)
            self.assertLess(time.monotonic() - started, 1.0)
            with self.assertRaises(subprocess.TimeoutExpired):
                guarded_command(["unused"], profile=object(), writable=[],
                                deadline_monotonic=time.monotonic() - 1)

    def test_rejects_editable_external_pth_and_historical_wheel(self):
        with tempfile.TemporaryDirectory() as temp:
            root, _ = environment(temp)
            site = next(root.glob("lib/python*/site-packages"))
            audit_runtime(root)
            cases = {
                "dev.egg-link": "/old/repo",
                "external.pth": "/old/repo",
                "__editable__.pth": "import stale_finder",
                "dev.dist-info/direct_url.json": '{"dir_info":{"editable":true}}',
                "cann_bench/__init__.py": "",
            }
            for name, content in cases.items():
                with self.subTest(name=name):
                    path = site / name
                    path.parent.mkdir(exist_ok=True)
                    path.write_text(content)
                    with self.assertRaises(IsolatedRuntimeError):
                        audit_runtime(root)
                    path.unlink()
                    if path.parent != site:
                        path.parent.rmdir()

    def test_layers_never_share_installed_candidates(self):
        with tempfile.TemporaryDirectory() as temp:
            base, _ = environment(temp)
            a = installation_layer(base, temp)
            b = installation_layer(base, temp)
            target = next(a.glob("lib/python*/site-packages")) / "test_candidate.py"
            target.write_text("VALUE = 42")
            self.assertFalse(
                (next(b.glob("lib/python*/site-packages")) / target.name).exists()
            )
            self.assertFalse(
                (next(base.glob("lib/python*/site-packages")) / target.name).exists()
            )

    def test_changes_and_new_dependencies_invalidate_fingerprint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "a").write_text("one")
            before = tree_stamp(root)
            (root / "a").write_text("two")
            self.assertNotEqual(before, tree_stamp(root))
            before = tree_stamp(root)
            (root / "new.pth").write_text("/outside")
            self.assertNotEqual(before, tree_stamp(root))

    def test_stale_private_runtimes_are_removed_before_the_next_call(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            work = base / "work"
            work.mkdir()
            venv, harness = environment(base)
            policy = base / "policy.json"
            policy.write_text(
                json.dumps(
                    dict(
                        isolated=True,
                        isolation_launcher=__file__,
                        evaluation_runtime_root=str(venv),
                        evaluation_harness_root=str(harness),
                    )
                )
            )
            profile = SimpleNamespace(host_mode=True, repository=base)
            _, first = guarded_command(
                ["true"],
                profile=profile,
                writable=[work],
                environment={"ASCEND_EXP_EXPERIMENT_POLICY": str(policy)},
            )
            _, second = guarded_command(
                ["true"],
                profile=profile,
                writable=[work],
                environment={"ASCEND_EXP_EXPERIMENT_POLICY": str(policy)},
            )
            left = sorted(work.glob(".runtime-*"))
            self.assertEqual(len(left), 1)
            self.assertTrue(
                Path(second["ASCEND_EXP_EVAL_PYTHON"]).is_relative_to(left[0].resolve())
            )
            self.assertFalse(Path(first["ASCEND_EXP_EVAL_PYTHON"]).exists())

    def test_missing_report_has_no_candidate_reward(self):
        result = map_adapter_result(
            {"status": "official_report_incomplete", "final_passed": None}
        )
        self.assertTrue(result.infrastructure)
        self.assertFalse(result.details["retryable"])
        result = map_adapter_result(
            {"status": "official_compile_failed", "compile_success": False}
        )
        self.assertFalse(result.infrastructure)
        self.assertEqual(result.status, "COMPILE_ERROR")

    def test_fatal_environment_failure_interrupts_once_and_checkpoint_resumes(self):
        class Broken:
            def evaluate(self, submission):
                return EvaluationResult.infra_error(
                    "harness import failed", retryable=False
                )

        with tempfile.TemporaryDirectory() as temp:
            config = MCTSConfig(
                max_search_steps=3, candidates_per_iteration=1, max_infra_failures=5
            )
            store = RunStore(temp)
            controller = MctsController(
                config=config,
                programmer=FakeProgrammer(),
                evaluator=Broken(),
                store=store,
            )
            with self.assertRaises(IsolatedRuntimeError):
                controller.run_search()
            self.assertEqual(controller.tree.root.visits, 0)
            self.assertEqual(len(controller.tree), 1)
            self.assertEqual(store.load_run_meta()["status"], "interrupted")
            self.assertEqual(store.load_checkpoint()["infrastructure_failures"], 1)
            resumed = MctsController(
                config=config,
                programmer=FakeProgrammer(),
                evaluator=FakeEvaluator(),
                store=store,
            )
            report = resumed.run_search()
            self.assertGreater(report.total_nodes, 0)

    @unittest.skipUnless(sys.platform == "linux", "Landlock requires Linux")
    def test_reused_checkout_readable_runtime_readonly_history_denied(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            venv, harness = environment(base)
            old = harness / "reports/old.json"
            old.parent.mkdir()
            old.write_text("history")
            artifact = base / "wheel.input"
            artifact.write_text("verified artifact")
            work = base / "work"
            work.mkdir()
            policy = base / "policy.json"
            policy.write_text(
                json.dumps(
                    dict(
                        isolated=True,
                        evaluation_runtime_root=str(venv),
                        evaluation_harness_root=str(harness),
                        isolation_launcher=str(ROOT / "scripts/isolated_agent.py"),
                    )
                )
            )
            code = f"""from pathlib import Path
assert Path({str(harness / "VERSION")!r}).read_text() == '1.0'
assert Path({str(harness / "src/kernel_eval/__init__.py")!r}).read_text() == ''
assert Path({str(harness / "scripts/run_evaluation.sh")!r}).read_text() == ''
assert Path({str(artifact)!r}).read_text() == 'verified artifact'
try: Path({str(old)!r}).read_text()
except PermissionError: pass
else: raise AssertionError('history leaked')
try: Path({str(venv / "polluted")!r}).write_text('bad')
except PermissionError: pass
else: raise AssertionError('base writable')
"""
            cmd, env = guarded_command(
                [sys.executable, "-c", code],
                profile=SimpleNamespace(host_mode=True, repository=harness),
                writable=[work],
                readable=[artifact],
                environment=dict(
                    os.environ,
                    ASCEND_EXP_EXPERIMENT_POLICY=str(policy),
                    PYTHONPATH="/old/repo",
                ),
            )
            self.assertNotIn("PYTHONPATH", env)
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            (harness / "VERSION").unlink()
            with self.assertRaisesRegex(IsolatedRuntimeError, "VERSION"):
                guarded_command(
                    ["true"],
                    profile=SimpleNamespace(host_mode=True, repository=ROOT),
                    writable=[work],
                    environment=env,
                )
