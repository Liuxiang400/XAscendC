"""Kernel-bench entrypoints preserve one deadline and bind child results."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from kernelbench_eval import controller, run_batch
from kernelbench_eval.task_budget import load_task_budget, read_budget_state, write_budget_state

REPO = Path(__file__).resolve().parents[2]


class KernelBenchBudgetStateTests(unittest.TestCase):
    def test_state_roundtrip_preserves_deadline_and_rejects_other_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("kernelbench_eval.task_budget.time.time", return_value=100.0):
                path, original = load_task_budget(root, "c", "op", "r1", 10)
            with patch("kernelbench_eval.task_budget.time.time", return_value=200.0):
                _, resumed = load_task_budget(root, "c", "op", "r1", 10, expected_deadline=110)
                _, fresh = load_task_budget(root, "c", "op", "r2", 10)
            self.assertEqual(resumed["deadline_unix"], original["deadline_unix"])
            self.assertEqual(fresh["deadline_unix"], 210)
            with self.assertRaisesRegex(ValueError, "cannot change"):
                load_task_budget(root, "c", "op", "r1", 20)
            with self.assertRaisesRegex(RuntimeError, "identity differs"):
                read_budget_state(path, {"condition": "different"})

    def test_missing_or_stale_result_keeps_budget_after_real_child_exit(self):
        for stale in (False, True):
            with self.subTest(stale=stale), tempfile.TemporaryDirectory() as tmp:
                root, clock, calls = Path(tmp), [100.0], []
                with patch.object(run_batch, "ROOT", root), \
                     patch.object(run_batch, "RUN_BUDGET_SECONDS", 10.0), \
                     patch.object(run_batch, "MAX_ATTEMPTS", 1), \
                     patch("kernelbench_eval.task_budget.time.time", side_effect=lambda clock=clock: clock[0]):
                    path, _ = load_task_budget(root, "c", "op", "same", 10)
                    if stale:
                        result = run_batch.result_path("c", "op", "same")
                        write_budget_state(result, {
                            "condition": "c", "operator": "op", "round": "same",
                            "attempt_id": "previous-attempt", "deadline_unix": 110.0,
                            "infrastructure_failure": False,
                        })

                    def child(
                        condition,
                        op,
                        device,
                        log,
                        round_tag,
                        config_path,
                        deadline,
                        *,
                        attempt_id,
                        calls=calls,
                        stale=stale,
                    ):
                        calls.append(deadline)
                        # Even exit 0 cannot make a stale result current.
                        code = 0 if stale else 75
                        return subprocess.run([sys.executable, "-c", f"raise SystemExit({code})"], check=False).returncode

                    available = [0]
                    kwargs = dict(devices_lock=threading.Lock(), available=available,
                                  round_tag="same", config_path=root / "config.json")
                    with patch.object(run_batch, "run_session_once", side_effect=child):
                        first = run_batch.one(("c", "op"), **kwargs)
                        self.assertEqual(first[3], 75)
                        self.assertTrue(run_batch.needs_run("c", "op", rerun=False, retry_infra=True, round_tag="same"))
                        clock[0] = 200.0
                        second = run_batch.one(("c", "op"), **kwargs)
                    self.assertEqual(second[3], 2)
                    self.assertEqual(calls, [110.0])
                    self.assertEqual(json.loads(path.read_text())["deadline_unix"], 110.0)
                    self.assertEqual(available, [0])

    def test_completed_child_keeps_terminal_budget_and_rerun_starts_no_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, calls = Path(tmp), []
            with patch.object(run_batch, "ROOT", root), \
                 patch.object(run_batch, "RUN_BUDGET_SECONDS", 10.0), \
                 patch("kernelbench_eval.task_budget.time.time", return_value=100.0):
                def child(condition, op, device, log, round_tag, config_path, deadline, *, attempt_id):
                    calls.append(attempt_id)
                    path = run_batch.result_path(condition, op, round_tag)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    payload = dict(condition=condition, operator=op, round=round_tag,
                                   attempt_id=attempt_id, deadline_unix=deadline,
                                   infrastructure_failure=False)
                    code = "import pathlib,sys;pathlib.Path(sys.argv[1]).write_text(sys.argv[2])"
                    return subprocess.run([sys.executable, "-c", code, str(path), json.dumps(payload)], check=False).returncode

                available = [0]
                kwargs = dict(devices_lock=threading.Lock(), available=available,
                              round_tag="same", config_path=root / "config.json")
                with patch.object(run_batch, "run_session_once", side_effect=child):
                    first = run_batch.one(("c", "op"), **kwargs)
                    again = run_batch.one(("c", "op"), **kwargs)
                self.assertEqual((first[3], again[3], len(calls)), (0, 0, 1))
                self.assertEqual(json.loads(run_batch.budget_state_path("c", "op", "same").read_text())["status"], "completed")
                self.assertFalse(run_batch.needs_run("c", "op", rerun=False, retry_infra=True, round_tag="same"))

    def test_direct_controller_reuses_budget_before_any_setup_or_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = json.loads((REPO / "control_plane/config/experiment.json.example").read_text())
            config["run_budget_seconds"] = 10
            path = root / "config.json"
            path.write_text(json.dumps(config))
            condition = next(iter(config["conditions"]))
            with patch.object(controller, "ROOT", root), \
                 patch("kernelbench_eval.task_budget.time.time", return_value=100.0):
                # Stop on the first task-specific read, before model/device work;
                # this models an interrupted direct CLI initialization.
                with patch.object(controller, "load_spec", side_effect=RuntimeError("initialization interrupted")), \
                     patch("tool_services.resource_cleanup.sweep_orphan_evaluation_dirs"):
                    with self.assertRaisesRegex(RuntimeError, "initialization interrupted"):
                        controller.run(condition, "example", 0, path, round_tag="same")
                # A previous controller may have saved its formal result and
                # crashed before marking the task completed. Preserve it.
                result_path = root / "artifacts/results" / f"{condition}__same/example.json"
                write_budget_state(result_path, {"final_passed": True, "attempt_id": "previous-attempt"})
                previous_result = result_path.read_bytes()
                with patch("kernelbench_eval.task_budget.time.time", return_value=200.0), \
                     patch.object(controller, "load_spec", side_effect=AssertionError("must not load task")), \
                     patch.object(controller, "prepare_workspace", side_effect=AssertionError("must not reset workspace")), \
                     patch.object(controller, "resolve_executables", side_effect=AssertionError("must not initialize model")), \
                     contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(controller.run(condition, "example", 0, path, round_tag="same"), 2)
                self.assertEqual(result_path.read_bytes(), previous_result)
                _, state = load_task_budget(root, condition, "example", "same", 10)
                self.assertEqual(state["deadline_unix"], 110.0)
                self.assertEqual(state["status"], "budget_exhausted")
                self.assertEqual(state["exit_code"], 2)

    def test_invalid_persisted_budget_returns_allocated_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(run_batch, "ROOT", root):
                state = run_batch.budget_state_path("c", "op", None)
                state.parent.mkdir(parents=True)
                state.write_text("not-json")
                available = [0]
                with self.assertRaisesRegex(RuntimeError, "unreadable"):
                    run_batch.one(("c", "op"), devices_lock=threading.Lock(), available=available,
                                  round_tag=None, config_path=root / "config.json")
                self.assertEqual(available, [0])

    def test_cli_receives_attempt_identity_and_inherits_expired_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = json.loads((REPO / "control_plane/config/experiment.json.example").read_text())
            config["run_budget_seconds"] = 10
            path = root / "config.json"
            path.write_text(json.dumps(config))
            condition = next(iter(config["conditions"]))
            with patch("kernelbench_eval.task_budget.time.time", return_value=0.0):
                load_task_budget(root, condition, "example", "same", 10)
            # Use the real CLI parser and run() in a separate process, redirecting
            # only its artifact root. The expired task must never reach NPU/LLM.
            entry = root / "kernelbench_eval/controller.py"
            entry.parent.mkdir()
            entry.write_text(
                "import sys\nfrom pathlib import Path\n"
                f"sys.path.insert(0, {str(REPO)!r})\n"
                "from kernelbench_eval import controller\n"
                f"controller.ROOT = Path({str(root)!r})\n"
                "raise SystemExit(controller.main())\n"
            )
            # Parent admits work just before its deadline; the real child sees
            # that deadline already expired during startup.
            with patch.object(run_batch, "ROOT", root), \
                 patch.object(run_batch, "RUN_BUDGET_SECONDS", 10), \
                 patch("kernelbench_eval.task_budget.time.time", return_value=0.0):
                outcome = run_batch.one(
                    (condition, "example"), devices_lock=threading.Lock(), available=[0],
                    round_tag="same", config_path=path,
                )
                result = json.loads(Path(outcome[5]).read_text().splitlines()[-1])
                _, state = load_task_budget(root, condition, "example", "same", 10)
            self.assertEqual(outcome[3], 2)
            self.assertEqual(outcome[-1], 1)
            self.assertEqual(result["attempt_id"], state["last_attempt_id"])
            self.assertEqual(result["deadline_unix"], 10.0)
            self.assertEqual(result["stop_reason"], "run_budget")
            self.assertFalse(result["infrastructure_failure"])


if __name__ == "__main__":
    unittest.main()
