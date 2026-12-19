"""Two concurrent experiments must never measure on the device at the same time."""
from __future__ import annotations

import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from cannbench_adapter.catalog import CannBenchCatalog
from cannbench_adapter.evaluator import evaluate_submission
from cannbench_adapter.profiler_transport import (
    _device_lock,
    device_work_lock_path,
    wait_device_lock,
)
from cannbench_adapter.workspace import prepare_workspace
from tests.support.cannbench_adapter import (
    complete_source,
    make_locked_catalog,
    make_profile,
    make_scaffold,
)


class DeviceWorkLockPathTest(unittest.TestCase):
    def test_one_file_per_device_shared_by_evaluation_and_diagnostics(self):
        self.assertEqual(device_work_lock_path(0), device_work_lock_path("0"))
        self.assertNotEqual(device_work_lock_path(0), device_work_lock_path(1))
        self.assertEqual(device_work_lock_path(0).parent.name, "locks")
        self.assertEqual(
            device_work_lock_path(0).name, "cannbench-profiler-device-0.lock"
        )


class WaitDeviceLockTest(unittest.TestCase):
    def test_busy_device_is_reported_instead_of_blocked_forever(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "device.lock"
            with _device_lock(path) as held:
                self.assertTrue(held)
                with wait_device_lock(path, 0.05, interval=0.01) as waiting:
                    self.assertFalse(waiting)

    def test_a_waiting_evaluation_starts_once_the_device_is_free(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "device.lock"
            holder_ready = threading.Event()
            release = threading.Event()

            def hold():
                with _device_lock(path) as held:
                    self.assertTrue(held)
                    holder_ready.set()
                    release.wait(5)

            thread = threading.Thread(target=hold)
            thread.start()
            self.assertTrue(holder_ready.wait(5))
            threading.Timer(0.2, release.set).start()
            with wait_device_lock(path, 5, interval=0.05) as acquired:
                self.assertTrue(acquired)
            thread.join(5)
            self.assertFalse(thread.is_alive())


class BusyDeviceEvaluationTest(unittest.TestCase):
    def test_busy_device_is_infrastructure_not_a_candidate_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 1)
            scaffold = make_scaffold(root)
            profile = make_profile(root, scaffold.parents[1], 1)
            catalog = CannBenchCatalog(lock, expected_count=1)
            workspace = root / "workspace"
            task = prepare_workspace(profile, catalog, "Op00", workspace)
            complete_source(workspace / "submission", task.slug)
            reports = root / "reports"
            reports.mkdir()
            device_lock = root / "device.lock"
            device_calls = []

            def device_work(*args, **kwargs):
                device_calls.append(args)
                raise AssertionError("device work started while the device was busy")

            with (
                mock.patch(
                    "cannbench_adapter.evaluator.probe_runtime",
                    return_value={"available": True, "reason": None},
                ),
                mock.patch(
                    "cannbench_adapter.evaluator.device_work_lock_path",
                    return_value=device_lock,
                ),
                mock.patch(
                    "cannbench_adapter.evaluator.run_bounded", side_effect=device_work
                ),
                mock.patch.dict(os.environ),
            ):
                os.environ.pop("ASCEND_EXP_EXPERIMENT_POLICY", None)
                with _device_lock(device_lock) as held:
                    self.assertTrue(held)
                    result = evaluate_submission(
                        profile,
                        catalog,
                        task.name,
                        workspace / "submission",
                        reports,
                        execute=True,
                        device=0,
                        timeout_seconds=0.05,
                    )

            self.assertEqual(device_calls, [])
            self.assertEqual(result["status"], "runtime_unavailable")
            self.assertEqual(result["failure_kind"], "device_busy")
            self.assertTrue(result["retryable"])
            self.assertIsNone(result["compile_success"])
            self.assertIsNone(result["correctness_passed"])
            self.assertIsNone(result["final_passed"])


if __name__ == "__main__":
    unittest.main()
