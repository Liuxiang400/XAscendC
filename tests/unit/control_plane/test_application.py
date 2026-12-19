from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from control_plane.application import RunApplication
from control_plane.contracts.run import RunResult
from control_plane.controllers.run_mcts_session import MctsSessionController
from control_plane.persistence.lifecycle import run_lifecycle
from control_plane.persistence.run_store import RunStore


class _LifecycleController:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir

    def run(self) -> RunResult:
        with run_lifecycle(RunStore(self.run_dir)):
            return RunResult(success=False, stop_reason="fixture", exit_code=2)


class ApplicationLifecycleTests(unittest.TestCase):
    def test_controller_owns_the_run_lifecycle(self):
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp) / "run"
            controller = _LifecycleController(run_dir)

            with patch.object(
                RunApplication, "_build_controller", return_value=controller
            ):
                result = RunApplication().run(
                    condition="full",
                    operator="Op",
                    device=0,
                    config_path=Path("control_plane/config/experiment.json.example"),
                    run_dir=run_dir,
                )

            self.assertEqual("fixture", result.stop_reason)
            self.assertTrue((run_dir / "run.json").is_file())
            self.assertFalse((run_dir / ".running.json").exists())
            self.assertFalse((run_dir / ".metadata-reserve").exists())


class MctsSessionControllerTests(unittest.TestCase):
    def test_returns_the_session_run_result(self):
        expected = RunResult(
            success=False,
            stop_reason="budget_exhausted",
            iterations=1,
            candidate_count=1,
            exit_code=2,
        )

        with patch(
            "control_plane.controllers.run_mcts_session.run_mcts_session",
            return_value=expected,
        ):
            actual = MctsSessionController(
                condition="full",
                operator="Op",
                config_path=Path("control_plane/config/experiment.json.example"),
            ).run()

        self.assertIs(expected, actual)
