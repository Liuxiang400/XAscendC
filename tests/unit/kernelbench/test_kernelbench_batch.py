from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
from kernelbench_eval import run_batch as run_conditions


class RunConditionsTests(unittest.TestCase):
    def test_needs_run_classifies_cached_run_conditions(self):
        cases = (
            (
                "infrastructure failure is retried",
                {"infrastructure_failure": True},
                True,
            ),
            (
                "compile failure is not retried",
                {"infrastructure_failure": False, "final_passed": False},
                False,
            ),
            (
                "completed success is skipped",
                {"infrastructure_failure": False, "final_passed": True},
                False,
            ),
        )
        for name, payload, expected in cases:
            with self.subTest(name), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                result = root / "artifacts/results/memory/op.json"
                result.parent.mkdir(parents=True, exist_ok=True)
                result.write_text(json.dumps(payload) + "\n")
                with patch.object(run_conditions, "ROOT", root):
                    self.assertEqual(
                        run_conditions.needs_run(
                            "memory", "op", rerun=False, retry_infra=True
                        ),
                        expected,
                    )

    def test_retry_delay_grows_with_attempt(self):
        with patch.object(
            run_conditions,
            "BATCH",
            {"retry_initial_seconds": 60, "retry_max_seconds": 600},
        ):
            self.assertEqual(
                [run_conditions.retry_delay(i) for i in (1, 2, 10)], [60, 120, 600]
            )


if __name__ == "__main__":
    unittest.main()
