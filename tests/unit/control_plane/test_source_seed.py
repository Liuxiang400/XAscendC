"""The source-only entry preserves controller verdict and recovery ownership."""
from pathlib import Path
from dataclasses import asdict
import json
import tempfile
import unittest

from cannbench_adapter.source_archive import pack_source
from control_plane.contracts.evidence import EvaluationResult, INCORRECT, SUCCESS
from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.controllers.mcts.report import report_to_run_result
from control_plane.persistence.run_store import RunStore
from scripts.run_source_seed import (
    SourceSeedController, SourceSeedPlanner, SourceSeedProgrammer,
)


class SourceSeedTests(unittest.TestCase):
    def make_controller(self, root, evaluator):
        source_dir = root / "submission"
        source_dir.mkdir(exist_ok=True)
        (source_dir / "kernel.cpp").write_text("void source_seed() {}\n")
        self.source = pack_source(source_dir)
        return SourceSeedController(
            config=MCTSConfig(max_search_steps=4, candidates_per_iteration=1,
                              min_family_candidates=1,
                              planner_max_families=1, max_depth=1,
                              max_measurement_retries=1),
            programmer=SourceSeedProgrammer(self.source, root,
                                           {"reference": "test seed", "changes": []}),
            evaluator=evaluator, store=RunStore(root),
            planner=SourceSeedPlanner("test-unverified", "test seed"),
            operator="Test", hardware="test",
        )

    def test_evaluator_failure_stays_failed_and_has_no_model_call(self):
        class Evaluator:
            def evaluate(self, submission):
                return EvaluationResult(status=INCORRECT, message="formal failure")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            controller = self.make_controller(root, Evaluator())
            report = controller.run_search()
            nodes = [node for node in controller.tree.nodes() if not node.is_root]
            self.assertEqual([node.status for node in nodes], [INCORRECT])
            self.assertEqual(report.generated_candidates, 1)
            self.assertEqual(report.llm_sessions_used, 0)
            self.assertEqual(report.planner_calls, 0)
            self.assertEqual(controller.store.load_source(nodes[0].source_sha256), self.source)
            self.assertEqual(len(list((root / "sessions").glob("*.json"))), 1)
            json.dumps({"mcts_report": asdict(report),
                        "result": asdict(report_to_run_result(report))})

    def test_completed_resume_does_not_measure_or_attach_again(self):
        class Evaluator:
            def __init__(self):
                self.calls = 0

            def evaluate(self, submission):
                self.calls += 1
                return EvaluationResult(status=SUCCESS, speedup=1.2,
                                        details={"correctness_evidence": {
                                            "passed_cases": 20, "total_cases": 20}})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluator = Evaluator()
            first = self.make_controller(root, evaluator)
            report = first.run_search()
            resumed = self.make_controller(root, evaluator)
            restored = resumed.run_search()
            self.assertEqual(evaluator.calls, 1)
            self.assertEqual(report.best_node_id, restored.best_node_id)
            self.assertEqual(restored.best_speedup, 1.2)
            self.assertEqual(restored.total_nodes, 1)
            self.assertEqual(restored.llm_sessions_used, 0)
            self.assertEqual(len(list((root / "sessions").glob("*.json"))), 1)

    def test_interrupted_evaluation_resumes_same_source_once(self):
        class Evaluator:
            def __init__(self):
                self.digests = []

            def evaluate(self, submission):
                self.digests.append(submission.source_sha256)
                if len(self.digests) == 1:
                    raise KeyboardInterrupt("simulated evaluation interruption")
                return EvaluationResult(status=SUCCESS, speedup=1.1)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluator = Evaluator()
            first = self.make_controller(root, evaluator)
            with self.assertRaises(KeyboardInterrupt):
                first.run_search()
            resumed = self.make_controller(root, evaluator)
            report = resumed.run_search()
            self.assertEqual(len(evaluator.digests), 2)
            self.assertEqual(len(set(evaluator.digests)), 1)
            self.assertEqual(report.total_nodes, 1)
            self.assertEqual(report.generated_candidates, 1)
            self.assertEqual(report.llm_sessions_used, 0)
            self.assertEqual(len(list((root / "sessions").glob("*.json"))), 2)


if __name__ == "__main__":
    unittest.main()
