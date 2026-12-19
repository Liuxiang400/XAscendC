"""Plan-driven MCTS candidate material: prompts, workspace, review, assembly.

Covers the unified-planner contract without a device or an LLM:

* INITIAL/DEBUG/OPTIMIZE prompts render the complete assigned plan and contain
  none of the removed profiler/diagnostic/architecture-guard material;
* ``task/feedback_summary.json`` is the slim default context (parent facts,
  assigned plan, case matrix, history refs) instead of five mandatory JSONs;
* ``change_intent.json`` is prefilled with the controller-owned plan binding;
* the delivery reviewer accepts plan-bound intents and flags missing pieces;
* planner/profile-collector/role/budget assembly is importable and
  config-valid without a device.

Run from the repository root::

    .venv/bin/python -m unittest tests.unit.control_plane.test_mcts_planning_prompts -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from cannbench_adapter import completion as completion_module
from cannbench_adapter.completion import CandidateReviewer
from cannbench_adapter.feedback_summary import workspace_feedback
from control_plane.adapters import cannbench_workspace as workspace_module
from control_plane.controllers.mcts.config import budgets_from_config
from substrate.registry import role_backend
from control_plane.tools.capabilities import feedback_mechanisms
from control_plane.context.candidate_prompts import make_prompt_builder
from control_plane.adapters.cannbench_workspace import WorkspaceFactory
from control_plane.contracts.planning import INITIAL, OPTIMIZE, Plan
from control_plane.contracts.candidate import DEBUG, CandidateRequest

TASK = SimpleNamespace(function_name="cummin", slug="cummin", name="Cummin")
PLAN_ID = "plan-000007"
PLAN_TITLE = "Output-tiled vector pipeline with double-buffered tiles"
PLAN_CHANGE = "Split rows across blocks and double-buffer UB input tiles."
PLAN_SOURCE = "csrc/ops/cummin/op_kernel/kernel.cpp"
PLAN_VALIDATION = "cases 1 and 2 plus one separate regression case"

BANNED_PROMPT_MARKERS = (
    "Parent expansion attempt",
    "parent_expansion_index",
    "Remaining run/session wall budget",
    "remaining_wall_seconds",
    "Architecture guard",
    "architecture guard",
    "falsification",
    "A/B",
    "analyze_cannbench_profile",
    "collect_cannbench_profile",
    "submit_profile_analysis",
    "diagnostic_feedback",
    "record_optimization_intent",
    "profile_analysis_agent",
    "proactive diagnostic",
    "must use all AI Cores",
)


def plan_dict(phase: str = INITIAL, plan_id: str = PLAN_ID) -> dict:
    initial = phase == INITIAL
    plan = Plan(
        plan_id=plan_id,
        phase=phase,
        family_id="family-vector-tiling",
        title=PLAN_TITLE,
        bottleneck_kind="memory",
        bottleneck_basis="large tensors with low reuse; DMA dominates the measured cases",
        bottleneck_is_inference=initial,
        target_cases=(1, 2),
        change=PLAN_CHANGE,
        source_locations=(PLAN_SOURCE,),
        work_partition="each block owns complete output rows and explicit tails",
        resource_limits="two UB input buffers plus one output staging buffer",
        validation_focus=PLAN_VALIDATION,
        hardware_risk="UB overflow on the largest case if tiles are not tail-aware",
        compute_unit="vector" if initial else "",
        dataflow="GM -> UB tile -> vector -> GM" if initial else "",
        sync_model="no cross-block synchronization" if initial else "",
        output_ownership="each output element is written by exactly one block" if initial else "",
        applicable_shapes="all public cases" if initial else "",
        required_steps=(
            {
                "id": "stage-input",
                "kind": "data_movement",
                "description": "stage GM input rows through UB queues",
                "markers": ("ub_staging",),
                "applies_to_cases": (1, 2),
            },
            {
                "id": "vector-compute",
                "kind": "compute",
                "description": "apply the vector operation inside UB",
                "markers": ("vector_path",),
                "applies_to_cases": (1, 2),
            },
        ),
        complexity={
            "input_reads": "one staged read per tile",
            "scalar_ops_bound": "only the non-divisible tail stays scalar",
            "work_growth": "linear in the input",
            "repeated_scan": False,
        },
        fallback={
            "allowed": True,
            "scope_cases": (2,),
            "condition": "only the non-divisible tail case may use it",
        },
        falsifiers=(
            {
                "condition": "the target cases regress against the parent",
                "action": "replan with a different algorithm family",
            },
        ),
    )
    return plan.to_dict()


def candidate_request(mode: str, *, feedback: str = "") -> CandidateRequest:
    return CandidateRequest(
        generation_mode=mode,
        parent_node_id="node-1",
        parent_status="SUCCESS" if mode == OPTIMIZE else "INCORRECT",
        parent_source_ref="" if mode == INITIAL else "f" * 64,
        feedback=feedback,
        extra={
            "plan": plan_dict(OPTIMIZE if mode == OPTIMIZE else INITIAL),
            "plan_id": PLAN_ID,
            "plan_family": "family-vector-tiling",
            "prior_attempts": [{"node_id": "node-2", "status": "COMPILE_ERROR"}],
            "history_refs": [
                {
                    "node_id": "node-2",
                    "status": "COMPILE_ERROR",
                    "speedup": None,
                    "plan_id": "plan-000003",
                }
            ],
            "tree_nodes": [],
            # Internal deadline only: must never be rendered into the prompt.
            "remaining_wall_seconds": 1234.0,
        },
    )


class ProgrammerPromptTests(unittest.TestCase):
    def build(self, mode: str, *, feedback: str = "", submission_cwd: bool = False):
        builder = make_prompt_builder(
            TASK,
            submission_cwd=submission_cwd,
            probe_note="Feedback tools: compile_check, smoke_evaluate, smoke_result.",
            source_query_enabled=True,
        )
        return builder(candidate_request(mode, feedback=feedback), "Cummin")

    def assert_plan_is_rendered(self, prompt: str, *, include_change: bool = True) -> None:
        self.assertIn(PLAN_ID, prompt)
        self.assertIn("family-vector-tiling", prompt)
        self.assertIn(PLAN_TITLE, prompt)
        if include_change:
            self.assertIn(PLAN_CHANGE, prompt)
            self.assertIn(PLAN_SOURCE, prompt)
        self.assertIn("Work partition:", prompt)
        self.assertIn("Resource limits:", prompt)
        self.assertIn("Validation focus:", prompt)
        # Contract fields: required steps, complexity bound, fallback and
        # falsifiers are rendered wherever the full plan is rendered.
        self.assertIn("Required steps", prompt)
        self.assertIn("stage-input", prompt)
        self.assertIn("Complexity bound:", prompt)
        self.assertIn("Fallback: allowed", prompt)
        self.assertIn("the target cases regress against the parent", prompt)
        self.assertIn("task/feedback_summary.json", prompt)
        self.assertIn("on-demand", prompt)
        for marker in BANNED_PROMPT_MARKERS:
            self.assertNotIn(marker, prompt)

    def test_mode_prompts_render_the_assigned_plan(self) -> None:
        with self.subTest(mode=INITIAL):
            prompt = self.build(INITIAL)
            self.assertIn("Generation mode: initial", prompt)
            self.assertIn("Implement the assigned architecture end to end", prompt)
            self.assertIn("Correctness must be satisfied", prompt)
            self.assertIn("not a placeholder for a later scalar version", prompt)
            self.assertNotIn("correctness first, deeper tuning later", prompt)
            self.assertIn("Compute unit: vector", prompt)
            self.assertIn("Dataflow: GM -> UB tile -> vector -> GM", prompt)
            self.assertIn("Sync model: no cross-block synchronization", prompt)
            self.assertIn("Build the complete Python entry, CMake", prompt)
            self.assertIn("change_intent.json", prompt)
            # The INITIAL brief now also carries the concrete change, target cases,
            # source locations and the plan contract.
            self.assertIn("Change: " + PLAN_CHANGE, prompt)
            self.assertIn("Source locations: " + PLAN_SOURCE, prompt)
            self.assertIn("Target cases: 1, 2", prompt)
            self.assert_plan_is_rendered(prompt)
        with self.subTest(mode=DEBUG):
            failure = "case 2 failed: indices mismatch at offset 3 (gather check failed)"
            prompt = self.build(DEBUG, feedback=failure)
            self.assertIn("Generation mode: debug", prompt)
            self.assertIn("same plan as the failed parent", prompt)
            self.assertIn("Inherited Plan", prompt)
            self.assertIn("finish the parent's unfinished required steps", prompt)
            self.assertIn("keep every inherited deviation", prompt)
            self.assertIn(failure, prompt)
            self.assertIn("repair", prompt.lower())
            self.assert_plan_is_rendered(prompt)
        with self.subTest(mode=OPTIMIZE):
            prompt = self.build(OPTIMIZE)
            self.assertIn("Generation mode: optimize", prompt)
            self.assertIn("exactly the assigned plan", prompt)
            self.assertIn("Assigned Plan", prompt)
            self.assert_plan_is_rendered(prompt)


class FeedbackSummaryTests(unittest.TestCase):
    def objects(self) -> dict:
        return {
            "node-1": {
                "archive_sha256": "a" * 64,
                "source_tree_sha256": "tree-sha",
                "result": {
                    "wheel_sha256": "wheel-sha",
                    "evaluation_run_id": "run-9",
                    "cases": [
                        {
                            "case_id": "level2/cummin_1",
                            "status": "success",
                            "passed": True,
                            "elapsed_us": 100.0,
                            "baseline_perf_us": 120.0,
                            "speedup": 1.2,
                        },
                        {
                            "case_id": "level2/cummin_2",
                            "status": "failed",
                            "passed": False,
                            "failure_type": "output_check_failed",
                            "error_msg": "indices mismatch at offset 3",
                            "outputs": [
                                {
                                    "name": "indices",
                                    "checks": {
                                        "gather": {"status": "failed"},
                                        "range": {"status": "unknown"},
                                    },
                                }
                            ],
                        },
                    ],
                },
            }
        }

    def public_cases(self) -> list:
        return [
            {
                "case_id": 1,
                "input_shape": [[363, 367, 373]],
                "dtype": "float16",
                "attrs": {"dim": 1},
            },
            {
                "case_id": 2,
                "input_shape": [[7, 9]],
                "dtype": "float16",
                "attrs": {"dim": 1},
            },
        ]

    def test_slim_feedback_has_parent_plan_matrix_failures_history(self) -> None:
        request = candidate_request(DEBUG)
        view = workspace_feedback(request, self.objects(), self.public_cases())
        self.assertEqual(view["schema_version"], 2)
        parent = view["parent"]
        self.assertEqual(parent["node_id"], "node-1")
        self.assertEqual(parent["status"], "INCORRECT")
        self.assertEqual(parent["source_tree_sha256"], "tree-sha")
        self.assertEqual(parent["wheel_sha256"], "wheel-sha")
        self.assertEqual(parent["evaluation_run_id"], "run-9")
        self.assertEqual(parent["archive_sha256"], request.parent_source_ref)
        self.assertIsNone(parent["speedup"])
        self.assertEqual(view["plan"]["plan_id"], PLAN_ID)
        self.assertEqual(view["plan_id"], PLAN_ID)
        self.assertEqual(view["family_id"], "family-vector-tiling")
        self.assertEqual(len(view["case_matrix"]), 2)
        first, second = view["case_matrix"]
        self.assertEqual(first["case_id"], 1)
        self.assertEqual(first["state"], "passed")
        self.assertEqual(first["elapsed_us"], 100.0)
        self.assertEqual(first["baseline_perf_us"], 120.0)
        self.assertEqual(first["layout"]["outer"], 363)
        self.assertEqual(first["layout"]["inner"], 373)
        self.assertNotIn("outputs", first)
        self.assertEqual(second["state"], "failed")
        self.assertEqual(len(view["failures"]), 1)
        failure = view["failures"][0]
        self.assertEqual(failure["case_id"], 2)
        self.assertEqual(failure["failure_type"], "output_check_failed")
        self.assertIn("indices mismatch", failure["error"])
        self.assertEqual(failure["checks"]["indices"]["gather"], "failed")
        self.assertEqual(view["history_refs"], request.extra["history_refs"])
        # The five-JSON context is no longer copied into the default view.
        for removed in ("negative_trials", "sibling_outcomes", "sibling_result_refs", "note"):
            self.assertNotIn(removed, view)

    def test_parent_speedup_comes_from_controller_node_facts(self) -> None:
        request = candidate_request(OPTIMIZE)
        request = CandidateRequest(
            generation_mode=OPTIMIZE,
            parent_node_id="node-1",
            parent_status="SUCCESS",
            parent_source_ref="f" * 64,
            extra={
                **request.extra,
                "tree_nodes": [{"node_id": "node-1", "speedup": 1.42}],
            },
        )
        view = workspace_feedback(request, self.objects(), self.public_cases())
        self.assertEqual(view["parent"]["speedup"], 1.42)


class ChangeIntentPrefillTests(unittest.TestCase):
    def test_workspace_prefills_plan_binding_and_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            factory = WorkspaceFactory(
                root / "workspaces",
                None,
                None,
                "Cummin",
                sources=None,
                probe_channel=None,
                mechanism_ledger_enabled=False,
            )
            request = candidate_request(INITIAL)

            def prepare_fixture(profile, catalog, operator, workspace, **kwargs):
                workspace.mkdir(parents=True, exist_ok=True)
                (workspace / "task").mkdir(exist_ok=True)
                (workspace / "task" / "manifest.json").write_text("{}", encoding="utf-8")
                (workspace / "task" / "cases.yaml").write_text(
                    "cases:\n"
                    "  - case_id: 1\n"
                    "    input_shape: [[8, 4]]\n"
                    "    dtype: float16\n"
                    "    attrs: {dim: 1}\n"
                    "  - case_id: 2\n"
                    "    input_shape: [[8, 4]]\n"
                    "    dtype: float16\n"
                    "    attrs: {dim: 1}\n",
                    encoding="utf-8",
                )
                (workspace / "submission").mkdir(exist_ok=True)

            with mock.patch.object(
                workspace_module, "prepare_task_workspace", side_effect=prepare_fixture
            ):
                workspace = factory(request)

            intent = json.loads((workspace / "change_intent.json").read_text())
            self.assertEqual(intent["plan_id"], PLAN_ID)
            self.assertEqual(intent["family_id"], "family-vector-tiling")
            self.assertEqual(intent["case_ids"], [1, 2])
            self.assertEqual(intent["planned_source_locations"], [PLAN_SOURCE])
            self.assertEqual(intent["source_locations"], [])
            self.assertEqual(intent["deviations"], [])

            feedback = json.loads(
                (workspace / "task" / "feedback_summary.json").read_text()
            )
            self.assertEqual(feedback["schema_version"], 2)
            self.assertEqual(feedback["plan_id"], PLAN_ID)
            self.assertEqual(feedback["plan"]["plan_id"], PLAN_ID)
            self.assertEqual(len(feedback["case_matrix"]), 2)
            self.assertNotIn("diagnostic_feedback", feedback)

            inputs = json.loads((workspace / "candidate_inputs.json").read_text())
            self.assertEqual(inputs["plan_id"], PLAN_ID)
            self.assertNotIn("diagnostic_feedback", inputs["paths"])


class DeliveryReviewTests(unittest.TestCase):
    def reviewer(self, root: Path) -> CandidateReviewer:
        return CandidateReviewer(
            SimpleNamespace(name="Cummin", slug="cummin", function_name="cummin", case_count=2),
            SimpleNamespace(),
            0,
            root / "reports",
            feedback_enabled=False,
            probe_enabled=False,
        )

    def workspace(self, root: Path, intent: dict) -> Path:
        workspace = root / "workspace"
        (workspace / "task").mkdir(parents=True)
        (workspace / "task" / "feedback_summary.json").write_text(
            json.dumps(
                {
                    "plan_id": PLAN_ID,
                    "plan": {"plan_id": PLAN_ID, "source_locations": [PLAN_SOURCE]},
                    "parent": {},
                    "case_matrix": [],
                }
            ),
            encoding="utf-8",
        )
        (workspace / "change_intent.json").write_text(
            json.dumps(intent), encoding="utf-8"
        )
        return workspace

    def review(self, root: Path, intent: dict) -> dict:
        request = SimpleNamespace(parent_source_ref="", generation_mode="debug")
        with (
            mock.patch.object(completion_module, "validate_source", return_value={"valid": True}),
            mock.patch.object(completion_module, "source_hash", return_value="digest"),
            mock.patch.object(completion_module, "runtime_identity", return_value="runtime"),
        ):
            return self.reviewer(root)(
                self.workspace(root, intent), request, b"present", "SUMMARY: implemented kernel.cpp"
            )

    def test_plan_steps_and_inherited_deviations_are_merged_in_review(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            review = self.review(
                Path(temp),
                {
                    "plan_id": PLAN_ID,
                    "source_locations": [PLAN_SOURCE],
                    "deviations": [
                        {"reason": "kept the tail scalar", "step_id": "vector-compute"}
                    ],
                    "inherited_deviations": [
                        {"reason": "parent skipped UB staging", "step_id": "stage-input"}
                    ],
                    "plan_steps": [
                        {
                            "id": "stage-input",
                            "status": "partial",
                            "evidence": "staged only the full tiles",
                        },
                        {"id": "vector-compute", "status": "done"},
                        {"status": "done"},
                        "not-a-step",
                    ],
                },
            )
        self.assertEqual(review["missing"], [])
        self.assertEqual(review["status"], "candidate_ready")
        self.assertEqual(
            review["plan_steps"],
            [
                {"id": "stage-input", "status": "partial", "evidence": "staged only the full tiles"},
                {"id": "vector-compute", "status": "done", "evidence": ""},
            ],
        )
        self.assertEqual(
            review["inherited_deviations"],
            [
                {
                    "reason": "parent skipped UB staging",
                    "step_id": "stage-input",
                    "inherited": True,
                }
            ],
        )
        # Inherited state is displayed first, then the candidate's own additions.
        self.assertEqual(
            review["plan_deviations"],
            [
                {
                    "reason": "parent skipped UB staging",
                    "step_id": "stage-input",
                    "inherited": True,
                },
                {"reason": "kept the tail scalar", "step_id": "vector-compute"},
            ],
        )

    def test_inherited_deviations_do_not_replace_a_concrete_change(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            review = self.review(
                Path(temp),
                {
                    "plan_id": PLAN_ID,
                    "source_locations": [],
                    "deviations": [],
                    "inherited_deviations": [
                        {"reason": "parent skipped UB staging", "step_id": "stage-input"}
                    ],
                },
            )
        # The inherited deviation is shown but is not this candidate's change or
        # reasoned deviation: the existing delivery requirement still applies.
        self.assertTrue(
            any("source_locations" in item or "deviations" in item for item in review["missing"])
        )
        self.assertEqual(review["status"], "incomplete")
        self.assertEqual(len(review["inherited_deviations"]), 1)

    def test_malformed_plan_steps_do_not_change_the_review_status(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            review = self.review(
                Path(temp),
                {
                    "plan_id": PLAN_ID,
                    "source_locations": [PLAN_SOURCE],
                    "deviations": [],
                    "plan_steps": {"not": "a list"},
                    "inherited_deviations": "not a list",
                },
            )
        self.assertEqual(review["missing"], [])
        self.assertEqual(review["plan_steps"], [])
        self.assertEqual(review["inherited_deviations"], [])
        self.assertEqual(review["plan_deviations"], [])

    def test_reasoned_deviation_replaces_source_locations(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            review = self.review(
                Path(temp),
                {
                    "plan_id": PLAN_ID,
                    "source_locations": [],
                    "deviations": [
                        {"reason": "the assigned file cannot compile with the target API"}
                    ],
                },
            )
        self.assertEqual(review["missing"], [])
        self.assertEqual(
            review["plan_deviations"],
            [{"reason": "the assigned file cannot compile with the target API"}],
        )

    def test_missing_or_mismatched_plan_id_and_locations_are_flagged(self) -> None:
        with self.subTest("missing plan id and locations"):
            with tempfile.TemporaryDirectory() as temp:
                review = self.review(Path(temp), {})
            self.assertTrue(any("plan_id" in item for item in review["missing"]))
            self.assertTrue(
                any("source_locations" in item or "deviations" in item for item in review["missing"])
            )
            self.assertEqual(review["status"], "incomplete")
        with self.subTest("mismatched plan id"):
            with tempfile.TemporaryDirectory() as temp:
                review = self.review(
                    Path(temp),
                    {
                        "plan_id": "plan-000099",
                        "source_locations": [PLAN_SOURCE],
                        "deviations": [],
                    },
                )
            self.assertTrue(any("does not match" in item for item in review["missing"]))


class AssemblyTests(unittest.TestCase):
    def base_config(self) -> dict:
        return {
            "agent": {
                "backend": "codex",
                "model": "executor-model",
                "session_timeout_seconds": 3600,
            },
            "roles": {
                "programmer": {"backend": "main"},
                "planner": {"backend": "planner"},
            },
            "backends": {
                "main": {"kind": "codex_cli"},
                "planner": {
                    "kind": "codex_cli",
                    "model": "planner-model",
                    "session_timeout_seconds": 120,
                },
            },
            "experiment": {"policy": "fixture"},
        }

    def test_budget_sources_and_zero_unlimited(self) -> None:
        config = self.base_config()
        config["run_budget_seconds"] = 1234
        config["mcts"] = {}
        self.assertEqual(budgets_from_config(config)["run_budget_seconds"], 1234)
        config["run_budget_seconds"] = 0
        self.assertEqual(budgets_from_config(config)["run_budget_seconds"], 0)
        config["mcts"] = json.loads(
            (Path(__file__).resolve().parents[3] / "control_plane/config/mcts-kernelpro.json.example").read_text()
        )["mcts"]
        config["mcts"].update(min_family_candidates=5, planner_max_families=2)
        budgets = budgets_from_config(config)
        # The example supplies the search parameters explicitly.
        self.assertTrue(budgets["virtual_child_enabled"])
        self.assertEqual(budgets["virtual_child_policy"], "uct")
        self.assertNotIn("root_reexpansion_enabled", budgets)
        self.assertEqual(budgets["select_beta"], 0)
        self.assertEqual(budgets["select_gamma"], 0)
        self.assertEqual(budgets["exploit_best_fraction"], 0)
        self.assertEqual(budgets["repair_best_fraction"], 0)
        self.assertFalse(budgets["epoch_depth_enabled"])
        self.assertEqual(budgets["max_children_per_node"], 0)
        self.assertEqual(budgets["max_depth"], 0)
        self.assertEqual(budgets["min_family_candidates"], 5)
        self.assertEqual(budgets["planner_max_families"], 2)

    def test_unknown_backend_kind_is_rejected(self) -> None:
        config = self.base_config()
        config["roles"] = {"planner": {"backend": "missing"}}
        config["backends"] = {"missing": {"kind": "carrier-pigeon"}}
        with self.assertRaises(ValueError):
            role_backend(config, "planner")

    def test_feedback_mechanisms_shape_and_validation(self) -> None:
        mechanisms = feedback_mechanisms({"mcts": {}})
        self.assertEqual(
            set(mechanisms),
            {"mechanism_ledger_enabled"},
        )
        self.assertFalse(mechanisms["mechanism_ledger_enabled"])
        enabled = feedback_mechanisms(
            {"mcts": {"mechanism_ledger_enabled": True}}
        )
        self.assertTrue(enabled["mechanism_ledger_enabled"])
        with self.assertRaises(ValueError):
            feedback_mechanisms({"mcts": {"mechanism_ledger_enabled": "yes"}})


class AncestorVisibilityTests(unittest.TestCase):
    def _pack_cpp(self, tmp: Path, name: str, code: str) -> bytes:
        from cannbench_adapter.source_archive import pack_source

        src = tmp / f"src_{name}"
        src.mkdir(parents=True, exist_ok=True)
        (src / "kernel.cpp").write_text(code, encoding="utf-8")
        blob = pack_source(src)
        assert blob is not None
        return blob

    def test_workspace_query_ledger_and_controller_enforce_ancestors_only_visibility(self) -> None:
        import hashlib
        from cannbench_adapter.fsutil import atomic_write_json
        from cannbench_adapter.node_query import NodeQuery
        from control_plane.contracts.evidence import SUCCESS, EvaluationResult
        from control_plane.controllers.mcts.config import MCTSConfig
        from control_plane.controllers.mcts.controller import MctsController
        from control_plane.persistence.artifacts import ContentAddressedStore
        from tests.support.mcts_fakes.fake_programmer import FakeProgrammer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_root = root / "run"
            store = ContentAddressedStore(run_root / "sources")
            sha1 = store.put(self._pack_cpp(root, "n1", "void k1() {} // ancestor_1\n"))
            sha2 = store.put(self._pack_cpp(root, "n2", "void k2() {} // ancestor_2\n"))
            sha3 = store.put(self._pack_cpp(root, "n3", "void k3() {} // sibling_secret_3\n"))

            tree_nodes = [
                {
                    "node_id": "node-000001", "parent_id": "node-000000", "status": SUCCESS,
                    "source_sha256": sha1, "speedup": 1.1, "architecture_family": "fam-a",
                    "plan_id": "plan-1", "agent_claim": "ancestor 1",
                    "raw_result": {"compile_success": True, "performance_completed": True},
                },
                {
                    "node_id": "node-000002", "parent_id": "node-000001", "status": SUCCESS,
                    "source_sha256": sha2, "speedup": 1.4, "architecture_family": "fam-a",
                    "plan_id": "plan-2", "agent_claim": "ancestor 2",
                    "raw_result": {"compile_success": True, "performance_completed": True},
                },
                {
                    "node_id": "node-000003", "parent_id": "node-000000", "status": SUCCESS,
                    "source_sha256": sha3, "speedup": 2.2, "architecture_family": "fam-a",
                    "plan_id": "plan-3", "agent_claim": "sibling secret 3",
                    "raw_result": {"compile_success": True, "performance_completed": True},
                },
            ]
            for sid, nid, sha in (
                ("sess-1", "node-000001", sha1),
                ("sess-2", "node-000002", sha2),
                ("sess-3", "node-000003", sha3),
            ):
                atomic_write_json(run_root / "sessions" / f"{sid}.json", {
                    "session_id": sid, "node_id": nid, "node_archive_sha256": sha,
                    "status": "completed", "agent_claim": f"claim {nid}",
                })
            atomic_write_json(run_root / "trials" / "sess-1" / "trial-1.json", {
                "trial_id": "trial-1", "session_id": "sess-1", "status": "passed",
                "archive_sha256": sha1, "source_tree_sha256": "tree1",
            })
            atomic_write_json(run_root / "trials" / "sess-3" / "trial-3.json", {
                "trial_id": "trial-3", "session_id": "sess-3", "status": "passed",
                "archive_sha256": sha3, "source_tree_sha256": "tree3",
            })

            synced_batches: list[list[str]] = []

            class SpyMemory:
                root = run_root
                run_id = run_root.name
                operator = "Cummin"
                hardware = "910b2"

                @staticmethod
                def sync(records, sessions=(), trials=(), *, scene=None):
                    del sessions, trials, scene
                    synced_batches.append([r["candidate_id"] for r in records])

            factory = WorkspaceFactory(
                run_root / "workspaces",
                None,
                None,
                "Cummin",
                sources=store,
                probe_channel=None,
                mechanism_ledger_enabled=True,
                experience_memory=SpyMemory(),
            )

            def prepare_fixture(profile, catalog, operator, workspace, **kwargs):
                workspace.mkdir(parents=True, exist_ok=True)
                (workspace / "task").mkdir(exist_ok=True)
                (workspace / "task" / "manifest.json").write_text("{}", encoding="utf-8")
                (workspace / "task" / "cases.yaml").write_text(
                    "cases:\n  - case_id: 1\n    input_shape: [[8, 4]]\n    dtype: float16\n",
                    encoding="utf-8",
                )
                (workspace / "submission").mkdir(exist_ok=True)

            with mock.patch.object(workspace_module, "prepare_task_workspace", side_effect=prepare_fixture):
                # 1) Root expansion: sees ZERO existing nodes/sessions/trials
                req_root = CandidateRequest(
                    generation_mode=INITIAL,
                    parent_node_id="node-000000",
                    parent_status="ROOT",
                    parent_source_ref="",
                    extra={"plan": plan_dict(INITIAL), "plan_id": "plan-root", "tree_nodes": tree_nodes, "history_refs": []},
                )
                ws_root = factory(req_root)
                tree_root = json.loads((ws_root / "task" / "search_tree.json").read_text())
                self.assertEqual(tree_root["nodes"], [])
                self.assertEqual(tree_root["sessions"], [])
                ledger_root = json.loads((ws_root / "task" / "mechanism_ledger.json").read_text())
                self.assertEqual(ledger_root["entries"], [])
                reg_root_path = run_root / "query_registries" / f"{ws_root.name}.json"
                q_root = NodeQuery(reg_root_path, hashlib.sha256(reg_root_path.read_bytes()).hexdigest())
                for hidden_id in ("node-000001", "node-000002", "node-000003", "session:sess-1", "session:sess-3", "trial:trial-3"):
                    with self.assertRaisesRegex(ValueError, "object is not visible"):
                        q_root.read_node_source(hidden_id)
                self.assertEqual(synced_batches[-1], ["node-000001", "node-000002", "node-000003"])

                # 2) Branch expansion from node-000002: sees ancestors 1 & 2 ONLY, never sibling 3
                req_b2 = CandidateRequest(
                    generation_mode=OPTIMIZE,
                    parent_node_id="node-000002",
                    parent_status=SUCCESS,
                    parent_source_ref=sha2,
                    extra={"plan": plan_dict(OPTIMIZE), "plan_id": PLAN_ID, "tree_nodes": tree_nodes, "history_refs": []},
                )
                ws_b2 = factory(req_b2)
                tree_b2 = json.loads((ws_b2 / "task" / "search_tree.json").read_text())
                self.assertEqual([n["node_id"] for n in tree_b2["nodes"]], ["node-000001", "node-000002"])
                self.assertEqual([s["session_id"] for s in tree_b2["sessions"]], ["sess-1", "sess-2"])
                ledger_b2 = json.loads((ws_b2 / "task" / "mechanism_ledger.json").read_text())
                full_ledger_b2 = json.loads((ws_b2 / "task" / "mechanism_ledger.full.json").read_text())
                self.assertEqual([e["node_id"] for e in full_ledger_b2["entries"]], ["node-000001", "node-000002"])
                self.assertEqual({e["node_id"] for e in ledger_b2["entries"]}, {"node-000001", "node-000002"})
                self.assertNotIn("node-000003", {e["node_id"] for e in ledger_b2["entries"]})
                run_ledger = json.loads((run_root / "mechanism_ledger.json").read_text())
                self.assertEqual([e["node_id"] for e in run_ledger["entries"]], ["node-000001", "node-000002", "node-000003"])

                reg_b2_path = run_root / "query_registries" / f"{ws_b2.name}.json"
                q_b2 = NodeQuery(reg_b2_path, hashlib.sha256(reg_b2_path.read_bytes()).hexdigest())
                self.assertIn("ancestor_1", "\n".join(q_b2.read_node_source("node-000001", "kernel.cpp")["lines"]))
                self.assertIn("ancestor_2", "\n".join(q_b2.read_node_source("node-000002", "kernel.cpp")["lines"]))
                self.assertEqual(q_b2.read_node_result("node-000001")["formal"]["node_status"], SUCCESS)
                self.assertEqual(q_b2.read_node_result("node-000002")["formal"]["node_status"], SUCCESS)
                for forbidden in ("node-000003", "session:sess-3", "trial:trial-3"):
                    with self.assertRaisesRegex(ValueError, "object is not visible"):
                        q_b2.read_node_source(forbidden)
                    with self.assertRaisesRegex(ValueError, "object is not visible"):
                        q_b2.read_node_result(forbidden)

            # 3) Controller _history_refs & CandidateRequest.extra["prior_attempts"] exclude siblings
            captured_requests: list[CandidateRequest] = []
            inner_prog = FakeProgrammer(seed=7)

            class RecordingProgrammer:
                def generate(self, request):
                    captured_requests.append(request)
                    return inner_prog.generate(request)

            class EvalOk:
                def evaluate(self, submission):
                    return EvaluationResult(status=SUCCESS, speedup=1.2, message="ok")

                def load_raw_result(self, sha):
                    return {}

            from control_plane.contracts.planning import fallback_initial_plans

            ctrl = MctsController(
                config=MCTSConfig(max_search_steps=5, min_family_candidates=1, planner_max_families=3),
                programmer=RecordingProgrammer(),
                evaluator=EvalOk(),
            )
            ctrl._initial_plans = ctrl._assign_plan_ids(fallback_initial_plans(3))
            n1 = ctrl.tree.add_node(parent_id=ctrl.tree.root.node_id, status=SUCCESS, generation_mode=INITIAL, speedup=1.1)
            n1.architecture_family = "fam-a"
            n2 = ctrl.tree.add_node(parent_id=n1.node_id, status=SUCCESS, generation_mode=OPTIMIZE, speedup=1.4)
            n2.architecture_family = "fam-a"
            n3 = ctrl.tree.add_node(parent_id=ctrl.tree.root.node_id, status=SUCCESS, generation_mode=INITIAL, speedup=2.0)
            n3.architecture_family = "fam-a"

            simple_nodes = [
                {"node_id": n1.node_id, "parent_id": n1.parent_id, "status": SUCCESS, "architecture_family": "fam-a"},
                {"node_id": n2.node_id, "parent_id": n2.parent_id, "status": SUCCESS, "architecture_family": "fam-a"},
                {"node_id": n3.node_id, "parent_id": n3.parent_id, "status": SUCCESS, "architecture_family": "fam-a"},
            ]
            self.assertEqual(ctrl._history_refs(ctrl.tree.root, simple_nodes), [])
            self.assertEqual([r["node_id"] for r in ctrl._history_refs(n2, simple_nodes)], [n1.node_id, n2.node_id])

            ctrl._one_candidate(ctrl.tree.root, INITIAL, 1, 0)
            self.assertEqual(len(captured_requests), 1)
            self.assertEqual(captured_requests[0].extra["prior_attempts"], [])
            self.assertEqual(captured_requests[0].extra["history_refs"], [])

            ctrl._one_candidate(n2, OPTIMIZE, 1, 0)
            self.assertEqual(len(captured_requests), 2)
            self.assertEqual(captured_requests[1].extra["prior_attempts"], [])
            self.assertEqual(
                [r["node_id"] for r in captured_requests[1].extra["history_refs"]],
                [n1.node_id, n2.node_id],
            )


class PlannerDigestAndFallbackTests(unittest.TestCase):
    def _cummin_profile(self) -> dict:
        return {
            "status": "ok",
            "cases": [
                {
                    "case_number": 13,
                    "diagnosis": {"bottleneck": "unknown", "confidence": "unknown"},
                    "kernels": [
                        {
                            "name": "_Z11cummin_rowsIL10CumminType1EEvPhS1_S1_12CumminTiling",
                            "block_dims": [1.0],
                            "launch_count": {"available": True, "value": 3.0},
                            "duration_us": {"p50": {"available": True, "value": 7346.527}},
                            "raw_hardware_metrics": {
                                "pipe::aiv_vec_ratio": {"available": True, "value": 84.9, "unit": "percent"},
                                "pipe::aiv_scalar_ratio": {"available": True, "value": 70.4, "unit": "percent"},
                                "pipe::aiv_mte2_ratio": {"available": True, "value": 1.5, "unit": "percent"},
                            },
                        }
                    ],
                }
            ],
        }

    def _topk_profile(self) -> dict:
        return {
            "status": "ok",
            "cases": [
                {
                    "case_number": 13,
                    "diagnosis": {"bottleneck": "unknown", "confidence": "unknown"},
                    "kernels": [
                        {
                            "name": "_Z11top_k_startILi6ELb0EEvPhS0_S0_10TopKTilingb",
                            "block_dims": [48.0],
                            "launch_count": {"available": True, "value": 3.0},
                            "duration_us": {"p50": {"available": True, "value": 30053.681}},
                            "raw_hardware_metrics": {
                                "pipe::aiv_vec_ratio": {"available": True, "value": 35.5, "unit": "percent"},
                                "pipe::aiv_scalar_ratio": {"available": True, "value": 65.0, "unit": "percent"},
                                "pipe::aiv_mte2_ratio": {"available": True, "value": 0.9, "unit": "percent"},
                            },
                        }
                    ],
                }
            ],
        }

    def test_inline_digest_renders_top5_profile_history_and_bounds_bytes(self) -> None:
        from control_plane.context.planner_prompts import (
            DIGEST_MAX_BYTES,
            build_inline_evidence_digest,
            build_optimization_prompt,
        )
        from control_plane.contracts.planning import PlanningRequest

        formal_cases = [
            {
                "case_number": idx,
                "elapsed_us": float(idx * 100),
                "baseline_perf_us": 50.0,
                "speedup": 50.0 / (idx * 100),
                "shape": [16, idx * 32],
                "dtype": "float16",
            }
            for idx in range(1, 8)
        ]
        request = PlanningRequest(
            phase=OPTIMIZE,
            task_name="Cummin",
            family_id="column-stripe-recurrence",
            parent_node_id="node-000002",
            parent_source_sha256="a" * 64,
            parent_speedup=0.06,
            formal_report={
                "report_status": "available",
                "performance_status": "available",
                "speedup": 0.0601,
                "cases": formal_cases,
            },
            profile=self._cummin_profile(),
            profile_status="collected",
            recent_candidates=(
                {"node_id": "node-000002", "family_id": "column-stripe-recurrence", "status": "SUCCESS", "speedup": 0.06, "plan_id": "plan-000002"},
            ),
            other_best_candidates=(
                {"node_id": "node-000001", "architecture_family": "row-key", "status": "SUCCESS", "speedup": 0.047, "plan_id": "plan-000001"},
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            digest = build_inline_evidence_digest(request, ws)
            self.assertLessEqual(len(digest.encode("utf-8")), DIGEST_MAX_BYTES)
            for slowest in ("case 7:", "case 6:", "case 5:", "case 4:", "case 3:"):
                self.assertIn(slowest, digest)
            self.assertNotIn("case 1:", digest)
            self.assertIn("block_dims=[1.0]", digest)
            self.assertIn("aiv_scalar_ratio=70.4%", digest)
            self.assertIn("aiv_vec_ratio=84.9%", digest)
            self.assertIn("aiv_mte2_ratio=1.5%", digest)
            self.assertIn("node-000002", digest)
            self.assertIn("node-000001", digest)
            prompt = build_optimization_prompt(request, ws)
            self.assertIn(digest, prompt)
            self.assertIn("without running serial cat/jq commands", prompt)
            self.assertIn("../task/knowledge/vector-perf.md", prompt)
            self.assertIn("14.0x_slower", digest)
            self.assertIn("HIGH_SCALAR_STALL", digest)
            self.assertIn("MULTI_LAUNCH", digest)
            self.assertIn("LOW_BLOCK_DIM", digest)

            # Bounded <= 3072 bytes even with oversized kernel names and history
            huge_profile = {
                "status": "ok",
                "cases": [
                    {
                        "case_number": 1,
                        "kernels": [
                            {"name": f"k{i}_" + ("x" * 200), "block_dims": [48], "p50_us": 100.0 + i, "aiv_scalar_ratio": 0.65}
                            for i in range(10)
                        ],
                    }
                ],
            }
            huge_req = PlanningRequest(
                phase=OPTIMIZE,
                task_name="Cummin",
                family_id="fam",
                parent_node_id="node-1",
                parent_source_sha256="b" * 64,
                formal_report={"report_status": "available", "performance_status": "available", "cases": formal_cases},
                profile=huge_profile,
                profile_status="collected",
                recent_candidates=tuple(
                    {"node_id": f"n-{i}", "family_id": "f" * 120, "status": "SUCCESS", "speedup": 1.0, "plan_id": f"p-{i}"}
                    for i in range(10)
                ),
            )
            self.assertLessEqual(len(build_inline_evidence_digest(huge_req, ws).encode("utf-8")), 3072)

    def test_inline_digest_unavailable_profile_omits_fabricated_counters(self) -> None:
        from control_plane.context.planner_prompts import build_inline_evidence_digest
        from control_plane.contracts.planning import PlanningRequest

        request = PlanningRequest(
            phase=OPTIMIZE,
            task_name="Cummin",
            family_id="fam",
            parent_node_id="node-1",
            parent_source_sha256="c" * 64,
            profile=None,
            profile_status="budget_exhausted",
            profile_error="diagnostic budget exhausted",
        )
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            digest = build_inline_evidence_digest(request, ws)
            self.assertLessEqual(len(digest.encode("utf-8")), 3072)
            self.assertIn("Profile: unavailable (status=budget_exhausted", digest)
            self.assertIn("inference=true", digest)
            self.assertIn("zero fabricated counters", digest)
            self.assertNotIn("aiv_scalar_ratio=", digest)
            self.assertNotIn("block_dims=", digest)

    def test_fallback_optimization_plan_preserves_parallelism_and_compute_hotspots(self) -> None:
        from control_plane.contracts.planning import fallback_optimization_plan

        cummin_plan = fallback_optimization_plan(
            family_id="column-stripe-recurrence",
            target_cases=(13,),
            profile=self._cummin_profile(),
        )
        self.assertEqual(cummin_plan.bottleneck_kind, "parallelism")
        self.assertFalse(cummin_plan.bottleneck_is_inference)
        self.assertIn("case 13", cummin_plan.bottleneck_basis)
        self.assertIn("_Z11cummin_rowsIL10CumminType1EEvPhS1_S1_12CumminTiling", cummin_plan.bottleneck_basis)
        self.assertIn("[1.0]", cummin_plan.bottleneck_basis)
        self.assertIn("7346.527", cummin_plan.bottleneck_basis)
        self.assertNotIn("preserves the parent's correct algorithm", cummin_plan.change)
        self.assertNotIn("Preserve the parent's output ownership", cummin_plan.work_partition)
        self.assertIn("multi-core", cummin_plan.change.lower())

        topk_plan = fallback_optimization_plan(
            family_id="exact-radix-threshold",
            target_cases=(13,),
            profile=self._topk_profile(),
        )
        self.assertEqual(topk_plan.bottleneck_kind, "compute")
        self.assertFalse(topk_plan.bottleneck_is_inference)
        self.assertIn("case 13", topk_plan.bottleneck_basis)
        self.assertIn("_Z11top_k_startILi6ELb0EEvPhS0_S0_10TopKTilingb", topk_plan.bottleneck_basis)
        self.assertIn("65.0%", topk_plan.bottleneck_basis)
        self.assertIn("30053.681", topk_plan.bottleneck_basis)
        self.assertNotIn("preserves the parent's correct algorithm", topk_plan.change)
        self.assertNotIn("Preserve the parent's output ownership", topk_plan.work_partition)
        self.assertIn("vectorize", topk_plan.change.lower())

        unavailable_plan = fallback_optimization_plan(
            family_id="exact-radix-threshold",
            target_cases=(13,),
            profile={"status": "unavailable"},
        )
        self.assertTrue(unavailable_plan.bottleneck_is_inference)
        self.assertEqual(unavailable_plan.bottleneck_kind, "unknown")

    def test_extract_profile_kernels_and_bottleneck_flags(self) -> None:
        from control_plane.context.planner_prompts import (
            DIGEST_MAX_BYTES,
            build_inline_evidence_digest,
        )
        from control_plane.contracts.planning import PlanningRequest
        from control_plane.contracts.profile_metrics import extract_profile_kernels

        profile = {
            "status": "ok",
            "cases": [
                {
                    "case_number": 1,
                    "kernels": [
                        {
                            "name": "_Z11cummin_scanv",
                            "accelerator_cores": ["MIX_AIC"],
                            "block_dims": [32],
                            "mix_block_dims": [64],
                            "launch_count": {"available": True, "value": 3},
                            "duration_us": {"p50": {"available": True, "value": 105.0}},
                            "aiv_scalar_ratio": 45.0,
                        },
                        {
                            "name": "_Z12matmul_blockv",
                            "accelerator_cores": ["MIX_AIC"],
                            "block_dims": [24],
                            "mix_block_dims": [48],
                            "launch_count": {"available": True, "value": 2},
                            "duration_us": {"p50": {"available": True, "value": 99.0}},
                            "aiv_scalar_ratio": 44.9,
                        },
                    ],
                }
            ],
        }
        extracted = extract_profile_kernels(profile)
        self.assertEqual(extracted[0]["accelerator_cores"], ["MIX_AIC"])
        self.assertEqual(extracted[0]["mix_block_dims"], [64])
        self.assertEqual(extracted[1]["accelerator_cores"], ["MIX_AIC"])
        self.assertEqual(extracted[1]["mix_block_dims"], [48])

        request = PlanningRequest(
            phase=OPTIMIZE,
            task_name="Cummin",
            family_id="fam",
            parent_node_id="node-1",
            parent_source_sha256="d" * 64,
            formal_report={
                "report_status": "available",
                "performance_status": "available",
                "speedup": 0.057,
                "cases": [
                    {
                        "case_number": 1,
                        "elapsed_us": 175.0,
                        "baseline_perf_us": 10.0,
                        "speedup": 0.057,
                    },
                    {
                        "case_number": 2,
                        "elapsed_us": 8.0,
                        "baseline_perf_us": 10.0,
                        "speedup": 1.25,
                    },
                ],
            },
            profile=profile,
            profile_status="collected",
        )
        with tempfile.TemporaryDirectory() as tmp:
            digest = build_inline_evidence_digest(request, Path(tmp))
        self.assertLessEqual(len(digest.encode("utf-8")), DIGEST_MAX_BYTES)
        self.assertIn("17.5x_slower", digest)
        self.assertNotIn("0.8x_slower", digest)

        lines = digest.splitlines()
        cummin_line = next(line for line in lines if "_Z11cummin_scanv" in line)
        matmul_line = next(line for line in lines if "_Z12matmul_blockv" in line)
        for flag in (
            "HIGH_SCALAR_STALL",
            "MULTI_LAUNCH",
            "LOW_BLOCK_DIM",
            "MIX_AIC_DISPATCH",
        ):
            self.assertIn(flag, cummin_line)
        self.assertNotIn("flags=", matmul_line)


class InlineProgrammerContextTests(unittest.TestCase):
    def test_inline_task_contract_case_matrix_and_missing_path_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = root / "tasks" / "level2" / "cummin"
            meta_dir = root / "tasks" / "metadata"
            task_dir.mkdir(parents=True)
            meta_dir.mkdir(parents=True)
            (task_dir / "proto.yaml").write_text(
                "operator:\n"
                "  name: Cummin\n"
                "  schema: cummin(Tensor self, int dim=0) -> (Tensor values, Tensor indices)\n",
                encoding="utf-8",
            )
            cases = [
                {
                    "case_id": i,
                    "input_shape": [[32, 64 * i]],
                    "dtype": "float16",
                    "attrs": {"dim": 0},
                }
                for i in range(1, 50)
            ]
            import yaml

            (task_dir / "cases.yaml").write_text(
                yaml.safe_dump({"cases": cases}), encoding="utf-8"
            )
            (meta_dir / "910b2.json").write_text(
                json.dumps(
                    {
                        "level2": {
                            "cummin": {
                                "1": {"baseline_perf_us": 12.5},
                                "2": {"baseline_perf_us": 24.75},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            real_task = SimpleNamespace(
                level="level2",
                slug="cummin",
                function_name="cummin",
                schema="fallback_schema(Tensor x) -> Tensor y",
                path=task_dir,
            )
            prompt = make_prompt_builder(real_task, probe_note="Tools")(
                candidate_request(OPTIMIZE), "Cummin"
            )
            self.assertIn("## Task Contract & Case Matrix", prompt)
            self.assertIn("cummin(Tensor self, int dim=0) -> (Tensor values, Tensor indices)", prompt)
            self.assertIn("12.500", prompt)
            self.assertIn("24.750", prompt)
            self.assertIn("more cases in cases.yaml", prompt)
            self.assertIn("instead of serially `cat`/`sed`-ing", prompt)
            contract_block = prompt.split("## Task Contract & Case Matrix", 1)[1].split("\n\n## ", 1)[0]
            self.assertLessEqual(
                len(("## Task Contract & Case Matrix" + contract_block).encode("utf-8")), 2400
            )

            (task_dir / "proto.yaml").unlink()
            fallback_prompt = make_prompt_builder(real_task, probe_note="Tools")(
                candidate_request(INITIAL), "Cummin"
            )
            self.assertIn("fallback_schema(Tensor x) -> Tensor y", fallback_prompt)

            missing_path_task = SimpleNamespace(
                function_name="cummin",
                slug="cummin",
                schema="cummin(Tensor x) -> Tensor y",
                path=root / "does_not_exist",
            )
            safe_prompt = make_prompt_builder(missing_path_task)(
                candidate_request(INITIAL), "Cummin"
            )
            self.assertIn("cummin(Tensor x) -> Tensor y", safe_prompt)

    def test_inline_submission_summary_and_candidate_service_passthrough(self) -> None:
        from control_plane.context.candidate_prompts import (
            SUBMISSION_SUMMARY_MAX_BYTES,
            summarize_submission_layout,
        )
        from control_plane.services.candidate import CandidateService
        from substrate.base import InvocationResult
        from substrate.registry import BackendRegistry

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspaces" / "candidate-0001"
            sub = ws / "submission"
            (sub / "cann_bench").mkdir(parents=True)
            (sub / "csrc" / "ops" / "cummin" / "op_kernel").mkdir(parents=True)
            (sub / "csrc" / "ops" / "cummin" / "op_plugin").mkdir(parents=True)
            (sub / "cann_bench" / "__init__.py").write_text(
                "def cummin(self, dim=0):\n    return None\n", encoding="utf-8"
            )
            (sub / "csrc" / "ops" / "cummin" / "CMakeLists.txt").write_text(
                "register_direct_launch_op(cummin KERNEL_SRCS op_kernel/cummin_kernel.cpp)\n",
                encoding="utf-8",
            )
            (sub / "csrc" / "ops" / "cummin" / "op_kernel" / "cummin_launch.h").write_text(
                'extern "C" void launch_cummin(void* stream);\n', encoding="utf-8"
            )
            (sub / "csrc" / "ops" / "cummin" / "op_kernel" / "cummin_kernel.cpp").write_text(
                '__global__ __aicore__ __vector__ void cummin_kernel(GM_ADDR x) {}\n',
                encoding="utf-8",
            )
            (sub / "csrc" / "ops" / "cummin" / "op_plugin" / "cummin_plugin.cpp").write_text(
                "void register_cummin_plugin() {}\n", encoding="utf-8"
            )

            summary = summarize_submission_layout(sub)
            self.assertLessEqual(len(summary.encode("utf-8")), SUBMISSION_SUMMARY_MAX_BYTES)
            self.assertIn("cann_bench/__init__.py", summary)
            self.assertIn("def cummin(self, dim=0):", summary)
            self.assertIn("register_direct_launch_op", summary)
            self.assertIn("launch_cummin", summary)
            self.assertIn("__global__ __aicore__ __vector__ void cummin_kernel", summary)
            self.assertIn("void register_cummin_plugin()", summary)

            captured_prompts: list[str] = []

            class FakeBackend:
                def invoke(self, req):
                    captured_prompts.append(req.prompt)
                    return InvocationResult(
                        status="completed",
                        provider="fake",
                        returncode=0,
                        timed_out=False,
                        final_message="SUMMARY:\nok\n",
                    )

            reg = BackendRegistry()
            reg.register("fake", lambda cfg: FakeBackend())
            svc = CandidateService(
                backend_kind="fake",
                workspace_root=root / "workspaces",
                source_relpath="submission/cann_bench/__init__.py",
                registry=reg,
                prepare_workspace=lambda req: ws,
                read_source=lambda w: b"source",
                prompt_builder=make_prompt_builder(TASK, probe_note="Tools"),
                operator="Cummin",
            )
            req = candidate_request(OPTIMIZE)
            orig_extra = dict(req.extra)
            out = svc.generate(req)
            self.assertTrue(out.ok)
            self.assertEqual(dict(req.extra), orig_extra)
            self.assertNotIn("submission_summary", req.extra)
            self.assertIn("## Parent ./submission Layout & Entry Signatures", captured_prompts[0])
            self.assertIn("cummin_kernel", captured_prompts[0])


class AicCubeMetricsAndDigestTests(unittest.TestCase):
    def test_extract_aic_counters_skips_duplicate_mte2_on_pure_aiv(self) -> None:
        from control_plane.context.planner_prompts import (
            DIGEST_MAX_BYTES,
            build_inline_evidence_digest,
        )
        from control_plane.contracts.planning import PlanningRequest
        from control_plane.contracts.profile_metrics import extract_profile_kernels

        profile = {
            "status": "ok",
            "cases": [
                {
                    "case_number": 1,
                    "kernels": [
                        {
                            "name": "pure_vec_kernel",
                            "accelerator_cores": ["AI_VECTOR_CORE"],
                            "block_dims": [48],
                            "p50_us": 50.0,
                            "raw_hardware_metrics": {
                                "pipe::aiv_vec_ratio": 82.0,
                                "pipe::mte2_ratio": 12.5,
                            },
                        },
                        {
                            "name": "fused_mix_cube_kernel",
                            "accelerator_cores": ["MIX_AIC"],
                            "block_dims": [24],
                            "mix_block_dims": [48],
                            "p50_us": 120.0,
                            "raw_hardware_metrics": {
                                "pipe::aic_mac_ratio": 74.5,
                                "pipe::aic_mte1_ratio": 61.0,
                                "pipe::aic_fixpipe_ratio": 28.0,
                                "pipe::aiv_vec_ratio": 15.0,
                            },
                            "hardware_metrics": {
                                "mte2_active_pct": 44.0,
                            },
                        },
                    ],
                }
            ],
        }
        kernels = extract_profile_kernels(profile)
        pure, mix = kernels[0], kernels[1]
        self.assertEqual(pure["aiv_mte2_ratio"], 12.5)
        self.assertIsNone(pure["aic_mte2_ratio"])
        self.assertIsNone(pure["aic_mac_ratio"])
        self.assertEqual(mix["aic_mac_ratio"], 74.5)
        self.assertEqual(mix["aic_mte1_ratio"], 61.0)
        self.assertEqual(mix["aic_mte2_ratio"], 44.0)
        self.assertEqual(mix["aic_fixpipe_ratio"], 28.0)

        request = PlanningRequest(
            phase=OPTIMIZE,
            task_name="Matmul",
            family_id="cube-fam",
            parent_node_id="node-1",
            parent_source_sha256="e" * 64,
            profile=profile,
            profile_status="collected",
        )
        with tempfile.TemporaryDirectory() as tmp:
            digest = build_inline_evidence_digest(request, Path(tmp))
        self.assertLessEqual(len(digest.encode("utf-8")), DIGEST_MAX_BYTES)
        pure_line = next(line for line in digest.splitlines() if "pure_vec_kernel" in line)
        mix_line = next(line for line in digest.splitlines() if "fused_mix_cube_kernel" in line)
        self.assertNotIn("aic_", pure_line)
        self.assertIn("aic_mac_ratio=74.5%", mix_line)
        self.assertIn("aic_mte1_ratio=61.0%", mix_line)
        self.assertIn("aic_mte2_ratio=44.0%", mix_line)
        self.assertIn("aic_fixpipe_ratio=28.0%", mix_line)


if __name__ == "__main__":
    unittest.main()
