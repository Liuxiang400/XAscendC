"""Unified planning schema: parsing, inference labelling, fallbacks, alignment."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from control_plane.contracts.planning import (
    INITIAL,
    MAX_FORMAL_REPORT_CASES,
    OPTIMIZE,
    Plan,
    PlanningRequest,
    check_plan_alignment,
    fallback_initial_plans,
    fallback_optimization_plan,
    formal_case_report,
    format_plan_id,
    parse_initial_plans,
    parse_optimization_plans,
    render_initial_brief,
    render_plan,
    validate_plan_payload,
)
from tests.support.cannbench_profiler import write_final

REPORT_DIGEST = "40e657e876159f5d"
REPORT_RUN_ID = "20261017T164912Z-1e373c93"


def _report_layout(root: Path, *, elapsed: list[float] | None = None):
    """Real official report layout: <root>/reports/<digest>/runs/<run_id>/..."""
    run_dir = root / "evaluations" / "reports" / REPORT_DIGEST / "runs" / REPORT_RUN_ID
    final_path = write_final(run_dir, elapsed)
    performance_path = run_dir / "cann_performance_eval_fixture.json"
    performance_path.write_text(
        json.dumps(
            {
                "result_stage": "performance",
                "contains_performance": True,
                "operators": [],
            }
        ),
        encoding="utf-8",
    )
    manifest_path = run_dir / "evaluation_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "evaluation_run_id": REPORT_RUN_ID,
                "wheel_sha256": "c" * 64,
                "source_tree_sha256": "e" * 64,
                "task_sha256": "a" * 64,
                "device": "0",
                "runtime": {
                    "device": 0,
                    "environment": {"LD_LIBRARY_PATH": "x" * 4096},
                },
            }
        ),
        encoding="utf-8",
    )
    return run_dir, final_path, performance_path, manifest_path


def _adapter_summary(run_dir: Path, reports: dict) -> dict:
    return {
        "schema_version": 1,
        "status": "evaluated",
        "operator": "Op00",
        "function_name": "op_00",
        "final_passed": True,
        "official_evaluation_completed": True,
        "reports": reports,
        "evaluation_run_id": REPORT_RUN_ID,
        "evaluation_run_dir": str(run_dir),
        "evaluation_manifest": str(run_dir / "evaluation_manifest.json"),
    }


def _correctness_payload(final_path: Path) -> dict:
    """Correctness-only official report: no performance fields."""
    payload = json.loads(final_path.read_text(encoding="utf-8"))
    cases = [
        {
            key: value
            for key, value in case.items()
            if key not in {"elapsed_us", "baseline_perf_us", "speedup", "perf_score", "op_times"}
        }
        for case in payload["operators"][0]["cases"]
    ]
    return {
        "result_stage": "correctness",
        "contains_performance": False,
        "operators": [{"operator": "Op00", "cases": cases}],
    }


def _fail_one_case(payload: dict, number: int) -> dict:
    case = payload["operators"][0]["cases"][number - 1]
    case.update(
        status="failed",
        accuracy={"passed": False},
        failure_type="accuracy",
        error_msg="elementwise mismatch 7/64",
        elapsed_us=None,
        baseline_perf_us=None,
        speedup=None,
    )
    case.pop("op_times", None)
    payload["passed_cases"] = len(payload["operators"][0]["cases"]) - 1
    payload["failed_cases"] = 1
    payload["operators"][0]["passed_cases"] = payload["passed_cases"]
    payload["operators"][0]["failed_cases"] = 1
    return payload


def initial_family(family_id="vector-tiling", **overrides):
    payload = {
        "family_id": family_id,
        "name": "Output tiled vector pipeline",
        "bottleneck": {"kind": "memory", "basis": "large tensors, low reuse", "inference": False},
        "compute_unit": "vector",
        "work_partition": "split output rows across cores, one owner per row",
        "dataflow": "GM -> UB tile -> vector -> GM",
        "output_ownership": "exclusive output tiles",
        "sync_model": "none",
        "resource_limits": "two UB tiles per buffer plus tail",
        "applicable_shapes": "all cases",
        "target_cases": [1, 2],
        "change": "Implement an output-tiled vector kernel.",
        "source_locations": ["csrc/ops/op/op_kernel/kernel.cpp (new)"],
        "validation_focus": "case 2 boundary and a regression case",
        "hardware_risk": "UB overflow for the largest case",
    }
    payload.update(overrides)
    return payload


def optimize_plan_payload(**overrides):
    payload = {
        "title": "Overlap DMA with vector compute",
        "bottleneck": {"kind": "memory", "basis": "profile copy time dominates", "inference": False},
        "target_cases": [1, 3],
        "change": "Double-buffer the input tiles and start the next DMA earlier.",
        "source_locations": ["csrc/ops/op/op_kernel/kernel.cpp"],
        "work_partition": "keep output ownership",
        "resource_limits": "two UB input buffers",
        "validation_focus": "cases 1 and 3 plus case 2 regression",
        "hardware_risk": "queue depth may serialize on small tiles",
    }
    payload.update(overrides)
    return payload


class InitialPlanParsingTests(unittest.TestCase):
    def test_initial_plan_contract_is_optional_and_bottleneck_is_inference(self):
        text = json.dumps({"families": [initial_family()]})
        plans = parse_initial_plans(text)
        self.assertEqual(len(plans), 1)
        plan = plans[0]
        self.assertEqual(plan.phase, INITIAL)
        self.assertEqual(plan.family_id, "vector-tiling")
        # Initial bottleneck claims are always labelled as inferences.
        self.assertTrue(plan.bottleneck_is_inference)
        self.assertEqual(plan.target_cases, (1, 2))
        # A plan without a contract is still valid; it declares no steps.
        self.assertEqual(plan.required_steps, ())
        self.assertEqual(plan.falsifiers, ())
        self.assertIn("validation_focus", plan.to_dict())

    def test_initial_plans_cover_distinct_compute_units_and_are_truncated(self):
        text = json.dumps(
            {
                "families": [
                    initial_family("vector-a", compute_unit="vector"),
                    initial_family("cube-a", compute_unit="cube"),
                    initial_family("mix-a", compute_unit="mix"),
                    initial_family("vector-b", compute_unit="vector"),
                ]
            }
        )
        plans = parse_initial_plans(text, max_families=3)
        self.assertEqual([plan.family_id for plan in plans], ["vector-a", "cube-a", "mix-a"])
        self.assertEqual({plan.compute_unit for plan in plans}, {"vector", "cube", "mix"})

    def test_native_schema_is_closed_and_requires_positive_capacity(self):
        from control_plane.contracts.planning import planning_response_schema
        def check(node):
            if isinstance(node, dict):
                if node.get("type") == "object":
                    self.assertFalse(node["additionalProperties"])
                    self.assertEqual(set(node["required"]), set(node["properties"]))
                for value in node.values():
                    check(value)
            elif isinstance(node, list):
                for value in node:
                    check(value)
        for phase in (INITIAL, OPTIMIZE):
            check(planning_response_schema(phase, 2))
            with self.assertRaises(ValueError):
                planning_response_schema(phase, 0)

    def test_complete_final_object_required(self):
        valid = json.dumps({"families": [initial_family()]})
        for invalid in (valid + "}", "status\n" + valid,
                        json.dumps({"wrapper": {"families": [initial_family()]}}),
                        json.dumps({"plans": [initial_family()]}),
                        json.dumps({"families": [initial_family(), {}]})):
            with self.subTest(invalid=invalid):
                self.assertIsNone(parse_initial_plans(invalid))

    def test_missing_required_parts_are_rejected(self):
        self.assertIsNone(parse_initial_plans('{"families": []}'))
        self.assertIsNone(parse_initial_plans("not json"))
        broken = initial_family()
        broken.pop("target_cases")
        self.assertIsNone(validate_plan_payload(broken, phase=INITIAL))
        broken = initial_family()
        broken.pop("work_partition")
        self.assertIsNone(validate_plan_payload(broken, phase=INITIAL))
        broken = initial_family(compute_unit="scalar")
        self.assertIsNone(validate_plan_payload(broken, phase=INITIAL))
        broken = initial_family(family_id="")
        self.assertIsNone(validate_plan_payload(broken, phase=INITIAL))

    def test_unknown_bottleneck_becomes_unknown_not_fabricated(self):
        payload = initial_family(bottleneck={"kind": "quantum", "basis": "guess"})
        plan = validate_plan_payload(payload, phase=INITIAL)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.bottleneck_kind, "unknown")


class OptimizationPlanParsingTests(unittest.TestCase):
    def test_full_case_scope_and_step_scope_survive_parsing_and_rendering(self):
        payload = optimize_plan_payload()
        payload['target_cases'] = list(range(1, 21))
        payload['required_steps'] = [{'id': 'all-shapes', 'description': 'all supported shapes',
                                      'applies_to_cases': list(range(1, 21))}]
        plan = parse_optimization_plans(json.dumps({'plans': [payload]}), max_plans=1)[0]
        self.assertEqual(plan.target_cases, tuple(range(1, 21)))
        self.assertEqual(plan.required_steps[0]['applies_to_cases'], tuple(range(1, 21)))
        self.assertEqual(Plan.from_dict(plan.to_dict()).target_cases, tuple(range(1, 21)))
        payload['target_cases'] = list(range(1, 66))
        with self.assertRaisesRegex(ValueError, 'exceeds 64'):
            parse_optimization_plans(json.dumps({'plans': [payload]}), max_plans=1)

    def test_optimize_plans_inherit_family_and_keep_measured_evidence(self):
        text = json.dumps({"plans": [optimize_plan_payload(), optimize_plan_payload(title="Second plan")]})
        plans = parse_optimization_plans(text, max_plans=2, family_id="vector-tiling")
        self.assertEqual(len(plans), 2)
        self.assertEqual([plan.family_id for plan in plans], ["vector-tiling", "vector-tiling"])
        self.assertFalse(plans[0].bottleneck_is_inference)
        self.assertEqual(plans[0].source_locations, ("csrc/ops/op/op_kernel/kernel.cpp",))

    def test_optimize_plan_count_is_bounded_by_available_slots(self):
        text = json.dumps({"plans": [optimize_plan_payload(title=f"plan {i}") for i in range(4)]})
        plans = parse_optimization_plans(text, max_plans=1)
        self.assertEqual(len(plans), 1)

    def test_plan_requires_evidence_basis_and_source_locations(self):
        payload = optimize_plan_payload()
        payload.pop("source_locations")
        self.assertIsNone(validate_plan_payload(payload, phase=OPTIMIZE))
        payload = optimize_plan_payload()
        payload["bottleneck"].pop("basis")
        self.assertIsNone(validate_plan_payload(payload, phase=OPTIMIZE))

    def test_missing_profile_is_marked_as_inference(self):
        payload = optimize_plan_payload()
        payload["bottleneck"] = {"kind": "compute", "basis": "parent is slower than baseline"}
        plan = validate_plan_payload(payload, phase=OPTIMIZE)
        self.assertIsNotNone(plan)
        self.assertTrue(plan.bottleneck_is_inference)


class FallbackTests(unittest.TestCase):
    def test_initial_fallback_is_generic_not_reduction_only(self):
        plans = fallback_initial_plans(3)
        self.assertEqual(len(plans), 3)
        self.assertEqual([plan.family_id for plan in plans], [
            "fallback-vector-tiling",
            "fallback-cube-vector",
            "fallback-staged-pipeline",
        ])
        self.assertEqual({plan.compute_unit for plan in plans}, {"vector", "mix"})
        self.assertTrue(all(plan.is_fallback for plan in plans))
        for plan in plans:
            self.assertTrue(plan.target_cases)
            self.assertTrue(plan.source_locations)
            self.assertEqual(plan.phase, INITIAL)
            # A deterministic fallback declares no contract; plan execution for
            # it must stay unavailable instead of being judged implemented.
            self.assertEqual(plan.required_steps, ())
            self.assertEqual(plan.complexity, {})
            self.assertEqual(plan.fallback, {})
            self.assertEqual(plan.falsifiers, ())

    def test_optimize_fallback_profile_evidence_or_inference(self):
        with self.subTest("uses profile evidence when available"):
            profile = {"status": "ok", "cases": [{"case_number": 2, "diagnosis": {"bottleneck": "memory", "confidence": "high"}}]}
            plan = fallback_optimization_plan(
                family_id="vector-tiling",
                target_cases=(2, 4),
                profile=profile,
            )
            self.assertEqual(plan.phase, OPTIMIZE)
            self.assertEqual(plan.family_id, "vector-tiling")
            self.assertEqual(plan.bottleneck_kind, "memory")
            self.assertFalse(plan.bottleneck_is_inference)
            self.assertEqual(plan.target_cases, (2, 4))
            self.assertTrue(plan.is_fallback)
        with self.subTest("without profile is inference"):
            plan = fallback_optimization_plan(family_id="cube", target_cases=(1,))
            self.assertTrue(plan.bottleneck_is_inference)
            self.assertEqual(plan.bottleneck_kind, "unknown")
            self.assertIn("inferred from formal per-case latency only", plan.bottleneck_basis)

    def test_fallback_plan_ids_are_controller_owned(self):
        plan = fallback_initial_plans(1)[0]
        self.assertEqual(plan.plan_id, "")
        assigned = plan.with_plan_id(format_plan_id(7))
        self.assertEqual(assigned.plan_id, "plan-000007")
        self.assertEqual(Plan.from_dict(assigned.to_dict()), assigned)


def contract_initial_payload(**overrides):
    """One INITIAL family payload carrying the four plan-contract fields."""
    payload = initial_family()
    payload.update(
        {
            "required_steps": [
                {
                    "id": "stage-input",
                    "kind": "data_movement",
                    "description": "Stage GM input through UB queues",
                    "markers": ["ub_staging", "vector_path", "not-a-marker"],
                    "applies_to_cases": [1, 2],
                },
                {"id": "vector-add", "markers": ["vector_path"], "kind": "compute"},
                # Duplicate id and non-mapping entries are dropped.
                {"id": "vector-add", "markers": ["reduce_copy"]},
                "not-a-step",
                {"markers": ["ub_staging"]},
            ],
            "complexity": {
                "input_reads": "one staged read per tile",
                "scalar_ops_bound": 64,
                "work_growth": "linear in the input",
                "repeated_scan": "true",
                "free_form": "dropped",
            },
            "fallback": {
                "allowed": True,
                "scope_cases": [2],
                "condition": "only for the odd tail layout",
                "extra": "dropped",
            },
            "falsifiers": [
                {"condition": "case 2 is slower than the parent", "action": "replan"},
                {"condition": "", "action": "dropped"},
            ],
        }
    )
    payload.update(overrides)
    return payload


class PlanContractSchemaTests(unittest.TestCase):
    """The four contract fields are optional, tolerant and round-trip cleanly."""

    def test_contract_fields_are_normalized_without_static_markers(self):
        plan = validate_plan_payload(contract_initial_payload(), phase=INITIAL)
        self.assertIsNotNone(plan)
        self.assertEqual([step["id"] for step in plan.required_steps], ["stage-input", "vector-add"])
        first = plan.required_steps[0]
        self.assertNotIn("markers", first)
        self.assertEqual(first["kind"], "data_movement")
        self.assertEqual(first["applies_to_cases"], (1, 2))
        self.assertEqual(plan.complexity["scalar_ops_bound"], 64)
        self.assertIs(plan.complexity["repeated_scan"], True)
        self.assertNotIn("free_form", plan.complexity)
        self.assertEqual(plan.fallback["allowed"], True)
        self.assertEqual(plan.fallback["scope_cases"], (2,))
        self.assertEqual(plan.fallback["condition"], "only for the odd tail layout")
        self.assertNotIn("extra", plan.fallback)
        self.assertEqual(len(plan.falsifiers), 1)
        self.assertEqual(plan.falsifiers[0]["action"], "replan")

    def test_tolerant_missing_or_malformed_contract_fields(self):
        with self.subTest("malformed contract fields keep the plan valid"):
            payload = initial_family(
                required_steps="not-a-list",
                complexity=["not", "a", "mapping"],
                fallback=7,
                falsifiers={"condition": "not a list"},
            )
            plan = validate_plan_payload(payload, phase=INITIAL)
            self.assertIsNotNone(plan)
            self.assertEqual(plan.required_steps, ())
            self.assertEqual(plan.complexity, {})
            self.assertEqual(plan.fallback, {})
            self.assertEqual(plan.falsifiers, ())
        with self.subTest("old plan without contract loads with empty contract"):
            old = fallback_initial_plans(1)[0].to_dict()
            for key in ("required_steps", "complexity", "fallback", "falsifiers"):
                old.pop(key)
            plan = Plan.from_dict(old)
            self.assertEqual(plan.required_steps, ())
            self.assertEqual(plan.complexity, {})
            self.assertEqual(plan.fallback, {})
            self.assertEqual(plan.falsifiers, ())

    def test_plan_contract_roundtrips_through_dict(self):
        plan = validate_plan_payload(contract_initial_payload(), phase=INITIAL)
        dumped = plan.to_dict()
        # Deep JSON value conversion: no tuples leak into the serialized plan.
        self.assertIsInstance(dumped["required_steps"], list)
        self.assertNotIn("markers", dumped["required_steps"][0])
        self.assertIsInstance(dumped["fallback"]["scope_cases"], list)
        json.dumps(dumped)
        self.assertEqual(Plan.from_dict(json.loads(json.dumps(dumped))), plan)
        self.assertEqual(Plan.from_dict(plan.to_dict()), plan)


class RenderingTests(unittest.TestCase):
    def test_plan_rendering_contract(self):
        with self.subTest("initial brief and full plan render required fields"):
            plan = fallback_initial_plans(1)[0].with_plan_id("plan-000001")
            brief = render_initial_brief(plan)
            for text in ("Compute unit", "Work partition", "Dataflow", "Sync model", "Resource limits", "Validation focus"):
                self.assertIn(text, brief)
            optimize = fallback_optimization_plan(family_id="vector-tiling", target_cases=(1, 2)).with_plan_id("plan-000002")
            rendered = render_plan(optimize)
            for text in ("plan-000002", "Target cases: 1, 2", "Bottleneck", "Change:", "Source locations", "Hardware risk"):
                self.assertIn(text, rendered)
        with self.subTest("contract fields render in full plan and initial brief"):
            plan = validate_plan_payload(
                contract_initial_payload(), phase=INITIAL
            ).with_plan_id("plan-000009")
            rendered = render_plan(plan)
            for text in (
                "Required steps",
                "stage-input",
                "Complexity bound:",
                "scalar_ops_bound=64",
                "Fallback: allowed",
                "only for the odd tail layout",
                "Falsifiers:",
                "case 2 is slower than the parent",
            ):
                self.assertIn(text, rendered)
            brief = render_initial_brief(plan)
            for text in (
                "- Change:",
                "- Target cases: 1, 2",
                "- Source locations:",
                "- Required steps",
                "stage-input",
                "- Complexity bound:",
                "- Fallback: allowed",
                "- Falsifiers:",
            ):
                self.assertIn(text, brief)
        with self.subTest("missing contract renders explicitly unavailable"):
            rendered = render_plan(fallback_initial_plans(1)[0])
            self.assertIn("Required steps: (none declared", rendered)
            self.assertIn("Complexity bound: (not declared)", rendered)
            self.assertIn("Fallback: (not declared", rendered)
            self.assertIn("Falsifiers: (none declared)", rendered)


class PlanningRequestTests(unittest.TestCase):
    def test_request_rejects_invalid_inputs(self):
        with self.subTest("unknown phase and empty slots"):
            with self.assertRaises(ValueError):
                PlanningRequest(phase="unknown", task_name="op")
            with self.assertRaises(ValueError):
                PlanningRequest(phase=INITIAL, task_name="op", available_plans=0)
        with self.subTest("unknown plan kind"):
            with self.assertRaises(ValueError):
                PlanningRequest(phase=OPTIMIZE, task_name="op", plan_kind="rewrite")


class AlignmentTests(unittest.TestCase):
    def test_file_annotations_do_not_create_false_untouched_locations(self):
        path = 'csrc/ops/op/op_kernel/kernel.cpp'
        for annotation in (': geometry dispatch and slab launch loop', ':92', ' (new module)'):
            with self.subTest(annotation=annotation):
                result = check_plan_alignment({'source_locations': [path + annotation]},
                                              {path: b'old'}, {path: b'new'})
                self.assertEqual(result['planned_touched'], [path])
                self.assertEqual(result['planned_untouched'], [])

    def test_untouched_planned_locations_are_reported_advisory(self):
        plan = fallback_optimization_plan(
            family_id="f", target_cases=(1,)
        ).with_plan_id("plan-000001")
        plan = Plan.from_dict(
            {
                **plan.to_dict(),
                "source_locations": [
                    "csrc/ops/op/op_kernel/kernel.cpp",
                    "csrc/ops/op/op_kernel/missing.cpp",
                ],
            }
        )
        parent = {"csrc/ops/op/op_kernel/kernel.cpp": b"old", "csrc/ops/op/op_kernel/other.cpp": b"same"}
        child = {"csrc/ops/op/op_kernel/kernel.cpp": b"new", "csrc/ops/op/op_kernel/other.cpp": b"same"}
        alignment = check_plan_alignment(plan, parent, child)
        self.assertEqual(alignment["planned_touched"], ["csrc/ops/op/op_kernel/kernel.cpp"])
        self.assertEqual(alignment["planned_untouched"], ["csrc/ops/op/op_kernel/missing.cpp"])
        self.assertIn("Advisory", alignment["note"])
        self.assertEqual(alignment["changed_paths"], ["csrc/ops/op/op_kernel/kernel.cpp"])
        with self.subTest("changed paths are omission hints not a verdict"):
            plan = fallback_initial_plans(1)[0]
            alignment = check_plan_alignment(plan, {}, {"csrc/new.cpp": b"x"})
            self.assertEqual(alignment["changed_paths"], ["csrc/new.cpp"])
            self.assertEqual(alignment["planned_touched"], [])


class FormalCaseReportTests(unittest.TestCase):
    """Planner material must carry official per-case evidence, never raw reports."""

    def test_failed_case_keeps_false_passed_and_failure_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir, final_path, performance_path, _manifest = _report_layout(root)
            final_path.write_text(
                json.dumps(_fail_one_case(json.loads(final_path.read_text()), 2)),
                encoding="utf-8",
            )
            raw = _adapter_summary(
                run_dir, {"final": str(final_path), "performance": str(performance_path)}
            )
            raw["final_passed"] = False
            report = formal_case_report(raw, "INCORRECT")

        self.assertEqual(report["report_status"], "available")
        self.assertIs(report["final_passed"], False)
        failed = next(case for case in report["cases"] if case["case_number"] == 2)
        self.assertEqual(failed["status"], "failed")
        self.assertIs(failed["passed"], False)
        self.assertEqual(failed["failure_type"], "accuracy")
        self.assertIn("mismatch", failed["error"])
        # Missing timing is omitted, not zero-filled.
        for key in ("elapsed_us", "baseline_perf_us", "speedup"):
            self.assertNotIn(key, failed)
        self.assertEqual(report["coverage"]["failed_cases"], 1)
        self.assertEqual(report["coverage"]["passed_cases"], 3)

    def test_missing_performance_report_is_explicit_but_correctness_usable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir, final_path, _performance_path, _manifest = _report_layout(root)
            correctness_path = run_dir / "cann_correctness_eval_fixture.json"
            correctness_path.write_text(
                json.dumps(_correctness_payload(final_path)), encoding="utf-8"
            )
            raw = _adapter_summary(run_dir, {"correctness": str(correctness_path)})
            report = formal_case_report(raw, "SUCCESS")

        self.assertEqual(report["report_status"], "available")
        self.assertEqual(report["performance_status"], "unavailable")
        self.assertIn("performance", report["performance_error"])
        self.assertIsNone(report["speedup"])
        self.assertEqual(len(report["cases"]), 4)
        self.assertTrue(all(case["passed"] is True for case in report["cases"]))
        for case in report["cases"]:
            self.assertNotIn("elapsed_us", case)

    def test_missing_or_unreadable_report_is_explicitly_unavailable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained = {
                "status": "evaluated",
                "final_passed": True,
                "evaluation_run_id": "run-0001",
                "reports": {},
            }
            report = formal_case_report(retained, "SUCCESS")
            self.assertEqual(report["report_status"], "unavailable")
            self.assertIn("report", report["report_error"])
            self.assertEqual(report["cases"], [])
            self.assertEqual(report["performance_status"], "unavailable")
            # Adapter-recorded summary identity is retained, timing is not.
            self.assertEqual(report["status"], "evaluated")
            self.assertIs(report["final_passed"], True)
            self.assertEqual(report["evaluation_run_id"], "run-0001")
            self.assertIsNone(report["speedup"])

            missing = formal_case_report(
                {"status": "evaluated", "reports": {"final": str(root / "absent.json")}},
                "SUCCESS",
            )
            self.assertEqual(missing["report_status"], "unavailable")
            self.assertIn("missing or unreadable", missing["report_error"])

            corrupt = root / "cann_final_eval_corrupt.json"
            corrupt.write_text("{not json", encoding="utf-8")
            broken = formal_case_report(
                {"status": "evaluated", "reports": {"final": str(corrupt)}}, "SUCCESS"
            )
            self.assertEqual(broken["report_status"], "unavailable")
            self.assertIn("failed", broken["report_error"])
            self.assertEqual(broken["cases"], [])

            self.assertEqual(formal_case_report(None)["report_status"], "unavailable")

    def test_report_cases_are_capped(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir, final_path, performance_path, _manifest = _report_layout(
                root, elapsed=[float(index + 1) for index in range(MAX_FORMAL_REPORT_CASES + 6)]
            )
            raw = _adapter_summary(
                run_dir, {"final": str(final_path), "performance": str(performance_path)}
            )
            report = formal_case_report(raw, "SUCCESS")
        self.assertEqual(len(report["cases"]), MAX_FORMAL_REPORT_CASES)
        self.assertEqual(report["coverage"]["total_cases"], MAX_FORMAL_REPORT_CASES + 6)


class M4AntiAnchoringTests(unittest.TestCase):
    def _make_fixed_planner(self):
        import dataclasses

        class _FixedPlanner:
            def __init__(self) -> None:
                self.requests: list[PlanningRequest] = []
                self._seq = 0

            def plan(self, request: PlanningRequest) -> list[Plan]:
                self.requests.append(request)
                base = fallback_initial_plans(request.available_plans)
                plans: list[Plan] = []
                for idx, tmpl in enumerate(base):
                    self._seq += 1
                    fid = "shared-fam" if idx == 0 else f"fam-{self._seq}"
                    plans.append(
                        dataclasses.replace(
                            tmpl,
                            family_id=fid,
                            title=f"Plan {self._seq}",
                            memory_policy=request.memory_policy,
                            is_fallback=False,
                        )
                    )
                return plans

        return _FixedPlanner()

    def _make_simple_programmer(self):
        from control_plane.contracts.candidate import CandidateOutput

        class _SimpleProgrammer:
            def __init__(self) -> None:
                self.calls = 0
                self.seen_memory_policies: list[str] = []

            def generate(self, request) -> CandidateOutput:
                self.calls += 1
                self.seen_memory_policies.append(str(request.extra.get("memory_policy") or "inherit"))
                return CandidateOutput(
                    source=f"candidate-source-{self.calls}".encode(),
                    strategy_summary="Generated candidate",
                    session_id=f"s-{self.calls}",
                )

        return _SimpleProgrammer()

    def test_memory_free_root_branches_splits_initial_planning_and_dedupes_family_id(self) -> None:
        from control_plane.controllers.mcts.config import MCTSConfig
        from control_plane.controllers.mcts.controller import MctsController
        from tests.support.mcts_fakes.fake_evaluator import FakeEvaluator

        planner = self._make_fixed_planner()
        programmer = self._make_simple_programmer()
        cfg = MCTSConfig(
            planner_max_families=3,
            memory_free_root_branches=1,
            memory_free_branch_scope="branch_lineage",
            max_search_steps=3,
            min_family_candidates=1,
        )
        ctrl = MctsController(
            config=cfg, programmer=programmer, evaluator=FakeEvaluator(), planner=planner, operator="RmsNorm",
        )
        ctrl.run_search()
        self.assertEqual(ctrl._initial_plan_error, "")
        init_reqs = [r for r in planner.requests if r.phase == INITIAL]
        self.assertEqual(len(init_reqs), 2)
        self.assertEqual(init_reqs[0].available_plans, 2)
        self.assertEqual(init_reqs[0].memory_policy, "inherit")
        self.assertEqual(init_reqs[1].available_plans, 1)
        self.assertEqual(init_reqs[1].memory_policy, "disabled")

        initial_plans = ctrl._initial_plans
        self.assertEqual(len(initial_plans), 3)
        self.assertEqual(len({p.family_id for p in initial_plans}), 3)
        self.assertIn("shared-fam-nofb", [p.family_id for p in initial_plans])
        self.assertEqual([p.memory_policy for p in initial_plans], ["inherit", "inherit", "disabled"])
        self.assertIn("disabled", programmer.seen_memory_policies)

    def test_build_experience_mcp_omits_experience_server_when_memory_policy_disabled(self) -> None:
        from types import SimpleNamespace
        from control_plane.memory.skillbook import SkillbookConfig
        from control_plane.tools.mcp import build_experience_mcp

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem_root = root / "mem"
            mem_root.mkdir()
            run_dir = root / "run"
            ws = run_dir / "candidates" / "candidate-0001"
            (ws / "task").mkdir(parents=True)
            base_cfg = root / "base.json"
            base_cfg.write_text(json.dumps({"mcpServers": {"cannbench_feedback": {"command": "python"}}}))
            factory = build_experience_mcp(
                settings=SkillbookConfig.parse({"memory_root": str(mem_root)}),
                run_dir=run_dir, operator="RmsNorm", hardware="910b2", role="programmer",
                budget_chars=8000, top_k=6, curated_top_k=2, curated_max_chars=4000,
                base_factory=lambda *_: base_cfg,
            )
            disabled_path = factory(
                ws, SimpleNamespace(generation_mode="initial", parent_status="", extra={"memory_policy": "disabled"})
            )
            self.assertEqual(disabled_path, base_cfg)
            self.assertNotIn("experience", json.loads(disabled_path.read_text())["mcpServers"])

            enabled_path = factory(
                ws, SimpleNamespace(generation_mode="initial", parent_status="", extra={"memory_policy": "inherit"})
            )
            self.assertIn("experience", json.loads(enabled_path.read_text())["mcpServers"])

    def test_resume_rejects_changing_memory_free_root_branches(self) -> None:
        from control_plane.controllers.mcts.config import MCTSConfig
        from control_plane.controllers.mcts.controller import MctsController
        from control_plane.persistence.run_store import RunStore
        from tests.support.mcts_fakes.fake_evaluator import FakeEvaluator

        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp) / "run_resume")
            cfg1 = MCTSConfig(planner_max_families=3, memory_free_root_branches=1, max_search_steps=1, min_family_candidates=1)
            ctrl1 = MctsController(
                config=cfg1, programmer=self._make_simple_programmer(), evaluator=FakeEvaluator(),
                planner=self._make_fixed_planner(), store=store, operator="RmsNorm",
            )
            ctrl1.run()

            cfg2 = MCTSConfig(planner_max_families=3, memory_free_root_branches=0, max_search_steps=2, min_family_candidates=1)
            ctrl2 = MctsController(
                config=cfg2, programmer=self._make_simple_programmer(), evaluator=FakeEvaluator(),
                planner=self._make_fixed_planner(), store=store, operator="RmsNorm",
            )
            with self.assertRaisesRegex(ValueError, "memory_free_root_branches"):
                ctrl2.run_search()


if __name__ == "__main__":
    unittest.main()
