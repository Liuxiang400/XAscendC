"""Workspace routing and provenance checks for prompts and evidence references."""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from control_plane.context.workspace import provision_evidence_contract
from control_plane.context.candidate_prompts import make_prompt_builder
from control_plane.context.workspace import pack_submission_tree, WorkspaceManager
from control_plane.adapters.cannbench_workspace import WorkspaceFactory
from substrate.codex import _executor_suffix
from substrate.process import run_cli_process
from control_plane.persistence.artifacts import ContentAddressedStore
from control_plane.contracts.planning import INITIAL, OPTIMIZE, Plan, PlanningRequest
from cannbench_adapter.catalog import CannBenchCatalog
from cannbench_adapter.workspace import prepare_workspace
from scripts.extract_c220_api_cheatsheet import (
    generate_cheatsheet,
    generate_vec_math_cheatsheet,
)
from tests.support.cannbench_adapter import (
    make_locked_catalog,
    make_profile,
    make_scaffold,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PLAN_SOURCE = "csrc/ops/cummin/op_kernel/kernel.cpp"


def plan_dict(phase: str) -> dict:
    """The controller-assigned plan shape the prompt/workspace must render."""
    initial = phase == INITIAL
    return Plan(
        plan_id="plan-000001",
        phase=phase,
        family_id="family-vector-tiling",
        title="Output-tiled vector pipeline",
        bottleneck_kind="memory",
        bottleneck_basis="large tensors with low reuse",
        bottleneck_is_inference=initial,
        target_cases=(1,),
        change="Split rows across blocks and double-buffer UB input tiles.",
        source_locations=(PLAN_SOURCE,),
        work_partition="each block owns complete output rows",
        resource_limits="two UB input buffers",
        validation_focus="case 1 and a regression case",
        hardware_risk="UB overflow on the largest shape if tails are ignored",
        compute_unit="vector" if initial else "",
        dataflow="GM -> UB tile -> vector -> GM" if initial else "",
        sync_model="no cross-block synchronization" if initial else "",
        output_ownership="each output element is written by one block" if initial else "",
        applicable_shapes="all public cases" if initial else "",
    ).to_dict()


def plan_extra(phase: str) -> dict:
    plan = plan_dict(phase)
    return {
        "plan": plan,
        "plan_id": plan["plan_id"],
        "plan_family": plan["family_id"],
    }


class AgentWorkflowTests(unittest.TestCase):
    def test_canonical_intent_path_follows_backend_cwd(self):
        task = SimpleNamespace(function_name="cummin", slug="cummin")
        for submission_cwd in (True, False):
            request = SimpleNamespace(
                generation_mode="debug",
                extra=plan_extra(OPTIMIZE),
                parent_status="INCORRECT",
                feedback="case 1 failed",
                memory_excerpt="",
            )
            prompt = make_prompt_builder(
                task, submission_cwd=submission_cwd, probe_note="Tools enabled"
            )(request, "Cummin")
            prefix = "../" if submission_cwd else "./"
            # The plan-bound intent path and workspace inputs are stated.
            self.assertIn(f"`{prefix}change_intent.json`", prompt)
            self.assertIn(f"`{prefix}candidate_inputs.json`", prompt)
            self.assertIn(f"`{prefix}task/knowledge/README.md`", prompt)
            self.assertIn(f"`{prefix}task/feedback_summary.json`", prompt)
            self.assertIn('"plan_id"', prompt)
            self.assertIn('"source_locations"', prompt)
            self.assertIn('"deviations"', prompt)
            self.assertIn("blocker", prompt)
            # The slimmer prompt keeps the plan but drops the old protocol essay.
            self.assertNotIn("Initial workflow:", prompt)
            self.assertNotIn("falsifiable repair", prompt)
            self.assertNotIn("different conditions or new evidence", prompt)
            self.assertNotIn("architecture guard", prompt)

    def test_search_memory_marks_prior_candidate_source_unverified(self):
        task = SimpleNamespace(function_name="cummin", slug="cummin")
        request = SimpleNamespace(
            generation_mode="debug",
            extra=plan_extra(OPTIMIZE),
            parent_status="INCORRECT",
            feedback="case 1 failed",
            memory_excerpt="// file: csrc/ops/demo/op_kernel/demo_kernel.cpp\nkernel body",
        )
        prompt = make_prompt_builder(task, probe_note="Tools enabled")(request, "Cummin")
        self.assertIn("## Search Memory", prompt)
        self.assertIn("historical teaching material", prompt)
        self.assertIn("not the task's reference solution", prompt)

    def test_workspace_delivers_protocol_and_excludes_inherited_intent(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parent = root / "parent"
            (parent / "submission").mkdir(parents=True)
            (parent / "submission/kernel.cpp").write_text("source to inherit")
            (parent / "submission/change_intent.json").write_text(
                '{"hypothesis":"stale"}'
            )
            store = ContentAddressedStore(root / "sources")
            digest = store.put(pack_submission_tree(parent))
            request = SimpleNamespace(
                generation_mode="debug",
                parent_source_ref=digest,
                feedback="case 2 [precision_mismatch]",
                parent_node_id="parent",
                parent_status="INCORRECT",
                extra=plan_extra(OPTIMIZE),
            )
            factory = WorkspaceFactory(
                root / "workspaces", None, None, "Cummin", sources=store
            )

            def scaffold(profile, catalog, operator, workspace, **kwargs):
                (workspace / "submission").mkdir(parents=True)
                (workspace / "task").mkdir()
                (workspace / "task/cases.yaml").write_text("cases: [{case_id: 1}]\n")

            with patch(
                "control_plane.adapters.cannbench_workspace.prepare_task_workspace",
                side_effect=scaffold,
            ):
                workspace = factory(request)
            self.assertEqual(
                (workspace / "submission/kernel.cpp").read_text(), "source to inherit"
            )
            # Inherited metadata stays out of the submission tree, while the
            # controller prefills the plan binding the delivery review checks.
            self.assertFalse((workspace / "submission/change_intent.json").exists())
            intent = json.loads((workspace / "change_intent.json").read_text())
            self.assertEqual(intent["plan_id"], "plan-000001")
            self.assertEqual(intent["family_id"], "family-vector-tiling")
            self.assertEqual(intent["case_ids"], [1])
            self.assertEqual(intent["planned_source_locations"], [PLAN_SOURCE])
            self.assertEqual(intent["source_locations"], [])
            self.assertEqual(intent["deviations"], [])
            feedback = json.loads(
                (workspace / "task/feedback_summary.json").read_text()
            )
            self.assertEqual(feedback["schema_version"], 2)
            self.assertEqual(feedback["plan_id"], "plan-000001")
            inputs = json.loads((workspace / "candidate_inputs.json").read_text())
            self.assertEqual(
                inputs["paths"]["change_intent"],
                str(workspace.resolve() / "change_intent.json"),
            )
            self.assertEqual(inputs["plan_id"], "plan-000001")
            self.assertEqual(inputs["feedback_case_ids"], [2])
            reference = Path(inputs["paths"]["evidence_contract"])
            digest = inputs["evidence_contract_sha256"]
            self.assertEqual(hashlib.sha256(reference.read_bytes()).hexdigest(), digest)
            reference.write_text("stale evidence reference")
            self.assertEqual(provision_evidence_contract(workspace), digest)
            self.assertEqual(hashlib.sha256(reference.read_bytes()).hexdigest(), digest)
            self.assertFalse((workspace / "task/experiment_protocol").exists())

    def test_planning_workspace_writes_exact_recall_audit(self):
        text = "BEST RECORD: node-000028 | 20/20 | speedup=0.0449906694"
        payload = {
            "records": ["previous-run:node-000028"],
            "text": text,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "budget": {"soft": 6000, "used": len(text), "overflow": 0, "top1_forced": False},
            "audit": {"query": {"role": "planner"}},
            "skipped": [],
            "source": "reme",
        }
        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp) / "plan"
            manifest = WorkspaceManager().prepare_planning_workspace(
                workspace,
                PlanningRequest(
                    phase=INITIAL,
                    task_name="Op",
                    memory_excerpt=text,
                    memory_recall=payload,
                ),
            )
            audit = json.loads((workspace / "task/experience_recall.json").read_text())
            self.assertEqual(audit["text"], text)
            self.assertEqual(audit["text_sha256"], payload["text_sha256"])
            record = json.loads((workspace / "planning_request.json").read_text())
            self.assertEqual(record["memory_recall"]["path"], "task/experience_recall.json")
            self.assertEqual(record["memory_recall"]["text_sha256"], payload["text_sha256"])
            self.assertIn("task/experience_recall.json", manifest.file_hashes)

            legacy = Path(temp) / "legacy"
            WorkspaceManager().prepare_planning_workspace(
                legacy,
                PlanningRequest(
                    phase=INITIAL, task_name="Op", memory_excerpt="legacy lesson"
                ),
            )
            legacy_audit = json.loads((legacy / "task/experience_recall.json").read_text())
            self.assertEqual(legacy_audit["text"], "legacy lesson")
            self.assertEqual(legacy_audit["source"], "provided_excerpt")

    def test_workspace_uses_controller_recall_without_a_second_query(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parent = root / "parent"
            (parent / "submission").mkdir(parents=True)
            (parent / "submission/kernel.cpp").write_text("source to inherit")
            store = ContentAddressedStore(root / "sources")
            digest = store.put(pack_submission_tree(parent))
            text = "BEST RECORD: node-000028 | 20/20 | speedup=0.0449906694"
            payload = {
                "records": ["previous-run:node-000028"],
                "text": text,
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "budget": {"soft": 6000, "used": len(text), "overflow": 0, "top1_forced": False},
                "audit": {"query": {"role": "programmer"}},
                "skipped": [],
                "source": "reme+search_memory",
            }

            request = SimpleNamespace(
                generation_mode="optimize",
                parent_source_ref=digest,
                feedback="case 2 [precision_mismatch]",
                parent_node_id="parent",
                parent_status="SUCCESS",
                memory_excerpt=text,
                memory_recall=payload,
                extra=plan_extra(OPTIMIZE),
            )
            factory = WorkspaceFactory(
                root / "workspaces",
                None,
                None,
                "Cummin",
                sources=store,
            )

            def scaffold(profile, catalog, operator, workspace, **kwargs):
                (workspace / "submission").mkdir(parents=True)
                (workspace / "task").mkdir()
                (workspace / "task/cases.yaml").write_text("cases: [{case_id: 1}]\n")

            with patch(
                "control_plane.adapters.cannbench_workspace.prepare_task_workspace",
                side_effect=scaffold,
            ):
                workspace = factory(request)
            audit = json.loads((workspace / "task/experience_recall.json").read_text())
            self.assertEqual(audit["text"], text)
            self.assertEqual(audit["text_sha256"], payload["text_sha256"])
            inputs = json.loads((workspace / "candidate_inputs.json").read_text())
            self.assertEqual(
                inputs["paths"]["memory_recall"],
                str((workspace / "task/experience_recall.json").resolve()),
            )
            feedback = json.loads(
                (workspace / "task/feedback_summary.json").read_text()
            )
            self.assertEqual(
                feedback["experience_recall"]["text_sha256"], payload["text_sha256"]
            )

    def test_architecture_and_optimize_route_relevant_prompt(self):
        task = SimpleNamespace(function_name="cummin", slug="cummin")
        for mode in ("initial", "optimize"):
            phase = INITIAL if mode == "initial" else OPTIMIZE
            request = SimpleNamespace(
                generation_mode=mode,
                extra=plan_extra(phase),
                parent_status="SUCCESS",
                feedback="baseline",
                memory_excerpt="",
            )
            prompt = make_prompt_builder(
                task, submission_cwd=True, probe_note="Tools enabled"
            )(request, "Cummin")
            self.assertIn("plan-000001", prompt)
            self.assertIn("search_tree.json", prompt)
            self.assertIn("on-demand", prompt)
            self.assertIn("../task/feedback_summary.json", prompt)
            self.assertIn("smoke_result", prompt)
            self.assertIn("check_candidate", prompt)
            self.assertIn("source_matches_current", prompt)
            if mode == "initial":
                self.assertIn("Assigned architecture family", prompt)
                self.assertIn("Compute unit: vector", prompt)
            else:
                self.assertIn("exactly the assigned plan", prompt)
                self.assertIn("Change: Split rows across blocks", prompt)
                self.assertIn("probe_perf", prompt)
        suffix = _executor_suffix(True)
        self.assertNotIn("call the configured evaluator", suffix)
        self.assertIn("implement the assigned plan", suffix)
        self.assertIn("feedback tools", suffix)
        self.assertIn("do not finish with a running smoke job", suffix.lower())
        self.assertNotIn("record_optimization_intent", suffix)

    def test_backend_records_exact_stdin_after_suffix_and_material_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp)
            digest = provision_evidence_contract(workspace)
            prompt = "role prompt" + _executor_suffix(True)
            trace = workspace / "traces/programmer.jsonl"
            output = workspace / "stdin.txt"
            script = "import sys,pathlib; pathlib.Path(sys.argv[1]).write_text(sys.stdin.read())"
            result = run_cli_process(
                [sys.executable, "-c", script, str(output)],
                cwd=workspace,
                environment=os.environ.copy(),
                stdin_text=prompt,
                timeout_seconds=5,
                trace_path=trace,
                stderr_path=workspace / "traces/stderr.log",
            )
            self.assertEqual(result.returncode, 0)
            self.assertEqual(
                output.read_text(), trace.with_suffix(".prompt.md").read_text()
            )
            metadata = json.loads(trace.with_suffix(".prompt.json").read_text())
            self.assertEqual(
                metadata["prompt_sha256"], hashlib.sha256(prompt.encode()).hexdigest()
            )
            self.assertEqual(metadata["materials_sha256"], {"task/evidence_contract.md": digest})


class C220ApiCheatsheetTests(unittest.TestCase):
    def test_cheatsheet_exists_under_4kb_and_referenced_by_knowledge_docs(self):
        knowledge_dir = REPO_ROOT / "control_plane" / "prompts" / "knowledge"
        cheatsheet = knowledge_dir / "c220-api-cheatsheet.md"
        self.assertTrue(cheatsheet.is_file())
        raw = cheatsheet.read_bytes()
        self.assertLess(len(raw), 4096)
        text = raw.decode("utf-8")
        for api in ("Compare", "Select", "GatherMask", "MrgSort", "DataCopyPad", "Cast"):
            self.assertIn(api, text)
        self.assertNotIn("cummin", text.lower())
        self.assertNotIn("topk", text.lower())
        self.assertIn(
            "c220-api-cheatsheet.md",
            (knowledge_dir / "README.md").read_text(encoding="utf-8"),
        )
        self.assertIn(
            "c220-api-cheatsheet.md",
            (knowledge_dir / "dtype-api.md").read_text(encoding="utf-8"),
        )

    def test_extract_c220_api_cheatsheet_deterministic_on_fixture(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "basic_api"
            (root / "interface" / "micro_api").mkdir(parents=True)
            (root / "impl" / "dav_c220").mkdir(parents=True)
            (root / "interface" / "kernel_operator_vec_cmpsel_intf.h").write_text(
                "namespace AscendC {\n"
                "template <typename T, typename U, bool isSetMask = true>\n"
                "__aicore__ inline void Compare(const LocalTensor<U>& dst, const LocalTensor<T>& src0,\n"
                "    const LocalTensor<T>& src1, CMPMODE cmpMode, const uint64_t mask[], uint8_t repeatTime,\n"
                "    const BinaryRepeatParams& repeatParams);\n"
                "template <typename T, typename U, bool isSetMask = true>\n"
                "__aicore__ inline void Compare(const LocalTensor<U>& dst, const LocalTensor<T>& src0,\n"
                "    const LocalTensor<T>& src1, CMPMODE cmpMode, const uint64_t mask, uint8_t repeatTime,\n"
                "    const BinaryRepeatParams& repeatParams);\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "interface" / "kernel_operator_vec_vconv_intf.h").write_text(
                "namespace AscendC {\n"
                "template <typename T, typename U>\n"
                "__aicore__ inline void Cast(const LocalTensor<T>& dst, const LocalTensor<U>& src,\n"
                "    const RoundMode& roundMode, const uint32_t count);\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "interface" / "micro_api" / "kernel_micro_vec_binary_intf.h").write_text(
                "namespace AscendC { namespace MicroAPI {\n"
                "template <typename T = DefaultType, typename U> __simd_callee__ inline void Xor(U &dstReg);\n"
                "} }\n",
                encoding="utf-8",
            )
            (root / "impl" / "kernel_operator_vec_cmpsel_intf_impl.h").write_text(
                "template <typename T, typename U, bool isSetMask>\n"
                "__aicore__ inline void Compare(const LocalTensor<U>& dst, const LocalTensor<T>& src0,\n"
                "    const LocalTensor<T>& src1, CMPMODE cmpMode, const uint64_t mask[], uint8_t repeatTime,\n"
                "    const BinaryRepeatParams& repeatParams) {\n"
                "#if __NPU_ARCH__ == 2002\n"
                "    ASCENDC_ASSERT((SupportType<SrcPrimType, half>() && SupportType<DstPrimType, uint8_t>()), {});\n"
                "#elif __NPU_ARCH__ == 2201\n"
                "    ASCENDC_ASSERT((SupportType<SrcPrimType, half, float, int32_t>() && SupportType<DstPrimType, uint8_t>()), {});\n"
                "#endif\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "impl" / "dav_c220" / "kernel_operator_vec_vconv_impl.h").write_text(
                "__aicore__ inline void CastIntrinsicsImpl(__ubuf__ float* dst, __ubuf__ half* src,\n"
                "    const RoundMode& roundMode, uint8_t repeat, const UnaryRepeatParams& repeatParams) {}\n"
                "__aicore__ inline void CastIntrinsicsImpl(__ubuf__ uint8_t* dst, __ubuf__ int16_t* src,\n"
                "    const RoundMode& roundMode, uint8_t repeat, const UnaryRepeatParams& repeatParams) {\n"
                '    ASCENDC_REPORT_NOT_SUPPORT(false, "Cast from type int16_t to uint8_t");\n'
                "}\n",
                encoding="utf-8",
            )
            first = generate_cheatsheet(root)
            second = generate_cheatsheet(root)
            self.assertEqual(first, second)
            self.assertEqual(
                hashlib.sha256(first.encode("utf-8")).hexdigest(),
                hashlib.sha256(second.encode("utf-8")).hexdigest(),
            )
            self.assertLess(len(first.encode("utf-8")), 4096)
            self.assertIn("src:half/float/int32_t;dst:uint8_t", first)
            self.assertIn("half->{float}", first)
            self.assertNotIn("int16_t->{uint8_t}", first)
            self.assertIn("Xor [MicroAPI only", first)

    def test_workspace_copies_c220_cheatsheet_and_records_sha256(self):
        expected_bytes = (
            REPO_ROOT / "control_plane" / "prompts" / "knowledge" / "c220-api-cheatsheet.md"
        ).read_bytes()
        expected_sha = hashlib.sha256(expected_bytes).hexdigest()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 1)
            scaffold = make_scaffold(root)
            profile = make_profile(root, scaffold.parents[1], 1)
            catalog = CannBenchCatalog(lock, expected_count=1)
            workspace = root / "workspace"
            prepare_workspace(profile, catalog, "Op00", workspace)

            copied = workspace / "task" / "knowledge" / "c220-api-cheatsheet.md"
            self.assertTrue(copied.is_file())
            self.assertEqual(copied.read_bytes(), expected_bytes)

            knowledge_manifest = json.loads(
                (workspace / "task" / "knowledge" / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(knowledge_manifest["files_sha256"]["c220-api-cheatsheet.md"], expected_sha)
            task_manifest = json.loads(
                (workspace / "task" / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                task_manifest["device_knowledge"]["files_sha256"]["c220-api-cheatsheet.md"],
                expected_sha,
            )

    def test_vec_math_cheatsheet_and_knowledge_cards_deterministic_and_zero_leakage(self):
        knowledge_dir = REPO_ROOT / "control_plane" / "prompts" / "knowledge"
        vec_math_path = knowledge_dir / "c220-vec-math-cheatsheet.md"
        self.assertTrue(vec_math_path.is_file())
        raw = vec_math_path.read_bytes()
        self.assertLess(len(raw), 4096)

        basic_api_root = REPO_ROOT / "vendor" / "cann_headers" / "basic_api"
        generated = generate_vec_math_cheatsheet(basic_api_root)
        generated_again = generate_vec_math_cheatsheet(basic_api_root)
        self.assertEqual(generated, generated_again)
        self.assertEqual(raw.decode("utf-8"), generated)
        for token in (
            "ReduceMax",
            "ReduceMin",
            "ReduceSum",
            "WholeReduceMax",
            "WholeReduceMin",
            "WholeReduceSum",
            "BlockReduceMax",
            "BlockReduceSum",
            "CreateVecIndex",
            "Duplicate",
            "Brcb",
            "Exp",
            "Ln",
            "Sqrt",
            "Rsqrt",
            "Reciprocal",
            "Tanh",
            "Sigmoid",
            "ClampMax",
            "ClampMin",
            "Abs",
            "Axpy",
            "RoundMode",
            "DataCopyPad",
        ):
            self.assertIn(token, generated)

        readme = (knowledge_dir / "README.md").read_text(encoding="utf-8")
        new_cards = (
            "c220-vec-math-cheatsheet.md",
            "cube-vector-fusion.md",
            "vector-micro-idioms.md",
            "host-tiling-patterns.md",
        )
        forbidden_tokens = (
            "cummin",
            "top_k",
            "topk",
            "conv_2d",
            "mha",
            "gqa",
            "mla",
            "gru",
            "lstm",
            "arg_max",
            "dynamic_quant",
            "softmax",
        )
        for name in new_cards:
            card_path = knowledge_dir / name
            self.assertTrue(card_path.is_file(), f"missing knowledge card {name}")
            self.assertIn(name, readme)
            lowered = card_path.read_text(encoding="utf-8").lower()
            for token in forbidden_tokens:
                self.assertNotIn(token, lowered, f"leakage token {token!r} found in {name}")
