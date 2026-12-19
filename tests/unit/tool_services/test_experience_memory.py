"""Active experience recall: durable bounds and the real stdio entry point."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from control_plane.memory.skillbook import SkillbookConfig
from control_plane.tools.mcp import build_experience_mcp
from tool_services.experience_memory import ExperienceRecall, TOOL_NAME, SOURCE_TOOL_NAME


class ExperienceMemoryTests(unittest.TestCase):
    def settings(self, root, *, budget=4000, scene=None, base_factory=None, max_source_calls=None):
        memory_root = Path(root) / "shared"
        memory_root.mkdir(exist_ok=True)
        run = Path(root) / "run"
        workspace = run / "candidates" / "candidate-0001"
        (workspace / "task").mkdir(parents=True, exist_ok=True)
        if scene is not None:
            (workspace / "task/cases.yaml").write_text(json.dumps({"cases": scene}))
        cfg_dict = {"memory_root": str(memory_root)}
        if max_source_calls is not None:
            cfg_dict["max_source_calls"] = max_source_calls
        config = build_experience_mcp(
            settings=SkillbookConfig.parse(cfg_dict),
            run_dir=run, operator="Matmul", hardware="910b2", role="programmer",
            budget_chars=budget, top_k=3, curated_top_k=0, curated_max_chars=0,
            base_factory=base_factory,
        )(workspace, SimpleNamespace(generation_mode="initial", parent_status=""))
        server = json.loads(config.read_text())["mcpServers"]["experience"]
        args = server["args"]
        path = Path(args[args.index("--settings") + 1])
        digest = args[args.index("--settings-sha256") + 1]
        return path, digest, workspace, server

    def test_full_remaining_soft_budget_exact_results_and_restart_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, digest, workspace, _ = self.settings(tmp)
            service = ExperienceRecall(path, digest)
            first_text = "first capability\n" + "α" * 3700
            first = {"text": first_text, "records": ["source:node-000001"], "error": ""}
            service.publisher.recall_payload = mock.Mock(return_value=first)
            query = "fp16 blocked matrix multiply\nL1 double buffering, row-major output"
            answer = service.call(TOOL_NAME, {"query": query})
            self.assertEqual(service.publisher.recall_payload.call_args.kwargs["query_text"], query)
            self.assertEqual(service.publisher.recall_payload.call_args.kwargs["budget_chars"], 4000)
            self.assertEqual(answer["text"], first_text)
            self.assertEqual(answer["session_budget"]["call_limit"], 4)
            self.assertEqual(answer["text_sha256"], hashlib.sha256(first_text.encode()).hexdigest())
            projected = json.loads((workspace / "task/experience_recall.json").read_text())
            self.assertEqual(projected["query_text"], query)
            self.assertEqual(projected["records"], ["source:node-000001"])
            self.assertEqual(projected["text"], first_text)

            restarted = ExperienceRecall(path, digest)
            second_text = "another bounded capability summary"
            restarted.publisher.recall_payload = mock.Mock(return_value={
                "text": second_text, "records": ["source:node-000002"]})
            answer = restarted.call(TOOL_NAME, {"query": "pipeline matrix tiles"})
            self.assertEqual(restarted.publisher.recall_payload.call_args.kwargs["budget_chars"],
                             4000 - len(first_text))
            self.assertEqual(answer["text"], second_text)
            self.assertEqual(answer["session_budget"]["overflow"], 0)
            for idx in (3, 4):
                restarted.publisher.recall_payload = mock.Mock(return_value={
                    "text": f"summary {idx}", "records": []})
                self.assertEqual(restarted.call(TOOL_NAME, {"query": f"query {idx}"})["session_budget"]["call_index"], idx)
            rebuilt_path, rebuilt_digest, _, _ = self.settings(tmp)
            self.assertEqual(rebuilt_path, path)
            self.assertEqual(rebuilt_digest, digest)
            denied = ExperienceRecall(rebuilt_path, rebuilt_digest)
            denied.publisher.recall_payload = mock.Mock()
            rejected = denied.call(TOOL_NAME, {"query": "fifth"})
            self.assertTrue(rejected["_mcp_is_error"])
            self.assertIn("4 per session", rejected["error"])
            denied.publisher.recall_payload.assert_not_called()
            state_path = Path(json.loads(path.read_text())["state_path"])
            state = json.loads(state_path.read_text())
            self.assertEqual(len(state["calls"]), 4)
            self.assertEqual(state["calls"][0]["result"]["text"], first_text)

    def test_failed_and_interrupted_attempts_are_charged_before_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, digest, _, _ = self.settings(tmp)
            service = ExperienceRecall(path, digest)
            state_path = Path(json.loads(path.read_text())["state_path"])

            def fail(**_kwargs):
                state = json.loads(state_path.read_text())
                self.assertEqual(len(state["calls"]), 1)
                self.assertEqual(state["calls"][0]["status"], "pending")
                raise OSError("service unavailable")

            service.publisher.recall_payload = fail
            self.assertIn("OSError", service.call(TOOL_NAME, {"query": "matrix tiles"})["error"])
            restarted = ExperienceRecall(path, digest)
            restarted.publisher.recall_payload = mock.Mock(side_effect=KeyboardInterrupt)
            with self.assertRaises(KeyboardInterrupt):
                restarted.call(TOOL_NAME, {"query": "retry matrix tiles"})
            restarted2 = ExperienceRecall(path, digest)
            restarted2.publisher.recall_payload = mock.Mock(return_value={"text": "ok3", "records": []})
            restarted2.call(TOOL_NAME, {"query": "third"})
            restarted2.call(TOOL_NAME, {"query": "fourth"})
            denied = ExperienceRecall(path, digest)
            denied.publisher.recall_payload = mock.Mock()
            self.assertTrue(denied.call(TOOL_NAME, {"query": "fifth"})["_mcp_is_error"])
            denied.publisher.recall_payload.assert_not_called()

    def test_settings_identity_and_trusted_paths_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, digest, workspace, _ = self.settings(tmp)
            with self.assertRaises(ValueError):
                ExperienceRecall(path, "0" * 64)
            copied = workspace / "settings.json"
            copied.write_bytes(path.read_bytes())
            with self.assertRaises(ValueError):
                ExperienceRecall(copied, digest)
            values = json.loads(path.read_text())
            values["state_path"] = str(workspace / "task/accounting.json")
            path.write_text(json.dumps(values))
            with self.assertRaises(ValueError):
                ExperienceRecall(path, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_partial_recall_is_journaled_and_charged_without_claiming_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, digest, workspace, _ = self.settings(tmp)
            service = ExperienceRecall(path, digest)
            service.publisher.recall_payload = mock.Mock(return_value={
                "text": "search snippet only", "records": ["run:node-000001"],
                "status": "partial", "error": "whole note unavailable"})
            result = service.call(TOOL_NAME, {"query": "matrix tiles"})
            state = json.loads(Path(json.loads(path.read_text())["state_path"]).read_text())
            self.assertEqual(state["calls"][0]["status"], "partial")
            self.assertEqual(state["used_chars"], len(result["text"]))
            projected = json.loads((workspace / "task/experience_recall.json").read_text())
            self.assertEqual(projected["status"], "partial")

    def test_corrupt_or_differently_bound_state_does_not_refund_calls(self):
        for corrupt in (True, False):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as tmp:
                path, digest, _, _ = self.settings(tmp)
                service = ExperienceRecall(path, digest)
                service.publisher.recall_payload = mock.Mock(return_value={"text": "", "records": []})
                service.call(TOOL_NAME, {"query": "matrix tiles"})
                settings = json.loads(path.read_text())
                state_path = Path(settings["state_path"])
                if corrupt:
                    state_path.write_text("{incomplete")
                else:
                    settings["budget_chars"] += 1000
                    path.write_text(json.dumps(settings))
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                restarted = ExperienceRecall(path, digest)
                restarted.publisher.recall_payload = mock.Mock()
                answer = restarted.call(TOOL_NAME, {"query": "retry"})
                self.assertTrue(answer["_mcp_is_error"])
                restarted.publisher.recall_payload.assert_not_called()

    def _authorize_source(self, service, *, complete=True, hardware="910b2"):
        option = {"record_id": "donor:node-000001", "complete": complete,
                  "origin_channel": "candidate",
                  "record": {"run_id": "donor", "source_ref": "a" * 64,
                             "hardware": hardware, "private_field": "not for model"}}
        service.publisher.recall_payload = mock.Mock(return_value={
            "status": "ok", "text": "bounded summary", "records": [option["record_id"]],
            "source_options": [option]})
        return service.call(TOOL_NAME, {"query": "matrix tiles"})

    def test_source_budget_is_independent_and_duplicate_body_is_not_replayed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, digest, workspace, _ = self.settings(tmp, budget=100)
            service = ExperienceRecall(path, digest)
            answer = self._authorize_source(service)
            self.assertNotIn("record", answer["source_options"][0])
            self.assertNotIn("private_field", json.dumps(answer))
            state_path = Path(json.loads(path.read_text())["state_path"])
            state = json.loads(state_path.read_text())
            self.assertEqual(state["source_records"]["donor:node-000001"]["record"]["private_field"],
                             "not for model")
            text = "// file: kernel.cpp\n" + "x" * 5000
            loader = mock.Mock(return_value={"text": text, "complete": True,
                "archive_sha256": "a" * 64, "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "files": [{"path": "kernel.cpp", "bytes": 5000, "sha256": "b" * 64}],
                "selected_paths": ["kernel.cpp"]})
            service.publisher.recall_source_loader = loader
            first = service.call(SOURCE_TOOL_NAME, {"record_id": "donor:node-000001"})
            self.assertEqual(first["text"], text)
            self.assertEqual(first["source_budget"]["call_limit"], 4)
            self.assertEqual(json.loads(state_path.read_text())["used_chars"], len("bounded summary"))
            restarted = ExperienceRecall(path, digest)
            restarted.publisher.recall_source_loader = mock.Mock()
            duplicate = restarted.call(SOURCE_TOOL_NAME, {"record_id": "donor:node-000001",
                                                         "paths": ["kernel.cpp"]})
            self.assertEqual(duplicate["status"], "already_delivered")
            self.assertEqual(duplicate["text"], "")
            self.assertEqual(duplicate["result_ref"], first["result_ref"])
            restarted.publisher.recall_source_loader.assert_not_called()
            restarted.call(SOURCE_TOOL_NAME, {"record_id": "donor:node-000001"})
            restarted.call(SOURCE_TOOL_NAME, {"record_id": "donor:node-000001"})
            denied = restarted.call(SOURCE_TOOL_NAME, {"record_id": "donor:node-000001"})
            self.assertIn("4 per session", denied["error"])
            self.assertEqual(json.loads(Path(first["result_ref"]).read_text())["text"], text)
            self.assertTrue((workspace / "task/experience_source_calls/0002.json").is_file())

    def test_manifest_only_does_not_deduplicate_later_selected_body_and_is_quota_exempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, digest, workspace, _ = self.settings(tmp)
            service = ExperienceRecall(path, digest)
            self._authorize_source(service)
            manifest = [
                {"path": "f1.cpp", "bytes": 1, "sha256": "b" * 64},
                {"path": "f2.cpp", "bytes": 1, "sha256": "c" * 64},
                {"path": "f3.cpp", "bytes": 1, "sha256": "d" * 64},
                {"path": "f4.cpp", "bytes": 1, "sha256": "e" * 64},
            ]
            service.publisher.recall_source_loader = mock.Mock(return_value={
                "text": "", "complete": False, "files": manifest, "selected_paths": []})
            first = service.call(SOURCE_TOOL_NAME, {
                "record_id": "donor:node-000001", "paths": []})
            self.assertEqual(first["text"], "")
            self.assertFalse(first["complete"])
            self.assertEqual(first["source_budget"]["call_index"], 0)
            self.assertEqual(first["source_budget"]["call_limit"], 4)
            self.assertTrue(first["source_budget"]["manifest_exempt"])
            restarted = ExperienceRecall(path, digest)
            for idx, fname in enumerate(["f1.cpp", "f2.cpp", "f3.cpp", "f4.cpp"], start=1):
                restarted.publisher.recall_source_loader = mock.Mock(return_value={
                    "text": f"body-{fname}", "complete": False,
                    "files": manifest, "selected_paths": [fname]})
                res = restarted.call(SOURCE_TOOL_NAME, {
                    "record_id": "donor:node-000001", "paths": [fname]})
                self.assertEqual(res["status"], "ok")
                self.assertEqual(res["text"], f"body-{fname}")
                self.assertEqual(res["source_budget"]["call_index"], idx)
                self.assertFalse(res["source_budget"]["manifest_exempt"])
            denied = restarted.call(SOURCE_TOOL_NAME, {
                "record_id": "donor:node-000001", "paths": ["f5.cpp"]})
            self.assertTrue(denied["_mcp_is_error"])
            self.assertIn("4 per session", denied["error"])
            self.assertTrue((workspace / "task/experience_source_calls/0005.json").is_file())
            state = json.loads(Path(json.loads(path.read_text())["state_path"]).read_text())
            self.assertTrue(state["source_calls"][0]["manifest_only"])
            self.assertEqual(len(state["source_calls"]), 5)

    def test_source_only_accepts_this_sessions_complete_same_hardware_record(self):
        for complete, hardware in ((False, "910b2"), (True, "910b3")):
            with self.subTest(complete=complete, hardware=hardware), tempfile.TemporaryDirectory() as tmp:
                path, digest, _, _ = self.settings(tmp)
                service = ExperienceRecall(path, digest)
                service.publisher.recall_source_loader = mock.Mock()
                self._authorize_source(service, complete=complete, hardware=hardware)
                self.assertTrue(service.call(SOURCE_TOOL_NAME, {"record_id": "donor:node-000001"})["_mcp_is_error"])
                self.assertTrue(service.call(SOURCE_TOOL_NAME, {"record_id": "unrecalled:node-1"})["_mcp_is_error"])
                service.publisher.recall_source_loader.assert_not_called()

    def test_source_failures_and_interruption_are_charged_before_archive_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, digest, _, _ = self.settings(tmp)
            service = ExperienceRecall(path, digest)
            self._authorize_source(service)
            state_path = Path(json.loads(path.read_text())["state_path"])
            def fail(*args, **kwargs):
                self.assertEqual(json.loads(state_path.read_text())["source_calls"][0]["status"], "pending")
                raise ValueError("archive digest mismatch")
            service.publisher.recall_source_loader = fail
            self.assertIn("digest mismatch", service.call(SOURCE_TOOL_NAME, {"record_id": "donor:node-000001"})["error"])
            service = ExperienceRecall(path, digest)
            service.publisher.recall_source_loader = mock.Mock(side_effect=KeyboardInterrupt)
            with self.assertRaises(KeyboardInterrupt):
                service.call(SOURCE_TOOL_NAME, {"record_id": "donor:node-000001"})
            resumed = ExperienceRecall(path, digest)
            resumed.publisher.recall_source_loader = mock.Mock(return_value={"text": "ok3", "complete": True,
                "files": [{"path": "k.cpp", "bytes": 3, "sha256": "b" * 64}], "selected_paths": ["k.cpp"]})
            resumed.call(SOURCE_TOOL_NAME, {"record_id": "donor:node-000001"})
            resumed.call(SOURCE_TOOL_NAME, {"record_id": "donor:node-000001"})
            self.assertIn("4 per session", resumed.call(SOURCE_TOOL_NAME, {"record_id": "donor:node-000001"})["error"])
            self.assertEqual([c["status"] for c in json.loads(state_path.read_text())["source_calls"]],
                             ["failed", "pending", "completed", "completed"])

    def test_factory_merges_feedback_and_snapshots_scene_outside_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "feedback.json"
            feedback = {"command": "python", "enabled_tools": ["compile_check"]}
            base.write_text(json.dumps({"mcpServers": {"cannbench_feedback": feedback}}))
            scene = [{"case_id": 1, "shape": [16, 32, 64], "dtype": "float16"}]
            path, digest, workspace, _ = self.settings(
                tmp, scene=scene, base_factory=lambda *_: base)
            self.assertFalse(path.is_relative_to(workspace))
            state_path = Path(json.loads(path.read_text())["state_path"])
            self.assertFalse(state_path.is_relative_to(workspace))
            merged = json.loads(path.with_name("experience__programmer__candidate-0001.json").read_text())
            self.assertEqual(merged["mcpServers"]["cannbench_feedback"], feedback)
            (workspace / "task/cases.yaml").write_text("cases: []")
            service = ExperienceRecall(path, digest)
            self.assertEqual(service.publisher.scene, scene)

    def test_max_source_calls_zero_blocks_read_source_even_for_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, digest, _, _ = self.settings(tmp, max_source_calls=0)
            service = ExperienceRecall(path, digest)
            self._authorize_source(service)
            res = service.call(SOURCE_TOOL_NAME, {"record_id": "donor:node-000001", "paths": []})
            self.assertIn("disabled (max_source_calls=0)", res.get("error", ""))

    def test_v4_m4_decoupled_tier1_and_tier2_source_read_pools(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, digest, _, _ = self.settings(tmp)
            service = ExperienceRecall(path, digest)
            t1_opt = {
                "record_id": "hw-rule:910b2:ub-align",
                "complete": True,
                "origin_channel": "knowledge",
                "record": {"run_id": "donor1", "source_ref": "a" * 64, "hardware": "910b2", "tier": "hardware_general"},
            }
            t2_opt = {
                "record_id": "recipe:910b2:normalization:rms_norm",
                "complete": True,
                "origin_channel": "pattern_recipe",
                "record": {"run_id": "donor2", "source_ref": "b" * 64, "hardware": "910b2", "tier": "pattern_recipe"},
            }
            service.publisher.recall_payload = mock.Mock(return_value={
                "status": "ok", "text": "summary", "records": [t1_opt["record_id"], t2_opt["record_id"]],
                "source_options": [t1_opt, t2_opt],
            })
            service.call(TOOL_NAME, {"query": "rms_norm 910b2"})

            # Exhaust all 4 Tier 2 source calls -> Tier 1 reserve pool (1 call) MUST still be available!
            for idx in range(1, 5):
                service.publisher.recall_source_loader = mock.Mock(return_value={
                    "text": f"t2-body-{idx}", "complete": False,
                    "files": [{"path": f"f{idx}.cpp", "bytes": 10, "sha256": f"{idx}" * 64}],
                    "selected_paths": [f"f{idx}.cpp"],
                })
                res = service.call(SOURCE_TOOL_NAME, {"record_id": t2_opt["record_id"], "paths": [f"f{idx}.cpp"]})
                self.assertEqual(res["status"], "ok")
                self.assertEqual(res["source_budget"]["mode"], "decoupled")
                self.assertEqual(res["source_budget"]["channel"], "pattern_recipe")
                self.assertEqual(res["source_budget"]["tier2"]["used"], idx)
                self.assertEqual(res["source_budget"]["tier2"]["limit"], 4)

            # 5th Tier 2 call is rejected
            t2_denied = service.call(SOURCE_TOOL_NAME, {"record_id": t2_opt["record_id"], "paths": ["f5.cpp"]})
            self.assertTrue(t2_denied.get("_mcp_is_error"))
            self.assertIn("pattern_recipe", t2_denied["error"])

            # Restart service and verify Tier 1 reserve pool still allows 1 read, then blocks 2nd
            restarted = ExperienceRecall(path, digest)
            restarted.publisher.recall_source_loader = mock.Mock(return_value={
                "text": "t1-rule-body", "complete": True,
                "files": [{"path": "rule.cpp", "bytes": 12, "sha256": "c" * 64}],
                "selected_paths": ["rule.cpp"],
            })
            t1_ok = restarted.call(SOURCE_TOOL_NAME, {"record_id": t1_opt["record_id"], "paths": ["rule.cpp"]})
            self.assertEqual(t1_ok["status"], "ok")
            self.assertEqual(t1_ok["source_budget"]["channel"], "knowledge")
            self.assertEqual(t1_ok["source_budget"]["tier1"]["used"], 1)
            self.assertEqual(t1_ok["source_budget"]["tier1"]["limit"], 1)

            t1_denied = restarted.call(SOURCE_TOOL_NAME, {"record_id": t1_opt["record_id"], "paths": ["other.cpp"]})
            self.assertTrue(t1_denied.get("_mcp_is_error"))
            self.assertIn("knowledge", t1_denied["error"])

    def test_v4_m5_session_clock_wrapup_warning_and_experience_injection(self):
        import time
        from tool_services.session_clock import (
            attach_wrapup_warning,
            build_wrapup_warning,
            session_remaining_seconds,
        )

        with tempfile.TemporaryDirectory() as tmp:
            clock_path = Path(tmp) / "session_clock.json"
            now = time.time()

            # Before soft_wrapup_epoch -> no warning
            clock_path.write_text(json.dumps({
                "soft_wrapup_enabled": True,
                "session_start_epoch": now - 100.0,
                "hard_deadline_epoch": now + 900.0,
                "soft_wrapup_epoch": now + 600.0,
                "urgent_epoch": now + 780.0,
            }))
            self.assertIsNone(build_wrapup_warning(clock_path, now=now))
            self.assertAlmostEqual(session_remaining_seconds(clock_path, now=now), 900.0, places=2)

            # Between soft_wrapup_epoch and urgent_epoch -> soft_wrapup warning attached
            clock_path.write_text(json.dumps({
                "soft_wrapup_enabled": True,
                "session_start_epoch": now - 1300.0,
                "hard_deadline_epoch": now + 500.0,
                "soft_wrapup_epoch": now - 40.0,
                "urgent_epoch": now + 260.0,
            }))
            out = attach_wrapup_warning({"status": "ok"}, clock_path, now=now)
            self.assertEqual(out["session_wrapup_warning"]["level"], "soft_wrapup")
            self.assertIn("zero smoke runs", out["session_wrapup_warning"]["instruction"])
            self.assertIn("1 fast targeted smoke case", out["session_wrapup_warning"]["instruction"])

            # Past urgent_epoch -> urgent_finalize + ExperienceRecall attaches it on real call
            clock_path.write_text(json.dumps({
                "soft_wrapup_enabled": True,
                "session_start_epoch": now - 1740.0,
                "hard_deadline_epoch": now + 60.0,
                "soft_wrapup_epoch": now - 480.0,
                "urgent_epoch": now - 180.0,
            }))
            warn = build_wrapup_warning(clock_path, now=now)
            self.assertEqual(warn["level"], "urgent_finalize")
            self.assertAlmostEqual(session_remaining_seconds(clock_path, now=now), 60.0, places=2)

            path, digest, _, _ = self.settings(tmp)
            service = ExperienceRecall(path, digest, session_clock=clock_path)
            service.publisher.recall_payload = mock.Mock(return_value={"status": "ok", "text": "x", "records": []})
            res = service.call(TOOL_NAME, {"query": "rms_norm"})
            self.assertIn("session_wrapup_warning", res)
            self.assertEqual(res["session_wrapup_warning"]["level"], "urgent_finalize")


if __name__ == "__main__":
    unittest.main()
