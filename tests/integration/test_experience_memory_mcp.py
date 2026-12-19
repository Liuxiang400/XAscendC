"""Real experience-recall stdio MCP entry point backed by Skillbook store."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
from types import SimpleNamespace
import unittest

from control_plane.adapters.cannbench_experience import sync_observed
from control_plane.memory.skillbook import ExperiencePublisher, SkillbookConfig
from control_plane.tools.mcp import build_experience_mcp
from tool_services.experience_memory import SOURCE_TOOL_NAME, TOOL_NAME

ROOT = Path(__file__).resolve().parents[3]


class SkillbookExperienceMemoryMCPTests(unittest.TestCase):
    def _build_archive(self, files: dict[str, str]) -> tuple[bytes, str]:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            for name, content in files.items():
                data = content.encode("utf-8")
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        raw = buffer.getvalue()
        return raw, hashlib.sha256(raw).hexdigest()

    def _invoke(self, server: dict, messages: list[dict]) -> list[dict]:
        protocol = "".join(json.dumps(item) + "\n" for item in messages)
        completed = subprocess.run(
            [server["command"], *server["args"]],
            cwd=ROOT,
            input=protocol,
            text=True,
            capture_output=True,
            timeout=20,
            check=True,
        )
        return [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]

    def test_stdio_mcp_skillbook_v3_budgets_and_manifest_exemption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared"
            shared.mkdir()
            donor_run = root / "donor_run"
            donor_run.mkdir()
            active_run = root / "active_run"
            workspace = active_run / "workspaces" / "candidate-0001"
            (workspace / "task").mkdir(parents=True)

            files = {
                "kernel.cpp": "// kernel\nKERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);\nPipeBarrier<PIPE_V>();\n",
                "host.cpp": "// host\nvoid launch_matmul() {}\n",
                "tiling.h": "// tiling\nstruct Tiling {};\n",
                "build.py": "# build\n",
            }
            archive_bytes, digest = self._build_archive(files)
            (donor_run / "sources").mkdir()
            (donor_run / "sources" / digest).write_bytes(archive_bytes)

            bad_bytes, bad_digest = self._build_archive({
                "kernel.cpp": "// missing pipe barrier\n",
            })
            (donor_run / "sources" / bad_digest).write_bytes(bad_bytes)

            report = donor_run / "compile_failed.json"
            report.write_text(json.dumps({
                "total_cases": 2, "passed_cases": 0, "failed_cases": 0,
                "operators": [{"cases": [{"case_id": "c1", "status": "cascade",
                                           "error_msg": "error: EZ7777 invalid pipe barrier"}]}],
            }))

            settings = SkillbookConfig.parse({
                "memory_root": str(shared),
                "source_run_dirs": [str(donor_run)],
            })

            class MockClient:
                class _Completions:
                    @staticmethod
                    def create(model, messages):
                        payload = json.loads(messages[-1]["content"])
                        if payload["target_subkind"] == "positive_recipe":
                            body = {
                                "skip": False,
                                "title": "Conv2D SetFlag/WaitFlag sync pair",
                                "trigger_condition": "Conv2D MTE2/Vector barrier sync on 910b2",
                                "hardware_constraint": "910b2 requires SetFlag/WaitFlag between MTE2 and Vector.",
                                "strategy_rule": "When EZ7777 pipe barrier occurs on 910b2, insert SetFlag/WaitFlag sync pair between MTE2 and Vector.",
                                "code_snippet": "PipeBarrier<PIPE_V>();",
                                "keywords": ["910b2", "pipe_barrier", "ez7777", "setflag"],
                            }
                        else:
                            body = {
                                "skip": False,
                                "title": "EZ7777 invalid pipe barrier",
                                "trigger_condition": "Missing pipe barrier in Conv2D",
                                "hardware_constraint": "910b2 barrier rules",
                                "strategy_rule": "Insert SetFlag/WaitFlag sync pair.",
                                "code_snippet": "// missing pipe barrier",
                                "keywords": ["910b2", "ez7777"],
                            }
                        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(body)))])

                chat = SimpleNamespace(completions=_Completions())

            donor_pub = ExperiencePublisher(
                settings, donor_run, "Conv2D", "910b2", llm_client=MockClient(),
            )
            sync_observed(donor_pub, [
                {
                    "node_id": "node-000001", "parent_id": "node-000000",
                    "status": "COMPILE_ERROR", "source_sha256": bad_digest,
                    "raw_result": {"compile_success": False, "reports": {"compile_failed": str(report)}},
                },
                {
                    "node_id": "node-000002", "parent_id": "node-000001",
                    "status": "SUCCESS", "source_sha256": digest, "speedup": 1.3,
                    "agent_claim": "Insert SetFlag/WaitFlag sync pair between MTE2 and Vector.",
                    "raw_result": {"compile_success": True, "performance_completed": True},
                },
            ])

            mcp_path = build_experience_mcp(
                settings=settings, run_dir=active_run, operator="Matmul", hardware="910b2",
                role="programmer", budget_chars=settings.recall_max_chars,
                top_k=settings.recall_top_k, curated_top_k=settings.curated_top_k,
                curated_max_chars=settings.curated_max_chars,
                max_recall_calls=settings.max_recall_calls,
                max_source_calls=settings.max_source_calls,
            )(workspace, SimpleNamespace(generation_mode="initial", parent_status=""))
            server = json.loads(mcp_path.read_text())["mcpServers"]["experience"]

            skills_payload = json.loads((shared / "skills.json").read_text())
            self.assertEqual(skills_payload["schema_version"], "4.0")
            self.assertTrue((shared / "HANDBOOK.md").is_file())
            skill_id = next(
                sid for sid, entry in skills_payload["skills"].items()
                if entry.get("subkind") == "positive_recipe" and entry.get("source_ref") == digest
            )

            messages = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                    "name": TOOL_NAME, "arguments": {"query": "EZ7777 pipe barrier SetFlag"}}},
                {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
                    "name": TOOL_NAME, "arguments": {"query": "query 2"}}},
                {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
                    "name": TOOL_NAME, "arguments": {"query": "query 3"}}},
                {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {
                    "name": TOOL_NAME, "arguments": {"query": "query 4"}}},
                {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {
                    "name": TOOL_NAME, "arguments": {"query": "query 5"}}},
                {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {
                    "name": SOURCE_TOOL_NAME, "arguments": {"record_id": skill_id, "paths": []}}},
                {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {
                    "name": SOURCE_TOOL_NAME, "arguments": {"record_id": skill_id, "paths": ["kernel.cpp"]}}},
                {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {
                    "name": SOURCE_TOOL_NAME, "arguments": {"record_id": skill_id, "paths": ["host.cpp"]}}},
                {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {
                    "name": SOURCE_TOOL_NAME, "arguments": {"record_id": skill_id, "paths": ["tiling.h"]}}},
                {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {
                    "name": SOURCE_TOOL_NAME, "arguments": {"record_id": skill_id, "paths": ["build.py"]}}},
                {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {
                    "name": SOURCE_TOOL_NAME, "arguments": {"record_id": skill_id}}},
            ]

            responses = self._invoke(server, messages)
            self.assertEqual(responses[0]["result"]["serverInfo"]["name"], "experience")
            self.assertEqual([t["name"] for t in responses[1]["result"]["tools"]],
                             [TOOL_NAME, SOURCE_TOOL_NAME])

            first_recall = json.loads(responses[2]["result"]["content"][0]["text"])
            self.assertEqual(first_recall["status"], "ok")
            self.assertIn("[Skillbook]", first_recall["text"])
            self.assertIn(skill_id, first_recall["text"])
            self.assertIn("SetFlag/WaitFlag", first_recall["text"])
            self.assertEqual(first_recall["session_budget"]["call_limit"], 4)

            self.assertTrue(responses[6]["result"]["isError"])
            fifth_err = json.loads(responses[6]["result"]["content"][0]["text"])
            self.assertIn("4 per session", fifth_err["error"])

            manifest_resp = json.loads(responses[7]["result"]["content"][0]["text"])
            self.assertEqual(manifest_resp["text"], "")
            self.assertEqual(manifest_resp["source_budget"]["call_index"], 0)
            self.assertTrue(manifest_resp["source_budget"]["manifest_exempt"])
            self.assertEqual({f["path"] for f in manifest_resp["files"]}, set(files.keys()))

            for idx, fname in enumerate(["kernel.cpp", "host.cpp", "tiling.h", "build.py"], start=1):
                resp = json.loads(responses[7 + idx]["result"]["content"][0]["text"])
                self.assertEqual(resp["status"], "ok")
                self.assertIn(files[fname], resp["text"])
                self.assertEqual(resp["source_budget"]["call_index"], idx)
                self.assertFalse(resp["source_budget"]["manifest_exempt"])

            self.assertTrue(responses[12]["result"]["isError"])
            src_err = json.loads(responses[12]["result"]["content"][0]["text"])
            self.assertIn("4 per session", src_err["error"])


if __name__ == "__main__":
    unittest.main()
