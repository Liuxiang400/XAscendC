"""Memory selection remains explicit through the real MCP service."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class MemoryMCPTests(unittest.TestCase):
    def test_read_returns_only_the_configured_lesson_ids(self):
        for selected, pinned, expected in (
            (["allowed"], None, ["allowed"]),
            ([], None, []),
            (["unselected"], ["allowed"], ["allowed"]),
        ):
            with (
                self.subTest(selected=selected, pinned=pinned),
                tempfile.TemporaryDirectory() as temp,
            ):
                root = Path(temp)
                namespace = root / "memory"
                namespace.mkdir(parents=True)
                records = [
                    {
                        "memory_id": identity,
                        "content": "Mask unaligned tail transfers.",
                        "op": "softplus",
                        "category": "activation",
                        "tags": ["alignment"],
                    }
                    for identity in ("allowed", "unselected")
                ]
                (namespace / "canonical.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in records)
                )
                config = json.loads(
                    (ROOT / "control_plane/config/experiment.json.example").read_text()
                )
                config["experiment"]["memory_ids"] = selected
                config_path = root / "config.json"
                config_path.write_text(json.dumps(config))
                request = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_read",
                        "arguments": {"query": "alignment"},
                    },
                }
                environment = os.environ.copy()
                environment.pop("PYTHONPATH", None)
                environment.pop("ASCEND_EXP_EXPERIMENT_POLICY", None)
                if pinned is not None:
                    manifest = root / "experiment.json"
                    manifest.write_text(
                        json.dumps(
                            {
                                "isolated": True,
                                "memory_ids": pinned,
                            }
                        )
                    )
                    environment["ASCEND_EXP_EXPERIMENT_POLICY"] = str(manifest)
                process = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "tool_services/memory_server.py"),
                        "--run-id",
                        "test",
                        "--op",
                        "softplus",
                        "--category",
                        "activation",
                        "--memory-root",
                        str(root / "memory"),
                        "--config",
                        str(config_path),
                    ],
                    cwd=root,
                    env=environment,
                    input=json.dumps(request) + "\n",
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=True,
                )
                response = json.loads(process.stdout)
                payload = json.loads(response["result"]["content"][0]["text"])
                self.assertEqual(
                    [row["memory_id"] for row in payload["memories"]], expected
                )
