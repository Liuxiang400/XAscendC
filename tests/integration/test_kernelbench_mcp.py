"""Exercise moved MCP entry points with real stdio and stack configuration."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def exchange(service, workspace, messages):
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    process = subprocess.run(
        [
            sys.executable,
            str(ROOT / "kernelbench_eval/services" / f"{service}.py"),
            "--mcp",
            "--workspace",
            str(workspace),
            "--op",
            "softplus",
            "--config",
            str(ROOT / "kernelbench_eval/config/suite.json"),
        ],
        cwd=workspace,
        env=environment,
        input="".join(json.dumps(message) + "\n" for message in messages),
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    return [json.loads(line) for line in process.stdout.splitlines()]


class KernelbenchMCPTests(unittest.TestCase):
    def test_evaluator_reports_the_real_submission_gate_through_mcp(self):
        messages = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "evaluate_operator", "arguments": {}},
            },
        ]
        with tempfile.TemporaryDirectory() as temp:
            responses = exchange("evaluator", Path(temp), messages)
            verdict = json.loads(responses[1]["result"]["content"][0]["text"])
            self.assertEqual(
                (
                    responses[0]["result"]["serverInfo"]["name"],
                    verdict["stage"],
                    verdict["compile_success"],
                ),
                ("ascendc-evaluator", "submission_format", False),
            )

    def test_profiler_exposes_its_stack_specific_tools(self):
        with tempfile.TemporaryDirectory() as temp:
            responses = exchange(
                "profiler",
                Path(temp),
                [{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}],
            )
            self.assertEqual(
                {tool["name"] for tool in responses[0]["result"]["tools"]},
                {"analyze_operator_profile", "collect_operator_profile"},
            )
