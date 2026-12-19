"""Kernel-bench services receive their suite config independently of agent settings."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kernelbench_eval.configuration import load_suite
from kernelbench_eval import controller


class SuiteConfigurationTests(unittest.TestCase):
    def test_machine_override_selects_the_kernelbench_suite(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "suite.json"
            suite = {
                "hardware": {"cann_home": "/fixture/toolkit"},
                "evaluation_root": "kernelbench_eval",
            }
            path.write_text(json.dumps(suite))
            with patch.dict("os.environ", {"KERNELBENCH_CONFIG": str(path)}):
                self.assertEqual(load_suite(), suite)

    def test_mcp_evaluator_and_profiler_receive_the_separate_suite_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            suite = root / "suite.json"
            config = {
                "_config_path": str(root / "agent.json"),
                "batch": {},
                "conditions": {
                    "test": {
                        "interactive_evaluator": True,
                        "interactive_profiler": True,
                    }
                },
            }
            spec = {"name": "softplus"}
            with (
                patch.object(controller, "ROOT", root),
                patch.dict("os.environ", {"KERNELBENCH_CONFIG": str(suite)}),
            ):
                path = controller.mcp_config(
                    config, "test", spec, root / "workspace", 0, "test", "python"
                )
            servers = json.loads(path.read_text())["mcpServers"]
            actual = {
                name: server["args"][server["args"].index("--config") + 1]
                for name, server in servers.items()
            }
            self.assertEqual(
                actual,
                {"evaluator": str(suite.resolve()), "profiler": str(suite.resolve())},
            )
