"""Configuration and role-entry wiring for the unified planner contract.

No device, backend process or LLM is started.  These checks prove that the
shipped templates load through the real configuration/assembly functions and
that MCTS/linear resolve the programmer and planner roles.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from control_plane.configuration import load_config
from control_plane.controllers.mcts.config import budgets_from_config
from substrate.registry import role_backend
from control_plane.controllers.run_cannbench_session import controller_kind
from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.tools.capabilities import allowed_tools, auto_profile_enabled

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = ROOT / "control_plane" / "config" / "experiment.json.example"


class TemplateLoadingTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(TEMPLATE)

    def test_roles_are_programmer_and_planner_only(self):
        roles = self.config["roles"]
        self.assertEqual(sorted(roles), ["planner", "programmer"])
        self.assertNotIn("profiler", roles)
        self.assertNotIn("profile_analysis_agent", self.config)
        planner_kind, planner_cfg = role_backend(self.config, "planner")
        programmer_kind, _ = role_backend(self.config, "programmer")
        self.assertEqual(planner_kind, "codex")
        self.assertEqual(programmer_kind, "codex")
        self.assertEqual(planner_cfg["agent"]["backend"], "codex")

    def test_conditions_use_auto_profile_not_interactive_profiler(self):
        for name, condition in self.config["conditions"].items():
            self.assertNotIn("interactive_profiler", condition, name)
            self.assertIn("auto_profile", condition, name)
        self.assertTrue(auto_profile_enabled(self.config, "full"))
        self.assertFalse(auto_profile_enabled(self.config, "baseline"))

    def test_planner_profile_budgets_match_the_controller_config(self):
        budgets = budgets_from_config(self.config)
        self.assertEqual(budgets["min_family_candidates"], 3)
        self.assertEqual(budgets["planner_max_families"], 3)
        self.assertEqual(budgets["run_budget_seconds"], 21600)
        self.assertEqual(budgets["max_profile_collections_per_planning"], 1)
        self.assertNotIn("max_profile_sessions", budgets)
        fields = set(MCTSConfig.__dataclass_fields__)
        unknown = sorted(key for key in budgets if key not in fields)
        self.assertEqual(unknown, [])
        config = MCTSConfig(**{key: value for key, value in budgets.items() if key in fields})
        self.assertEqual(config.min_family_candidates, 3)
        self.assertEqual(config.planner_max_families, 3)

    def test_mcts_controller_entry_is_selected_by_default_and_linear_is_rejected(self):
        self.assertEqual(controller_kind(self.config), "mcts")
        with self.assertRaisesRegex(ValueError, "linear was removed"):
            controller_kind({"controller": {"kind": "linear"}})

    def test_legacy_profile_configuration_is_rejected_with_guidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiment.json"
            payload = json.loads(TEMPLATE.read_text())
            payload["profile_analysis_agent"] = {"enabled": True}
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "roles.planner"):
                load_config(path)
            payload = json.loads(TEMPLATE.read_text())
            name = next(iter(payload["conditions"]))
            payload["conditions"][name]["interactive_profiler"] = False
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "auto_profile"):
                load_config(path)
            payload = json.loads(TEMPLATE.read_text())
            payload["mcts"]["diagnostic_mode"] = "proactive"
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "planner owns diagnosis"):
                load_config(path)

    def test_programmer_tools_contain_no_profiler_mcp_tools(self):
        tools = allowed_tools(self.config, "full", include_memory=False)
        self.assertTrue(any("cannbench_evaluator" in tool for tool in tools))
        self.assertFalse(any("cannbench_profiler" in tool for tool in tools))
        self.assertFalse(any("analysis" in tool for tool in tools))

    def test_condition_capabilities_follow_flags_instead_of_name(self):
        self.assertFalse(any(tool.startswith("mcp__") for tool in allowed_tools(self.config, "baseline")))
        full_tools = allowed_tools(self.config, "full")
        self.assertIn("mcp__cannbench_evaluator__evaluate_cannbench_submission", full_tools)
        self.assertIn("mcp__experience__recall_experience", full_tools)
        self.config["conditions"]["full"].update(memory=False, interactive_evaluator=False)
        self.assertFalse(any(tool.startswith("mcp__") for tool in allowed_tools(self.config, "full")))


if __name__ == "__main__":
    unittest.main()
