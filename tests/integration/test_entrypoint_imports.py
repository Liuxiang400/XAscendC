"""Regression tests for standalone Python entry-point imports and the
unified-planner wiring surface.

These checks are device-free: they assert that every entry point can be
imported for ``--help`` outside the repository, that the removed profiler
modules/services are not importable, and that the assembled tool allow-lists
contain no profiler MCP tools.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENTRYPOINTS = (
    "control_plane/controllers/run_cannbench_session.py",
    "kernelbench_eval/controller.py",
    "control_plane/controllers/run_mcts_session.py",
    "kernelbench_eval/services/evaluator.py",
    "kernelbench_eval/services/profiler.py",
    "kernelbench_eval/run_batch.py",
    "kernelbench_eval/import_task_specs.py",
    "kernelbench_eval/generate_eval_manifests.py",
    "tests/integration/check_environment.py",
    "tests/integration/prepare_runtime.py",
)

# Modules deleted by the unified-planner refactor (no MCP profiler service, no
# separate profiler role, no architecture portfolio, no ledger feedback).
REMOVED_MODULES = (
    "tool_services.cannbench_profiler",
    "tool_services.profiler_session",
    "control_plane.mcts.architecture_portfolio",
    "control_plane.agents",
    "control_plane.mcts.schemas.feedback",
    "control_plane.mcts.testing.fake_profiler",
    "control_plane.controllers.profile_phase",
    "control_plane.controllers.profiler_service",
    "control_plane.controllers.mcts_diagnostics",
    # Consolidated into shared contracts/memory packages.
    "control_plane.mcts.planning",
    "control_plane.mcts.schemas.evaluation",
    "control_plane.mcts.schemas.candidate",
    "control_plane.recall",
    "control_plane.mcts.backends",
    "control_plane.mcts.persistence",
    "control_plane.mcts.agents",
    "control_plane.mcts.testing",
    "control_plane.mcts.mvp",
    "control_plane.mcts",
    "control_plane.reme",
    "control_plane.reme_delivery",
    "control_plane.controllers.mcts_prompts",
    "control_plane.controllers.session_prompts",
    "control_plane.session_support",
    "control_plane.controllers.mcts_memory",
    "control_plane.controllers.mcts_assembly",
)


class StandaloneEntrypointImportTests(unittest.TestCase):
    def test_help_works_outside_repository_without_pythonpath(self) -> None:
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)

        for relative_path in ENTRYPOINTS:
            with (
                self.subTest(entrypoint=relative_path),
                tempfile.TemporaryDirectory() as cwd,
            ):
                result = subprocess.run(
                    [sys.executable, str(ROOT / relative_path), "--help"],
                    cwd=cwd,
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(
                    result.returncode,
                    0,
                    msg=(
                        f"{relative_path} failed outside the repository\n"
                        f"stdout:\n{result.stdout}\n"
                        f"stderr:\n{result.stderr}"
                    ),
                )


class RemovedModuleImportTests(unittest.TestCase):
    def test_removed_modules_have_no_source_files(self) -> None:
        # Check source files instead of importability: a stale ignored
        # ``__pycache__`` directory left after a git pull would otherwise turn
        # the old path into a namespace package and make this check flaky
        # depending on the developer's local cache state.
        for module in REMOVED_MODULES:
            with self.subTest(module=module):
                relative = Path(*module.split("."))
                module_file = ROOT / (relative.as_posix() + ".py")
                self.assertFalse(module_file.exists(), msg=f"{module}.py is still present")
                path = ROOT / relative
                if path.is_dir():
                    sources = sorted(p.relative_to(ROOT).as_posix() for p in path.rglob("*.py"))
                    self.assertEqual(
                        sources,
                        [],
                        msg=f"{module} still contains source files: {sources}",
                    )


class UnifiedPlannerWiringTests(unittest.TestCase):

    def test_capability_and_mcp_modules_expose_auto_profile_and_no_profiler_helpers(self) -> None:
        from control_plane import configuration
        from control_plane.tools import capabilities
        from control_plane.tools import mcp as mcp_module

        self.assertTrue(callable(capabilities.auto_profile_enabled))
        self.assertTrue(callable(capabilities.allowed_tools))
        self.assertTrue(callable(mcp_module.build_experience_mcp))
        self.assertFalse(hasattr(mcp_module, "mcp_config"))
        for module in (configuration, capabilities, mcp_module):
            for removed in (
                "has_profiler",
                "profile_analysis_enabled",
                "profile_agent_config",
                "requires_profile_intent",
            ):
                self.assertFalse(hasattr(module, removed), f"{module.__name__}.{removed}")

        config = {
            "agent": {"backend": "codex", "allow_subagents": False},
            "conditions": {
                "auto": {
                    "auto_profile": True,
                    "interactive_evaluator": True,
                    "memory": True,
                }
            },
        }
        tools = capabilities.allowed_tools(config, "auto")
        self.assertIn("Bash", tools)
        self.assertIn(
            "mcp__cannbench_evaluator__evaluate_cannbench_submission", tools
        )
        self.assertEqual(
            [tool for tool in tools if "profil" in tool.lower()],
            [],
        )


if __name__ == "__main__":
    unittest.main()
