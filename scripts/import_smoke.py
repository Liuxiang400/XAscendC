#!/usr/bin/env python3
"""Import-smoke the split modules so a broken header fails CI immediately."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODULES = [
    "control_plane.cli",
    "control_plane.application",
    "control_plane.assembly",
    "control_plane.configuration",
    "control_plane.run_budget",
    "control_plane.reporting",
    "control_plane.contracts",
    "control_plane.controllers",
    "control_plane.services",
    "control_plane.context",
    "control_plane.tools",
    "substrate",
    "substrate.agent",
    "substrate.config",
    "substrate.session",
    "substrate.workspace_guard",
    "control_plane.adapters",
    "control_plane.memory",
    "control_plane.memory.query",
    "control_plane.memory.handbook_curation",
    "control_plane.memory.eval_diagnostics",
    "control_plane.memory.retrieval",
    "control_plane.memory.skillbook",
    "control_plane.persistence",
    "control_plane.controllers.run_cannbench_session",
    "control_plane.controllers.run_mcts_session",
    "control_plane.context.candidate_prompts",
    "control_plane.context.planner_prompts",
    "control_plane.adapters.cannbench_workspace",
    "control_plane.memory.excerpts",
    "control_plane.controllers.mcts.config",
    "substrate.agent",
    "substrate.registry",
    "control_plane.tools.capabilities",
    "control_plane.tools.mcp",
    "control_plane.controllers.mcts.controller",
    "control_plane.contracts.planning",
    "control_plane.services.planning",
    "control_plane.controllers.mcts_bootstrap",
    "control_plane.persistence.controller_resume",
    "control_plane.adapters.cannbench_profile",
    "cannbench_adapter.fsutil",
    "cannbench_adapter.probe",
    "cannbench_adapter.evaluator",
    "cannbench_adapter.performance_history",
    "cannbench_adapter.locking",
    "cannbench_adapter.agent_feedback",
    "kernelbench_eval.configuration",
    "kernelbench_eval.controller",
    "kernelbench_eval.run_batch",
    "kernelbench_eval.services.profiler",
    "kernelbench_eval.services.evaluator",
]


def main() -> int:
    failed = 0
    for name in MODULES:
        try:
            importlib.import_module(name)
            print("OK", name)
        except Exception as exc:  # noqa: BLE001 - CI wants the type and message
            failed += 1
            print("FAIL", name, type(exc).__name__, exc)
    print(f"import_smoke: {len(MODULES) - failed}/{len(MODULES)} ok")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
