"""MCTS wiring used by the real entry point and by device-free tests.

Connects the real Programmer role, the unified Planner role, the internal
controller-side profile collector and a deterministic evaluator to the MCTS
Controller.  ROOT expands one planned architecture per iteration, DEBUG
repairs a failed parent under its inherited plan, and OPTIMIZE runs one
planning batch (profile collection + planner) whose plans are assigned one
per child candidate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from control_plane.controllers.mcts.controller import MctsController
from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.persistence.run_store import RunStore


def build_mcts_controller(
    config: MCTSConfig,
    programmer,
    evaluator,
    run_dir: Optional[Path] = None,
    *,
    store: Optional[RunStore] = None,
    planner=None,
    profile_collector=None,
    memory_agent=None,
    search_memory=None,
    memory_service=None,
    operator: str = "",
    hardware: str = "",
    task_material_dir: Optional[Path] = None,
    clock=None,
) -> MctsController:
    """Assemble a controller; with ``run_dir`` the run is crash-safe.

    ``planner`` / ``profile_collector`` are optional only for focused search
    tests; without them the controller uses explicit deterministic fallback
    plans and records missing-profile status.
    """
    if store is None and run_dir is not None:
        store = RunStore(Path(run_dir))
    kwargs = {}
    if clock is not None:
        kwargs["clock"] = clock
    return MctsController(
        config=config,
        programmer=programmer,
        evaluator=evaluator,
        store=store,
        planner=planner,
        profile_collector=profile_collector,
        memory_agent=memory_agent,
        search_memory=search_memory,
        memory_service=memory_service,
        operator=operator,
        hardware=hardware,
        task_material_dir=task_material_dir,
        **kwargs,
    )
