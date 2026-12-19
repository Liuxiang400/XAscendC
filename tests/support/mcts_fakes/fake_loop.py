"""Deterministic fake closed loop: 30 iterations x 2 candidates, no LLM/NPU.

Usage:
    python3 -m tests.support.mcts_fakes.fake_loop
    python3 -m tests.support.mcts_fakes.fake_loop --run-dir artifacts/mcts/demo
    (re-run the same command to resume a crashed run)
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Optional, Tuple

from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.controllers.mcts.controller import SearchReport, MctsController
from control_plane.persistence.events import EventLog
from control_plane.persistence.run_store import RunStore
from .fake_evaluator import FakeEvaluator
from .fake_programmer import FakeProgrammer


def run_fake_search(
    iterations: int = 30,
    candidates_per_iteration: int = 2,
    seed: int = 17,
    event_log_path: Optional[Path] = None,
    config: Optional[MCTSConfig] = None,
    run_dir=None,
) -> Tuple[MctsController, SearchReport]:
    base = config or MCTSConfig()
    resolved = replace(
        base,
        max_search_steps=iterations,
        candidates_per_iteration=candidates_per_iteration,
    )
    store = RunStore(run_dir) if run_dir is not None else None
    event_log = EventLog(event_log_path) if event_log_path is not None else None
    controller = MctsController(
        config=resolved,
        programmer=FakeProgrammer(seed=seed),
        evaluator=FakeEvaluator(),
        event_log=event_log,
        store=store,
    )
    report = controller.run_search()
    return controller, report


def _main() -> None:
    parser = argparse.ArgumentParser(description="MCTS fake closed loop")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--candidates", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--run-dir",
        default=None,
        help="persist run artifacts and enable crash resume",
    )
    args = parser.parse_args()
    controller, report = run_fake_search(
        iterations=args.iterations,
        candidates_per_iteration=args.candidates,
        seed=args.seed,
        run_dir=args.run_dir,
    )
    print(f"stop_reason            : {report.stop_reason}")
    print(f"iterations_run         : {report.iterations_run}")
    print(f"nodes (excl. ROOT)     : {report.total_nodes}")
    print(f"generation_attempts    : {report.generation_attempts}")
    print(f"infrastructure_failures: {report.infrastructure_failures}")
    for status, count in sorted(report.status_counts.items()):
        print(f"  {status:<18}: {count}")
    print(f"best node              : {report.best_node_id}")
    best_speedup_text = (
        f"{report.best_speedup:.4f}" if report.best_speedup else "n/a"
    )
    print(f"best speedup           : {best_speedup_text}")
    best = (
        controller.tree.get(report.best_node_id)
        if report.best_node_id
        else None
    )
    if best is not None:
        print(f"best depth             : {best.depth}")
        print(f"best source sha256     : {best.source_sha256[:16]}...")


if __name__ == "__main__":
    _main()
