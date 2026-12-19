#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.config import DEFAULT_PROFILE
from control_plane.configuration import load_config


def controller_kind(config: dict) -> str:
    """Return the only supported controller kind."""
    controller = config.get("controller") or {}
    kind = str(controller.get("kind", "mcts")).strip().lower()
    if kind == "linear":
        raise ValueError("controller.kind=linear was removed; use controller.kind=mcts")
    if kind != "mcts":
        raise ValueError(f"unsupported controller kind {kind!r}")
    return kind


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one budgeted CANN Bench MCTS session")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--config", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--lock", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    controller_kind(config)
    from control_plane.controllers.run_mcts_session import run_mcts_session

    return run_mcts_session(
        args.condition,
        args.operator,
        args.device,
        args.config,
        args.profile or args.config,
        args.lock,
        run_dir=args.run_dir,
    ).exit_code


if __name__ == "__main__":
    raise SystemExit(main())
