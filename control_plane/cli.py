"""Unified CLI entry point for the control plane."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from control_plane.application import RunApplication
from control_plane.configuration import DEFAULT_CONFIG, ResolvedConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Control Plane CLI for Ascend C operator experiments")
    subparsers = parser.add_subparsers(dest="subcommand", help="Subcommand to execute")

    check_parser = subparsers.add_parser(
        "check-config", help="Inspect and validate effective configuration"
    )
    check_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    check_parser.add_argument("--condition", default="full")
    check_parser.add_argument("--device", type=int, default=0)

    run_parser = subparsers.add_parser("run", help="Run an operator experiment session")
    _add_run_arguments(run_parser)
    return parser


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--condition", required=True)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--lock", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "check-config":
        try:
            resolved = ResolvedConfig.resolve(args.config, condition=args.condition, logical_device=args.device)
            print(json.dumps(resolved.to_dict(), indent=2))
            return 0
        except Exception as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2

    if args.subcommand != "run":
        parser.print_help(sys.stderr)
        return 2

    app = RunApplication()
    result = app.run(
        condition=args.condition,
        operator=args.operator,
        device=args.device,
        config_path=args.config,
        profile_path=args.profile,
        lock_path=args.lock,
        run_dir=args.run_dir,
    )
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
