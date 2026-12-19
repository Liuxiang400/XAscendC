from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr

from control_plane.cli import build_parser, main


class CliTests(unittest.TestCase):
    def test_subcommand_options_are_scoped(self):
        with self.subTest("run"):
            args = build_parser().parse_args(
                ["run", "--condition", "baseline", "--operator", "Cummin", "--device", "1"]
            )
            self.assertEqual(
                ("run", "baseline", "Cummin", 1),
                (args.subcommand, args.condition, args.operator, args.device),
            )
        with self.subTest("check-config"):
            args = build_parser().parse_args(
                ["check-config", "--condition", "baseline", "--device", "1"]
            )
            self.assertEqual(
                ("check-config", "baseline", 1),
                (args.subcommand, args.condition, args.device),
            )

    def test_run_requires_condition_and_operator(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                build_parser().parse_args(["run"])
        self.assertEqual(2, raised.exception.code)

    def test_missing_subcommand_returns_usage_error(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(2, main([]))
