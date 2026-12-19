"""Tests for scripts/verify_code_hygiene.py and repository hygiene invariants."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.verify_code_hygiene import ROOT, check_repository


def _write(root: Path, rel_path: str, content: str) -> None:
    path = root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


class CodeHygieneCheckerTest(unittest.TestCase):
    def test_real_repository_passes_hygiene(self) -> None:
        report = check_repository(ROOT)
        self.assertTrue(report["ok"], msg=json.dumps(report["findings"], indent=2))

    def test_cli_json_flag_emits_valid_report(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "verify_code_hygiene.py"), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        payload = json.loads(proc.stdout)
        self.assertIn("ok", payload)
        self.assertIn("summary", payload)
        self.assertIn("findings", payload)
        self.assertEqual(proc.returncode, 0 if payload["ok"] else 1)

    def test_detects_synthetic_import_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "control_plane/__init__.py", "")
            _write(root, "control_plane/alpha.py", "from control_plane import beta\n")
            _write(root, "control_plane/beta.py", "from control_plane.alpha import something\n")
            report = check_repository(root)
            self.assertFalse(report["ok"])
            self.assertEqual(
                report["findings"]["import_cycles"],
                [["control_plane.alpha", "control_plane.beta"]],
            )

    def test_detects_layer_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "substrate/__init__.py", "")
            _write(root, "substrate/bad.py", "import control_plane.configuration\n")
            _write(root, "cannbench_adapter/__init__.py", "")
            _write(root, "cannbench_adapter/bad.py", "from kernelbench_eval import controller\n")
            _write(root, "control_plane/contracts/__init__.py", "")
            _write(root, "control_plane/contracts/bad.py", "import cannbench_adapter.evaluator\n")
            _write(root, "control_plane/memory/__init__.py", "")
            _write(root, "control_plane/memory/ok.py", "from cannbench_adapter.fsutil import utc_now\n")
            _write(root, "control_plane/memory/bad.py", "from control_plane.configuration import load_config\n")

            report = check_repository(root)
            rules = {item["rule"] for item in report["findings"]["layer_violations"]}
            self.assertEqual(
                rules,
                {
                    "substrate_no_upper_layers",
                    "cannbench_no_kernelbench",
                    "contracts_no_upper_or_adapter",
                    "memory_boundary",
                },
            )
            self.assertEqual(len(report["findings"]["layer_violations"]), 4)

    def test_detects_mutable_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root,
                "control_plane/bad_defaults.py",
                "def f(a=[]):\n    return a\n\n"
                "def g(*, b={}):\n    return b\n\n"
                "async def h(c={1}):\n    return c\n",
            )
            report = check_repository(root)
            self.assertEqual(len(report["findings"]["mutable_defaults"]), 3)

    def test_detects_oversized_directory_and_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(16):
                _write(root, f"tool_services/mod_{idx}.py", "VALUE = 1\n")
            for idx in range(16):
                _write(root, f"tests/unit/sample/test_{idx}.py", "VALUE = 1\n")
            _write(root, "substrate/huge.py", "\n".join(["x = 1"] * 805) + "\n")

            report = check_repository(root)
            dirs = {item["dir"] for item in report["findings"]["oversized_dirs"]}
            self.assertEqual(dirs, {"tool_services", "tests/unit/sample"})
            self.assertEqual(len(report["findings"]["oversized_files"]), 1)
            self.assertEqual(report["findings"]["oversized_files"][0]["file"], "substrate/huge.py")

    def test_detects_commented_out_code_banners_and_todos_without_string_false_positives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root,
                "control_plane/comments.py",
                'TEMPLATE = """\n'
                "# def inside_string():\n"
                "# --------------\n"
                "# -- inside_string ---\n"
                "# TODO: inside string\n"
                '"""\n'
                "# from byte-native fields so the adapter converts explicitly.\n"
                "# def dead_helper(x):\n"
                "# import os\n"
                "# return x + 1\n"
                "# ----------------\n"
                "# -- section ---\n"
                "# === another ===\n"
                "# TODO: remove this\n",
            )
            _write(
                root,
                "tests/unit/test_sample_comments.py",
                "# -- test section ---\n"
                "# def dead_test():\n"
                "# TODO: clean test\n",
            )
            report = check_repository(root)
            self.assertEqual(len(report["findings"]["commented_code"]), 4)
            self.assertEqual(len(report["findings"]["banner_comments"]), 4)
            self.assertEqual(len(report["findings"]["todo_comments"]), 2)

    def test_detects_nested_class_local_import_global_and_duplicate_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root,
                "control_plane/first.py",
                "COUNT = 0\n"
                "def _atomic_write_text(path, text):\n    pass\n\n"
                "def outer():\n"
                "    import json\n"
                "    global COUNT\n"
                "    class Inner:\n        pass\n"
                "    return json, Inner\n",
            )
            _write(
                root,
                "control_plane/second.py",
                "def _atomic_write_text(path, text):\n    pass\n",
            )
            report = check_repository(root)
            self.assertEqual(len(report["findings"]["nested_classes"]), 1)
            self.assertEqual(len(report["findings"]["local_import_violations"]), 1)
            self.assertEqual(len(report["findings"]["global_violations"]), 1)
            self.assertEqual(len(report["findings"]["duplicate_helpers"]), 1)
            self.assertEqual(report["findings"]["duplicate_helpers"][0]["name"], "_atomic_write_text")

    def test_vector_perf_knowledge_entry_is_indexed_and_bounded(self) -> None:
        knowledge_dir = ROOT / "control_plane" / "prompts" / "knowledge"
        vector_perf = knowledge_dir / "vector-perf.md"
        readme = knowledge_dir / "README.md"
        self.assertTrue(vector_perf.is_file())
        self.assertLessEqual(len(vector_perf.read_bytes()), 2500)
        self.assertIn("vector-perf.md", readme.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
