from __future__ import annotations
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tool_services.resource_cleanup import (
    prune_workspace_heavy_dirs,
    sweep_orphan_evaluation_dirs,
)
from kernelbench_eval.services import environment as eval_environment


class ResourceCleanupTests(unittest.TestCase):
    def test_prune_keeps_submission_removes_build(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "submission").mkdir()
            (ws / "submission" / "operator.txt").write_text("x=1\n")
            (ws / "build_out").mkdir()
            (ws / "build_out" / "a.o").write_text("obj")
            (ws / "SoftplusCustom").mkdir()
            (ws / "SoftplusCustom" / "CMakeLists.txt").write_text("cmake")
            removed = prune_workspace_heavy_dirs(ws)
            self.assertTrue((ws / "submission" / "operator.txt").is_file())
            self.assertFalse((ws / "build_out").exists())
            self.assertFalse((ws / "SoftplusCustom").exists())
            self.assertTrue(removed)

    def test_sweep_orphan_eval_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            orphan = root / "interactive" / "softplus" / "softplus-abc12345"
            orphan.mkdir(parents=True)
            (orphan / "ops").mkdir()
            (orphan / "build").mkdir()
            keep = root / "interactive" / "softplus" / "1783911111.json"
            keep.write_text("{}\n")
            removed = sweep_orphan_evaluation_dirs(root)
            self.assertFalse(orphan.exists())
            self.assertTrue(keep.exists())
            self.assertEqual(
                removed, [str(Path("interactive/softplus/softplus-abc12345"))]
            )

    def test_eval_env_defaults_to_four_jobs(self):
        import os

        old = os.environ.pop("LLM4ASCENDC_BUILD_JOBS", None)
        try:
            env = eval_environment.build_eval_subprocess_env()
            self.assertEqual(env["LLM4ASCENDC_BUILD_JOBS"], "4")
            self.assertEqual(env["MAKEFLAGS"], "-j4")
            self.assertEqual(env["EVAL_OPS_BUILD_JOBS"], "4")
        finally:
            if old is not None:
                os.environ["LLM4ASCENDC_BUILD_JOBS"] = old


if __name__ == "__main__":
    unittest.main()
