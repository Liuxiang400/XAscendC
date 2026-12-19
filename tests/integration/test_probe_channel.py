"""P1 restricted-probe-channel tests.

The channel must stay restricted: no ASCEND_RT_VISIBLE_DEVICES passthrough,
no --privileged/--device flags (SoC-remap pitfall), budget-enforced, and it
must never invoke the official evaluator.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cannbench_adapter.probe import (
    PROBE_ENTRYPOINT,
    PROBE_KIT,
    PROBE_SCRIPT,
    build_probe_command,
    check_and_consume_budget,
    provision_probe_channel,
    render_probe_kit,
    render_probe_script,
)

REPO = Path(__file__).resolve().parents[2]


class RenderProbeScriptTest(unittest.TestCase):
    def setUp(self):
        self.script = render_probe_script(
            image="registry.test/cann-bench-eval:tag",
            repo_root=REPO,
            budget_path=Path("/run/probe_budget.json"),
            session_budget_path=Path("/ws/probe_budget.json"),
            default_timeout=90,
            max_total=15,
            max_per_session=5,
        )

    def test_delegates_everything_to_the_adapter_cli(self):
        # The script is rendered by the long-lived controller process, so any
        # launch shape embedded here would outlive the code change that fixed
        # it.  Only paths and caps may appear.
        with self.subTest("paths and caps only, delegated at every call"):
            self.assertIn("cannbench_adapter/probe.py", self.script)
            self.assertIn("--launch", self.script)
            self.assertIn("registry.test/cann-bench-eval:tag", self.script)
            self.assertIn("/run/probe_budget.json", self.script)
            self.assertIn("/ws/probe_budget.json", self.script)
            self.assertIn("--max-total 15", self.script)
            self.assertIn("--max-per-session 5", self.script)
            self.assertIn("--default-timeout 90", self.script)
            self.assertIn('"$@"', self.script)
            for stale in (
                "docker",
                "slurm-docker-run",
                "--entrypoint",
                "--mount",
                "build.sh",
            ):
                self.assertNotIn(
                    stale, self.script, f"{stale} must not be frozen into the workspace"
                )
        with self.subTest("never names the official evaluator"):
            self.assertNotIn("staged_eval", self.script)
            self.assertNotIn("run_evaluation", self.script)


class BuildProbeCommandTest(unittest.TestCase):
    def setUp(self):
        self.command = build_probe_command(
            launcher="/usr/local/bin/slurm-docker-run",
            workspace=Path("/ws/candidate-0001"),
            image="registry.test/cann-bench-eval:tag",
            timeout=90,
        )
        self.body = self.command[-1]

    def test_build_probe_command_keeps_a_restricted_launch_shape(self):
        joined = " ".join(self.command)
        with self.subTest("no device passthrough or privileged"):
            self.assertNotIn("ASCEND_RT_VISIBLE_DEVICES", joined)
            self.assertNotIn("--privileged", joined)
            self.assertNotIn("--device", joined)
            self.assertNotIn("--rm", joined)
        with self.subTest("keeps the image entrypoint and its toolkit env"):
            self.assertNotIn("--entrypoint", self.command)
            # set_env.sh exports ASCEND_OPP_PATH/ASCEND_AICPU_PATH and prepends
            # the toolkit lib64; a caller-supplied LD_LIBRARY_PATH would
            # truncate it.
            self.assertNotIn("LD_LIBRARY_PATH", joined)
            self.assertEqual(
                self.command[
                    self.command.index("registry.test/cann-bench-eval:tag") + 1 :
                ][:2],
                ["bash", "-c"],
            )
        with self.subTest("mounts at probe_ws not workspace"):
            # The eval image declares a VOLUME at /workspace; binding over it
            # fails with "Duplicate mount point" (seen live in RmsNorm round 1).
            self.assertIn("--mount", self.command)
            mount = self.command[self.command.index("--mount") + 1]
            self.assertEqual(mount, "/ws/candidate-0001:/probe_ws:rw")
            self.assertIn("cd /probe_ws", self.body)
        with self.subTest("builds then runs the probe under a timeout"):
            self.assertIn("bash build.sh --install", self.body)
            self.assertIn("timeout 90 python3 probe.py", self.body)


class BudgetTest(unittest.TestCase):
    def test_consume_increments_until_exhausted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe_budget.json"
            ok, msg = check_and_consume_budget(path, max_total=2)
            self.assertTrue(ok)
            self.assertEqual(json.loads(path.read_text())["used"], 1)
            ok, _ = check_and_consume_budget(path, max_total=2)
            self.assertTrue(ok)
            ok, msg = check_and_consume_budget(path, max_total=2)
            self.assertFalse(ok)
            self.assertIn("exhausted", msg)
            self.assertEqual(json.loads(path.read_text())["used"], 2)

    def test_malformed_file_still_allows_advisory_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe_budget.json"
            path.write_text("{corrupt")
            ok, _ = check_and_consume_budget(path, max_total=1)
            self.assertTrue(ok)


class ProvisionTest(unittest.TestCase):
    def test_provisions_script_kit_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "candidate-0001"
            ws.mkdir()
            budget = Path(tmp) / "run_probe_budget.json"
            provision_probe_channel(
                ws,
                image="img:1",
                repo_root=REPO,
                budget_path=budget,
                session_budget_path=ws / "probe_budget.json",
                max_total=20,
            )
            script = ws / PROBE_SCRIPT
            self.assertTrue(script.exists())
            self.assertTrue(
                script.stat().st_mode & 0o111, "run_probe.sh must be executable"
            )
            self.assertTrue((ws / PROBE_KIT).exists())
            self.assertEqual(
                json.loads(budget.read_text()), {"used": 0, "max_total": 20}
            )
            self.assertEqual(
                json.loads((ws / "probe_budget.json").read_text()),
                {"used": 0, "max_total": 6},
            )
            self.assertIn("img:1", script.read_text())

    def test_provision_is_idempotent_for_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            budget = Path(tmp) / "b.json"
            provision_probe_channel(
                ws,
                image="img:1",
                repo_root=REPO,
                budget_path=budget,
                session_budget_path=ws / "probe_budget.json",
            )
            check_and_consume_budget(budget, max_total=20)
            provision_probe_channel(
                ws,
                image="img:1",
                repo_root=REPO,
                budget_path=budget,
                session_budget_path=ws / "probe_budget.json",
            )
            self.assertEqual(json.loads(budget.read_text())["used"], 1)


class BudgetCliTest(unittest.TestCase):
    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            for expected in (0, 0, 3):  # two allowed, third refused
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(REPO / "cannbench_adapter" / "probe.py"),
                        "--budget-file",
                        str(path),
                        "--max-total",
                        "2",
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, expected)


class ProbeKitTest(unittest.TestCase):
    def test_kit_warns_about_the_builtin_op_gap(self):
        # Agents were reading the image's ACL 500001 as a bug in their own
        # kernel; the harness they copy has to say where it comes from.
        kit = render_probe_kit()
        compile(kit, "probe_kit.py", "exec")  # the template must be valid python
        self.assertIn("OPS_MODE=none", kit)
        self.assertIn("500001", kit)
        self.assertIn("import time", kit)


class ScriptBehaviourTest(unittest.TestCase):
    """Run the generated script's early-exit paths (no docker involved)."""

    def test_refuses_invalid_invocations_before_launching(self):
        with self.subTest("missing probe.py"):
            with tempfile.TemporaryDirectory() as tmp:
                ws = Path(tmp) / "ws"
                ws.mkdir()
                provision_probe_channel(
                    ws,
                    image="img:1",
                    repo_root=REPO,
                    budget_path=Path(tmp) / "b.json",
                    session_budget_path=ws / "probe_budget.json",
                    max_total=5,
                )
                proc = subprocess.run(
                    ["bash", str(ws / PROBE_SCRIPT)],
                    capture_output=True,
                    text=True,
                )
                # Distinct from a container launch failure, which would refund.
                self.assertEqual(proc.returncode, 4)
                self.assertIn("write probe.py first", proc.stdout + proc.stderr)
        with self.subTest("per-session budget exhausted with unlimited run budget"):
            with tempfile.TemporaryDirectory() as tmp:
                ws = Path(tmp) / "ws"
                ws.mkdir()
                budget = Path(tmp) / "b.json"
                provision_probe_channel(
                    ws,
                    image="img:1",
                    repo_root=REPO,
                    budget_path=budget,
                    session_budget_path=ws / "probe_budget.json",
                    max_total=0,
                    max_per_session=1,
                )
                (ws / "probe_budget.json").write_text(
                    json.dumps({"used": 1, "max_total": 1})
                )
                (ws / PROBE_ENTRYPOINT).write_text("print('hi')\n")
                proc = subprocess.run(
                    ["bash", str(ws / PROBE_SCRIPT)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 3)

    def test_launch_errors_refund_but_real_build_failures_charge(self):
        cases = (
            ("launch failure refunds both budgets", 126, True),
            ("real build failure still charges the budget", 1, False),
        )
        for name, launcher_exit, refunds in cases:
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                stub = Path(tmp) / "stub"
                stub.mkdir()
                (stub / "sudo").write_text(
                    '#!/usr/bin/env bash\n[ "$1" = "-n" ] && shift\nexec "$@"\n'
                )
                (stub / "slurm-docker-run").write_text(
                    f"#!/usr/bin/env bash\nexit {launcher_exit}\n"
                )
                for stub_name in ("sudo", "slurm-docker-run"):
                    (stub / stub_name).chmod(0o755)

                ws = Path(tmp) / "ws"
                ws.mkdir()
                budget = Path(tmp) / "b.json"
                provision_probe_channel(
                    ws,
                    image="img:1",
                    repo_root=REPO,
                    budget_path=budget,
                    session_budget_path=ws / "probe_budget.json",
                    max_total=5,
                )
                (ws / PROBE_ENTRYPOINT).write_text("print('hi')\n")
                proc = subprocess.run(
                    ["bash", str(ws / PROBE_SCRIPT)],
                    capture_output=True,
                    text=True,
                    env={**os.environ, "PATH": f"{stub}:{os.environ['PATH']}"},
                )
                self.assertEqual(proc.returncode, launcher_exit)
                if refunds:
                    self.assertIn("refunding budget", proc.stdout + proc.stderr)
                    self.assertEqual(json.loads(budget.read_text())["used"], 0)
                    self.assertEqual(
                        json.loads((ws / "probe_budget.json").read_text())["used"], 0
                    )
                else:
                    self.assertNotIn("refunding budget", proc.stdout + proc.stderr)
                    self.assertEqual(json.loads(budget.read_text())["used"], 1)


if __name__ == "__main__":
    unittest.main()
