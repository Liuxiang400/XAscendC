from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cannbench_adapter.agent_feedback import (
    AgentFeedbackRunner,
)
from cannbench_adapter.compile_check import RESULT_PREFIX
from cannbench_adapter.fsutil import atomic_write_json
from tool_services.cannbench_feedback import _tool_specs

from tests.support.feedback_tools import _StubRunner


class FeedbackToolSurfaceTest(unittest.TestCase):
    def test_batch_limits_report_counts_and_preserve_valid_case_ids(self):
        from tool_services.stdio_mcp import StdioMCP, _InvalidParams

        calls = []
        server = StdioMCP("feedback", _tool_specs(True),
                          lambda name, args: calls.append((name, args)) or args)
        advertised = server._dispatch({"jsonrpc": "2.0", "method": "tools/list"})["tools"]
        for name, limit in (("smoke_evaluate", 12), ("probe_perf", 3)):
            with self.subTest(tool=name):
                spec = next(tool for tool in advertised if tool["name"] == name)
                self.assertEqual(spec["inputSchema"]["properties"]["case_ids"]["maxItems"], limit)
                for count in (0, limit + 1):
                    before = len(calls)
                    bound = "minItems=1" if count == 0 else f"maxItems={limit}"
                    with self.assertRaisesRegex(_InvalidParams, f"received={count}, {bound}"):
                        server._dispatch({"jsonrpc": "2.0", "method": "tools/call", "params": {
                            "name": name, "arguments": {"case_ids": list(range(1, count + 1))}}})
                    self.assertEqual(len(calls), before)
                ids = list(range(limit, 0, -1))
                server._dispatch({"jsonrpc": "2.0", "method": "tools/call", "params": {
                    "name": name, "arguments": {"case_ids": ids}}})
                self.assertEqual(calls[-1], (name, {"case_ids": ids}))

    def test_tool_surface_gates_probe_perf_by_mode(self):
        with self.subTest(case="correctness_tools_always_available"):
            names = {item["name"] for item in _tool_specs(False)}
            self.assertEqual(
                names,
                {
                    "compile_check",
                    "smoke_evaluate",
                    "smoke_result",
                    "cancel_smoke",
                    "read_node_source",
                    "read_node_result",
                },
            )
        with self.subTest(case="perf_probe_optimize_only"):
            names = {item["name"] for item in _tool_specs(True)}
            self.assertEqual(
                names,
                {
                    "compile_check",
                    "smoke_evaluate",
                    "smoke_result",
                    "cancel_smoke",
                    "read_node_source",
                    "read_node_result",
                    "probe_perf",
                },
            )
            probe = next(item for item in _tool_specs(True) if item["name"] == "probe_perf")
            self.assertNotIn("timeout_seconds", probe["inputSchema"]["properties"])
            from tool_services.stdio_mcp import StdioMCP, _InvalidParams

            with patch("builtins.print"):
                server = StdioMCP(
                    "feedback",
                    _tool_specs(True),
                    lambda *_: self.fail("rejected request reached runner"),
                )
                with self.assertRaises(_InvalidParams):
                    server._dispatch(
                        {
                            "jsonrpc": "2.0",
                            "method": "tools/call",
                            "params": {
                                "name": "probe_perf",
                                "arguments": {"case_ids": [1], "timeout_seconds": 60},
                            },
                        }
                    )


class CompileCommandTest(unittest.TestCase):
    IMAGE = "registry.test/cann-bench-eval:tag"

    def test_image_entrypoint_is_kept_and_invoked_with_bash(self):
        runner = AgentFeedbackRunner.__new__(AgentFeedbackRunner)
        runner.profile = SimpleNamespace(docker_image=self.IMAGE, host_mode=False)
        runner.task = SimpleNamespace(function_name="cummin")
        with patch.dict(os.environ, {}, clear=True):
            command = AgentFeedbackRunner._compile_command(
                runner, Path("/tmp/snap"), Path("/tmp/.cannbench_compile_check.py")
            )
        # Overriding the entrypoint drops the CANN toolkit LD_LIBRARY_PATH that
        # torch_npu auto-load needs, which breaks build.sh's SoC detection.
        self.assertNotIn("--entrypoint", command)
        self.assertNotIn("/bin/bash", command)
        self.assertEqual(
            command[command.index(self.IMAGE) + 1 :],
            [
                "bash",
                "-c",
                "python3 -u /submission/.cannbench_compile_check.py "
                "--submission /submission --operator cummin",
            ],
        )


class CompileStatusTest(unittest.TestCase):
    def _compile_with_rc(self, returncode: int) -> tuple[dict, bool]:
        with tempfile.TemporaryDirectory() as temp:
            runner = _StubRunner(Path(temp))
            stdout = (
                ""
                if returncode in {126, 127}
                else RESULT_PREFIX
                + '{"status":"failed","phase":"build","error":"compiler diagnostic"}\n'
            )
            completed = subprocess.CompletedProcess([], returncode, stdout, "")
            with patch(
                "cannbench_adapter.agent_feedback.run_bounded", return_value=completed
            ):
                result = runner.compile_check()
            return result, (runner._root() / "compile.json").exists()

    def test_compile_status_classification_and_cache_policy(self):
        with self.subTest(case="launch_failure"):
            result, cached = self._compile_with_rc(126)
            self.assertEqual(result["status"], "infrastructure_error")
            self.assertFalse(cached, "a launcher failure must not be cached")
        with self.subTest(case="candidate_compile_error"):
            result, cached = self._compile_with_rc(1)
            self.assertEqual(result["status"], "compile_error")
            self.assertEqual(result["phase"], "build")
            self.assertTrue(cached)

    def test_old_build_only_cache_is_ignored(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = _StubRunner(Path(temp))
            cache = runner._root() / "compile.json"
            cache.parent.mkdir(parents=True)
            cache.write_text(
                '{"schema_version": 7, "source_sha256": "'
                + runner.source_digest
                + '", "status": "passed"}',
                encoding="utf-8",
            )
            completed = subprocess.CompletedProcess(
                [],
                1,
                RESULT_PREFIX
                + '{"status":"failed","phase":"install","error":"pip failed"}\n',
                "",
            )
            with patch(
                "cannbench_adapter.agent_feedback.run_bounded",
                return_value=completed,
            ):
                result = runner.compile_check()
            self.assertFalse(result.get("cached", False))
            self.assertEqual(result["phase"], "install")
            self.assertEqual(result["status"], "compile_error")

    def test_compile_failure_phases_are_distinct_errors(self):
        with self.subTest(case="import_failure_keeps_symbol_chain"):
            with tempfile.TemporaryDirectory() as temp:
                runner = _StubRunner(Path(temp))
                payload = (
                    RESULT_PREFIX + '{"status":"failed","phase":"import",'
                    '"error":"ImportError: Cannot import cann_bench._C",'
                    '"exception_chain":"ImportError: '
                    '/tmp/cann_bench/_C.abi3.so: undefined symbol: cummin_float"}\n'
                )
                completed = subprocess.CompletedProcess([], 43, payload, "")
                with patch(
                    "cannbench_adapter.agent_feedback.run_bounded",
                    return_value=completed,
                ):
                    result = runner.compile_check()
                self.assertEqual(result["status"], "compile_error")
                self.assertEqual(result["phase"], "import")
                self.assertIn("undefined symbol: cummin_float", result["exception_chain"])
        with self.subTest(case="registration_failure_is_not_build_pass"):
            with tempfile.TemporaryDirectory() as temp:
                runner = _StubRunner(Path(temp))
                payload = (
                    RESULT_PREFIX + '{"status":"failed","phase":"registration",'
                    '"error":"AttributeError: torch.ops.cann_bench.cummin"}\n'
                )
                completed = subprocess.CompletedProcess([], 44, payload, "")
                with patch(
                    "cannbench_adapter.agent_feedback.run_bounded",
                    return_value=completed,
                ):
                    result = runner.compile_check()
                self.assertEqual(result["status"], "compile_error")
                self.assertEqual(result["phase"], "registration")

    def test_primary_errors_lead_the_raw_tail(self):
        inner = (
            "/tmp/submission/csrc/ops/conv_2d/op_kernel/conv2d_direct_aiv.cpp:203:10: "
            "fatal error: 'matmul/tiling/matmul_tiling.h' file not found\n"
            "gmake[2]: *** [build.make:76: all_kernels_obj] Error 1\n"
            "[ERROR] 2026-10-28-21:47:05 (PID:1572047, Device:-1, RankID:-1) "
            "ERR99999 UNKNOWN applicaiton exception\n"
        )
        # The build wrapper embeds this log JSON-escaped on one line; both shapes
        # must surface the real diagnostics above the trailing ERR99999.
        escaped = RESULT_PREFIX + json.dumps(
            {"status": "failed", "phase": "build",
             "error": "candidate build exited with status 1", "stderr": inner}
        ) + "\n"
        for name, stderr in {"plain": inner, "json_escaped": escaped}.items():
            with self.subTest(shape=name), tempfile.TemporaryDirectory() as temp:
                runner = _StubRunner(Path(temp))
                completed = subprocess.CompletedProcess(
                    [],
                    1,
                    RESULT_PREFIX
                    + '{"status":"failed","phase":"build","error":"candidate build exited with status 1"}\n',
                    stderr,
                )
                with patch(
                    "cannbench_adapter.agent_feedback.run_bounded",
                    return_value=completed,
                ):
                    result = runner.compile_check()
                self.assertEqual(result["status"], "compile_error")
                self.assertIn("matmul_tiling.h' file not found", result["primary_errors"])
                self.assertNotIn("ERR99999", result["primary_errors"])
                self.assertIn("ERR99999", result["diagnostic_tail"])
                self.assertIn("primary_errors", result["primary_errors_note"])

    def test_runtime_checker_rejects_a_build_without_a_wheel(self):
        from cannbench_adapter.compile_check import __file__ as checker

        with tempfile.TemporaryDirectory() as temp:
            submission = Path(temp)
            build = submission / "build.sh"
            build.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            build.chmod(0o755)
            result = subprocess.run(
                [
                    sys.executable,
                    checker,
                    "--submission",
                    str(submission),
                    "--operator",
                    "cummin",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('"phase": "build"', result.stdout)
            self.assertIn("expected exactly one wheel", result.stdout)


class SmokeCommandTest(unittest.TestCase):
    @staticmethod
    def _reports_mount(command):
        for index, value in enumerate(command):
            if value == "--mount" and ":/reports:rw" in command[index + 1]:
                return Path(command[index + 1].split(":")[0])
        raise AssertionError("smoke launcher must mount its report directory")

    @staticmethod
    def _submission_mount(command):
        for index, value in enumerate(command):
            if value == "--mount" and ":/submission:rw" in command[index + 1]:
                return Path(command[index + 1].split(":")[0])
        raise AssertionError("smoke launcher must mount the submission")

    def test_non_host_smoke_uses_one_batched_eval_child(self):
        commands: list[list[str]] = []

        def fake_run(command, *args, **kwargs):
            commands.append(list(command))
            reports = self._reports_mount(command)
            snapshot = self._submission_mount(command)
            request = json.loads((snapshot / ".smoke-request.json").read_text())
            atomic_write_json(
                reports / "cann_correctness.json",
                {
                    "result_stage": "correctness",
                    "operators": [
                        {
                            "operator": "Cummin",
                            "cases": [
                                {
                                    "case_id": f"level1/cummin_{case}",
                                    "status": "success",
                                    "accuracy": {"output_results": []},
                                }
                                for case in request["case_ids"]
                            ],
                        }
                    ],
                },
            )
            atomic_write_json(
                reports / "progress.json",
                {
                    "phase": "complete",
                    "completed_case_ids": request["case_ids"],
                },
            )
            return subprocess.CompletedProcess(command, 0, "", "")

        with tempfile.TemporaryDirectory() as temp:
            runner = _StubRunner(Path(temp))
            task_dir = Path(temp) / "task"
            task_dir.mkdir()
            (task_dir / "cases.yaml").write_text(
                "cases:\n  - case_id: 1\n  - case_id: 8\n"
            )
            runner.task = SimpleNamespace(name="Cummin", case_count=30, path=task_dir)
            with (
                patch(
                    "cannbench_adapter.smoke_pipeline.run_bounded",
                    side_effect=fake_run,
                ),
                patch(
                    "cannbench_adapter.smoke_pipeline.guarded_command",
                    side_effect=lambda command, **kwargs: (command, {}),
                ),
                patch(
                    "cannbench_adapter.agent_feedback._smoke_case_ids",
                    return_value=[1],
                ),
                patch.dict(
                    os.environ, {"ASCEND_EXP_COMPILE_LAUNCHER": "/tmp/run_cluster.sh"}
                ),
            ):
                result = runner.smoke_evaluate([8, 1])

        self.assertEqual(len(commands), 1, "one launcher call for the whole batch")
        self.assertNotIn("--case-id", commands[0])
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["case_ids"], [8, 1])
        self.assertEqual(result["passed_cases"], 2)

    def test_no_evidence_or_launcher_failure_is_not_a_cached_verdict(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = _StubRunner(Path(temp))
            runner.task = SimpleNamespace(name="Cummin", case_count=30)
            for returncode in (0, 125):
                with (
                    patch(
                        "cannbench_adapter.smoke_pipeline.run_bounded",
                        return_value=subprocess.CompletedProcess([], returncode, "", ""),
                    ),
                    patch(
                        "cannbench_adapter.smoke_pipeline.guarded_command",
                        side_effect=lambda command, **kwargs: (command, {}),
                    ),
                    patch(
                        "cannbench_adapter.agent_feedback._smoke_case_ids",
                        return_value=[1],
                    ),
                    patch.dict(
                        os.environ,
                        {"ASCEND_EXP_COMPILE_LAUNCHER": "/tmp/run_cluster.sh"},
                    ),
                ):
                    result = runner.smoke_evaluate()
                expected = "no_evidence" if returncode == 0 else "infrastructure_error"
                self.assertEqual(result["status"], expected)
                self.assertFalse((runner._root() / "smoke.json").exists())

    def test_old_per_case_cache_is_ignored_after_grouping_change(self):
        from cannbench_adapter.smoke_pipeline import cached_cases

        with tempfile.TemporaryDirectory() as temp:
            runner = _StubRunner(Path(temp))
            cache = runner._root() / "smoke-cases/1.json"
            atomic_write_json(
                cache,
                {
                    "version": 9,
                    "source_sha256": runner.source_digest,
                    "runtime": {},
                    "case": {"case_id": "level1/cummin_1", "passed": True},
                },
            )
            self.assertIsNone(
                cached_cases(runner, [1], runner._static_result())
            )


class ProbeRenderFreshnessTest(unittest.TestCase):
    """A workspace provisioned by an older controller must not stay broken."""

    STALE = (
        "#!/usr/bin/bash\n"
        "# Restricted performance probe (generated by cannbench_adapter.probe).\n"
        "set -euo pipefail\n"
        'sudo -n "$(command -v slurm-docker-run)" --entrypoint /bin/bash \\\n'
        '    --mount "$WS:/probe_ws:rw" "IMG" /bin/bash -c "echo stale"\n'
    )

    def _runner(self, root: Path):
        workspace = root / "workspaces" / "candidate-0001"
        workspace.mkdir(parents=True)
        (root / "probe_budget.json").write_text('{"used": 3, "max_total": 80}')
        (workspace / "probe_budget.json").write_text('{"used": 1, "max_total": 5}')
        runner = _StubRunner(root / "evaluations")
        runner.workspace = workspace
        return runner

    def test_stale_embedded_render_is_replaced_by_the_delegating_stub(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = self._runner(Path(temp))
            script = runner.workspace / "run_probe.sh"
            script.write_text(self.STALE)
            self.assertEqual(runner._probe_script(), script)
            rendered = script.read_text()
            self.assertIn("--launch", rendered)
            self.assertNotIn("slurm-docker-run", rendered)
            self.assertIn("--max-total 80", rendered)
            self.assertIn("--max-per-session 5", rendered)

    def test_current_stub_is_left_alone(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = self._runner(Path(temp))
            script = runner.workspace / "run_probe.sh"
            script.write_text('# marker\nexec python3 probe.py --launch "$@"\n')
            runner._probe_script()
            self.assertIn("marker", script.read_text())

    def test_unprovisioned_workspace_is_reported_as_unavailable(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = self._runner(Path(temp))
            result = runner.probe_perf()
            self.assertEqual(result["status"], "unavailable")


class MidSessionVerificationCheckpointTest(unittest.TestCase):
    @staticmethod
    def _write_clock(path: Path, now: float, elapsed: float, timeout: float = 1000.0) -> None:
        start = now - elapsed
        atomic_write_json(
            path,
            {
                "session_id": "candidate-0001",
                "soft_wrapup_enabled": True,
                "session_start_epoch": start,
                "hard_deadline_epoch": start + timeout,
                "soft_wrapup_epoch": start + 0.80 * timeout,
                "urgent_epoch": start + 0.90 * timeout,
                "session_timeout_seconds": timeout,
            },
        )

    def test_checkpoint_thresholds_modes_and_terminal_smoke_suppression(self):
        import time
        from tool_services.session_clock import (
            attach_verification_checkpoint,
            attach_wrapup_warning,
            build_verification_checkpoint,
        )

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            workspace = root / "ws"
            workspace.mkdir()
            clock = root / "session_clock.json"
            now = time.time()

            # Before 0.45 * timeout and < 25 tool calls -> no checkpoint.
            atomic_write_json(workspace / "candidate_inputs.json", {"generation_mode": "initial"})
            self._write_clock(clock, now, elapsed=440.0, timeout=1000.0)
            self.assertIsNone(
                build_verification_checkpoint(clock, workspace=workspace, tool_calls_used=24, now=now)
            )

            # Triggers on tool_calls_used >= 25 even before 0.45 * timeout.
            cp_calls = build_verification_checkpoint(
                clock, workspace=workspace, tool_calls_used=25, now=now
            )
            self.assertIsNotNone(cp_calls)
            self.assertEqual(cp_calls["level"], "mid_session_smoke_required")
            self.assertIn("compile_check", cp_calls["instruction"])
            self.assertIn("smoke_evaluate", cp_calls["instruction"])

            # Triggers on elapsed >= 0.45 * timeout in initial and debug modes.
            self._write_clock(clock, now, elapsed=450.0, timeout=1000.0)
            for mode in ("initial", "debug"):
                atomic_write_json(workspace / "candidate_inputs.json", {"generation_mode": mode})
                cp = build_verification_checkpoint(
                    clock, workspace=workspace, tool_calls_used=3, compile_completed=True, now=now
                )
                self.assertIsNotNone(cp)
                self.assertEqual(cp["level"], "mid_session_smoke_required")
                self.assertEqual(cp["generation_mode"], mode)
                self.assertTrue(cp["compile_completed"])

            # Suppressed in optimize mode.
            atomic_write_json(workspace / "candidate_inputs.json", {"generation_mode": "optimize"})
            self.assertIsNone(
                build_verification_checkpoint(clock, workspace=workspace, tool_calls_used=30, now=now)
            )

            # Suppressed once soft_wrapup becomes active.
            atomic_write_json(workspace / "candidate_inputs.json", {"generation_mode": "initial"})
            self._write_clock(clock, now, elapsed=850.0, timeout=1000.0)
            wrapped = attach_wrapup_warning({"status": "ok"}, clock, tool_calls_used=30, now=now)
            wrapped = attach_verification_checkpoint(
                wrapped, clock, workspace=workspace, tool_calls_used=30, now=now
            )
            self.assertIn("session_wrapup_warning", wrapped)
            self.assertNotIn("verification_checkpoint", wrapped)

            # Non-terminal smoke job keeps checkpoint; terminal smoke job clears it.
            self._write_clock(clock, now, elapsed=500.0, timeout=1000.0)
            job_dir = workspace / ".smoke_jobs" / ("b" * 32)
            atomic_write_json(job_dir / "result.json", {"job_id": "b" * 32, "status": "running"})
            self.assertIsNotNone(
                build_verification_checkpoint(clock, workspace=workspace, tool_calls_used=3, now=now)
            )
            for terminal in ("passed", "failed"):
                atomic_write_json(job_dir / "result.json", {"job_id": "b" * 32, "status": terminal})
                self.assertIsNone(
                    build_verification_checkpoint(clock, workspace=workspace, tool_calls_used=30, now=now)
                )

    def test_live_stdio_mcp_checkpoint_emitted_and_cleared_across_terminal_smoke(self):
        import time
        from tests.support.cannbench_adapter import make_locked_catalog, make_profile

        repo_root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "catalog", count=1)
            profile = make_profile(root, root, 1)
            config = {
                "hardware": profile.hardware,
                "repository": str(root),
                "state_root": str(root / "state"),
                "scaffold": profile.scaffold,
                "packaging": {"max_zip_bytes": profile.max_zip_bytes},
                "benchmark": {
                    k: getattr(profile, k)
                    for k in (
                        "slug",
                        "version",
                        "expected_operators",
                        "expected_cases",
                        "release_api",
                        "reference_url",
                    )
                },
                "runtime": {"docker_image": "fixture"},
            }
            config_path = root / "config.json"
            atomic_write_json(config_path, config)
            workspace = root / "ws"
            (workspace / "submission").mkdir(parents=True)
            (workspace / "task").mkdir()
            atomic_write_json(workspace / "candidate_inputs.json", {"generation_mode": "initial"})

            job_id = "a" * 32
            job_dir = workspace / ".smoke_jobs" / job_id
            atomic_write_json(job_dir / "request.json", {"job_id": job_id})
            atomic_write_json(job_dir / "result.json", {"job_id": job_id, "status": "running"})
            atomic_write_json(job_dir / "owner.json", {"pid": os.getpid()})

            clock_path = root / "session_clock.json"
            self._write_clock(clock_path, time.time(), elapsed=500.0, timeout=1000.0)

            cmd = [
                sys.executable,
                str(repo_root / "tool_services" / "cannbench_feedback.py"),
                "--mcp",
                "--workspace",
                str(workspace),
                "--operator",
                "Op00",
                "--profile",
                str(config_path),
                "--config",
                str(config_path),
                "--lock",
                str(lock),
                "--reports-dir",
                str(root / "reports"),
                "--session-clock",
                str(clock_path),
            ]
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
            )
            try:
                def call(req_id: int, name: str, arguments: dict) -> dict:
                    assert proc.stdin is not None and proc.stdout is not None
                    req = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "tools/call",
                        "params": {"name": name, "arguments": arguments},
                    }
                    proc.stdin.write(json.dumps(req) + "\n")
                    proc.stdin.flush()
                    reply = json.loads(proc.stdout.readline())
                    return json.loads(reply["result"]["content"][0]["text"])

                first_compile = call(1, "compile_check", {})
                self.assertEqual(
                    first_compile["verification_checkpoint"]["level"],
                    "mid_session_smoke_required",
                )

                running_res = call(2, "smoke_result", {"job_id": job_id, "wait_seconds": 0})
                self.assertEqual(running_res["status"], "running")
                self.assertEqual(
                    running_res["verification_checkpoint"]["level"],
                    "mid_session_smoke_required",
                )

                # Suppressed in optimize mode even while smoke is still non-terminal.
                atomic_write_json(workspace / "candidate_inputs.json", {"generation_mode": "optimize"})
                opt_res = call(3, "smoke_result", {"job_id": job_id, "wait_seconds": 0})
                self.assertEqual(opt_res["status"], "running")
                self.assertNotIn("verification_checkpoint", opt_res)

                # Restoring initial mode re-exposes it until terminal smoke completes.
                atomic_write_json(workspace / "candidate_inputs.json", {"generation_mode": "initial"})
                resumed_res = call(4, "smoke_result", {"job_id": job_id, "wait_seconds": 0})
                self.assertEqual(
                    resumed_res["verification_checkpoint"]["level"],
                    "mid_session_smoke_required",
                )

                # Terminal smoke_result clears the checkpoint immediately and persistently.
                atomic_write_json(job_dir / "result.json", {"job_id": job_id, "status": "passed"})
                done_res = call(5, "smoke_result", {"job_id": job_id, "wait_seconds": 0})
                self.assertEqual(done_res["status"], "passed")
                self.assertNotIn("verification_checkpoint", done_res)

                compile_res = call(6, "compile_check", {})
                self.assertNotIn("verification_checkpoint", compile_res)
            finally:
                if proc.stdin:
                    proc.stdin.close()
                if proc.stdout:
                    proc.stdout.close()
                proc.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
