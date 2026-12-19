"""Stage 3 contract tests for the pluggable backend layer.

Acceptance gate: the linear legacy flow behaves identically on both
backends.  The tests drive ``substrate.agent.run_agent`` through
fake CLI executables for claude_code and codex and assert the same
AgentRun/metrics surface as before the split, plus registry and parser
contracts.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from substrate.agent import parse_stream as facade_parse_stream
from substrate.agent import run_agent
from substrate import (
    ClaudeCodeCliBackend,
    CodexCliBackend,
    InvocationRequest,
    InvocationResult,
    default_registry,
)
from substrate.base import (
    ROLE_PLANNER,
    SUPPORTED_ROLES,
    result_from_metrics,
)
from substrate.codex import (
    _codex_command,
    _prepare_codex_home,
)
from substrate.trace import (
    parse_claude_stream,
    parse_codex_stream,
)

CLAUDE_SCRIPT = """#!/bin/sh
if [ "$1" = "--version" ]; then echo "fake-claude 9.9.9"; exit 0; fi
cat > stdin.txt
printf '{"session_id":"sess-1","type":"result","result":"done","is_error":false,"stop_reason":"end_turn","total_cost_usd":0.25,"usage":{"input_tokens":5,"output_tokens":7}}\\n'
"""

CODEX_SCRIPT = """#!/bin/sh
if [ "$1" = "--version" ]; then echo "fake-codex 8.8.8"; exit 0; fi
cat > stdin.txt
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--output-last-message" ]; then shift; printf 'done' > "$1"; fi
  shift
done
printf '{"thread_id":"thread-1","type":"turn.completed","usage":{"input_tokens":3,"output_tokens":4}}\\n'
"""

FAIL_SCRIPT = """#!/bin/sh
if [ "$1" = "--version" ]; then echo "fake-fail 1.0.0"; exit 0; fi
cat > /dev/null
exit 3
"""

SLOW_SCRIPT = """#!/bin/sh
if [ "$1" = "--version" ]; then echo "fake-slow 1.0.0"; exit 0; fi
sleep 5
"""


def make_config(backend: str = "claude_code", **agent_overrides) -> dict:
    agent = {
        "backend": backend,
        "permission_mode": "acceptEdits",
        "session_timeout_seconds": 30,
    }
    agent.update(agent_overrides)
    return {
        "agent": agent,
        "infrastructure_failure_policy": {"terminal_reasons": [], "http_statuses": []},
    }


class BackendLayerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mcts-backends-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write_script(self, name: str, body: str) -> Path:
        script = self.tmp / name
        script.write_text(body, encoding="utf-8")
        script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
        return script

    def workspace_layout(self) -> tuple:
        workspace = self.tmp / "workspace"
        workspace.mkdir()
        session = workspace / "session"
        session.mkdir()
        mcp_config = session / "mcp.json"
        mcp_config.write_text(json.dumps({}), encoding="utf-8")
        settings = session / "settings.json"
        settings.write_text(json.dumps({}), encoding="utf-8")
        return workspace, mcp_config, settings, session

    def test_default_registry_kinds(self) -> None:
        self.assertEqual(default_registry.kinds(), ["claude_code", "codex"])
        self.assertIsInstance(
            default_registry.create("claude_code", make_config()), ClaudeCodeCliBackend
        )
        self.assertIsInstance(
            default_registry.create("codex", make_config("codex")), CodexCliBackend
        )

    def test_planner_role_replaces_profile_analyst_role(self) -> None:
        self.assertEqual(ROLE_PLANNER, "planner")
        self.assertEqual(SUPPORTED_ROLES, frozenset({"executor", "planner"}))
        self.assertNotIn("profile_analyst", SUPPORTED_ROLES)

    def test_registry_unknown_kind(self) -> None:
        with self.assertRaises(KeyError):
            default_registry.create("gpt9", make_config())

    def test_backend_satisfies_protocol_fields(self) -> None:
        request = InvocationRequest(role="executor", prompt="p", workspace=Path("/tmp"))
        self.assertEqual(request.role, "executor")
        result = result_from_metrics(
            "claude_code",
            0,
            False,
            {"claude_is_error": False, "session_id": "s", "tool_calls": 2},
            started=1.0,
            trace_path=None,
            stderr_path=None,
        )
        self.assertIsInstance(result, InvocationResult)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.provider_session_id, "s")
        self.assertEqual(result.tool_calls, 2)
        failed = result_from_metrics(
            "codex",
            2,
            True,
            {"claude_is_error": True},
            started=1.0,
            trace_path=None,
            stderr_path=None,
        )
        self.assertEqual(failed.status, "failed")
        self.assertTrue(failed.timed_out)
        terminated_cleanly = result_from_metrics(
            "codex", 0, True, {"claude_result": "unfinished commentary"},
            started=1.0, trace_path=None, stderr_path=None,
        )
        self.assertEqual(terminated_cleanly.status, "failed")

    def test_codex_command_shapes(self) -> None:
        config = make_config("codex", model="m1", effort="high")
        command = _codex_command(config, "/bin/codex", Path("/w"))
        self.assertEqual(
            command[:5],
            ["/bin/codex", "exec", "--json", "--skip-git-repo-check", "--cd"],
        )
        self.assertIn("--approve-for-me", command)
        self.assertIn("--model", command)
        self.assertNotIn("--ephemeral", command)
        self.assertEqual(command[-1], "-")

        bypass = _codex_command(
            make_config("codex", codex_dangerously_bypass=True),
            "/bin/codex",
            Path("/w"),
        )
        self.assertIn("--dangerously-bypass-approvals-and-sandbox", bypass)

        planner = _codex_command(
            make_config("codex", model="m1", effort="high"),
            "/bin/codex",
            Path("/w"),
            role="planner",
        )
        # The planner is a read-only turn: it reads controller-materialized
        # input and must not edit/build or receive approval bypass.
        self.assertIn("--sandbox", planner)
        self.assertEqual(planner[planner.index("--sandbox") + 1], "read-only")
        self.assertNotIn("--approve-for-me", planner)
        self.assertNotIn("--dangerously-bypass-approvals-and-sandbox", planner)
        self.assertIn("--model", planner)

        ephemeral = _codex_command(
            make_config("codex", session_persistence=False), "/bin/codex", Path("/w")
        )
        self.assertIn("--ephemeral", ephemeral)

        isolated = _codex_command(
            make_config("codex", codex_permission_profile="cannbench-isolated"),
            "/bin/codex",
            Path("/w"),
        )
        self.assertNotIn("--approve-for-me", isolated)
        self.assertNotIn("--sandbox", isolated)
        self.assertNotIn("--ask-for-approval", isolated)
        self.assertNotIn("never", isolated)

    def test_explicit_subagent_denial_overrides_codex_defaults(self) -> None:
        command = _codex_command(
            make_config("codex", allow_subagents=False), "/bin/codex", Path("/w")
        )
        self.assertIn("features.multi_agent=false", command)
        self.assertIn("features.multi_agent_v2=false", command)
        for value in ({}, {"allow_subagents": True}):
            command = _codex_command(
                make_config("codex", **value), "/bin/codex", Path("/w")
            )
            self.assertNotIn("features.multi_agent=false", command)

    def test_codex_permission_profile_limits_read_scope(self) -> None:
        workspace, mcp_config, _, session = self.workspace_layout()
        base_home = self.tmp / "base-codex-home"
        base_home.mkdir()
        (base_home / "config.toml").write_text(
            'model = "fixture"\n[features]\nfixture_flag = true\n', encoding="utf-8"
        )
        config = make_config(
            "codex",
            codex_home=str(base_home),
            codex_permission_profile="cannbench-isolated",
            codex_read_roots=[],
        )
        session_home = _prepare_codex_home(config, mcp_config)
        rendered = (session_home / "config.toml").read_text(encoding="utf-8")
        self.assertEqual(
            rendered.splitlines()[0], 'default_permissions = "cannbench-isolated"'
        )
        self.assertIn('":minimal" = "read"', rendered)
        self.assertIn(json.dumps(str(session.resolve())), rendered)
        self.assertIn('"." = "write"', rendered)
        self.assertNotIn("sandbox_mode", rendered)

        (base_home / "config.toml").write_text(
            'sandbox_mode = "workspace-write"\n', encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            _prepare_codex_home(config, mcp_config)

    def test_isolated_catalog_is_copied_without_history_and_bound_to_invocation(self) -> None:
        workspace, mcp_config, _, session = self.workspace_layout()
        (workspace / "submission").mkdir()
        base = self.tmp / "provider"
        base.mkdir()
        catalog = json.dumps({"models": [{"slug": "test-flash", "base_instructions": "reviewed static template"}]}).encode()
        (base / "models.json").write_bytes(catalog)
        (base / "sessions").mkdir()
        (base / "sessions/old.json").write_text("old experience")
        (base / "AGENTS.md").write_text("old instructions")
        (base / "config.toml").write_text(
            'model = "ignored-base-default"\nmodel_provider = "gateway"\n'
            'model_catalog_json = "models.json"\nweb_search = "disabled"\n'
            '[model_providers.gateway]\nname = "gateway"\nbase_url = "https://example.invalid/v1"\n'
            'wire_api = "responses"\nenv_key = "TEST_API_KEY"\n'
            '[mcp_servers.old_memory]\ncommand = "old-memory"\n'
            '[plugins.old]\nenabled = true\n'
        )
        binary = self.write_script("catalog-codex", CODEX_SCRIPT)
        config = make_config("codex", codex_home=str(base), codex_binary=str(binary), model="test-flash")
        config["experiment"] = {"isolation_launcher": "/unused-in-this-unit-test"}
        trace = session / "trace.jsonl"
        # Exercise the real CLI subprocess and file preparation; OS isolation is
        # separately verified on Linux through the public invoke entry point.
        with mock.patch.dict(os.environ, {"ASCEND_EXP_CODEX_BIN": str(binary)}):
            result = CodexCliBackend(config)._invoke(InvocationRequest(
                role="executor", prompt="fixture", workspace=workspace, mcp_servers=mcp_config,
                trace_path=trace, stderr_path=session / "stderr.log",
            ))
        self.assertEqual(result.status, "completed")
        home = session / "codex_home"
        native = tomllib.loads((home / "config.toml").read_text())
        target = Path(native["model_catalog_json"])
        self.assertEqual(target, home.resolve() / "models.json")
        self.assertEqual(target.read_bytes(), catalog)
        self.assertFalse(target.is_symlink())
        self.assertEqual(native["web_search"], "disabled")
        self.assertEqual(native["model_providers"]["gateway"]["wire_api"], "responses")
        self.assertNotIn("model", native)
        self.assertNotIn("old_memory", native.get("mcp_servers", {}))
        self.assertNotIn("plugins", native)
        self.assertFalse((home / "sessions").exists())
        self.assertFalse((home / "AGENTS.md").exists())
        identity = json.loads(trace.with_suffix(".model-catalog-identity.json").read_text())
        self.assertEqual(identity["sha256"], hashlib.sha256(catalog).hexdigest())
        self.assertEqual(identity["models"], ["test-flash"])
        (base / "models.json").write_text("changed after invocation")
        self.assertEqual(trace.with_suffix(".model-catalog.json").read_bytes(), catalog)
        self.assertEqual(target.read_bytes(), catalog)

    def test_isolated_catalog_rejects_escape_invalid_data_and_destination_symlink(self) -> None:
        _, mcp_config, _, session = self.workspace_layout()
        base = self.tmp / "provider"
        base.mkdir()
        good = json.dumps({"models": [{"slug": "test-flash"}]})
        outside = self.tmp / "outside.json"
        outside.write_text(good)
        (base / "escape.json").symlink_to(outside)
        config = make_config("codex", codex_home=str(base), model="test-flash")
        config["experiment"] = {"isolation_launcher": "/unused"}
        cases = [
            (str(outside), None), ("escape.json", None), ("missing.json", None),
            ("models.json", "{"), ("models.json", "{}"),
            ("models.json", '{"models":[{"slug":"different"}]}'),
            ("models.json", '{"models":[{"slug":"test-flash"},{"slug":"test-flash"}]}'),
        ]
        for source, content in cases:
            with self.subTest(source=source, content=content):
                (base / "config.toml").write_text("model_catalog_json = " + json.dumps(source))
                if content is not None:
                    (base / "models.json").write_text(content)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    _prepare_codex_home(config, mcp_config)
                self.assertFalse((session / "codex_home/models.json").exists())
        (base / "models.json").write_text(good)
        (base / "config.toml").write_text('model_catalog_json = "models.json"')
        (session / "codex_home/models.json").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "destinations must not be symlinks"):
            _prepare_codex_home(config, mcp_config)
        self.assertEqual(outside.read_text(), good)

    def test_isolated_home_does_not_infer_catalog_or_web_policy(self) -> None:
        _, mcp_config, _, _ = self.workspace_layout()
        base = self.tmp / "provider"
        base.mkdir()
        (base / "config.toml").write_text('model_provider = "fixture"\n')
        (base / "models.json").write_text("not explicitly selected")
        config = make_config("codex", codex_home=str(base))
        config["experiment"] = {"isolation_launcher": "/unused"}
        home = _prepare_codex_home(config, mcp_config)
        native = tomllib.loads((home / "config.toml").read_text())
        self.assertNotIn("model_catalog_json", native)
        self.assertNotIn("web_search", native)
        self.assertFalse((home / "models.json").exists())
        (base / "config.toml").write_text('web_search = "invalid"\n')
        with self.assertRaisesRegex(ValueError, "web_search"):
            _prepare_codex_home(config, mcp_config)

    def test_codex_command_outcomes_are_counted(self) -> None:
        trace = self.tmp / "codex-command-outcomes.jsonl"
        rows = [
            {
                "type": "item.completed",
                "item": {
                    "type": "command_execution",
                    "status": "completed",
                    "exit_code": 0,
                },
            },
            {
                "type": "item.completed",
                "item": {
                    "type": "command_execution",
                    "status": "failed",
                    "exit_code": 1,
                },
            },
        ]
        trace.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )

        metrics = parse_codex_stream(trace)

        self.assertEqual(metrics["command_execution_calls"], 2)
        self.assertEqual(metrics["command_execution_successes"], 1)
        self.assertEqual(metrics["command_execution_failures"], 1)

    def run_fake_agent(self, backend: str, script: Path, **agent_overrides):
        workspace, mcp_config, settings, session = self.workspace_layout()
        if backend == "codex" and "codex_home" not in agent_overrides:
            agent_overrides["codex_home"] = str(workspace / "base_codex_home")
        config = make_config(backend, **agent_overrides)
        env_key = (
            "ASCEND_EXP_CLAUDE_BIN"
            if backend == "claude_code"
            else "ASCEND_EXP_CODEX_BIN"
        )
        with mock.patch.dict(os.environ, {env_key: str(script)}, clear=False):
            agent_run = run_agent(
                config,
                prompt="implement the kernel",
                workspace=workspace,
                mcp_config=mcp_config,
                settings=settings,
                trace=session / "trace.jsonl",
                stderr=session / "stderr.log",
                allowed_tools=["Bash", "Read"],
            )
        return agent_run, workspace

    def test_run_agent_claude_code_backend(self) -> None:
        script = self.write_script("fake-claude", CLAUDE_SCRIPT)
        agent_run, workspace = self.run_fake_agent("claude_code", script)
        self.assertEqual(agent_run.backend, "claude_code")
        self.assertEqual(agent_run.returncode, 0)
        self.assertFalse(agent_run.timed_out)
        self.assertEqual(agent_run.claude_version, "fake-claude 9.9.9")
        metrics = agent_run.metrics
        self.assertEqual(metrics["session_id"], "sess-1")
        self.assertEqual(metrics["input_tokens"], 5)
        self.assertEqual(metrics["output_tokens"], 7)
        self.assertEqual(metrics["cost_usd"], 0.25)
        self.assertEqual(metrics["claude_result"], "done")
        self.assertFalse(metrics["claude_is_error"])
        # Claude Code receives the prompt verbatim on stdin.
        self.assertEqual((workspace / "stdin.txt").read_text(), "implement the kernel")

    def test_run_agent_codex_backend(self) -> None:
        script = self.write_script("fake-codex", CODEX_SCRIPT)
        agent_run, workspace = self.run_fake_agent("codex", script)
        self.assertEqual(agent_run.backend, "codex")
        self.assertEqual(agent_run.returncode, 0)
        self.assertEqual(agent_run.claude_version, "fake-codex 8.8.8")
        metrics = agent_run.metrics
        self.assertEqual(metrics["session_id"], "thread-1")
        self.assertEqual(metrics["input_tokens"], 3)
        self.assertEqual(metrics["terminal_reason"], "completed")
        # Codex receives the execution-contract prompt suffix.
        stdin_text = (workspace / "stdin.txt").read_text()
        self.assertIn("implement the kernel", stdin_text)
        self.assertIn("## Codex execution contract", stdin_text)
        self.assertIn("No evaluator or feedback MCP tool is exposed", stdin_text)
        self.assertIn("assigned plan", stdin_text)
        self.assertNotIn("record_optimization_intent", stdin_text)
        # Per-session CODEX_HOME was materialised next to the session dir.
        self.assertTrue((workspace / "codex_home" / "mcp" / "config.toml").is_file())

    def test_run_agent_nonzero_exit_marks_process_error(self) -> None:
        script = self.write_script("fake-fail", FAIL_SCRIPT)
        agent_run, _ = self.run_fake_agent("claude_code", script)
        self.assertEqual(agent_run.returncode, 3)
        metrics = agent_run.metrics
        self.assertTrue(metrics["claude_is_error"])
        self.assertEqual(metrics["claude_result"], "claude_code exited with code 3")
        self.assertEqual(metrics["terminal_reason"], "process_error")

    def test_run_agent_timeout(self) -> None:
        script = self.write_script("fake-slow", SLOW_SCRIPT)
        agent_run, _ = self.run_fake_agent(
            "claude_code", script, session_timeout_seconds=0.5
        )
        self.assertTrue(agent_run.timed_out)
        self.assertNotEqual(agent_run.returncode, 0)

    def test_probe_capabilities(self) -> None:
        script = self.write_script("fake-claude", CLAUDE_SCRIPT)
        config = make_config("claude_code")
        with mock.patch.dict(os.environ, {"ASCEND_EXP_CLAUDE_BIN": str(script)}):
            capabilities = ClaudeCodeCliBackend(config).probe()
        self.assertTrue(capabilities.available)
        self.assertEqual(capabilities.version, "fake-claude 9.9.9")
        with mock.patch.dict(
            os.environ,
            {
                "ASCEND_EXP_CLAUDE_BIN": "/nonexistent/claude",
                "CANNBENCH_CLAUDE_BIN": "",
            },
        ):
            missing = ClaudeCodeCliBackend(config).probe()
        self.assertFalse(missing.available)

    def test_parse_stream_dispatch(self) -> None:
        claude_trace = self.tmp / "claude.jsonl"
        claude_trace.write_text(
            json.dumps(
                {
                    "session_id": "s9",
                    "type": "result",
                    "result": "ok",
                    "is_error": False,
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 2},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        self.assertEqual(
            facade_parse_stream(claude_trace), parse_claude_stream(claude_trace)
        )
        metrics = facade_parse_stream(claude_trace)
        self.assertEqual(metrics["session_id"], "s9")
        self.assertEqual(metrics["input_tokens"], 1)

        codex_trace = self.tmp / "codex.jsonl"
        codex_trace.write_text(
            json.dumps(
                {
                    "thread_id": "t9",
                    "type": "turn.completed",
                    "usage": {
                        "input_tokens": 3,
                        "output_tokens": 4,
                        "cached_input_tokens": 2,
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        self.assertEqual(
            facade_parse_stream(codex_trace, backend="codex"),
            parse_codex_stream(codex_trace),
        )
        codex_metrics = facade_parse_stream(codex_trace, backend="codex")
        self.assertEqual(codex_metrics["session_id"], "t9")
        self.assertEqual(codex_metrics["cache_read_input_tokens"], 2)
        self.assertEqual(codex_metrics["terminal_reason"], "completed")


if __name__ == "__main__":
    unittest.main()
