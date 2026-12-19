
"""Actual OS-boundary tests; Linux launcher intentionally has no fallback."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

from substrate.isolation import broker, wrap_command

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(sys.platform == "linux", "Landlock integration requires Linux")
class IsolationIntegrationTests(unittest.TestCase):
    def test_broker_exit_cleans_detached_compile_descendants(self):
        """Closing an agent must cancel a synchronous check, not just its MCP."""
        for deadline_stop in (False, True):
            with self.subTest(deadline_stop=deadline_stop):
                self._assert_broker_stops_compile_descendants(deadline_stop)

    def _assert_broker_stops_compile_descendants(self, deadline_stop):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            ready = base / "compile-processes.json"
            leaf = "import time; time.sleep(120)"
            launcher = (
                "import json,os,subprocess,sys,time; from pathlib import Path; "
                f"p=subprocess.Popen([sys.executable,'-c',{leaf!r}],start_new_session=True); "
                f"Path({str(ready)!r}).write_text(json.dumps([os.getpid(),p.pid])); "
                "time.sleep(120)"
            )
            service = (
                f"import sys; sys.path.insert(0,{str(ROOT)!r}); "
                "from cannbench_adapter.bounded_process import run_bounded; "
                f"run_bounded([sys.executable,'-c',{launcher!r}],cwd=None,env=None,timeout=100)"
            )
            mcp = base / "source.json"
            mcp.write_text(json.dumps({"mcpServers": {"compile": {
                "command": sys.executable, "args": ["-c", service], "env": {},
            }}}))
            owned = {}
            client = socket.socket(socket.AF_UNIX)

            def identity(pid):
                try:
                    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                    return fields[19] if fields[0] != "Z" else None
                except FileNotFoundError:
                    return None

            try:
                deadline = time.monotonic() + 2 if deadline_stop else None
                with broker(mcp, base, deadline_monotonic=deadline) as rewritten:
                    spec = json.loads(rewritten.read_text())["mcpServers"]["compile"]
                    client.connect(spec["args"][1])
                    ready_deadline = time.monotonic() + 5
                    while not ready.exists() and time.monotonic() < ready_deadline:
                        time.sleep(.02)
                    self.assertTrue(ready.exists(), "compile launcher did not start")
                    owned = {pid: identity(pid) for pid in json.loads(ready.read_text())}
                    self.assertTrue(all(owned.values()))
                    # An active session must remain usable before its deadline.
                    time.sleep(.1)
                    self.assertTrue(all(identity(pid) == birth for pid, birth in owned.items()))
                    if deadline_stop:
                        while time.monotonic() < deadline + 2 and any(
                            identity(pid) == birth for pid, birth in owned.items()
                        ):
                            time.sleep(.02)
                        self.assertFalse(
                            any(identity(pid) == birth for pid, birth in owned.items()),
                            "absolute deadline did not stop checks while the agent session stayed open",
                        )
                    closed_at = time.monotonic()
                self.assertLess(time.monotonic() - closed_at, 5)
                survivors = [pid for pid, birth in owned.items() if identity(pid) == birth]
                self.assertEqual(survivors, [], "broker left detached compile work alive")
            finally:
                client.close()
                # Repair the intentionally failing pre-fix run without touching
                # any process not created by this test, including reused PIDs.
                for pid, birth in owned.items():
                    if birth and identity(pid) == birth:
                        try:
                            os.kill(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    def test_old_artifacts_direct_symlink_and_child_shell_are_denied(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            workspace = base / "current"
            workspace.mkdir()
            (workspace / "submission").mkdir()
            private = base / "private"
            private.mkdir()
            (private / "tmp").mkdir()
            old = base / "old-run"
            old.mkdir()
            (old / "canonical.jsonl").write_text("old solution")
            (workspace / "submission" / "leak").symlink_to(old / "canonical.jsonl")
            (workspace / "task").mkdir()
            (workspace / "task" / "desc.md").write_text("allowed task")
            config = {
                "experiment": {
                    "isolated": True,
                    "isolation_launcher": str(ROOT / "scripts/isolated_agent.py"),
                }
            }
            code = f"""from pathlib import Path
import subprocess
assert Path({str(workspace / "task" / "desc.md")!r}).read_text() == 'allowed task'
for p in [{str(old / "canonical.jsonl")!r},{str(workspace / "submission" / "leak")!r}]:
 try:Path(p).read_text()
 except PermissionError:pass
 else:raise AssertionError('old solution leaked')
p=subprocess.run(['/bin/cat',{str(old / "canonical.jsonl")!r}],capture_output=True)
assert p.returncode != 0
Path({str(workspace / "submission" / "new.cpp")!r}).write_text('new code')
"""
            cmd, env = wrap_command(
                config, workspace, private, [sys.executable, "-c", code], os.environ
            )
            result = subprocess.run(cmd, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_runtime_wrapper_missing_is_fatal(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            with self.assertRaises(ValueError):
                wrap_command({"experiment": {"isolated": True}}, p, p, ["true"], {})

    def test_mcp_broker_can_reconnect_without_exposing_server_environment(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            mcp = p / "source.json"
            mcp.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "echo": {
                                "command": sys.executable,
                                "args": [
                                    "-u",
                                    "-c",
                                    "import sys;\nfor l in sys.stdin: print(l.strip(),flush=True)",
                                ],
                                "env": {"PRIVATE": "not for agent"},
                            }
                        }
                    }
                )
            )
            with broker(mcp, p) as config:
                spec = json.loads(config.read_text())["mcpServers"]["echo"]
                self.assertEqual(spec["env"], {})
                # Each invocation starts a fresh service; preflight cannot consume the live stream.
                for _ in range(2):
                    proc = subprocess.Popen(
                        [spec["command"], *spec["args"]],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                    proc.stdin.write('{"id":1}\n')
                    proc.stdin.flush()
                    self.assertEqual(proc.stdout.readline().strip(), '{"id":1}')
                    proc.terminate()
                    proc.wait(timeout=3)
                    proc.stdin.close()
                    proc.stdout.close()

    def test_candidate_runtime_cannot_read_history_through_proc(self):
        from cannbench_adapter.runtime_guard import guarded_command
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as temp:
            from tests.support.runtime_release import environment

            base = Path(temp)
            work = base / "work"
            work.mkdir()
            venv, harness = environment(base)
            old = base / "old.json"
            old.write_text("old implementation")
            policy = base / "experiment.json"
            policy.write_text(
                json.dumps(
                    {
                        "isolated": True,
                        "isolation_launcher": str(ROOT / "scripts/isolated_agent.py"),
                        "evaluation_runtime_root": str(venv),
                        "evaluation_harness_root": str(harness),
                    }
                )
            )
            env = dict(os.environ, ASCEND_EXP_EXPERIMENT_POLICY=str(policy))
            code = f"from pathlib import Path;\nfor p in [{str(old)!r},{('/proc/self/root' + str(old))!r}]:\n try:Path(p).read_text()\n except PermissionError:pass\n else:raise AssertionError('history escaped through runtime')"
            command, env = guarded_command(
                [sys.executable, "-c", code],
                profile=SimpleNamespace(host_mode=True, repository=ROOT),
                writable=[work],
                environment=env,
            )
            result = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_real_backend_invocation_inherits_the_os_boundary(self):
        from substrate.codex import CodexCliBackend
        from substrate.base import InvocationRequest

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            workspace = base / "current"
            workspace.mkdir()
            (workspace / "submission").mkdir()
            old = base / "old.json"
            old.write_text("historical kernel")
            binary = base / "fake-codex"
            binary.write_text(
                '#!/usr/bin/env python3\nimport pathlib,sys\nassert "--ephemeral" in sys.argv\n'
                + "try: pathlib.Path("
                + repr(str(old))
                + ").read_text()\n"
                + 'except PermissionError: pass\nelse: raise SystemExit("backend leaked old code")\n'
                + 'print(\'{"type":"turn.completed"}\')\n'
            )
            binary.chmod(0o755)
            mcp = base / "mcp.json"
            mcp.write_text("{}")
            config = {
                "agent": {
                    "codex_binary": str(binary),
                    "codex_home": str(base / "empty-home"),
                },
                "experiment": {
                    "isolated": True,
                    "isolation_launcher": str(ROOT / "scripts/isolated_agent.py"),
                },
            }
            request = InvocationRequest(
                role="executor",
                prompt="test",
                workspace=workspace,
                mcp_servers=mcp,
                trace_path=workspace / "trace.jsonl",
                stderr_path=workspace / "stderr.log",
            )
            result = CodexCliBackend(config).invoke(request)
            self.assertEqual(
                result.returncode, 0, (workspace / "stderr.log").read_text()
            )
