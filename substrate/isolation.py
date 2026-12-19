"""Isolated agent boundary plus an external trusted MCP stdio broker.

Agent children see their current workspace and declared runtime files only.
Evaluator services stay outside that boundary; their API is still bounded to
one candidate. A missing/broken platform launcher is fatal, never a downgrade.
"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time


def isolation_configured(config):
    return bool((config.get("experiment") or {}).get("isolation_launcher"))


def _relay(reader, writer, close_writer=False):
    try:
        while True:
            chunk = reader.read(1)
            if not chunk:
                break
            writer.write(chunk)
            writer.flush()
    except (BrokenPipeError, OSError, ValueError):
        pass
    finally:
        if close_writer:
            writer.close()


def _linux_process_table():
    processes = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
            if fields[0] != "Z":
                processes[int(path.parent.name)] = (int(fields[1]), fields[19])
        except (OSError, ValueError, IndexError):
            pass
    return processes


def _stop_service(child):
    """Stop a broker-owned service, including checks that call setsid()."""
    if child.poll() is not None:
        return
    processes = _linux_process_table()
    if child.pid in processes:
        owned = {child.pid: processes[child.pid][1]}

        def signal_owned(pid, birth, sig):
            current = _linux_process_table().get(pid)
            if current is not None and current[1] == birth:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass

        # Freeze parents before discovering descendants: otherwise an active
        # compiler could fork after our snapshot or lose its parent link when
        # the MCP service is killed. Birth times guard against PID reuse.
        signal_owned(child.pid, owned[child.pid], signal.SIGSTOP)
        while True:
            processes = _linux_process_table()
            discovered = {pid: birth for pid, (parent, birth) in processes.items()
                          if parent in owned and pid not in owned}
            if not discovered:
                break
            for pid, birth in discovered.items():
                signal_owned(pid, birth, signal.SIGSTOP)
            owned.update(discovered)
        for pid, birth in reversed(list(owned.items())):
            signal_owned(pid, birth, signal.SIGKILL)
    else:
        child.kill()
    child.wait(timeout=3)


@contextmanager
def broker(mcp_path, private, *, deadline_monotonic=None):
    """Proxy only the controller-configured MCP services, with no shell API."""
    payload = json.loads(Path(mcp_path).read_text())
    servers = payload.get("mcpServers") or {}
    listeners, children = [], []
    stopped = threading.Event()
    finished = threading.Event()
    children_lock = threading.Lock()
    cleanup_lock = threading.Lock()
    cleanup_errors = []
    watchdog = None

    def stop_services():
        with cleanup_lock:
            if stopped.is_set():
                return
            stopped.set()
            for listener in listeners:
                try:
                    listener.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                listener.close()
            with children_lock:
                owned = list(children)
            for child in owned:
                try:
                    _stop_service(child)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    cleanup_errors.append(f"service {child.pid}: {exc}")

    def watch_deadline():
        if not finished.wait(max(0.0, deadline_monotonic - time.monotonic())):
            stop_services()
    bridge = private / "mcp_bridge.py"
    bridge.write_text('''import socket,sys,threading
s=socket.socket(socket.AF_UNIX);s.connect(sys.argv[1])
f=s.makefile("rwb",buffering=0)
def send():
 while True:
  b=sys.stdin.buffer.read(1)
  if not b: break
  f.write(b)
 try:s.shutdown(socket.SHUT_WR)
 except OSError:pass
threading.Thread(target=send,daemon=True).start()
while True:
 b=f.read(1)
 if not b:break
 sys.stdout.buffer.write(b);sys.stdout.buffer.flush()
''')
    try:
        for index, (name, spec) in enumerate(servers.items()):
            sock_path = str(private / f"m{index}.sock")
            listener = socket.socket(socket.AF_UNIX)
            listener.bind(sock_path)
            listener.listen(4)
            listeners.append(listener)
            original = dict(spec)
            def serve(listener=listener, original=original):
                while True:
                    try:
                        client, _ = listener.accept()
                    except OSError:
                        return
                    with children_lock:
                        if stopped.is_set():
                            client.close()
                            return
                        env = os.environ.copy()
                        env.update(original.get("env") or {})
                        child = subprocess.Popen([original["command"], *original.get("args", [])],
                                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                 stderr=subprocess.DEVNULL, env=env, bufsize=0)
                        children.append(child)
                    channel = client.makefile("rwb", buffering=0)
                    def exchange(child=child, channel=channel, client=client):
                        threading.Thread(target=_relay, args=(channel, child.stdin, True), daemon=True).start()
                        try:
                            _relay(child.stdout, channel)
                        finally:
                            try:
                                client.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                            channel.close()
                            client.close()
                    threading.Thread(target=exchange, daemon=True).start()
            threading.Thread(target=serve, daemon=True).start()
            servers[name] = {**spec, "command": sys.executable,
                             "args": [str(bridge), sock_path], "env": {}}
        rewritten = private / "mcp.json"
        rewritten.write_text(json.dumps(payload))
        if deadline_monotonic is not None:
            watchdog = threading.Thread(target=watch_deadline, daemon=True,
                                        name="mcp-budget-watchdog")
            watchdog.start()
        yield rewritten
    finally:
        finished.set()
        stop_services()
        if watchdog is not None:
            watchdog.join(timeout=5)
        for child in children:
            if child.stdin:
                child.stdin.close()
            if child.stdout:
                child.stdout.close()
        if cleanup_errors:
            raise RuntimeError("MCP service cleanup failed: " + "; ".join(cleanup_errors))


def policy_for(config, workspace, private, command, extra_reads=()):
    settings = config["experiment"]
    # System libraries only; no /home, /root, /data, /tmp or entire repository.
    read = [Path(p).resolve() for p in ("/usr", "/bin", "/lib", "/lib64", "/etc") if Path(p).exists()]
    # The interpreter prefix carries libpython (e.g. /opt/hostedtoolcache on CI).
    read.append(Path(sys.base_prefix).resolve())
    read += [Path(p).resolve(strict=True) for p in settings.get("runtime_read_roots", [])]
    binary = Path(shutil.which(command[0]) or command[0]).resolve(strict=True)
    read += [binary, *[Path(p).resolve(strict=True) for p in extra_reads]]
    for path in read:
        if path == Path("/") or path == workspace or path in workspace.parents:
            raise ValueError(f"isolation read root exposes experiment history: {path}")
    # Task material may be symlinked to a declared immutable reference.
    task = workspace / "task"
    for path in [task, *list(task.rglob("*"))] if task.exists() else []:
        if path.is_symlink():
            read.append(path.resolve(strict=True))
    read.append(workspace)
    write = [workspace / "submission", private]
    for name in ("probe.py", "change_intent.json"):
        path = workspace / name
        if not path.exists():
            path.write_text("{}" if name.endswith("json") else "")
        write.append(path)
    for path in ("/dev/null", "/dev/urandom", "/dev/random"):
        if Path(path).exists():
            read.append(Path(path))
    write.append(Path("/dev/null"))
    return {"read_roots": sorted({str(p) for p in read}), "write_roots": [str(p) for p in write]}


@contextmanager
def isolated_session(config, workspace, mcp_path, *, deadline_monotonic=None):
    if not isolation_configured(config):
        yield Path(mcp_path), None
        return
    with tempfile.TemporaryDirectory(prefix="isolated-agent-") as temp:
        private = Path(temp)
        (private / "tmp").mkdir()
        with broker(mcp_path, private, deadline_monotonic=deadline_monotonic) as rewritten:
            yield rewritten, private


def wrap_command(config, workspace, private, command, environment):
    if private is None:
        return command, environment
    launcher = (config.get("experiment") or {}).get("isolation_launcher")
    if not launcher:
        raise ValueError("isolated execution requires experiment.isolation_launcher; no fallback")
    executable = Path(launcher).expanduser().resolve(strict=True)
    codex_home = Path(environment["CODEX_HOME"]) if environment.get("CODEX_HOME") else None
    policy = policy_for(config, workspace, private, command, [executable])
    if codex_home:
        policy["write_roots"].append(str(codex_home))
    path = private / "policy.json"
    path.write_text(json.dumps(policy))
    public = {"isolated": True, "policy": policy,
              "policy_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (workspace / "input_manifest.json").write_text(json.dumps(public, indent=2))
    env = dict(environment)
    env.pop("SSH_AUTH_SOCK", None)
    env.pop("PYTHONPATH", None)
    env["HOME"] = str(private)
    env["TMPDIR"] = str(private / "tmp")
    prefix = [sys.executable, str(executable), "--policy", str(path), "--"]
    # Prove enforcement before spending a model call; include symlink escape.
    forbidden = workspace.parent / (private.name + "-canary.txt")
    forbidden.write_text("isolated agents must not read sibling artifacts")
    link = private / "escape"
    link.symlink_to(forbidden)
    code = "import pathlib; p=pathlib.Path(" + repr(str(link)) + ");\ntry: p.read_text()\nexcept PermissionError: pass\nelse: raise SystemExit('isolation failed: sibling readable')"
    try:
        check = subprocess.run(prefix + [sys.executable, "-c", code], env=env,
                               cwd=workspace, text=True, capture_output=True, timeout=15)
    finally:
        forbidden.unlink(missing_ok=True)
    if check.returncode:
        raise RuntimeError("isolation preflight failed: " + check.stderr[-1500:])
    return prefix + command, env
