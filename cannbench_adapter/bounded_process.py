"""Bounded subprocess execution including evaluator/compiler descendants."""
from __future__ import annotations
import os
import signal
import subprocess
import time
from pathlib import Path


def remaining_timeout(timeout, deadline_monotonic=None, *, command="operation"):
    """Bound a stage by an existing deadline; never start an expired stage."""
    if deadline_monotonic is None:
        return float(timeout)
    remaining = float(deadline_monotonic) - time.monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired(command, 0.0)
    return min(float(timeout), remaining)


def _linux_processes():
    """Snapshot parent links and birth times before killing the launcher."""
    processes = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = path.read_text().rsplit(')', 1)[1].split()
            processes[int(path.parent.name)] = (int(fields[1]), fields[19])
        except (OSError, ValueError, IndexError):
            continue
    return processes


def _kill_detached_descendants(pid):
    # eval-child starts a new session. killpg(launcher) alone cannot kill it;
    # capture the tree while the launcher is still alive, verify PID identity,
    # then kill descendants from leaves toward the launcher.
    if not Path('/proc').is_dir():
        return
    processes = _linux_processes()
    descendants, pending = [], [pid]
    while pending:
        parent = pending.pop()
        children = [p for p, (ppid, _) in processes.items() if ppid == parent]
        descendants.extend(children)
        pending.extend(children)
    for child in reversed(descendants):
        try:
            fields = Path(f'/proc/{child}/stat').read_text().rsplit(')', 1)[1].split()
            if fields[19] == processes[child][1]:
                os.kill(child, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass


def run_bounded(command, *, cwd, env, timeout):
    options = {"start_new_session": True} if os.name != "nt" else {
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP,
    }
    with subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, **options) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except BaseException as exc:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                               capture_output=True, timeout=10)
            else:
                _kill_detached_descendants(process.pid)
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                stdout, stderr = process.communicate(timeout=5)
            except subprocess.TimeoutExpired as drain:
                # A remaining pipe owner must not defeat the original bound.
                stdout, stderr = drain.stdout or '', drain.stderr or ''
                if isinstance(stdout, bytes): stdout = stdout.decode(errors='replace')
                if isinstance(stderr, bytes): stderr = stderr.decode(errors='replace')
                stderr += '\n[cleanup] output pipe remained open after descendant cleanup\n'
                process.stdout.close()
                process.stderr.close()
                process.wait(timeout=5)
            if isinstance(exc, subprocess.TimeoutExpired):
                exc.stdout, exc.stderr = stdout, stderr
            raise
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
