"""Shared subprocess execution for CLI backends.

One implementation of the timeout/kill discipline for all backends: the
child runs in its own session, gets SIGTERM on timeout, SIGKILL after a
grace period, and streams stdout/stderr into trace files.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Mapping, Optional, Sequence


def invocation_timeout(configured_timeout, deadline_monotonic):
    """Preserve configured CLI timeouts unless a shared deadline is supplied."""
    if deadline_monotonic is None:
        return configured_timeout
    remaining = max(.001, deadline_monotonic - time.monotonic())
    return min(float(configured_timeout), remaining) if configured_timeout is not None else remaining


@dataclass(frozen=True)
class ProcessOutcome:
    returncode: Optional[int]
    timed_out: bool


def probe_version(executable: str) -> str:
    """Ask a CLI backend for its version string."""
    probe = subprocess.run([executable, "--version"], text=True, capture_output=True, timeout=15)
    if probe.returncode:
        raise RuntimeError(f"could not query agent version: {(probe.stderr or probe.stdout).strip()}")
    return (probe.stdout or probe.stderr).strip()


def resolve_binary(
    *,
    env_names: Sequence[str],
    configured: Optional[str],
    fallback_name: str,
    label: str,
) -> str:
    """Resolve one backend executable with the configured env/config precedence."""
    candidate: Optional[str] = configured
    for env_name in env_names:
        candidate = os.environ.get(env_name) or candidate
    candidate = candidate or shutil.which(fallback_name)
    primary_env = env_names[0]
    if not candidate:
        raise RuntimeError(f"{label} executable is unavailable; set {primary_env}")
    path = shutil.which(str(candidate)) or str(candidate)
    if not os.path.isfile(path) or not os.access(path, os.X_OK):
        raise RuntimeError(f"{label} executable is unavailable: {candidate!r}; set {primary_env}")
    return os.path.realpath(path)


def run_cli_process(
    command: List[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    stdin_text: str,
    timeout_seconds: Optional[float],
    trace_path: Path,
    stderr_path: Path,
) -> ProcessOutcome:
    """Run one backend turn, streaming output to trace files."""
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path = trace_path.with_suffix(".prompt.md")
    prompt_path.write_text(stdin_text, encoding="utf-8")
    prompt_metadata = {"prompt_sha256": hashlib.sha256(stdin_text.encode("utf-8")).hexdigest()}
    evidence_contract = cwd / "task" / "evidence_contract.md"
    if evidence_contract.is_file():
        prompt_metadata["materials_sha256"] = {
            "task/evidence_contract.md": hashlib.sha256(evidence_contract.read_bytes()).hexdigest()
        }
    trace_path.with_suffix(".prompt.json").write_text(json.dumps(prompt_metadata, indent=2) + "\n")
    timed_out = False
    with trace_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as error:
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                cwd=cwd,
                stdout=stdout,
                stderr=error,
                env=environment,
                text=True,
                start_new_session=os.name != "nt",
            )
            try:
                process.communicate(input=stdin_text, timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGTERM)
                else:
                    process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    if os.name != "nt":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                    process.wait(timeout=10)
        except Exception:
            if "process" in locals() and process.poll() is None:
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            raise
    return ProcessOutcome(returncode=process.returncode, timed_out=timed_out)
