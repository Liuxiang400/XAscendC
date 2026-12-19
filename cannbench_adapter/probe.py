"""Restricted active-probe channel for programmer agents.

Probes use the official evaluation image through Docker or Slurm when available.
When staged evaluation uses host_eval_launcher.sh, a companion host wrapper
runs the bounded probe in the same host CANN/PyTorch environment. The generated
run_probe.sh delegates launcher selection on every call, so candidate
workspaces use the current runtime configuration.

The channel enforces advisory budgets, incrementally rebuilds the submission,
and runs only the agent-written probe.py. It never invokes the official
evaluator. Container probes keep the image entrypoint so its set_env.sh
exports the required CANN paths; host probes source the toolkit environment
through the host wrapper.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROBE_SCRIPT = "run_probe.sh"
PROBE_KIT = "probe_kit.py"
PROBE_ENTRYPOINT = "probe.py"
BUDGET_FILE = "probe_budget.json"
CONTAINER_MOUNT = "/probe_ws"

_EXIT_BUDGET_EXHAUSTED = 3
_EXIT_MISSING_PROBE = 4
_EXIT_NO_LAUNCHER = 127
# Extra wall time granted around the probe itself: the container rebuilds the
# submission before every run, and the harness has no way to know how long the
# candidate's build.sh takes.
_BUILD_SLACK_SECONDS = 300

# Exit codes that mean the container never ran the candidate's build: the
# wrapper rejects its arguments with 2, docker itself uses 125, and 126/127
# are the shell's "cannot execute"/"not found". None of them describe the
# submission, so they must not be cached or charged against the probe budget.
LAUNCH_ERROR_CODES = frozenset({2, 125, 126, 127})


def refund_budget(path: Path) -> tuple[int, int]:
    """Give one probe slot back.  Returns (used, max_total) after the refund."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        used = int(payload.get("used") or 0)
        max_total = int(payload.get("max_total") or 0)
    except (OSError, ValueError, json.JSONDecodeError):
        return 0, 0
    used = max(0, used - 1)
    try:
        path.write_text(json.dumps({"used": used, "max_total": max_total}), encoding="utf-8")
    except OSError:
        pass  # advisory enforcement: never block a probe on bookkeeping
    return used, max_total


def check_and_consume_budget(path: Path, max_total: int) -> tuple[bool, str]:
    """Consume one probe slot if available.  Returns (allowed, message)."""
    path = Path(path)
    used = 0
    if path.exists():
        try:
            used = int(json.loads(path.read_text(encoding="utf-8")).get("used") or 0)
        except Exception:
            used = 0
    if max_total > 0 and used >= max_total:
        return False, f"probe budget exhausted ({used}/{max_total} used)"
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"used": used + 1, "max_total": max_total}), encoding="utf-8")
    if max_total <= 0:
        return True, f"probe {used + 1} (unlimited)"
    remaining_before = max_total - used
    return True, f"probe {used + 1}/{max_total} ({remaining_before - 1} remaining after this one)"


def resolve_probe_launcher() -> tuple[str, bool]:
    """Return ``(launcher_path, use_sudo)`` for one probe container.

    Resolution order:

    1. ``ASCEND_EXP_PROBE_LAUNCHER`` — explicit wrapper (host docker script,
       cluster wrapper, etc.).  Privilege escalation is off unless
       ``ASCEND_EXP_PROBE_SUDO=1`` or the wrapper is the cluster
       ``slurm-docker-run``.
    2. the companion host launcher when the evaluator uses host_eval_launcher.sh.
    3. slurm-docker-run on PATH (cluster profile, needs sudo -n).
    4. docker on PATH (container-host / local).

    Returns an empty launcher when no container runtime is available; the
    caller refunds the probe budget instead of failing the candidate.
    """
    explicit = os.environ.get("ASCEND_EXP_PROBE_LAUNCHER")
    if explicit:
        path = shutil.which(explicit) or explicit
        use_sudo = (
            os.environ.get("ASCEND_EXP_PROBE_SUDO", "").strip().lower()
            in {"1", "true", "yes"}
            or Path(explicit).name == "slurm-docker-run"
        )
        return path, use_sudo
    eval_launcher = os.environ.get("ASCEND_EXP_EVAL_LAUNCHER", "")
    if Path(eval_launcher).name == "host_eval_launcher.sh":
        host_probe = Path(__file__).resolve().parents[1] / "scripts" / "host_probe_launcher.sh"
        if host_probe.is_file() and os.access(host_probe, os.X_OK):
            return str(host_probe), False
    for name, use_sudo in (("slurm-docker-run", True), ("docker", False)):
        path = shutil.which(name)
        if path:
            return path, use_sudo
    return "", False


def build_probe_command(
    *, launcher: str, workspace: Path, image: str, timeout: int, use_sudo: bool = True
) -> list[str]:
    """Launcher argv for one probe run.

    The image's own entrypoint must be the one that runs: it sources
    ``set_env.sh``, which exports ``ASCEND_OPP_PATH``/``ASCEND_AICPU_PATH`` and
    prepends the toolkit ``lib64`` that torch_npu's backend auto-load needs.
    Passing ``--entrypoint`` drops all of that and every probe then dies on
    "Failed to load the backend extension: torch_npu".  Likewise no
    ``LD_LIBRARY_PATH`` is set here, so the image keeps its own search path.
    """
    body = (
        f"cd {CONTAINER_MOUNT}/submission; "
        f"bash build.sh --install > {CONTAINER_MOUNT}/probe_build.log 2>&1 || "
        f"{{ echo '[probe] build failed:'; tail -40 {CONTAINER_MOUNT}/probe_build.log; exit 1; }}; "
        f"cd {CONTAINER_MOUNT} && timeout {timeout} python3 {PROBE_ENTRYPOINT}"
    )
    command: list[str] = []
    if use_sudo:
        command.extend(["sudo", "-n"])
    command.extend(
        [
            launcher,
            "--pull",
            "missing",
            "--shm-size",
            "8g",
            "--mount",
            f"{workspace}:{CONTAINER_MOUNT}:rw",
            image,
            "bash",
            "-c",
            body,
        ]
    )
    return command


def launch_probe(
    *,
    workspace: Path,
    image: str,
    timeout: int,
    run_budget: Path,
    session_budget: Path,
    max_total: int,
    max_per_session: int,
) -> int:
    """Gate on the budgets, run one probe container, refund if the launch failed."""
    workspace = Path(workspace)
    if not (workspace / PROBE_ENTRYPOINT).is_file():
        print(f"[probe] write {PROBE_ENTRYPOINT} first (harness: {PROBE_KIT})")
        return _EXIT_MISSING_PROBE

    for path, cap in ((Path(run_budget), max_total), (Path(session_budget), max_per_session)):
        allowed, message = check_and_consume_budget(path, cap)
        print(f"[probe] {message}")
        if not allowed:
            return _EXIT_BUDGET_EXHAUSTED

    def refund() -> None:
        for path in (run_budget, session_budget):
            used, cap = refund_budget(Path(path))
            print(f"[probe] {path}: {used}/{cap} used")

    launcher, use_sudo = resolve_probe_launcher()
    if not launcher:
        print("[probe] no probe launcher (ASCEND_EXP_PROBE_LAUNCHER / slurm-docker-run / docker); refunding budget")
        refund()
        return _EXIT_NO_LAUNCHER

    command = build_probe_command(
        launcher=launcher,
        workspace=workspace,
        image=image,
        timeout=timeout,
        use_sudo=use_sudo,
    )
    try:
        process = subprocess.run(
            command,
            cwd=workspace,
            text=True,
            capture_output=True,
            timeout=timeout + _BUILD_SLACK_SECONDS,
        )
    except subprocess.TimeoutExpired:
        print(f"[probe] timed out after {timeout + _BUILD_SLACK_SECONDS}s")
        return 124
    output = (process.stdout or "") + (process.stderr or "")
    print(output[-4000:])
    if process.returncode in LAUNCH_ERROR_CODES:
        # The candidate's build never started, so this run says nothing about
        # the submission and must not consume a slot from a fixed budget.
        print(f"[probe] container launch failed (rc={process.returncode}); refunding budget")
        refund()
    return process.returncode


def _main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="probe budget bookkeeping")
    parser.add_argument("--budget-file")
    parser.add_argument("--max-total", type=int)
    parser.add_argument(
        "--refund",
        action="store_true",
        help="return one slot instead of taking one (used after a launch failure)",
    )
    parser.add_argument("--launch", action="store_true", help="run one probe container")
    parser.add_argument("--workspace")
    parser.add_argument("--image")
    parser.add_argument("--session-budget")
    parser.add_argument("--run-budget")
    parser.add_argument("--default-timeout", type=int, default=300)
    parser.add_argument("--max-per-session", type=int, default=6)
    parser.add_argument("timeout", nargs="?", type=int)
    args = parser.parse_args(argv)

    if args.launch:
        for required in ("workspace", "image", "run_budget", "session_budget"):
            if not getattr(args, required):
                parser.error(f"--{required.replace('_', '-')} is required with --launch")
        timeout = args.timeout if args.timeout is not None else args.default_timeout
        return launch_probe(
            workspace=Path(args.workspace),
            image=args.image,
            timeout=max(1, min(timeout, 600)),
            run_budget=Path(args.run_budget),
            session_budget=Path(args.session_budget),
            max_total=args.max_total if args.max_total is not None else 20,
            max_per_session=args.max_per_session,
        )

    if not args.budget_file:
        parser.error("--budget-file is required unless --launch")
    if args.refund:
        used, max_total = refund_budget(Path(args.budget_file))
        print(f"[probe] budget refunded: {used}/{max_total} used")
        return 0
    if args.max_total is None:
        parser.error("--max-total is required unless --refund")
    allowed, message = check_and_consume_budget(Path(args.budget_file), args.max_total)
    print(f"[probe] {message}")
    return 0 if allowed else _EXIT_BUDGET_EXHAUSTED


def render_probe_script(
    *,
    image: str,
    repo_root: Path,
    budget_path: Path,
    session_budget_path: Path,
    default_timeout: int = 300,
    max_total: int = 20,
    max_per_session: int = 6,
) -> str:
    """Render the host-side ``run_probe.sh`` for one workspace.

    The agent runs ``bash run_probe.sh [timeout_seconds]`` from its workspace;
    the script builds (cached) and executes ``probe.py`` inside the official
    eval image on the job's assigned NPU.

    This is a thin stub on purpose.  Everything that decides *how* the
    container is launched lives in ``cannbench_adapter/probe.py``, which is
    read from disk on every call: this file is rendered by the long-lived
    controller process, so an embedded docker command would freeze whatever
    launcher shape that process happened to have in memory and keep every
    workspace provisioned early in a run broken for the rest of that run.
    """
    repo = Path(repo_root).resolve()
    budget = Path(budget_path).resolve()
    session_budget = Path(session_budget_path).resolve()
    probe_cli = repo / "cannbench_adapter" / "probe.py"
    return f"""#!/usr/bin/bash
# Restricted performance probe (generated by cannbench_adapter.probe).
# Advisory evidence ONLY: official evaluation remains the sole verdict.
# Usage: bash run_probe.sh [timeout_seconds]   (default {default_timeout})
set -euo pipefail

exec python3 "{probe_cli}" --launch \\
    --workspace "$(cd "$(dirname "$0")" && pwd)" \\
    --image "{image}" \\
    --run-budget "{budget}" --max-total {max_total} \\
    --session-budget "{session_budget}" --max-per-session {max_per_session} \\
    --default-timeout {default_timeout} \\
    "$@"
"""


def render_probe_kit() -> str:
    """Render the ``probe_kit.py`` harness template copied into workspaces."""
    return '''"""Probe harness template -- copy/adapt into probe.py.

A probe answers ONE question with ONE number (e.g. "does time scale with
segment-id skew?" -> contention hypothesis; "sweep block count" ->
parallelism hypothesis; "sweep tile width" -> transfer granularity).
Keep probes small: the whole run has a fixed probe budget.

HARD CONSTRAINT -- the eval image is built with OPS_MODE=none, so the CANN
built-in operator info (``$ASCEND_OPP_PATH/built-in/op_proto``) is absent and
GE cannot initialise.  Any *builtin* ATen op executed on the NPU (torch.add,
torch.cummin, torch.randn(...).npu() arithmetic, ...) dies with
``AclSetCompileopt ... error code is 500001`` / ``GEInitialize failed``.
That is the image, not your kernel.  Only the submission\'s own custom op --
which ``build.sh --install`` registers -- runs on the device.  So: build
inputs on the CPU and ``.npu()`` them, time only the custom op, and wrap any
``torch.*`` reference comparison in try/except (or run it on CPU).
"""

import sys
import time

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "submission"))

import torch  # noqa: E402
import torch_npu  # noqa: E402  (initialises the NPU runtime)

torch.npu.set_device(0)  # container-local view: the job\'s assigned card


def time_call(fn, *, warmup: int = 3, iters: int = 20) -> float:
    """Median wall time (us) of fn() on the NPU, sync-correct."""
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    times = []
    for _ in range(iters):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.npu.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)  # ms -> us
    times.sort()
    return times[len(times) // 2]


def geomean(values):
    import math
    return math.exp(sum(math.log(max(v, 1e-9)) for v in values) / len(values))


if __name__ == "__main__":
    # TODO: replace with your experiment.
    # 1) import the built submission package (registers the custom op):
    #    import cann_bench
    # 2) build inputs matching the case you are investigating
    #    (see task material cases.yaml for shapes/dtypes/ids distributions);
    # 3) call the op the way the official cases do; wrap in time_call.
    #
    # Example skeleton:
    #   x = torch.randn(1024, 8192, dtype=torch.float16).npu()
    #   ids = torch.randint(0, 512, (1024,), dtype=torch.int32).npu()
    #   us = time_call(lambda: <your op call>)
    #   print(f"median_us={us:.1f}")
    print("probe.py: replace this template body with your experiment")
'''


def provision_probe_channel(
    workspace: Path,
    *,
    image: str,
    repo_root: Path,
    budget_path: Path,
    session_budget_path: Path,
    default_timeout: int = 300,
    max_total: int = 20,
    max_per_session: int = 6,
) -> None:
    """Write the probe channel into one fresh candidate workspace."""
    workspace = Path(workspace)
    script = workspace / PROBE_SCRIPT
    script.write_text(
        render_probe_script(
            image=image,
            repo_root=repo_root,
            budget_path=budget_path,
            session_budget_path=session_budget_path,
            default_timeout=default_timeout,
            max_total=max_total,
            max_per_session=max_per_session,
        ),
        encoding="utf-8",
    )
    script.chmod(0o755)
    kit = workspace / PROBE_KIT
    if not kit.exists():
        kit.write_text(render_probe_kit(), encoding="utf-8")
    for budget, cap in (
        (Path(budget_path), max_total),
        (Path(session_budget_path), max_per_session),
    ):
        if not budget.exists():
            budget.parent.mkdir(parents=True, exist_ok=True)
            budget.write_text(
                json.dumps({"used": 0, "max_total": cap}), encoding="utf-8"
            )


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
