#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from substrate.agent import (
    infrastructure_failure as agent_infrastructure_failure,
    resolve_executables,
    run_agent,
    write_settings,
)
from control_plane.configuration import (
    DEFAULT_CONFIG,
    condition_config,
    load_config,
    run_budget_seconds,
)
from control_plane.memory.route import (
    canonical_mcp_server,
    finalize_canonical,
    memory_backend,
    memory_enabled,
    memory_tool_names,
)
from control_plane.tools.mcp import build_experience_mcp
from kernelbench_eval.configuration import suite_config_path
from substrate.config import agent_backend
from kernelbench_eval.task_budget import (
    artifact_condition_dir,
    load_task_budget,
    normalize_round,
    write_budget_state,
)


def load_spec(name: str) -> dict:
    paths = list((ROOT / "kernelbench_eval" / "task_specs").glob(f"*_{name}.json"))
    if len(paths) != 1:
        raise ValueError(f"Missing or ambiguous task spec for {name}; generate it with python -m kernelbench_eval.import_task_specs /path/to/LLM4AscendC")
    return json.loads(paths[0].read_text(encoding="utf-8"))


def prepare_workspace(condition: str, name: str) -> Path:
    workspace = ROOT / "workspaces" / condition / name / "workspace"
    if workspace.exists():
        if ROOT not in workspace.parents:
            raise RuntimeError("unsafe workspace path")
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    return workspace


def _session_resource_env(config: dict, condition: str, op: str) -> dict[str, str]:
    jobs = str(config["batch"].get("build_jobs_per_worker", 4))
    opp = ROOT / "artifacts" / "session_opp" / condition / op
    opp.mkdir(parents=True, exist_ok=True)
    return {
        "PYTHONPATH": str(ROOT),
        "LLM4ASCENDC_BUILD_JOBS": jobs,
        "EVAL_OPS_BUILD_JOBS": jobs,
        "MAKEFLAGS": f"-j{jobs}",
        "CMAKE_BUILD_PARALLEL_LEVEL": jobs,
        "LLM4ASCENDC_ASCEND_CUSTOM_OPP_PATH": str(opp),
        "ASCEND_CUSTOM_OPP_PATH": str(opp),
    }


def maybe_materialize_codebank(config, condition, spec, workspace, run_id):
    if not condition_config(config, condition).get("codebank"):
        return None
    from kernelbench_eval.solution_bank import SolutionBank

    bank = SolutionBank(
        ROOT / config["codebank"]["root"],
        condition,
        run_id=run_id,
        op=spec["name"],
        category=spec.get("category", ""),
        workspace_mount=config["codebank"].get("workspace_mount", "successful_ops"),
    )
    return bank.materialize(workspace)


def maybe_finalize_codebank(config, condition, spec, workspace, run_id, commit, reason):
    if not condition_config(config, condition).get("codebank"):
        return None
    from kernelbench_eval.solution_bank import SolutionBank

    bank = SolutionBank(
        ROOT / config["codebank"]["root"],
        condition,
        run_id=run_id,
        op=spec["name"],
        category=spec.get("category", ""),
    )
    return bank.commit(workspace / "submission" / "operator.txt", reason=reason) if commit else bank.discard(reason=reason)


def mcp_config(config, condition, spec, workspace, device, run_id, python):
    env = _session_resource_env(config, condition, spec["name"])
    servers = {}
    features = condition_config(config, condition)
    if features.get("interactive_evaluator"):
        servers["evaluator"] = {
            "command": python,
            "args": [
                str(ROOT / "kernelbench_eval" / "services" / "evaluator.py"),
                "--mcp",
                "--workspace",
                str(workspace),
                "--op",
                spec["name"],
                "--device",
                str(device),
                "--config",
                str(suite_config_path()),
            ],
            "env": env,
        }
    if features.get("interactive_profiler"):
        servers["profiler"] = {
            "command": python,
            "args": [
                str(ROOT / "kernelbench_eval" / "services" / "profiler.py"),
                "--mcp",
                "--execute",
                "--workspace",
                str(workspace),
                "--op",
                spec["name"],
                "--device",
                str(device),
                "--condition",
                condition,
                "--config",
                str(suite_config_path()),
            ],
            "env": env,
        }
    path = ROOT / "artifacts" / "mcp_configs" / f"{condition}__{spec['name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mcpServers": servers}, indent=2), encoding="utf-8")
    if not memory_enabled(config, condition):
        return path
    if memory_backend(config) == "canonical":
        servers["memory"] = canonical_mcp_server(
            python=python,
            run_id=run_id,
            operator=spec["name"],
            category=spec["category"],
            config_path=str(config["_config_path"]),
            memory_root=ROOT / "memory_data",
            env=env,
        )
        path.write_text(json.dumps({"mcpServers": servers}, indent=2), encoding="utf-8")
        return path
    from control_plane.memory.skillbook import enable_skillbook

    settings = enable_skillbook(config, condition)
    if settings is None:
        return path
    hardware = ""
    from kernelbench_eval.configuration import load_suite

    suite_hw = load_suite().get("hardware")
    if isinstance(suite_hw, str):
        hardware = suite_hw
    recall_budget = settings.recall_max_chars if settings.recall_max_chars is not None else 32000
    factory = build_experience_mcp(
        settings=settings,
        run_dir=workspace,
        operator=spec["name"],
        hardware=hardware,
        budget_chars=recall_budget,
        top_k=settings.recall_top_k,
        curated_top_k=settings.curated_top_k,
        curated_max_chars=settings.curated_max_chars,
        role="programmer",
        max_recall_calls=settings.max_recall_calls,
        max_source_calls=settings.max_source_calls,
        base_factory=lambda _workspace, _request: path,
    )
    return factory(workspace, SimpleNamespace(phase="execute", generation_mode="execute"))


def claude_settings(condition: str, spec: dict, workspace: Path, config_path: Path = DEFAULT_CONFIG) -> Path:
    del spec
    config = load_config(config_path)
    condition_config(config, condition)
    python = config["agent"].get("python") or sys.executable
    return write_settings(
        config,
        ROOT,
        workspace,
        str(python),
        ROOT / "artifacts" / "claude_settings" / f"{condition}__{workspace.parent.name}.json",
    )


def prompt(condition: str, spec: dict) -> str:
    common = (ROOT / "kernelbench_eval" / "prompts" / "common.md").read_text(encoding="utf-8")
    conditions = json.loads(
        (ROOT / "kernelbench_eval" / "prompts" / "conditions.json").read_text(encoding="utf-8")
    )
    example = (ROOT / "kernelbench_eval" / "prompts" / "leaky_relu_example.py").read_text(encoding="utf-8").strip()
    return f"""{common}

## Known-good six-part AscendC example

The following LeakyReLU artifact is the repository's frozen known-good
one-shot example.
Use it only as a structural and interface template: preserve the six-field
packaging pattern and the relationships among project JSON, host registration,
tiling, kernel entry, PyBind invocation, and `ModelNew`, but replace all
LeakyReLU-specific names, attributes, semantics, and code for the current
operator. The Markdown fences below delimit the prompt example only; do not put
fences or other top-level content in `submission/operator.txt`.

```python
{example}
```

## Condition
{conditions[condition]}

## Operator
name: {spec['name']}
type: {spec['type']}
category: {spec['category']}

## PyTorch reference
```python
{spec['reference']['python_source']}
```
"""


def run(
    condition: str,
    name: str,
    device: int,
    config_path: Path = DEFAULT_CONFIG,
    round_tag: str | None = None,
    deadline_unix: float | None = None,
    attempt_id: str | None = None,
) -> int:
    from tool_services.resource_cleanup import prune_workspace_heavy_dirs, sweep_orphan_evaluation_dirs

    config = load_config(config_path)
    round_tag = normalize_round(round_tag)
    budget_seconds = run_budget_seconds(config)
    budget_path, budget_state = load_task_budget(
        ROOT, condition, name, round_tag, budget_seconds,
        expected_deadline=deadline_unix,
    )
    started = float(budget_state["started_unix"])
    deadline = budget_state["deadline_unix"]
    attempt_id = attempt_id or uuid.uuid4().hex
    if budget_state.get("status") == "completed":
        return int(budget_state["exit_code"])
    if deadline is not None and time.time() >= deadline:
        budget_state.update(status="budget_exhausted", finished_unix=time.time(),
                            last_attempt_id=attempt_id, exit_code=2)
        write_budget_state(budget_path, budget_state)
        result = {
            "schema_version": 2, "attempt_id": attempt_id,
            "condition": condition, "operator": name, "round": round_tag,
            "stop_reason": "run_budget", "deadline_unix": deadline,
            "run_budget_seconds": budget_seconds,
            "wall_time_seconds": time.time() - started,
            "infrastructure_failure": False, "final_passed": None,
            "final_evaluation_skipped": True,
        }
        # This invocation did no evaluation. Its receipt belongs to the budget
        # state, never over an earlier formal result (including a result saved
        # just before the previous controller crashed during finalization).
        print(json.dumps(result))
        return 2
    backend = agent_backend(config)
    features = condition_config(config, condition)
    batch = config["batch"]
    artifact_dir = artifact_condition_dir(condition, round_tag)
    if batch.get("sweep_orphan_evaluations", True):
        sweep_orphan_evaluation_dirs()
    spec = load_spec(name)
    run_id = f"{condition}__{spec['id']:02d}__{name}"
    if round_tag:
        run_id = f"{condition}__{round_tag}__{spec['id']:02d}__{name}"
    workspace = prepare_workspace(condition, name)
    codebank_materialization = maybe_materialize_codebank(config, condition, spec, workspace, run_id)
    python, _ = resolve_executables(config)
    mcp = mcp_config(config, condition, spec, workspace, device, run_id, python)
    resource_env = _session_resource_env(config, condition, name)
    settings = write_settings(
        config,
        ROOT,
        workspace,
        python,
        ROOT / "artifacts" / "claude_settings" / f"{condition}__{name}.json",
        extra_env={key: value for key, value in resource_env.items() if key != "PYTHONPATH"},
    )
    trace = ROOT / "artifacts" / "traces" / artifact_dir / f"{name}.jsonl"
    stderr = trace.with_suffix(".stderr.log")
    allowed = ["Bash", "Read", "Write", "Edit", "Glob", "Grep"]
    if config["agent"].get("allow_subagents", False):
        allowed.append("Agent")
    if features.get("interactive_evaluator"):
        allowed.append("mcp__evaluator__evaluate_operator")
    if features.get("interactive_profiler"):
        allowed.extend([
            "mcp__profiler__analyze_operator_profile",
            "mcp__profiler__collect_operator_profile",
        ])
    allowed.extend(memory_tool_names(config, condition))
    child_env = dict(resource_env)
    base_settings = ROOT / ".claude" / "settings.json"
    if base_settings.is_file():
        local_env = json.loads(base_settings.read_text(encoding="utf-8")).get("env", {}) or {}
        child_env.update({key: str(value) for key, value in local_env.items() if key.startswith("CLAUDE_CODE_")})
    remaining = None if deadline is None else max(0.0, deadline - time.time())
    if remaining is not None and remaining <= 0:
        agent = SimpleNamespace(
            started=started,
            timed_out=False,
            returncode=None,
            metrics={},
            agent_binary=None,
            agent_version=None,
        )
    else:
        session_config = copy.deepcopy(config)
        if remaining is not None:
            configured = float(
                (session_config.get("agent") or {}).get("session_timeout_seconds")
                or remaining
            )
            session_config["agent"]["session_timeout_seconds"] = min(
                configured, remaining
            )
        agent = run_agent(
            session_config,
            prompt=prompt(condition, spec),
            workspace=workspace,
            mcp_config=mcp,
            settings=settings,
            trace=trace,
            stderr=stderr,
            allowed_tools=allowed,
            child_env=child_env,
        )

    submission_exists = (workspace / "submission" / "operator.txt").is_file()
    agent_limit_with_submission = submission_exists and (
        agent.timed_out or "maximum context length" in str(agent.metrics.get("claude_result") or "")
    )
    infrastructure_failure = (not agent_limit_with_submission) and agent_infrastructure_failure(
        config, agent.timed_out, agent.metrics
    )
    deadline_expired = deadline is not None and time.time() >= deadline
    final_command = [
        python,
        str(ROOT / "kernelbench_eval" / "services" / "evaluator.py"),
        "--workspace",
        str(workspace),
        "--op",
        name,
        "--phase",
        f"final_{condition}",
        "--device",
        str(device),
        "--config",
        str(suite_config_path()),
    ]
    final_env = os.environ.copy()
    final_env.update(resource_env)
    if deadline_expired:
        # Kernel-bench keeps its own result contract, but a generation that
        # crossed the task deadline must not acquire a new final evaluation.
        final = {
            "compile_success": None,
            "passed": False,
            "status": "skipped_run_budget",
            "stage": "final_evaluation_skipped",
            "message": "task deadline expired before the final evaluation started",
        }
    else:
        final_process = subprocess.run(final_command, text=True, capture_output=True, cwd=ROOT, env=final_env)
        try:
            final = json.loads(final_process.stdout.splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            final = {
                "compile_success": False,
                "passed": False,
                "status": "ERROR",
                "stage": "evaluator_process",
                "message": (final_process.stderr or final_process.stdout)[-4000:],
            }
            infrastructure_failure = True

    memory_finalization = None
    memory_finalization_error = None
    if memory_enabled(config, condition) and memory_backend(config) == "canonical":
        try:
            commit = bool(final.get("compile_success")) and not infrastructure_failure
            reason = "compile_success" if commit else "final_compile_failed"
            memory_finalization = finalize_canonical(
                memory_root=ROOT / "memory_data",
                run_id=run_id,
                operator=name,
                category=spec["category"],
                config=config,
                commit=commit,
                reason=reason,
            )
        except Exception as exc:
            memory_finalization_error = f"{type(exc).__name__}: {exc}"
            infrastructure_failure = True
    elif memory_enabled(config, condition) and memory_backend(config) == "skillbook":
        from control_plane.memory.skillbook import ExperiencePublisher, enable_skillbook

        try:
            settings = enable_skillbook(config, condition)
            if settings is not None:
                status = "SUCCESS" if final.get("passed") else (
                    "COMPILE_ERROR" if not final.get("compile_success") else "INCORRECT"
                )
                publisher = ExperiencePublisher(
                    settings, workspace, name, "", allow_llm=False,
                )
                memory_finalization = publisher.publish_record({
                    "authority": "formal_evaluator",
                    "run_id": run_id,
                    "candidate_id": "final",
                    "operator": name,
                    "hardware": "",
                    "status": status,
                    "source_ref": "",
                    "compile_success": final.get("compile_success"),
                    "speedup_vs_official": None,
                })
                memory_finalization = {"backend": "skillbook", **memory_finalization}
        except Exception as exc:
            memory_finalization_error = f"{type(exc).__name__}: {exc}"
            infrastructure_failure = True

    codebank_commit = bool(final.get("passed")) and bool(final.get("compile_success")) and not infrastructure_failure
    codebank_reason = (
        "eval_passed"
        if codebank_commit
        else ("infrastructure_failure" if infrastructure_failure else "final_eval_failed")
    )
    codebank_finalization = maybe_finalize_codebank(
        config, condition, spec, workspace, run_id, codebank_commit, codebank_reason
    )
    pass_archive = None
    if bool(final.get("passed")) and not infrastructure_failure:
        from kernelbench_eval.pass_archive import archive_pass_submission

        pass_archive = archive_pass_submission(
            root=ROOT,
            condition=condition,
            op=name,
            artifact_dir=artifact_dir,
            run_id=run_id,
            submission=workspace / "submission" / "operator.txt",
            category=str(spec.get("category") or ""),
        )

    final_passed = bool(final.get("compile_success")) if not infrastructure_failure else None
    result = {
        "schema_version": 2,
        "attempt_id": attempt_id,
        "config_path": config["_config_path"],
        "run_id": run_id,
        "condition": condition,
        "round": round_tag,
        "artifact_dir": artifact_dir,
        "operator": name,
        "device": device,
        "agent_backend": backend,
        "agent_binary": agent.agent_binary,
        "agent_version": agent.agent_version,
        "difficulty": spec["difficulty"],
        "started_at": datetime.fromtimestamp(agent.started, timezone.utc).isoformat(),
        "wall_time_seconds": time.time() - started,
        "run_budget_seconds": budget_seconds,
        "deadline_unix": deadline,
        "stop_reason": "run_budget" if deadline_expired else "completed",
        "session_timeout": agent.timed_out,
        "infrastructure_failure": infrastructure_failure,
        "claude_exit_code": agent.returncode,
        "submission_exists": submission_exists,
        "final_passed": final_passed,
        "compile_success": bool(final.get("compile_success")),
        "final_evaluation": final,
        "final_evaluation_skipped": bool(deadline_expired),
        "memory_finalization": memory_finalization,
        "memory_finalization_error": memory_finalization_error,
        "codebank_materialization": codebank_materialization,
        "codebank_finalization": codebank_finalization,
        "pass_archive": pass_archive,
        **agent.metrics,
    }
    result_path = ROOT / "artifacts" / "results" / artifact_dir / f"{name}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (ROOT / "artifacts" / "results" / "individual_runs.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    if batch.get("prune_workspace_after_session", True):
        prune_workspace_heavy_dirs(workspace)
    session_opp = ROOT / "artifacts" / "session_opp" / condition / name
    if session_opp.exists():
        shutil.rmtree(session_opp, ignore_errors=True)
    if batch.get("sweep_orphan_evaluations", True):
        sweep_orphan_evaluation_dirs()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    exit_code = 75 if infrastructure_failure else (0 if final_passed else 2)
    budget_state.update(
        status="blocked" if infrastructure_failure else "completed",
        exit_code=exit_code, last_attempt_id=attempt_id, finished_unix=time.time(),
    )
    write_budget_state(budget_path, budget_state)
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one kernel-bench six-part AscendC agent session")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--round", default=None)
    parser.add_argument("--deadline-unix", type=float, default=None)
    parser.add_argument("--attempt-id", default=None)
    args = parser.parse_args()
    return run(
        args.condition,
        args.operator,
        args.device,
        args.config,
        round_tag=args.round,
        deadline_unix=args.deadline_unix,
        attempt_id=args.attempt_id,
    )


if __name__ == "__main__":
    raise SystemExit(main())
