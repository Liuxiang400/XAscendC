"""MCTS session entry: CLI, service assembly and artifact delivery.

The search loop lives in ``controllers/mcts/controller.py``; concrete roles,
backends and services are assembled by ``assembly.py``.  This module keeps the
batch contract: CLI flags, exit codes (0 pass, 2 fail, 75 infrastructure),
result JSON and operator package under the run directory.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.catalog import CannBenchCatalog
from cannbench_adapter.config import DEFAULT_PROFILE, load_profile
from cannbench_adapter.fsutil import atomic_write_json, read_json
from cannbench_adapter.packaging import package_operator

from control_plane.adapters.cannbench_experience import finish_observed, sync_observed
from control_plane.assembly import assemble_services
from control_plane.configuration import (
    ResolvedConfig,
    condition_config,
    evaluation_device,
    load_config,
)
from control_plane.experiment_policy import prepare_experiment
from control_plane.controllers.mcts.config import MCTSConfig, budgets_from_config
from control_plane.controllers.mcts.controller import STOP_INFRA_LIMIT
from control_plane.controllers.mcts.report import report_to_run_result
from control_plane.controllers.mcts_bootstrap import build_mcts_controller
from control_plane.contracts.candidate import DEBUG
from control_plane.contracts.evidence import CORRECT_PERF_PARTIAL
from control_plane.contracts.run import RunResult, StopReason
from control_plane.controllers.base import Controller

from control_plane.tools.capabilities import feedback_mechanisms
from control_plane.context.workspace import (
    unpack_submission_tree,
)


def ensure_mechanism_protocol(config, run_dir, mechanisms, protocol):
    """Validate or initialize ``<run-dir>/mechanism_protocol.json``.

    New runs write the resolved protocol.  A paused run may only continue with
    the exact same protocol; an existing checkpoint without a protocol file may
    not acquire new feedback mechanisms.
    """
    run_dir = Path(run_dir)
    previous = read_json(run_dir / "mechanism_protocol.json")
    if previous is None:
        if (run_dir / "checkpoints/latest.json").is_file() and mechanisms != feedback_mechanisms({}):
            raise ValueError(
                "an existing run without a mechanism protocol cannot acquire new feedback mechanisms; use a new run"
            )
        atomic_write_json(run_dir / "mechanism_protocol.json", protocol)
        return protocol
    if previous != protocol:
        raise ValueError(
            "cannot change feedback/search mechanism protocol on resume; use a new run"
        )
    return protocol


def run_mcts_session(
    condition: str,
    operator: str,
    device: int,
    config_path: Path,
    profile_path: Path,
    lock_path: Optional[Path],
    run_dir: Optional[Path] = None,
) -> RunResult:
    """Run one MCTS search session with full CannBench compatibility."""
    run_started = time.time()
    config = load_config(config_path)
    condition_config(config, condition)
    physical_device = evaluation_device(config, device)
    profile = load_profile(profile_path)
    catalog = CannBenchCatalog(
        lock_path or profile.lock_path, expected_count=profile.expected_operators
    )
    task = catalog.get(operator)
    run_id = f"cannbench__{condition}__{task.level}__{task.slug}"
    if run_dir is None:
        run_dir = ROOT / "artifacts" / "mcts" / condition / task.slug / run_id
    run_dir = Path(run_dir).expanduser().resolve()

    resolved_config = ResolvedConfig.resolve(
        config, condition=condition, logical_device=device
    )
    budgets = budgets_from_config(config)
    mechanisms = feedback_mechanisms(config)
    protocol = {**mechanisms, 'search': {key: budgets[key] for key in (
        'virtual_child_enabled', 'virtual_child_policy', 'virtual_child_bonus',
        'reward_mode', 'reward_failed', 'reward_incorrect', 'select_beta', 'select_gamma',
        'exploit_best_fraction', 'repair_best_fraction', 'epoch_depth_enabled',
        'reward_partial_margin', 'c_pw_partial',
        'memory_free_root_branches', 'memory_free_branch_scope')}}
    ensure_mechanism_protocol(config, run_dir, mechanisms, protocol)
    from control_plane.memory.skillbook import enable_skillbook

    skillbook = enable_skillbook(config, condition)
    experiment_policy = prepare_experiment(config, run_dir, profile=profile)

    services = assemble_services(
        resolved_config=resolved_config,
        run_dir=run_dir,
        operator=task.name,
        catalog=catalog,
        profile=profile,
        task=task,
        config_path=Path(config_path),
        profile_path=Path(profile_path),
        skillbook=skillbook,
    )
    skillbook = services.skillbook
    if skillbook is not None:
        print(
            f"[memory] Skillbook shared_live enabled: {skillbook.memory_root}",
            flush=True,
        )
    experience_memory = services.experience_memory
    history_path = services.history_path
    history_dir = services.history_dir
    track_performance = history_path is not None
    workspace = services.workspace

    cross_run_memory = {
        "enabled": False,
        "loaded": 0,
        "available": 0,
        "memory_ids": [],
        "error": None,
    }
    if skillbook is not None:
        cross_run_memory = {"enabled": True, "backend": "skillbook", "scope": "shared_live",
                            "memory_root": skillbook.memory_root, "retrieval": "per_session", "memory_ids": []}

    controller = build_mcts_controller(
        MCTSConfig(
            run_budget_seconds=budgets["run_budget_seconds"],
            max_search_steps=budgets["max_search_steps"],
            candidates_per_iteration=budgets["candidates_per_iteration"],
            target_speedup=budgets["target_speedup"],
            max_children_per_node=budgets["max_children_per_node"],
            max_depth=budgets["max_depth"],
            failed_terminal_min_repair_children=budgets[
                "failed_terminal_min_repair_children"
            ],
            min_family_candidates=budgets["min_family_candidates"],
            planner_max_families=budgets["planner_max_families"],
            memory_free_root_branches=budgets["memory_free_root_branches"],
            memory_free_branch_scope=budgets["memory_free_branch_scope"],
            max_agent_session_timeouts=budgets["max_agent_session_timeouts"],
            max_timeouts_per_parent=budgets["max_timeouts_per_parent"],
            virtual_child_enabled=budgets["virtual_child_enabled"],
            virtual_child_bonus=budgets["virtual_child_bonus"],
            virtual_child_policy=budgets['virtual_child_policy'],
            reward_mode=budgets['reward_mode'],
            max_profile_collections_per_planning=budgets[
                "max_profile_collections_per_planning"
            ],
            max_infra_failures=budgets["max_infra_failures"],
            max_measurement_retries=budgets["max_measurement_retries"],
            evaluation_timeout_seconds=budgets["evaluation_timeout_seconds"],
            termination_reserve_seconds=budgets["termination_reserve_seconds"],
            reward_failed=budgets["reward_failed"],
            reward_incorrect=budgets["reward_incorrect"],
            reward_incorrect_progress=budgets['reward_incorrect_progress'],
            repair_best_fraction=budgets['repair_best_fraction'],
            reward_correct_lambda=budgets["reward_correct_lambda"],
            reward_correct_tau=budgets["reward_correct_tau"],
            reward_incumbent_lambda=budgets["reward_incumbent_lambda"],
            c_pw_partial=budgets["c_pw_partial"],
            reward_partial_margin=budgets["reward_partial_margin"],
            select_beta=budgets["select_beta"],
            select_gamma=budgets["select_gamma"],
            exploit_best_fraction=budgets["exploit_best_fraction"],
            epoch_depth_enabled=budgets["epoch_depth_enabled"],
        ),
        services.candidate_service,
        services.evaluation_service,
        run_dir=run_dir,
        store=services.run_store,
        planner=services.planning_service,
        profile_collector=services.diagnostic_service,
        memory_service=services.memory_service,
        operator=task.name,
        hardware=profile.hardware,
        task_material_dir=services.task_material_dir,
    )
    def publish_committed_nodes(*, final=False):
        if experience_memory is None:
            return
        nodes = [
            {"node_id": n.node_id, "parent_id": n.parent_id, "status": n.status,
             "source_sha256": n.source_sha256, "speedup": n.speedup,
             "agent_claim": n.strategy_summary,
             "architecture_family": n.architecture_family,
             "plan_id": n.plan_id,
             "performance_status": n.performance_status,
             "correctness_passed_cases": n.correctness_passed_cases,
             "correctness_total_cases": n.correctness_total_cases,
             "observed_cases": list(n.observed_cases or []),
             "terminal": bool(getattr(n, "terminal", False)),
             "exhausted": bool(getattr(n, "exhausted", False)),
             "terminal_reason": getattr(n, "terminal_reason", ""),
             "raw_result": services.evaluation_service.load_raw_result(n.source_sha256) or {}}
            for n in controller.tree.nodes() if not n.is_root]
        pending = run_dir / "experience_pending.json"
        atomic_write_json(pending, {"node_ids": [n["node_id"] for n in nodes],
                                "state": "publication_pending"})
        # A completed task deadline stops new memory LLM work.  The pending
        # record stays for the queue's explicit memory-visibility protocol.
        if controller.budget.expired():
            return
        if final:
            finish_observed(experience_memory, nodes)
        else:
            sessions_dir = run_dir / "sessions"
            sessions = (
                [read_json(p) or {} for p in sorted(sessions_dir.glob("*.json"))]
                if sessions_dir.is_dir()
                else []
            )
            sync_observed(experience_memory, nodes, sessions)
        if not experience_memory.state["errors"]:
            pending.unlink(missing_ok=True)

    controller.node_committed = publish_committed_nodes
    from cannbench_adapter.isolated_runtime import IsolatedRuntimeError
    try:
        report = controller.run_search()
    except IsolatedRuntimeError as exc:
        print(f"[evaluation blocked] checkpoint preserved: {exc}", flush=True)
        return RunResult(
            success=False,
            stop_reason=StopReason.INFRASTRUCTURE_FAILURE,
            exit_code=75,
            infrastructure_failure=True,
            details={"error": f"{type(exc).__name__}: {exc}"},
        )
    finally:
        publish_committed_nodes(final=True)
        if mechanisms['mechanism_ledger_enabled']:
            from cannbench_adapter.mechanism_ledger import refresh_run_ledger
            facts = [{'node_id': n.node_id, 'parent_id': n.parent_id, 'status': n.status,
                      'source_sha256': n.source_sha256, 'agent_claim': n.strategy_summary,
                      'raw_result': services.evaluation_service.load_raw_result(n.source_sha256) or {}}
                     for n in controller.tree.nodes() if not n.is_root]
            refresh_run_ledger(run_dir, facts, load_source=controller.store.load_source)

    best = controller.tree.best_score_success() or controller.tree.best_success()
    partial_nodes = [node for node in controller.tree.nodes()
                     if node.status == CORRECT_PERF_PARTIAL]
    partial_nodes.sort(key=lambda node: (
        node.correctness_passed_cases or 0, len(node.observed_cases or []), node.node_id))
    partial_candidates = [
        {
            "node_id": node.node_id,
            "source_sha256": node.source_sha256,
            "correctness_passed_cases": node.correctness_passed_cases,
            "correctness_total_cases": node.correctness_total_cases,
            "performance_status": node.performance_status,
            "observed_cases": list(node.observed_cases or []),
            "plan_deviations": list(node.plan_deviations or []),
        }
        for node in partial_nodes
    ]
    best_restore = {"restored": False, "reason": "no_correct_candidate"}
    final = {
        "status": "not_started", "official_evaluation_completed": False,
        "compile_success": None, "correctness_passed": None,
        "final_passed": None, "score": None,
        "static_validation": {"valid": False, "errors": ["no candidate was evaluated"]},
    }
    final_path = None
    restore_candidate = best
    restore_trigger = "controller_best_restore"
    if restore_candidate is None and partial_nodes:
        # No candidate has complete comparable performance.  The best known
        # correct-but-unmeasured source is still the most useful final artifact;
        # it is reported as partial, never as a measured success.
        restore_candidate = partial_nodes[-1]
        restore_trigger = "controller_partial_restore"
    if restore_candidate is not None:
        raw = services.evaluation_service.load_raw_result(restore_candidate.source_sha256)
        if raw is not None:
            final = raw
        submission_dir = workspace / "submission"
        if submission_dir.exists():
            shutil.rmtree(submission_dir)
        submission_dir.mkdir(parents=True)
        unpack_submission_tree(
            controller.store.load_source(restore_candidate.source_sha256), submission_dir
        )
        best_restore = {
            "restored": True,
            "trigger": restore_trigger,
            "node_id": restore_candidate.node_id,
            "source_sha256": restore_candidate.source_sha256,
            "status": restore_candidate.status,
            "speedup": restore_candidate.speedup,
            "performance_status": restore_candidate.performance_status,
            "correctness_passed_cases": restore_candidate.correctness_passed_cases,
            "correctness_total_cases": restore_candidate.correctness_total_cases,
        }
        final_path = services.evaluation_service.report_dir(restore_candidate.source_sha256) / "adapter_result.json"

    infrastructure_failure = (
        report.stop_reason == STOP_INFRA_LIMIT
        or final.get("status") == "runtime_unavailable"
    )
    package = None
    package_error = None
    if final.get("static_validation", {}).get("valid"):
        try:
            package = package_operator(
                profile, catalog, task.name, workspace / "submission",
                run_dir / "packages" / f"{task.slug}.zip",
                reports=[final_path] if final_path is not None else [],
            )
        except Exception as exc:
            package_error = f"{type(exc).__name__}: {exc}"
            infrastructure_failure = True

    final_passed = (
        None if infrastructure_failure else (final.get("final_passed") is True)
    )
    memory_finalization = None
    memory_finalization_error = None
    if experience_memory is not None:
        memory_finalization = {"backend": "skillbook", "published": len(experience_memory.state["published"]),
                               "errors": experience_memory.state["errors"],
                               "journal": str(experience_memory.path),
                               "pending": (run_dir / "experience_pending.json").is_file(),
                               "finalized": not (run_dir / "experience_pending.json").is_file()}
    else:
        from control_plane.memory.route import (
            canonical_commit_from_nodes,
            finalize_canonical,
            memory_backend,
            memory_enabled,
        )
        if memory_enabled(config, condition) and memory_backend(config) == "canonical":
            observed = [
                {"node_id": n.node_id, "status": n.status,
                 "raw_result": services.evaluation_service.load_raw_result(n.source_sha256) or {}}
                for n in controller.tree.nodes() if not n.is_root
            ]
            commit = canonical_commit_from_nodes(observed)
            reason = "compile_success" if commit else "final_compile_failed"
            try:
                memory_finalization = finalize_canonical(
                    memory_root=ROOT / "memory_data",
                    run_id=run_id,
                    operator=task.function_name,
                    category=task.category,
                    config=config,
                    commit=commit,
                    reason=reason,
                )
                memory_finalization = {"backend": "canonical", **memory_finalization}
            except Exception as exc:
                memory_finalization_error = f"{type(exc).__name__}: {exc}"
                infrastructure_failure = True

    history_rows = []
    if history_path is not None and history_path.is_file():
        for line in history_path.read_text(encoding="utf-8").splitlines():
            try:
                history_rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    history_summary = {
        "unique_candidates": len({row.get("source_sha256") for row in history_rows}),
        "measurements": sum(
            1 for row in history_rows
            if isinstance(row.get("speedup"), (int, float)) and row["speedup"] > 0
        ),
        "best_speedup": report.best_speedup,
        "correct_partial_candidates": len(partial_candidates),
    }

    planning_batches = {
        node_id: {
            "plans": [plan.get("plan_id") for plan in batch.get("plans") or []],
            "fallback": bool(batch.get("fallback")),
            "planner_error": str(batch.get("planner_error") or ""),
            "profile": batch.get("profile"),
        }
        for node_id, batch in controller.plan_batches.items()
    }

    result = {
        "schema_version": 2,
        "config_path": config["_config_path"], "suite": "cannbench",
        "benchmark": profile.slug, "version": profile.version,
        "hardware": profile.hardware,
        "run_id": run_id, "condition": condition, "operator": task.name,
        "function_name": task.function_name, "device": device,
        "evaluation_device": physical_device,
        "controller_kind": "mcts",
        "agent_backend": services.programmer_kind,
        "planner_backend": services.planner_kind,
        "optimization_workflow": "unified_planner_with_controller_profile_collection",
        "started_at": datetime.fromtimestamp(run_started, timezone.utc).isoformat(),
        "wall_time_seconds": time.time() - run_started,
        "infrastructure_failure": infrastructure_failure,
        "submission_exists": (workspace / "submission").is_dir(),
        "official_evaluation_completed": final.get("official_evaluation_completed"),
        "compile_success": final.get("compile_success"),
        "correctness_passed": final.get("correctness_passed"),
        "final_passed": final_passed, "score": final.get("score"),
        "performance_run_id": run_id,
        "performance_history_dir": (
            str(history_dir) if track_performance else None
        ),
        "performance_history": (
            history_summary if track_performance else None
        ),
        "mcts_run_dir": str(run_dir),
        "mcts_report": asdict(report),
        "mcts_status_counts": dict(report.status_counts),
        "infrastructure_failures": report.infrastructure_failures,
        "agent_session_timeouts": report.agent_session_timeouts,
        "timeout_salvaged_candidates": report.timeout_salvaged_candidates,
        "programmer_calls": services.candidate_service.calls,
        "programmer_llm_sessions_used": services.candidate_service.calls,
        "budgeted_llm_sessions_used": report.llm_sessions_used,
        "planner_calls": controller.planner_calls,
        "profile_collections": controller.profile_collection_count(),
        "initial_plans": [plan.to_dict() for plan in controller.initial_plans],
        "planning_batches": planning_batches,
        "mechanism_protocol": protocol,
        "repair_attempts": sum(
            1 for node in controller.tree.nodes()
            if node.generation_mode == DEBUG
        ),
        "best_candidate_restore": best_restore,
        "correct_partial_candidates": partial_candidates,
        "best_partial_node_id": report.best_partial_node_id,
        "correct_partial_nodes": report.correct_partial_nodes,
        "final_evaluation": final,
        "package": package, "package_error": package_error,
        "stop_reason": report.stop_reason,
        "experiment_policy": experiment_policy,
        "cross_run_memory": cross_run_memory,
        "run_budget_seconds": budgets["run_budget_seconds"],
        "run_budget": (
            controller.budget.to_dict() if controller.budget is not None else None
        ),
        "formal_drain_seconds": report.formal_drain_seconds,
        "total_elapsed_seconds": time.time() - run_started,
        "cleanup_seconds": None,
        "unstarted_candidates": report.unstarted_candidates,
        "unstarted_source_sha256": report.unstarted_source_sha256,
        "memory_finalization": memory_finalization,
        "memory_finalization_error": memory_finalization_error,
    }
    result_path = run_dir / "result.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    exit_code = 75 if infrastructure_failure else (0 if final_passed is True else 2)
    run_result = report_to_run_result(report)
    run_result.success = bool(final_passed is True and not infrastructure_failure)
    run_result.exit_code = exit_code
    run_result.infrastructure_failure = bool(infrastructure_failure)
    run_result.details.update(
        {
            "final_status": final.get("status"),
            "official_evaluation_completed": final.get("official_evaluation_completed"),
            "final_passed": final_passed,
            "best_candidate_restore": best_restore,
            "correct_partial_candidates": len(partial_candidates),
            "result_path": str(result_path),
        }
    )
    return run_result



@dataclass
class MctsSessionController(Controller):
    """Controller-protocol wrapper for one complete MCTS session run.

    The session driver still owns config parsing, backend assembly, catalog
    loading and artifact delivery; this wrapper only exposes the shared
    ``Controller.run() -> RunResult`` contract so the application can drive the
    linear and MCTS flows uniformly.
    """

    condition: str
    operator: str
    device: int = 0
    config_path: Path = DEFAULT_PROFILE
    profile_path: Optional[Path] = None
    lock_path: Optional[Path] = None
    run_dir: Optional[Path] = None

    def run(self) -> RunResult:
        return run_mcts_session(
            condition=self.condition,
            operator=self.operator,
            device=self.device,
            config_path=self.config_path,
            profile_path=self.profile_path or self.config_path,
            lock_path=self.lock_path,
            run_dir=self.run_dir,
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one MCTS CANN Bench session"
    )
    parser.add_argument("--condition", default="mcts")
    parser.add_argument("--operator", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--config", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--lock", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    return run_mcts_session(
        args.condition,
        args.operator,
        args.device,
        args.config,
        args.profile or args.config,
        args.lock,
        run_dir=args.run_dir,
    ).exit_code


if __name__ == "__main__":
    sys.exit(main())
