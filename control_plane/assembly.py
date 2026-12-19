"""Production service assembly for one CannBench MCTS run.

This is the single place where concrete roles, harness backends, evaluation,
diagnostics, memory and workspace provisioning are constructed.  Session
drivers keep only configuration loading, leases, CLI compatibility and
artifact delivery.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import sys
from pathlib import Path
from typing import Any, Optional

from cannbench_adapter.workspace import (
    prepare_workspace as prepare_task_workspace,
    resolve_extra_knowledge_dir,
)

from control_plane.configuration import ResolvedConfig, profiler_image
from control_plane.context.builder import ContextBuilder
from control_plane.context.candidate_prompts import make_prompt_builder
from control_plane.context.workspace import (
    WorkspaceManager,
    pack_submission_tree,
    provision_evidence_contract,
)
from control_plane.contracts.candidate import OPTIMIZE
from control_plane.controllers.mcts.config import budgets_from_config
from control_plane.adapters.cannbench_workspace import WorkspaceFactory
from substrate.registry import default_registry, role_backend
from substrate.runner import SessionRunner
from control_plane.memory.route import (
    canonical_mcp_server,
    memory_backend,
    memory_enabled,
    memory_tool_names,
)
from control_plane.memory.skillbook import (
    ExperiencePublisher,
    enable_skillbook,
)
from control_plane.memory.search_memory import SearchMemory
from control_plane.persistence.artifacts import ContentAddressedStore
from control_plane.persistence.run_store import RunStore
from control_plane.services.candidate import (
    DEFAULT_TIMEOUT_SECONDS,
    CandidateService,
)
from control_plane.services.diagnostics import DiagnosticService
from control_plane.services.evaluation import EvaluationService
from control_plane.services.memory import DeterministicMemoryAgent, MemoryService
from control_plane.services.planning import PlanningService
from control_plane.tools.capabilities import (
    auto_profile_enabled,
    feedback_mechanisms,
    source_query_enabled,
    tracks_performance,
)
from control_plane.tools.mcp import (
    EXPERIENCE_MCP_TOOLS,
    _FEEDBACK_MCP_PREFIX,
    build_programmer_feedback_mcp,
    build_experience_mcp,
    mcp_child_environment,
)

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class RunServices:
    """Explicit collection of dependencies used by one production run."""

    run_store: RunStore
    source_store: ContentAddressedStore
    planning_service: PlanningService
    candidate_service: CandidateService
    evaluation_service: EvaluationService
    diagnostic_service: DiagnosticService
    memory_service: MemoryService
    # Session-level resources that are projected after the search completes.
    experience_memory: Optional[ExperiencePublisher]
    skillbook: Any
    history_path: Optional[Path]
    history_dir: Path
    programmer_kind: str
    planner_kind: str
    workspace: Path
    task_material_dir: Path


def assemble_services(
    *,
    resolved_config: ResolvedConfig,
    run_dir: Path,
    operator: str,
    catalog: Any,
    profile: Any,
    task: Any,
    config_path: Path,
    profile_path: Path,
    skillbook: Any = None,
) -> RunServices:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_cfg = resolved_config.raw_config
    condition = resolved_config.condition
    device = resolved_config.physical_device
    mcts_cfg = raw_cfg.get("mcts") or {}

    run_store = RunStore(run_dir)
    source_store = run_store.sources

    mcts_budgets = budgets_from_config(raw_cfg)

    if skillbook is None:
        skillbook = enable_skillbook(raw_cfg, condition)
    experience_memory = (
        ExperiencePublisher(skillbook, run_dir, task.name, profile.hardware,
                            source_loader=source_store.get)
        if skillbook is not None
        else None
    )

    memory_cfg = raw_cfg.get("memory") or {}
    recall_budget = (skillbook.recall_max_chars if skillbook is not None
                     and skillbook.recall_max_chars is not None
                     else int(memory_cfg.get("injection_max_chars") or 32000))
    memory_service = MemoryService(
        search_memory=SearchMemory(),
        memory_agent=DeterministicMemoryAgent(),
    )

    track_performance = tracks_performance(raw_cfg, condition)
    history_dir = run_dir / "performance_history"
    history_path = (
        history_dir / "performance_history.jsonl" if track_performance else None
    )

    programmer_kind, programmer_cfg = role_backend(raw_cfg, "programmer")
    planner_kind, planner_cfg = role_backend(raw_cfg, "planner")
    if skillbook is not None and (programmer_kind != "codex" or planner_kind != "codex"):
        raise ValueError(
            "Skillbook memory requires Codex for the active programmer and planner roles"
        )
    if programmer_kind != "codex" or planner_kind != "codex":
        raise ValueError(
            "isolated model execution currently requires Codex for programmer and planner"
        )

    source_queries = source_query_enabled(raw_cfg)
    feedback_tools_enabled = str(
        mcts_cfg.get("programmer_feedback_tools", "basic")
    ).strip().lower() not in {"", "none", "off", "false", "0"}
    feedback_mcp_factory = None
    programmer_allowed_tools = ["Read", "Write", "Edit", "Glob", "Grep"]
    if feedback_tools_enabled:
        programmer_allowed_tools.extend(
            [
                f"{_FEEDBACK_MCP_PREFIX}compile_check",
                f"{_FEEDBACK_MCP_PREFIX}smoke_evaluate",
                f"{_FEEDBACK_MCP_PREFIX}smoke_result",
                f"{_FEEDBACK_MCP_PREFIX}cancel_smoke",
                f"{_FEEDBACK_MCP_PREFIX}read_node_source",
                f"{_FEEDBACK_MCP_PREFIX}read_node_result",
                f"{_FEEDBACK_MCP_PREFIX}check_candidate",
            ]
        )
        if not source_queries:
            programmer_allowed_tools.remove(f"{_FEEDBACK_MCP_PREFIX}read_node_source")
        feedback_mcp_factory = build_programmer_feedback_mcp(
            config_path=config_path,
            profile_path=profile_path,
            catalog=catalog,
            task=task,
            physical_device=device,
            run_dir=run_dir,
            command_timeout=int(mcts_cfg.get("feedback_tool_timeout_seconds", 900)),
        )

    planner_mcp_factory = None
    planner_tools = ("Read", "Glob", "Grep")
    if skillbook is not None and recall_budget > 0 and skillbook.recall_top_k > 0:
        experience_args = dict(
            settings=skillbook, run_dir=run_dir, operator=task.name,
            hardware=profile.hardware, budget_chars=recall_budget, top_k=skillbook.recall_top_k,
            curated_top_k=skillbook.curated_top_k, curated_max_chars=skillbook.curated_max_chars,
            max_recall_calls=skillbook.max_recall_calls, max_source_calls=skillbook.max_source_calls,
        )
        exp_tools = memory_tool_names(raw_cfg, condition)
        feedback_mcp_factory = build_experience_mcp(
            **experience_args, role="programmer", base_factory=feedback_mcp_factory)
        programmer_allowed_tools.extend(exp_tools)
        planner_mcp_factory = build_experience_mcp(**experience_args, role="planner")
        planner_tools += exp_tools
    elif memory_enabled(raw_cfg, condition) and memory_backend(raw_cfg) == "canonical":
        canonical_server = canonical_mcp_server(
            python=sys.executable,
            run_id=run_dir.name,
            operator=task.function_name,
            category=task.category,
            config_path=str(Path(config_path).resolve()),
            memory_root=ROOT / "memory_data",
            env=mcp_child_environment(),
        )

        def _with_canonical(base):
            def build(workspace: Path, request):
                if base is not None:
                    path = Path(base(workspace, request))
                    payload = json.loads(path.read_text(encoding="utf-8"))
                else:
                    payload = {"mcpServers": {}}
                    path = Path(run_dir) / "mcp_configs" / f"memory__{workspace.name}.json"
                    path.parent.mkdir(parents=True, exist_ok=True)
                payload.setdefault("mcpServers", {})["memory"] = canonical_server
                path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                return path
            return build

        feedback_mcp_factory = _with_canonical(feedback_mcp_factory)
        programmer_allowed_tools.extend(memory_tool_names(raw_cfg, condition))

    probe_enabled = bool(mcts_cfg.get("probe_enabled", True))

    def programmer_tool_policy(request):
        tools = list(programmer_allowed_tools)
        extra = getattr(request, "extra", None)
        if isinstance(extra, dict) and str(extra.get("memory_policy") or "inherit").strip().lower() == "disabled":
            tools = [t for t in tools if t not in EXPERIENCE_MCP_TOOLS]
        if feedback_tools_enabled and request.generation_mode == OPTIMIZE and probe_enabled:
            tools.append(f"{_FEEDBACK_MCP_PREFIX}probe_perf")
        return tools

    probe_channel = None
    probe_note = ""
    if probe_enabled:
        probe_channel = dict(
            image=profile.docker_image,
            repo_root=ROOT,
            budget_path=run_dir / "probe_budget.json",
            session_budget_path=None,
            default_timeout=int(mcts_cfg.get("probe_timeout_seconds", 300)),
            max_total=0,  # no global count budget; per-session cap remains
            max_per_session=int(mcts_cfg.get("max_probes_per_session", 6)),
        )
        probe_note = (
            "Feedback tools: call the configured `compile_check` before spending "
            "time on runtime debugging, then use `smoke_evaluate` for a small "
            "official correctness sample. `probe_perf` is available only in "
            "optimize mode, after the parent is correctness-passed; its output "
            "is advisory and never a reward or final verdict."
        )
    elif feedback_tools_enabled:
        probe_note = (
            "Feedback tools: call the configured `compile_check` before spending "
            "time on runtime debugging, then use `smoke_evaluate` for a small "
            "official correctness sample. Performance probes are disabled by this run configuration."
        )

    mechanisms = feedback_mechanisms(raw_cfg)

    workspace = run_dir / "task_workspace"
    extra_knowledge = resolve_extra_knowledge_dir(raw_cfg)
    prepare_task_workspace(
        profile, catalog, task.name, workspace, extra_knowledge_dir=extra_knowledge,
    )
    provision_evidence_contract(workspace)
    task_material_dir = workspace / "task"

    workspace_factory = WorkspaceFactory(
        run_dir / "workspaces",
        profile,
        catalog,
        task.name,
        sources=source_store,
        probe_channel=probe_channel,
        mechanism_ledger_enabled=mechanisms["mechanism_ledger_enabled"],
        experience_memory=experience_memory,
        extra_knowledge_dir=extra_knowledge,
    )
    candidate_service = CandidateService(
        backend_kind=programmer_kind,
        workspace_root=run_dir / "workspaces",
        source_relpath="submission",
        config=programmer_cfg,
        timeout_seconds=float(
            programmer_cfg["agent"].get("session_timeout_seconds")
            or DEFAULT_TIMEOUT_SECONDS
        ),
        prepare_workspace=workspace_factory,
        read_source=pack_submission_tree,
        prompt_builder=make_prompt_builder(
            task,
            submission_cwd=programmer_kind == "codex",
            probe_note=probe_note,
            source_query_enabled=source_queries,
        ),
        operator=task.name,
        allowed_tools=programmer_allowed_tools,
        mcp_config_factory=feedback_mcp_factory,
        tool_policy_factory=programmer_tool_policy,
        source_store=source_store,
        mcp_config_dir=run_dir / "mcp_configs",
        salvage_task=task,
        salvage_profile=profile,
        salvage_device=device,
        salvage_report_root=run_dir / "evaluations",
    )

    evaluator = EvaluationService(
        task.name,
        profile,
        catalog,
        device,
        run_dir / "evaluations",
        history_path=history_path,
    )

    planner_timeout = float(
        planner_cfg["agent"].get("session_timeout_seconds") or 1200
    )
    planner = PlanningService(
        runner=SessionRunner(default_registry.create(planner_kind, planner_cfg)),
        context_builder=ContextBuilder(
            task_name=task.name,
            timeout_seconds=planner_timeout,
            child_env=dict((planner_cfg.get("agent") or {}).get("env") or {}),
        ),
        workspace_manager=WorkspaceManager(),
        planning_dir=run_dir / "planning_workspaces",
        timeout_seconds=planner_timeout,
        allowed_tools=planner_tools,
        mcp_config_factory=planner_mcp_factory,
    )

    diagnostic_service = DiagnosticService(
        profile=profile,
        task=task,
        condition=condition,
        evaluation_root=run_dir / "evaluations",
        profile_root=run_dir / "interactive_profiles",
        device=device,
        profiler_image=profiler_image(raw_cfg),
        run_budget_path=run_dir / "profile_budget.json",
        max_collections=0,
        planning_budget_root=run_dir / "profile_planning_budgets",
        max_collections_per_planning=(
            mcts_budgets["max_profile_collections_per_planning"]
        ),
        execute=auto_profile_enabled(raw_cfg, condition),
    )

    return RunServices(
        run_store=run_store,
        source_store=source_store,
        planning_service=planner,
        candidate_service=candidate_service,
        evaluation_service=evaluator,
        diagnostic_service=diagnostic_service,
        memory_service=memory_service,
        experience_memory=experience_memory,
        skillbook=skillbook,
        history_path=history_path,
        history_dir=history_dir,
        programmer_kind=programmer_kind,
        planner_kind=planner_kind,
        workspace=workspace,
        task_material_dir=task_material_dir,
    )


__all__ = ["RunServices", "assemble_services"]
