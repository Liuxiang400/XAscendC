"""Planning service: one read-only planner session per planning batch.

The service owns workspace materialisation, prompt construction, harness
invocation and output parsing.  Fallback plans and plan IDs stay with the
caller because they are part of the controller's search/budget state.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import shutil
import time
from typing import Callable, List, Mapping, Optional

from substrate.session import AgentSessionRequest
from control_plane.contracts.planning import (
    INITIAL,
    Plan,
    PlanningRequest,
    planning_response_schema,
    parse_initial_plans,
    parse_optimization_plans,
)
from control_plane.context.builder import ContextBuilder
from control_plane.context.planner_prompts import (
    build_initial_prompt,
    build_optimization_prompt,
)
from control_plane.context.workspace import WorkspaceManager
from control_plane.tools.mcp import EXPERIENCE_MCP_TOOLS
from substrate.runner import SessionRunner

PlannerPromptBuilder = Callable[[PlanningRequest, Path], str]


@dataclass
class PlanningService:
    """Run one planner session and return its validated plans."""

    runner: SessionRunner
    context_builder: Optional[ContextBuilder] = None
    workspace_manager: Optional[WorkspaceManager] = None
    planning_dir: Optional[Path] = None
    timeout_seconds: float = 1200.0
    allowed_tools: tuple = ("Read", "Glob", "Grep")
    prompt_builder: Optional[PlannerPromptBuilder] = None
    mcp_config_factory: Optional[Callable[[Path, PlanningRequest], Path]] = None
    calls: int = 0
    # Controller crash-resume hook: called after the call counter increments,
    # before the backend invocation, so an interrupted call stays charged.
    invocation_checkpoint: Optional[Callable[[Path], None]] = None

    def __post_init__(self) -> None:
        if self.planning_dir is not None:
            Path(self.planning_dir).mkdir(parents=True, exist_ok=True)

    @property
    def llm_calls(self) -> int:
        return self.calls

    def plan(self, request: PlanningRequest) -> List[Plan]:
        if (request.deadline_monotonic is not None
                and time.monotonic() >= request.deadline_monotonic):
            raise TimeoutError("run deadline exhausted before planner invocation")
        self.calls += 1
        planning_root = Path(self.planning_dir or ".")
        work_dir = planning_root / f"{request.phase}-{self.calls:04d}"

        workspace_manager = self.workspace_manager or WorkspaceManager()
        workspace_manager.prepare_planning_workspace(work_dir, request)
        memory_disabled = str(getattr(request, "memory_policy", "inherit") or "inherit").strip().lower() == "disabled"
        if self.mcp_config_factory is not None:
            mcp = self.mcp_config_factory(work_dir, request)
            shutil.copyfile(mcp, work_dir / "mcp.json")
        if self.invocation_checkpoint is not None:
            self.invocation_checkpoint(work_dir)

        prompt_fn = self.prompt_builder or (
            build_initial_prompt if request.phase == INITIAL else build_optimization_prompt
        )
        prompt = prompt_fn(request, work_dir)

        ctx_builder = self.context_builder or ContextBuilder(
            task_name=request.task_name, timeout_seconds=self.timeout_seconds
        )
        effective_tools = (
            [t for t in self.allowed_tools if t not in EXPERIENCE_MCP_TOOLS]
            if memory_disabled
            else list(self.allowed_tools)
        )
        context = ctx_builder.build_planner_context(
            workspace=work_dir,
            prompt=prompt,
            allowed_tools=effective_tools,
            timeout_seconds=self.timeout_seconds,
            deadline_monotonic=request.deadline_monotonic,
        )

        context = replace(context, response_schema=planning_response_schema(
            request.phase, request.max_families if request.phase == INITIAL else request.available_plans
        ))
        result = self.runner.run(
            AgentSessionRequest(
                role="planner",
                session_id=work_dir.name,
                context=context,
            )
        )
        (work_dir / "response.txt").write_text(str(result.final_message or ""), encoding="utf-8")
        def fail(message: str) -> None:
            (work_dir / "response-error.json").write_text(json.dumps({
                "error": message, "trace_path": str(result.trace_path or ""),
                "returncode": result.returncode, "error_class": result.error_class,
            }, indent=2) + "\n", encoding="utf-8")
            raise RuntimeError(message)

        if result.timed_out:
            fail("planner invocation timed out")
        if not result.ok:
            fail(
                "planner invocation failed: "
                f"{result.final_message or result.returncode}"
            )
        text = str(result.final_message or "")
        if request.phase == INITIAL:
            plans = parse_initial_plans(text, max_families=request.max_families)
        else:
            plans = parse_optimization_plans(
                text,
                max_plans=request.available_plans,
                family_id=request.family_id,
            )
        if not plans:
            fail("planner final response violates the plan contract (expected one complete phase JSON object)")
        return plans

    def get_state(self) -> dict:
        return {"calls": self.calls}

    def restore_state(self, state: Mapping[str, object]) -> None:
        self.calls = int(state.get("calls", 0))


__all__ = ["PlanningService"]
