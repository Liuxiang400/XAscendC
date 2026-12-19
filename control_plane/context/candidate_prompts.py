"""Prompt rendering for one MCTS candidate session."""
from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from typing import Any, List, Mapping, Optional

import yaml

from cannbench_adapter.feedback_limits import MAX_PROBE_CASES, MAX_SMOKE_CASES
from cannbench_adapter.source_archive import is_source_path
from control_plane.contracts.candidate import DEBUG, INITIAL, CandidateRequest
from control_plane.contracts.planning import render_initial_brief, render_plan

TASK_CONTRACT_MAX_BYTES = 2400
SUBMISSION_SUMMARY_MAX_BYTES = 1800

_ENTRY_SIG_RE = re.compile(
    r"^(?:def\s+[A-Za-z_]\w*\s*\(|"
    r".*\b__global__\b|"
    r"(?:extern\s+\"C\"\s+)?(?:static\s+|inline\s+|__aicore__\s+|__vector__\s+|__cube__\s+)*void\s+[A-Za-z_]\w*\s*\(|"
    r".*\bregister_direct_launch_op\b)"
)


def _bound_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    suffix = "\n... [truncated]"
    budget = max(0, max_bytes - len(suffix.encode("utf-8")))
    cut = encoded[:budget].decode("utf-8", errors="ignore").rstrip()
    return (cut + suffix) if cut else suffix[:max_bytes]


def _baseline_map_for_task(task: Any, task_path: Path) -> Mapping[str, Any]:
    raw_root = getattr(task, "tasks_root", None)
    if raw_root is not None:
        tasks_root = Path(raw_root)
    elif len(task_path.parents) >= 2:
        tasks_root = task_path.parents[1]
    else:
        return {}
    meta_path = tasks_root / "metadata" / "910b2.json"
    if not meta_path.is_file():
        return {}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(meta, Mapping):
        return {}
    level = str(getattr(task, "level", "") or task_path.parent.name or "")
    slug = str(getattr(task, "slug", "") or task_path.name or "")
    level_map = meta.get(level)
    if not isinstance(level_map, Mapping):
        return {}
    case_map = level_map.get(slug)
    return case_map if isinstance(case_map, Mapping) else {}


def _task_contract_summary(task: Any, max_bytes: int = TASK_CONTRACT_MAX_BYTES) -> str:
    func_name = str(getattr(task, "function_name", "") or "").strip()
    schema = " ".join(str(getattr(task, "schema", "") or "").split())
    cases: List[Mapping[str, Any]] = []
    baselines: Mapping[str, Any] = {}

    raw_path = getattr(task, "path", None)
    task_path: Optional[Path] = None
    if raw_path is not None:
        try:
            candidate_path = Path(raw_path)
            if candidate_path.is_dir():
                task_path = candidate_path
        except (TypeError, ValueError, OSError):
            task_path = None

    if task_path is not None:
        proto_path = task_path / "proto.yaml"
        if proto_path.is_file():
            try:
                proto = yaml.safe_load(proto_path.read_text(encoding="utf-8"))
                op = proto.get("operator", proto) if isinstance(proto, Mapping) else {}
                if isinstance(op, Mapping):
                    proto_schema = " ".join(str(op.get("schema") or "").split())
                    if proto_schema:
                        schema = proto_schema
                        if "(" in proto_schema:
                            func_name = proto_schema.split("(", 1)[0].strip() or func_name
            except (OSError, yaml.YAMLError, TypeError, ValueError):
                pass
        cases_path = task_path / "cases.yaml"
        if cases_path.is_file():
            try:
                raw_cases = yaml.safe_load(cases_path.read_text(encoding="utf-8"))
                items = raw_cases.get("cases") if isinstance(raw_cases, Mapping) else raw_cases
                if isinstance(items, list):
                    cases = [c for c in items if isinstance(c, Mapping)]
            except (OSError, yaml.YAMLError, TypeError, ValueError):
                pass
        baselines = _baseline_map_for_task(task, task_path)

    if not func_name and not schema and not cases:
        return ""
    lines = ["## Task Contract & Case Matrix"]
    if func_name:
        lines.append(f"- Function: `{func_name}`")
    if schema:
        lines.append(f"- Schema: `{schema}`")
    if cases:
        lines.append("- Cases (case_id | input_shape | dtype | attrs | baseline_us):")
        for idx, case in enumerate(cases):
            cid = case.get("case_id", idx + 1)
            shape = (
                json.dumps(case.get("input_shape"), separators=(",", ":"))
                if "input_shape" in case
                else "n/a"
            )
            dtype = case.get("dtype", "n/a")
            if isinstance(dtype, list):
                dtype = "/".join(str(item) for item in dtype)
            attrs = (
                json.dumps(case.get("attrs"), separators=(",", ":"))
                if case.get("attrs")
                else "{}"
            )
            base_entry = baselines.get(str(cid)) or baselines.get(cid)
            base_us = (
                base_entry.get("baseline_perf_us")
                if isinstance(base_entry, Mapping)
                else None
            )
            base_str = (
                f"{float(base_us):.3f}"
                if isinstance(base_us, (int, float)) and not isinstance(base_us, bool)
                else "n/a"
            )
            row = f"  - {cid} | {shape} | {dtype} | {attrs} | {base_str}"
            remaining = len(cases) - idx - 1
            tail = [f"  - ... (+{remaining} more cases in cases.yaml)"] if remaining > 0 else []
            if len("\n".join(lines + [row] + tail).encode("utf-8")) > max_bytes:
                lines.append(f"  - ... (+{len(cases) - idx} more cases in cases.yaml)")
                break
            lines.append(row)
    return _bound_utf8("\n".join(lines), max_bytes)


def _is_entry_summary_target(rel_path: str) -> bool:
    posix = PurePosixPath(rel_path)
    if rel_path == "cann_bench/__init__.py":
        return True
    if posix.name == "CMakeLists.txt" and (
        posix.match("csrc/ops/*/CMakeLists.txt") or rel_path == "CMakeLists.txt"
    ):
        return True
    if "op_plugin" in posix.parts and posix.suffix == ".cpp":
        return True
    if "op_kernel" in posix.parts and posix.suffix in {".cpp", ".h"}:
        return True
    return False


def _extract_entry_signatures(text: str, limit: int = 6) -> List[str]:
    lines = text.splitlines()
    signatures: List[str] = []
    idx = 0
    while idx < len(lines) and len(signatures) < limit:
        stripped = lines[idx].strip()
        if not stripped or stripped.startswith(("//", "/*", "*", "#")):
            idx += 1
            continue
        if _ENTRY_SIG_RE.match(stripped):
            parts = [stripped]
            lookahead = idx
            while (
                lookahead + 1 < len(lines)
                and lookahead - idx < 3
                and not parts[-1].endswith((")", ");", "{", ";"))
                and "(" in " ".join(parts)
                and ")" not in " ".join(parts)
            ):
                lookahead += 1
                next_line = lines[lookahead].strip()
                if next_line:
                    parts.append(next_line)
            sig = " ".join(parts)
            sig = " ".join(sig.split())[:160]
            if sig not in signatures:
                signatures.append(sig)
            idx = lookahead + 1
            continue
        idx += 1
    return signatures


def summarize_submission_layout(
    submission_dir: Path, max_bytes: int = SUBMISSION_SUMMARY_MAX_BYTES
) -> str:
    """Return a bounded compact file tree and key entry signatures for ``submission/``."""
    try:
        root = Path(submission_dir)
        if not root.is_dir():
            return ""
    except (TypeError, ValueError, OSError):
        return ""
    rel_paths: List[str] = []
    try:
        for path in root.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if is_source_path(rel):
                rel_paths.append(rel)
    except (OSError, ValueError):
        return ""
    rel_paths.sort()
    if not rel_paths:
        return ""

    shown_files = rel_paths[:40]
    files_line = "- Files: " + ", ".join(shown_files)
    if len(rel_paths) > 40:
        files_line += f" (+{len(rel_paths) - 40} more)"
    lines = [files_line]
    sig_lines: List[str] = []
    for rel in rel_paths:
        if not _is_entry_summary_target(rel):
            continue
        try:
            content = (root / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        sigs = _extract_entry_signatures(content)
        if sigs:
            sig_lines.append(f"  - `{rel}`: " + " | ".join(sigs))
    if sig_lines:
        lines.append("- Entry signatures:")
        lines.extend(sig_lines)
    return _bound_utf8("\n".join(lines), max_bytes)

def _plan_of(request) -> Mapping[str, Any]:
    plan = request.extra.get("plan")
    return plan if isinstance(plan, Mapping) else {}


def _plan_id_of(request, plan: Mapping[str, Any]) -> str:
    return str(request.extra.get("plan_id") or plan.get("plan_id") or "")


def make_prompt_builder(
    task,
    *,
    submission_cwd: bool = False,
    probe_note: str = "",
    source_query_enabled: bool = True,
):
    """Render one candidate brief for the CannBench submission tree layout."""
    submission_root = "." if submission_cwd else "./submission"
    task_root = "../task" if submission_cwd else "./task"
    intent_path = "../change_intent.json" if submission_cwd else "./change_intent.json"
    inputs_path = "../candidate_inputs.json" if submission_cwd else "./candidate_inputs.json"
    feedback_path = f"{task_root}/feedback_summary.json"

    task_contract_section = _task_contract_summary(task, max_bytes=TASK_CONTRACT_MAX_BYTES)

    reference = (
        "## Reference Material\n"
        f"- Workspace paths: `{inputs_path}` lists the canonical directories. Candidate code "
        f"belongs only in `{submission_root}/`; experiment metadata only in `{intent_path}`.\n"
        f"- Task contract & source shortcuts: rely on the inline Task Contract & Case Matrix, "
        f"Parent `./submission` Layout & Entry Signatures (when present), and `{feedback_path}` "
        f"directly on startup instead of serially `cat`/`sed`-ing unchanged contract or source files. "
        f"Open full `{task_root}/proto.yaml`, `{task_root}/cases.yaml`, `{task_root}/golden.py`, "
        f"`{task_root}/knowledge/README.md`, `{task_root}/submission_contract.md`, or "
        f"`{task_root}/direct_launch_example/README.md` only when you need exact bodies or lines "
        "not shown inline (the Direct Launch example is read-only teaching material).\n"
        f"- Tool-result meanings and evidence limits: `{task_root}/evidence_contract.md`.\n"
        f"- Default feedback entry: `{feedback_path}` holds the fixed parent identity, every "
        "public case's observed state and timing, the assigned plan and recent history references. "
        "Start here; it is the single default context source.\n"
        f"- Optional artifacts: `{task_root}/search_tree.json` (full current-run node index), "
        f"and `{task_root}/mechanism_ledger.json` are "
        "on-demand only; none is required reading."
    )
    if source_query_enabled:
        reference += (
            "\n- Related-node queries: `read_node_source` and `read_node_result` fetch one node's "
            "source or formal results on demand; start with `detail=\"compact\"` and inspect details "
            "only for a concrete question."
        )
    else:
        reference += (
            "\n- `read_node_source` is disabled for this run; inspect the inherited source in this "
            "workspace instead. `read_node_result` remains available for formal results of visible "
            "nodes when those artifacts are supplied."
        )

    def change_intent(request, plan: Mapping[str, Any]) -> str:
        plan_id = _plan_id_of(request, plan) or "(assigned plan id)"
        return (
            "## change_intent.json\n"
            f"`{intent_path}` (never inside `{submission_root}/`) is prefilled with "
            f"`\"plan_id\"`: `{plan_id}` (missing `\"plan_id\"` and `\"source_locations\"` "
            "are autofilled by the controller). Update it only to record "
            "`\"deviations\"`: `[{\"reason\": \"...\", \"step_id\": \"<optional>\"}]` "
            "(keeping prefilled `\"inherited_deviations\"`) or a `\"blocker\"`."
        )

    tools = (
        "## Verification Tools\n"
        "- `compile_check`: build and package the current source; read the concrete diagnostic. A "
        "cached result for identical source is not new evidence.\n"
        f"- `smoke_evaluate`: pass 1 to {MAX_SMOKE_CASES} unique public `case_ids` per call "
        "(prefer one targeted case first); larger batches are rejected. By default it "
        "waits for terminal evidence within the whole-batch deadline; inspect its cases before another repair. "
        "Use `wait_seconds=0` only when independent work needs an asynchronous job_id, then call "
        "`smoke_result(job_id)` once to await terminal evidence. Use `smoke_result(job_id, wait_seconds=0)` "
        "only for an immediate status query. Resume the same job after an interrupted/finite wait; do not "
        "start duplicate batches or loop on short status queries. Explicit IDs are exact; the controller runs the "
        "complete official evaluation.\n"
        "- `cancel_smoke(job_id)`: stop an obsolete or stuck smoke job and wait for "
        "`cleanup_complete=true` before another device check. Completed cases are retained. "
        "Never kill processes from a PID in a tool result or use shell kill to cancel feedback jobs.\n"
        f"- `probe_perf`: pass 1 to {MAX_PROBE_CASES} unique public `case_ids` per call; larger batches "
        "are rejected. Only when exposed (optimize mode); measures explicit public cases on the "
        "checked wheel with the official Level1 profiler and kernel_details elapsed_us aggregation. "
        "Default sampling is 3 warmups/5 measured calls, matching formal evaluation. Check metrics_valid, "
        "sampling_coverage and sampling_matches_official before comparing the same case against fixed "
        "parent/baseline timings; changed device/runtime or sampling needs a matched measurement. "
        "Never compare old npu_event_range/median_us values directly to kernel timings. "
        "Partial-case timings remain advisory, not a formal score. Reserve one available probe for "
        "the final source after the last performance edit; if no quota remains, report that blocker.\n"
        "- Do not finish with a running smoke job. `source_matches_current=false` means the evidence "
        "predates your latest edit.\n"
        "- Read long source or memory results separately in bounded sections. When using orchestration "
        "wrappers, return the needed text rather than the entire tool response object; combining several "
        "large outputs can truncate them. If output is marked truncated, fetch only the missing file "
        "or range instead of printing all results again.\n"
        "- `check_candidate(check summary=...)` before finishing; complete its missing items or "
        "report an exact blocker and unfinished work.\n"
        "- Session discipline: do not repeatedly list the same directories or re-run smoke on "
        "unchanged source. If any MCP tool response contains `verification_checkpoint`, stop "
        "adding secondary branches and immediately run `compile_check` plus 1 targeted "
        "`smoke_evaluate` case on the core working path. If any MCP tool response contains "
        "`session_wrapup_warning`, immediately stop new experiments, keep your best compilable "
        "source, update `change_intent.json`, run `check_candidate`, and finish with `SUMMARY:` "
        "within the remaining time."
    )
    if not probe_note:
        tools = (
            "## Verification Tools\n"
            "No device-feedback tool is exposed in this run. Do not build, run, profile or benchmark "
            "the candidate yourself; the controller evaluates it deterministically after the turn."
        )

    layout = (
        "## Submission Layout\n"
        "- Use the inline Parent `./submission` Layout & Entry Signatures (when provided) to "
        "orient on existing files and entry symbols without re-reading unchanged files on startup; "
        f"read `{task_root}/submission_contract.md` and `{task_root}/direct_launch_example/README.md` "
        "when adding new build units or launch wrappers.\n"
        f"- `{submission_root}/` must contain `build.sh` and `setup.py` at its root; "
        f"`cann_bench/__init__.py` exposing `{task.function_name}` with the exact signature from "
        f"`{task_root}/proto.yaml`; and `csrc/ops/{task.slug}/CMakeLists.txt`, "
        f"`csrc/ops/{task.slug}/op_kernel/*.cpp` and `csrc/ops/{task.slug}/op_plugin/*.cpp`.\n"
        "- Keep the submission self-contained and complete; one candidate per turn."
    )
    constraints = (
        "## AscendC Constraints\n"
        "- Capacity & tiling: on-chip memory is capacity constrained; choose explicit tiling rather "
        "than assuming the full tensor fits. Derive parallelism and block count from independent "
        "work, dependencies and resource bounds.\n"
        "- Alignment & dimensions: respect 32-byte alignment, dtype, tails and non-divisible "
        "dimensions for every case in cases.yaml.\n"
        "- Dynamic shapes: do not assume a fixed input shape unless the task contract guarantees it.\n"
        "- Zero-ops execution bar: evaluation uses an OPS_MODE=none build with no built-in operator "
        "libraries. Implement the full computation in `op_kernel/*.cpp`; allocate with `at::empty` "
        "only and never call torch/ATen composite operators (for example `at::cummin`, `at::zeros`, "
        "`index_add_`) or leave an empty kernel stub. Pass-through or stub submissions score zero.\n"
        "- API availability: use verified AscendC APIs and the scaffold's patterns; check exact "
        "signatures in the task material instead of guessing names."
    )
    summary_protocol = (
        "## Session Summary\n"
        "Before finishing, verify that every required file exists and that the final code matches "
        "what you claim. End your final message with:\n"
        "SUMMARY:\n"
        "<2-4 sentences: implemented files/symbols, actual compile/smoke evidence for the final "
        "source, and remaining limitations or unmeasured scope.>\n"
        "CAPABILITY_JSON:\n"
        '{"capability":"reusable computation actually implemented (max 300 characters)",'
        '"applicability":"hardware, dtype, layout and other actual preconditions (max 500 characters)",'
        '"key_steps":["1-8 concrete implementation steps, each max 180 characters"]}\n'
        "Keep the prose plus JSON within 2000 characters. Describe the final source, not the "
        "assigned plan or inherited parent. If incomplete, describe only the attempted mechanism "
        "and state its unresolved conditions. Do not invent verified hardware paths, supported "
        "shapes or performance; official evidence is attached separately by the controller. "
        "Use capability and applicability descriptions suitable for other tasks; do not list "
        "unrelated target operator names or predict future use cases.\n"
        "Do not present an intention, a compile pass or a historical parent result as the "
        "candidate's official correctness."
    )
    offline_rules = (
        "## Offline Environment Constraints\n"
        "Work fully offline: this sandbox has no internet access. Never use web search, WebFetch, "
        "curl, wget, git clone or pip install; such calls hang or fail and waste the turn. "
        f"Everything required is under `{task_root}/` plus your AscendC and CANN knowledge."
    )

    def build(request, operator: str) -> str:
        plan = _plan_of(request)
        header = (
            f"Operator: {operator} (CANN Bench task)\n"
            f"Generation mode: {request.generation_mode}"
        )
        early_core_check = (
            " Keep the custom kernel implementation compact (never PyTorch/ATen fallbacks or "
            "scalar stubs): establish a compiling core working path and run `compile_check` "
            "plus 1 targeted `smoke_evaluate` case within your first 15 to 20 tool calls before "
            "layering secondary fast-path specializations."
            if probe_note
            else " Keep the custom kernel implementation compact (never PyTorch/ATen fallbacks or "
            "scalar stubs): establish the core working path before layering secondary fast-path "
            "specializations."
        )
        if request.generation_mode == INITIAL:
            body = (
                "## Task Objective\n"
                "Implement the assigned architecture end to end for this operator. Build the "
                "complete Python entry, CMake, host tiling, plugin, launch and Ascend C kernel. "
                "Correctness must be satisfied; the assigned architecture and dataflow are this "
                "candidate's deliverable, not a placeholder for a later scalar version. The "
                "plan's required steps are the delivery target: implement all of "
                "them. A fallback is allowed only where the plan declares it "
                "(fallback.allowed and scope_cases), and every departure must be recorded as a "
                "deviation in change_intent.json."
                + early_core_check
                + "\n\n## Assigned Plan\n"
                + (render_initial_brief(plan) if plan else
                   "No plan payload was supplied; implement a complete baseline from the task "
                   "material and record that deviation in change_intent.json.")
            )
        elif request.generation_mode == DEBUG:
            feedback = str(request.feedback or "").strip() or (
                "No failure detail was supplied; inspect the parent's feedback summary and source."
            )
            body = (
                "## Task Objective\n"
                "This is the same plan as the failed parent. First inspect the inherited plan, "
                "parent source and execution evidence to determine whether the parent actually "
                "implements the required architecture and dataflow. Family "
                "names are advisory; unknown evidence requires inspection, not an assumed match "
                "or mismatch. Choose the repair scope in this order:\n"
                "1. If the required architecture/dataflow is missing or materially different, "
                "finish the parent's unfinished required steps first. Refactor or replace the "
                "kernel, host tiling, launch and dispatch as needed to implement the assigned "
                "plan. Preserve the task's correct semantics, not the parent's algorithm or "
                "code structure. Do not spend this turn only tuning or fixing a fallback that "
                "leaves the required architecture unimplemented.\n"
                "2. Only when the parent implements the assigned architecture/dataflow, make "
                "targeted correctness repairs to indexing, alignment, dtype, tails or "
                "synchronization while preserving unaffected behavior.\n"
                "Validate the resulting source with the available tools."
                + early_core_check
                + " If blocked, record "
                "the concrete attempted implementation, source-bound failure evidence and "
                "unfinished steps, and propose a plan revision; compile/smoke success alone "
                "does not establish plan completion. In change_intent.json, keep every inherited "
                "deviation as history and report which steps are now resolved with new evidence. "
                "Inherited deviations are outstanding work, not permission to retain a fallback; "
                "append any new deviations rather than deleting the history.\n\n"
                "## Inherited Plan\n"
                + (render_plan(plan) if plan else
                   "The parent's plan payload is unavailable; repair the observed failure and "
                   "record what you changed in change_intent.json.")
                + "\n\n## Failure Feedback\n"
                + feedback
            )
        else:
            body = (
                "## Task Objective\n"
                "The parent candidate is correct. Implement exactly the assigned plan below; "
                "preserve unaffected behavior and validate the target cases before delivery.\n\n"
                "## Assigned Plan\n"
                + (render_plan(plan) if plan else
                   "No plan payload was supplied; make one focused correctness-preserving change "
                   "and record that deviation in change_intent.json.")
            )
        performance_goal = (
            "Performance objective: formal correctness on the complete case set and a "
            "geometric-mean speedup greater than 1.0 against the locked task baseline. "
            "Use the per-case timings and baseline values in the feedback summary and task "
            "metadata to explain progress and the remaining gap; mark missing measurements "
            "unknown. Stage targets in the assigned plan come from the planner and guide "
            "this change; the controller's formal evaluation decides the result."
        )
        extra = request.extra if isinstance(getattr(request, "extra", None), Mapping) else {}
        submission_summary = str(extra.get("submission_summary") or "").strip()
        if not submission_summary and extra.get("workspace"):
            submission_summary = summarize_submission_layout(
                Path(str(extra["workspace"])) / "submission"
            )
        parts = [
            header,
            body,
            performance_goal,
        ]
        if task_contract_section:
            parts.append(task_contract_section)
        if submission_summary:
            parts.append("## Parent ./submission Layout & Entry Signatures\n" + submission_summary)
        parts.extend([
            reference,
            change_intent(request, plan),
            layout,
            tools,
        ])
        if probe_note:
            parts.append(f"## Run Feedback Configuration\n{probe_note}")
        parts.extend([constraints, summary_protocol, offline_rules])
        if request.memory_excerpt:
            parts.append(
                "## Search Memory\n"
                f"{request.memory_excerpt}\n\n"
                "Prior-candidate implementations in Search Memory are historical teaching material, "
                "not the task's reference solution, a correctness proof or a performance "
                "comparison. Adapt and revalidate them for this operator, dtype, layout and current "
                "source; the controller's official evaluation decides."
            )
        return "\n\n".join(parts)

    return build




SUMMARY_MARKER = "SUMMARY:"


def extract_summary_section(text: str, cap: int = 2000) -> str:
    """Return the text after the last ``SUMMARY:`` marker in a final message.

    Only this structured paragraph may become a durable strategy summary;
    reasoning models otherwise end with first-person editing narration that
    must not reach Search Memory or the cross-run experience store.
    """
    if not text:
        return ""
    marker_idx = str(text).rfind(SUMMARY_MARKER)
    if marker_idx < 0:
        return ""
    section = str(text)[marker_idx + len(SUMMARY_MARKER):].strip()
    return section[:cap]


def build_candidate_prompt(request: CandidateRequest, operator: str = "") -> str:
    """Render the generation prompt from controller-visible request data."""
    header = f"Operator: {operator}\n" if operator else ""
    if request.generation_mode == INITIAL:
        body = (
            "Generate a complete, self-contained candidate implementation for the "
            "operator described in the task material. Write the full source; do not "
            "leave placeholders, and do not evaluate or benchmark it yourself."
        )
    elif request.generation_mode == DEBUG:
        body = (
            "The parent candidate failed. Repair it into a complete working "
            "implementation. Address every issue in the feedback below; do not "
            "evaluate or benchmark the result yourself.\n\n"
            f"Parent status: {request.parent_status}\n"
            f"Failure feedback:\n{request.feedback}"
        )
    else:
        body = (
            "The parent candidate is correct. Produce one optimized variant that "
            "preserves correctness. Apply the performance guidance below as a "
            "single coherent change; do not evaluate or benchmark the result "
            f"yourself.\n\nPerformance guidance:\n{request.feedback}"
        )
    parts = [f"{header}Generation mode: {request.generation_mode}", body]
    if request.memory_excerpt:
        parts.append(f"Search memory:\n{request.memory_excerpt}")
    parts.append(
        "Finish by leaving the complete candidate source in the workspace. "
        "One candidate per turn."
    )
    return "\n\n".join(parts)

__all__ = [
    "SUBMISSION_SUMMARY_MAX_BYTES",
    "TASK_CONTRACT_MAX_BYTES",
    "build_candidate_prompt",
    "extract_summary_section",
    "make_prompt_builder",
    "summarize_submission_layout",
]
