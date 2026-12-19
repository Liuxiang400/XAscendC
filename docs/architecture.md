# Architecture and workflow design

Current module responsibilities are described in [Control plane design](control-plane-design.md).
For installation and a first run, use [Getting started](getting-started.md).

CannBench uses the shared control-plane CLI and MCTS session driver.
Kernel-bench keeps its own controller and evaluation contract; both stacks use
the top-level `substrate` for agent execution.

## Two evaluation stacks

This repository contains **two** evaluation engines, one per benchmark target.
Both are long-term: neither is slated for retirement.

| stack | modules | used by | target |
|-------|---------|---------|--------|
| **CannBench** | `cannbench_adapter/*`, `tool_services/cannbench_evaluator.py`, `tool_services/cannbench_feedback.py` | `run_cannbench_session` / `run_mcts_session`, MCTS feedback tools | CannBench submission trees, scored by the external `cann-bench` harness |
| **Kernel-bench** | `kernelbench_eval/` (config, tasks, manifests, services, controller, eval_core and vendor) | `kernelbench_eval/controller.py`, `kernelbench_eval/run_batch.py` | LLM4AscendC selected 20-task quick-mode six-part `.txt` artifacts; not official KernelBench coverage |

Do not wire new CannBench work through `kernelbench_eval/`, and do not wire
kernel-bench work through `cannbench_adapter/`: the two stacks target different
artifact formats and different scoring harnesses.

Shared low-level helpers live in `cannbench_adapter/fsutil.py` so both stacks
stop copying `_atomic_write_json` / `_utc_now` / `_sha256_file`.

## Session assembly

Condition feature flags (`memory`, `interactive_evaluator`, `auto_profile`,
`track_performance`), device mapping, MCP allow-lists and MCP server tables are
resolved from the same `conditions` entries in
`control_plane/tools/capabilities.py` and `control_plane/tools/mcp.py`; each controller uses the subset it needs,
and the Kernel-bench controller reads the same entries for its `codebank` flag.
Production MCTS wiring lives in `control_plane/assembly.py::assemble_services`.
It owns the concrete roles, harness backends, evaluation/diagnostics, memory,
workspace provisioning and source CAS; the controller consumes them through
`PlanningService`, `CandidateService`, `EvaluationService`,
`DiagnosticService` and `MemoryService`. `run_mcts_session.py` keeps
configuration loading, search invocation and artifact delivery, and no longer
assembles backends or services itself; the controller owns the run lifecycle
lease. Planner sessions run
through `SessionRunner` + `ContextBuilder` + `WorkspaceManager`; formal
evaluation and profile collection are owned by their services.

The removed linear state machine was deleted; MCTS is the only CannBench
controller. There is no profiler MCP service and no profiler role. Conditions no longer
enable a profiler tool allow-list: they enable `auto_profile`, which means the
controller may collect one diagnostic profile internally before optimization
planning. The planner is a read-only LLM backend role (single `roles.planner`
entry); programmer and planner are the only role entries.

CannBench uses the unified planner schema
(`control_plane/contracts/planning.py`), the planner service
(`control_plane/services/planning.py`) with prompts in
`control_plane/context/planner_prompts.py`, and the internal profile collector
(`control_plane/adapters/cannbench_profile.py`). The controller plans initial
architectures, collects profile evidence before optimization planning, and
assigns plans to candidates. See [planning.md](planning.md).

## Controller kind

`controller.kind` in the experiment config must be `"mcts"` (the code default).
`run_cannbench_session.py` routes to `run_mcts_session.py`, the MCTS (UCT
search) controller. The controller is the sole owner of search state (tree,
visits, rewards, the unified run budget, best, terminal/exhausted flags);
Claude Code and Codex are replaceable LLM backends selected per role, never
co-owners of the search. The controller also owns profile collection, plan IDs,
plan assignment and the decision of when to plan. `controller.kind=linear` is
rejected with an explicit removal error.

## MCTS main loop

1. **Task setup.** Load the operator from the CannBench catalog, prepare
   the task workspace, and, when memory is enabled, attach the scoped Skillbook
   experience channels for advisory planner/programmer recall.
2. **Initial planning.** One `roles.planner` session reads the task contract,
   proposes 1–3 competing architectures (`mcts.planner_max_families`), each
   with an inference-labelled bottleneck hypothesis, compute unit
   (Vector/Cube/mix), work partition, dataflow, sync model, resource limits,
   applicable shapes and a short hardware risk. The controller normalizes the
   plans, assigns `plan-000001…` IDs, persists
   `<run-dir>/initial_plans.json` and gives ROOT one INITIAL slot per accepted
   architecture, one candidate per iteration. A planner failure is retried once
   and then degrades to an explicitly inferred deterministic fallback
   architecture set; it never stops the search.
3. **Exploration quota.** After the INITIAL slots, each initial architecture
   branch (a ROOT child; a later planner family rename does not change lineage)
   receives up to `mcts.min_family_candidates - 1` further candidates
   (default total 3) in round-robin coverage: the least-covered branch with an
   expandable node is chosen, one candidate per allocation. Within that branch
   the controller prefers the best expandable formal-correct node (SUCCESS by
   measured speedup, then partial by official coverage, then incorrect by pass
   fraction), using the latest node only as a fallback. Branches with no
   expandable node are skipped; infrastructure failures create no node and
   therefore consume no quota. Once every branch reaches the quota, the
   existing exploit-reservation/UCT/batch selection resumes. `1` disables the
   extra coverage phase.
4. **Expansion and plan assignment.** `initial` consumes the next planned
   architecture; `debug` reuses the failed parent's assigned plan with no
   planner call; `optimize` runs one planning batch for the correct parent:
   the controller collects/reuses one representative profile (when
   `auto_profile` is on), then the planner reads the parent source, formal
   per-case results, profile report and recent history, and returns up to the
   remaining batch slots as independent plans. Each plan is assigned to exactly
   one child; extending the same parent in a later iteration re-plans from the
   new results. See [planning.md](planning.md) for the full input/output
   contract.
5. **Feedback tools.** Programmer sessions receive compile and exact-case smoke
   tools plus the read-only current-run source/result queries. Optimize sessions
   also receive fixed-input `probe_perf`, reusing the current checked wheel. The
   controller owns `probe_timeout_seconds`; agents cannot pass a timeout. Probe
   usage is persisted per run and session. The run has a wall-clock deadline,
   while `max_probes_per_session` remains a per-session tool limit.
6. **Programmer session.** The programmer receives its assigned plan, the
   compact `task/feedback_summary.json` (fixed parent facts, plan, key
   failure/performance evidence, history references), and on-demand read-only
   artifacts; it edits the child source, compiles, smoke-checks correctness and
   may probe performance. It does not own budgets, scores or search state.
7. **Evaluation.** The deterministic official evaluator owns correctness and
   scoring and updates the tree; the attached node stores its `plan_id`, the
   advisory plan/source-location alignment record. Formal timings use Level1; Level2 counters are
   collected on demand. Measurement level and per-stage evidence are saved in
   the evaluation manifest. With the gate enabled the candidate evaluation is
   split into one launcher invocation per stage under one monotonic deadline:
   compile once, full official correctness, the optional single-case
   performance gate, then only for a fast gate the full performance pass and
   merge. The verified wheel and correctness report are reused by later
   measurement attempts of the same source after an identity check. If a
   measured gate case exceeds the configured threshold it is `extremely_slow`
   and the candidate becomes `CORRECT_PERF_PARTIAL` instead of a generic
   infrastructure error: correctness is authoritative, the aggregate speedup
   stays absent, and the node enters the tree as a known-correct but formally
   unmeasured candidate. A gate timeout without a valid timing is classified by
   cause (`sampling_timeout` or the exact timed-out stage) and is never
   presented as evidence that the kernel is slow; only a measured
   over-threshold timing lets the planner request an algorithm replacement, and
   the programmer feedback says explicitly that missing measurement is not a
   complexity verdict. A correct-but-unmeasured verdict is measurement
   retryable: the controller re-measures the same source archive (bounded by
   `mcts.max_measurement_retries`) before attaching exactly one node and one
   reward, reusing the verified wheel and correctness report, spending no
   generation attempt or LLM session and no fresh run budget. Each evaluation
   invocation writes its own attempt directory; the latest verdict points at
   its evidence and older attempts are never overwritten. A resumed run
   continues a checkpointed pending measurement instead of generating a new
   candidate.
8. **Profile collection.** The controller calls
   `CannBenchProfileCollector` before optimization planning when the condition's
   `auto_profile` flag is on. It collects one representative correctness-passed
   case (worst latency relative to the official baseline whose sampling estimate
   fits), reuses the adapter cache for identical source/wheel/task/device/runtime
   identities (a cache hit consumes no collection slot), and degrades every
   failure to an explicit missing-profile status. There is no run-wide profile
   count limit; `mcts.max_profile_collections_per_planning` bounds a planning
   batch. Preparation, transport probes and collection share the task deadline.
   Diagnostic timings never replace formal scores.
9. **Selection.** UCT scoring with progressive widening, virtual-child
   policy, incumbent-relative reward resolution, exploit reservation
   for the best SUCCESS node (or, when none exists, for the best
   `CORRECT_PERF_PARTIAL` candidate), epoch-relative depth capping and
   dead-end pruning. `CORRECT_PERF_PARTIAL` routes to OPTIMIZE like SUCCESS so
   the planner can request an algorithm-family change; its reward sits between
   the best incorrect and the worst measured-correct reward and it never enters
   `best_success`.
10. **Termination.** Any of: the top-level `run_budget_seconds` deadline
    reached, target speedup reached, tree exhausted, or `max_infra_failures`
    consecutive infrastructure failures (exit 75). There are no global
    iteration, candidate, LLM-session, profile or probe count budgets.
    A formal evaluation that started before the deadline may finish with its
    normal timeout and bounded same-source retries; a delivered source that
    never started evaluation is reported as unstarted.
11. **Wrap-up.** The best candidate by measured speedup (not mean
    reward) is restored into the task workspace and packaged; with no measured
    success, the best known-correct `CORRECT_PERF_PARTIAL` source is restored
    and reported as partial (never scored). A compact summary of the best
    successful candidate is written to persistent memory through the final
    compilation gate, and every attached node is projected into the shared Skillbook
    library; a candidate with complete formal correctness publishes digest-verified
    source text in `source_excerpt` when it fits, or a verified source manifest
    for larger valid archives. Runtime source access is a separate authorized
    read of the CAS archive, not a read of this stored note field.
    The result JSON reports planner
    calls, profile collections, partial candidates and Skillbook publication counts
    alongside the other budgets.

## Persistence and resume

All search provenance is append-only/atomic: `events.jsonl` (event
log), `checkpoints/latest.json` (atomic checkpoints), CAS source
storage, per-candidate workspaces with backend traces, evaluations and
performance history — all under
`artifacts/mcts/<condition>/<slug>/<run_id>/`. Controller-collected profile
reports and their cache live under `<run-dir>/interactive_profiles/`; initial
task material, final result and package are also run-scoped (`task_workspace/`,
`result.json`, and `packages/<slug>.zip`). Parallel runs of the same operator
do not share writable workspace or profile paths. Re-running with the
same `--run-dir` auto-restores the tree from `checkpoints/latest.json`
(the `mcts_resume.slurm` pattern).

The checkpoint also stores the unified-planner state: the run's initial
architecture plans, the assigned plan registry and sequence counter, every
optimization planning batch (including its profile identity/status and planner
error/fallback flag), and the planner call counter. Completed planning or
collection is reused on resume instead of being re-run; an interrupted planner
invocation remains charged because the call counter is checkpointed before the
backend call. Search-shape/config keys that would
silently change a resumed search (`min_family_candidates`,
`planner_max_families`, `virtual_child_policy`, `reward_mode`) are fixed on
resume. A different checkpoint protocol requires a new run directory.

## Memory and outcome rules

Both evaluation stacks keep branch-scoped in-run `SearchMemory` where the controller has it. Cross-run memory is a separate route selected by `memory.backend`. `skillbook` and `canonical` are not owned by CannBench or KernelBench. A stack attaches the route's MCP tools and, after a formal result exists, calls that route's extract function. When `memory.backend` is `skillbook` and the condition's memory flag is set, planner/programmer agents generate a capability query during their session and call the experience MCP tool. When the backend is `canonical`, the same flag attaches `memory_read` / `memory_write` and the run finalizes `memory_data/canonical.jsonl`.

There is no legacy pre-session query or query fallback. The Skillbook service
keeps hardware/computation-pattern filtering and structured record reads. Skillbook relevance
orders results; shape/dtype/attrs overlap and evidence completeness break ties.
Historical KOPE reward/effect no longer reranks recall or propagates new graph
rewards. Candidate descriptions remain unverified interpretations bound to source
identity and are rendered separately from evaluator facts.

Each role session has at most two summary recall calls sharing a bounded character
budget, and at most two separately charged source reads. Summary recall does not
append source bodies. The source tool accepts only record IDs fully parsed in
that session and resolves their `run_id`/`source_ref` through trusted, explicitly
authorized CAS locations. Omitting `paths` requests the complete archive;
`paths=[]` requests its verified manifest; selected paths request exact members.
Large files can be read by page, with explicit `next_page` and a 128,000-character
response bound. The plain-tar archive limit is 4 MiB. Missing/invalid archives,
partial selections and paging are explicit; stored note snippets are never a
source fallback. Actual queries, returned text, hashes, selections and charged
calls persist in the trusted session journals and workspace projections.

Source and summaries have separate limits, so compare actual material/token usage,
not just recall-call counts. Source facts and descriptions do not prove transfer
to another task. Curated Dream notes remain unverified and separately budgeted.
The retired JSONL index is no longer a runtime store. See
[Skillbook](skillbook.md) for the complete contract.

The canonical route uses `memory_data/canonical.jsonl` with per-run pending
writes and explicit memory IDs. Skillbook uses `memory.skillbook.memory_root`.
These stores have different contracts and must not be treated as one database.
See [Skillbook](skillbook.md) and the [configuration reference](configuration.md).
Memory remains advisory; the formal evaluator owns correctness and performance.

## Workspace access guard

The runner generates per-session settings with a `PreToolUse` hook: file
tools are restricted to the workspace and Bash rejects parent/home and
sensitive absolute paths, inline interpreter code, and outside-tree
discovery while retaining ordinary local build/test commands. This is a
Claude-layer policy, not a kernel security boundary.

The CannBench evidence boundary validates positive per-case correctness coverage in `report_contract`; missing/duplicate/skipped evidence becomes an incomplete official report, never a candidate error invented by the adapter. `sampling` supplies pure advisory sampling plans to the internal profiler and structured probe; transport, native collector, parser and cache keep the actual measurement identity. `feedback_summary` constructs a small current-run parent/plan/case/performance view while registered full records, the search tree and the optional mechanism ledger remain available as on-demand read-only references. `completion` reviews final-source delivery evidence when the programmer calls `check_candidate` inside its single session turn. Linear and KernelBench do not opt into this delivery review.

The Kernel-bench subset owns all six-part submission handling under
`kernelbench_eval/`, including solution-bank and PASS archive utilities. It shares
agent harness and transactional memory services, not CannBench task catalogs or
formal scoring. [Dataset scope](../kernelbench_eval/NOTICE.md) documents its custom
cases and upstream provenance. Environment acceptance is an explicit integration
test; experiments do not import tests or require admission receipts.
