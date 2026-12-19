# Unified planning and controller-side profiling

This document describes the CannBench planning layer after the unified-planner
change: one `planner` role serves both initial architecture planning and
optimization planning, the controller collects diagnostic profiles internally,
and every plan is assigned to exactly one child candidate. The schema,
validation, rendering and deterministic fallbacks live in
`control_plane/contracts/planning.py`; the planner session is owned by
`control_plane/services/planning.py` with prompts in
`control_plane/context/planner_prompts.py`; the collector lives in
`control_plane/adapters/cannbench_profile.py`.

The change is validated as **wiring and deterministic behavior** (unit, entry
and config checks). It is not a claim of better optimization, NPU correctness
or measured speedup; see [What is not claimed](#what-is-not-claimed).

## One planner role, two input scenarios

`roles.planner` resolves a replaceable LLM backend exactly like the other roles
(see [configuration.md](configuration.md)). The planner never owns search
state, budgets or evidence: the controller materializes its read-only
workspace, assigns plan IDs, binds each plan to a parent source/report, persists
the batch and passes one assigned plan to each programmer session. The planner
session is ephemeral, has no MCP servers, requests only `Read`/`Glob`/`Grep`
tools, and runs read-only (Codex uses a read-only sandbox; editing, building and
evaluating are forbidden by the planner contract).

Planner calls are bounded by the task's top-level `run_budget_seconds`, not a
separate LLM session count. Profile collection is a separate tool path (below)
and is never counted as an LLM call.

Legacy native ReMe transcript capture (when enabled in older plugin runs)
followed each planner/programmer CLI session independently of formal search node
completion; active Skillbook runs publish evaluator-owned node skills without a
ReMe plugin worker queue. Pending turns (in legacy runs)
remained in the upstream durable queue; `codex_home/reme/delivery-job.json`,
`delivery-worker.log` and the native `delivery.json` receipt exposed delivery
status. MCTS planners also receive the remaining run deadline, so a nominal role
timeout cannot exceed the run.

### INITIAL planning

Runs before any candidate exists (at most two calls when the first fails). The
controller prepares:

| input | content |
|-------|---------|
| `task/` | task contract copy: `proto.yaml`, `cases.yaml`, `golden.py`, `desc.md` |
| memory excerpt | optional current-run/selected memory summary |
| `max_families` | `mcts.planner_max_families`, clamped to 1–3 |

The prompt asks for up to `planner_max_families` **substantively different**
implementations, not tiling variants of one design. Each family covers:

* bottleneck hypothesis (`memory` / `compute` / `mixed` / `parallelism` /
  `sync` / `unknown`) with its evidence; there are no measured profiles yet, so
  the controller records it as an **inference**;
* compute unit (`vector` / `cube` / `mix`);
* work partition across AI cores and physical output ownership;
* on-chip dataflow (GM → L1/L0/UB) and double buffering;
* synchronization model and resource footprint (UB/L1/L0/scratch);
* applicable shapes/cases and validation focus;
* a short hardware risk note (where the plan would serialize or fail);
* a machine-checkable contract: required implementation steps with marker
  vocabulary, a complexity bound, an allowed fallback scope, and falsifiers
  that force re-planning when observed evidence crosses them.

Output is one JSON object: `{"families": [...]}`. The first balanced JSON
object in the final message is used. Accepted field aliases are documented in
the parser (`planning.validate_plan_payload`): `name` → `title`,
`proposed_change` / `transformation` / `architecture` → `change`, `sources` →
`source_locations`, `cases` → `target_cases`, `partition` →
`work_partition`, `resources` → `resource_limits`, `validation` →
`validation_focus`, `risk` → `hardware_risk`, plus a nested
`bottleneck: {kind, basis, inference}` object or flat
`bottleneck_kind`/`bottleneck_basis`.

Validation rules (required content is never invented; a payload missing it is
dropped):

* a non-empty title, bottleneck basis, target cases, concrete change, source
  locations, work partition, resource limits and validation focus are
  required; INITIAL additionally requires a valid `compute_unit`, `dataflow`
  and `sync_model`;
* target cases must be positive public case IDs (at most 64, duplicates
  removed). Larger scopes are rejected explicitly, never truncated; required
  step case scopes use the same rule;
* duplicate `family_id` values are dropped, and at most `planner_max_families`
  plans are kept;
* a missing or unparseable object returns no plans, which triggers the retry
  and fallback path described below.

### OPTIMIZE planning

The controller runs this once per planning batch, immediately before expanding
a formally CORRECT parent. The controller first collects (or reuses) a hardware
profile and then materializes a fresh read-only workspace:

| input | content |
|-------|---------|
| `submission/` | the correct parent's source, unpacked from the CAS archive |
| `reports/formal_result.json` | bounded formal per-case status, latency, baseline latency, speedup, failure fields (`report_status`/`performance_status` plus evaluation identity: run id, wheel/source-tree/task hashes, device; raw tensors, runtime inventories and local paths are never copied) |
| `profile.json` | the controller-collected profile report, or an explicit `{"status": "...", "error": "..."}` missing-profile note |
| `history.json` | recent related candidates from the same architecture family (≤5) and the best candidates from other families (≤2), with node/status/speedup/plan IDs |
| `task/` | task contract copy |
| memory excerpt | bounded cross-run experience/current-run lessons rendered directly into the optimization prompt, with applicability and evidence caveats |
| `planning_request.json` | phase, available plan slots, parent identity/source hash, profile status/error |

The adapter summary alone (`evaluations/reports/<source-prefix>/adapter_result.json`)
does not carry the case rows; it records the report paths and run identity. The
controller normalizes the parent's raw adapter result through the same
`cannbench_adapter.node_query.formal_result` path used by current-run node
queries and writes the bounded result above. `report_status` is the first field
to read: when the official final/verdict report is missing or unreadable it is
`unavailable` with a `report_error`, the case list stays empty, and no timing is
invented; `performance_status` separately marks missing/unusable performance
evidence. The planner prompt states that an unavailable report must be planned
around from source only, with bottleneck statements marked as inferences.

The prompt asks for up to *remaining candidate slots in this batch* independent
change plans. Each plan is assigned to exactly one child, so the prompt requires
a plan to stand alone (no alternative options inside one plan, no ranking); the
parser does not split or re-rank a payload, it only normalizes each entry. Every
plan names:

* target public cases;
* bottleneck kind and basis (measured report metric, formal timing, or
  inference — the model must not invent measured counters);
* one concrete transformation (algorithm, work partition, dataflow or
  multi-phase structure), not only tiling parameters;
* source locations relative to `submission/` (a symbol/file or a module to
  create);
* work partition and resource limits;
* validation focus (which cases/checks decide success);
* a short hardware risk note.

Output is one JSON object: `{"plans": [...]}`. Plans are normalized with the
same validator as INITIAL plans, but optimization plans carry no
`compute_unit` / `dataflow` / `sync_model` requirement.

The planner proposes staged latency targets in the existing `validation_focus`
and `falsifiers`; the parent supplies source and measured evidence, and the
controller binds the resulting plan to a child programmer. These targets do not
change evaluator acceptance or search stopping conditions. The prompts ask both
roles to distinguish progress over the parent from the final research objective:
formal correctness on the complete case set and geometric-mean speedup greater
than 1.0 against the locked task baseline. Where measurements exist, a plan's
validation focus should include parent and baseline latency, their ratio, and
the remaining baseline gap at any staged target. Per-case baseline comparisons
are diagnostic references, not an added per-case performance gate.

Read each profile case's `semantics` and per-kernel durations before using its
counters. MAC cycle share and core execution utilization are different metrics;
pipeline activities can overlap, and case-level maxima are not whole-operator
averages. A reported zero alone does not prove that no Cube instruction ran.
Missing measurements remain unknown; a nonzero counter is not a performance
success criterion.

### Parsing and deterministic fallbacks

* Each planning batch makes at most two planner attempts. A transport error,
  timeout, unparseable message or wholly invalid payload is retried once; a
  partial payload keeps every valid plan and drops invalid entries.
* If the planner is absent, its LLM budget is exhausted, or both attempts
  fail, the controller adopts a deterministic fallback plan marked
  `is_fallback` and labels its bottleneck as an inference. The search does not
  stop and no candidate is created by the failure.
* INITIAL fallbacks are three generic Ascend C strategies (direct output-tiled
  Vector pipeline, Cube/Vector cooperation, staged multi-kernel pipeline with
  bounded GM scratch) and use the first `planner_max_families` of them.
* The optimization fallback names one focused change derived from the formal
  per-case timings (and the profile diagnosis when a profile is available),
  and lists recently evaluated plan IDs to avoid repeating.

## Plan schema

`planning.Plan` is the controller-owned normalized record; the controller
assigns `plan_id` (`plan-000001`, monotonic per run) and the planner never
returns one.

| field | meaning |
|-------|---------|
| `plan_id` | controller-assigned ID, unique per run |
| `phase` | `initial` or `optimize` |
| `family_id` | architecture family slug; INITIAL plans define the families, OPTIMIZE plans inherit the parent family when omitted |
| `title` | short plan name |
| `bottleneck_kind` | `memory` / `compute` / `mixed` / `parallelism` / `sync` / `unknown` |
| `bottleneck_basis` | evidence or reasoning behind the bottleneck statement |
| `bottleneck_is_inference` | `true` when no measured evidence backs the statement (always `true` for INITIAL and fallbacks) |
| `target_cases` | public case IDs this plan targets (up to 8) |
| `change` | the concrete transformation to implement |
| `source_locations` | files/symbols/modules relative to `submission/` that the plan expects to touch |
| `work_partition` | how work is split across blocks/cores and who writes which output |
| `resource_limits` | UB/L1/L0/scratch/block-count constraints |
| `validation_focus` | cases and checks that decide whether the change worked |
| `hardware_risk` | concise failure/serialization conditions |
| `compute_unit`, `dataflow`, `sync_model` | INITIAL-only architecture descriptors (`vector`/`cube`/`mix`) |
| `output_ownership`, `applicable_shapes` | optional INITIAL architecture descriptors |
| `is_fallback` | set by the controller when a deterministic fallback was used |
| `required_steps` | implementation steps: `{id, kind, description, applies_to_cases[]}`; planning material for the programmer, not a static check target |
| `complexity` | declared work bound: `input_reads`, `scalar_ops_bound`, `work_growth`, `repeated_scan` |
| `fallback` | `allowed`, `scope_cases`, `condition`; a scalar fallback outside this scope is a plan revision, not plan completion |
| `falsifiers` | observed conditions that require re-planning (`{condition, action}`) |

`render_plan` renders the complete plan for a programmer prompt or
`feedback_summary`; `render_initial_brief` renders the assigned architecture
for INITIAL, including the contract fields and the declared change/targets/source
locations.

The controller does not grade delivered source against planned steps: the
removed static plan-contract checker had no discriminative power (its markers
were mostly constants and its verdict did not track candidate outcome) and its
negative lessons pushed programmers toward scaffolding instead of the planned
algorithm. Required steps stay in the plan as material for the programmer.
A correct-but-measured-slow parent (`CORRECT_PERF_PARTIAL` with
`extremely_slow`) is the only case that makes the controller ask the planner
for an algorithm-family replacement. Inherited deviations travel with the plan
and may be extended, never silently dropped.

### REPLAN planning

OPTIMIZE requests carry `plan_kind` (`""` / `tune` / `replan`), the parent's
formal `performance_status`, its observed per-case timings and inherited
deviations. For a `replan` request the planner
prompt requires a different algorithm family with an explicit complexity bound
and the difference from the previous required steps; a repeated plan that keeps
an observed-omitted step is not an acceptable answer.

## Controller-owned IDs, assignment and persistence

* **Initial plans.** Accepted families get plan IDs in order and are written to
  `<run-dir>/initial_plans.json` (`source: planner|fallback`, `error`, plans).
  ROOT owns exactly one INITIAL slot per architecture plan and fills every one
  of them first, one candidate per iteration, before any DEBUG/OPTIMIZE
  expansion, initial-branch coverage quota or UCT descent. Initial slots are not
  gated by progressive widening or `max_children_per_node`; infrastructure
  failures create no node and therefore retry the same slot. After the planned
  slots are occupied ROOT never expands again.
* **Planning batches.** Each optimization batch is written to
  `<run-dir>/planning/<parent_node_id>.json` with the parent source hash,
  family, creation iteration, available plan slots, assigned plans, the profile
  identity/status and the planner error/fallback flag. The batch is reused
  within its iteration and never silently regenerated for the same parent
  source.
* **Plan registry.** Assigned plans are checkpointed in the plan registry and
  the plan sequence counter, so a restart cannot reuse or renumber IDs.
* **Node binding.** Attached nodes store `plan_id`, `architecture_family` and
  the advisory `plan_alignment` record. Rewards and best-candidate selection
  remain score-based, never plan-based.
* **DEBUG.** A failed parent's repair reuses the parent's assigned plan and
  spends no planner call. A DEBUG parent without a usable plan receives a
  controller-assigned fallback plan. The programmer first compares the source
  and execution evidence with that plan. Missing architecture/dataflow takes
  priority: replace or refactor the implementation as needed while preserving
  correct semantics. Targeted correctness repair applies only after the source
  implements the plan. Unknown static evidence requires inspection. Inherited
  deviations are history and unfinished work, not permission to keep a fallback.
  Blocked delivery records the attempted implementation and failure evidence.
  This is a prompt policy, not a new formal verdict or completion gate.
  Stage instructions live in the injected prompts; duplicate phase/workflow
  files are no longer distributed. `task/evidence_contract.md` retains tool-result
  semantics, with its content hash recorded in candidate and prompt metadata.
* **Re-planning.** Extending the same correct parent in a later iteration
  triggers a new planning batch that reads the newly available results; plans
  are never cached across different result states.
* **Budgets.** Planner calls count in the total LLM session budget. An
  interrupted planner invocation stays charged: the call counter is
  checkpointed before the backend call (`planning_start` event), and resume
  restores it.
* **Resume.** A checkpoint restores completed initial plans, the plan registry,
  every planning batch, the profile identity/status recorded with the batch and
  the planner call counter. Planning/collection that already completed is
  reused instead of re-planned, and a resumed mid-portfolio run fills only the
  still-open ROOT initial slots from the existing ROOT children. Changing
  `min_family_candidates`, `planner_max_families`, `virtual_child_policy` or
  `reward_mode` on resume is rejected; use a new run directory. Resume requires a checkpoint from the current supported protocol; use a new
  run directory when the protocol differs.

## Controller-side profile collection

There is **no profiler MCP service, socket bridge, profiler registration or
MCP tool allow-list** for diagnosis. Collection is an internal Python path:

```
controller
  -> control_plane.adapters.cannbench_profile.CannBenchProfileCollector.collect()
     -> cannbench_adapter.profiler.collect_cannbench_profile()
        (identity checks, sampling adaptation, cache, device lock,
         timeout cleanup, isolated runtime, persisted budgets)
```

The five profiler MCP tools (`analyze_cannbench_profile`,
`collect_cannbench_profile`, `submit_profile_analysis`,
`record_optimization_intent`, `reject_profile_recommendation`) and the separate
profiler role are deleted. The adapter functions remain the internal interface
for collection, parsing and caching; only the MCTS controller calls them.

When `conditions.<name>.auto_profile` is true, the MCTS controller collects one
representative diagnostic before each optimization planning batch:

* **Selection.** The raw adapter result records the parent's official
  `evaluation_run_dir`; the collector locates the candidate report root from it
  (`<run-dir>/evaluations/reports/<source-prefix>`), checks that the run id
  matches the directory
  and that it stays inside the run's evaluation root, and only then ranks
  correctness-passed cases by worst latency *relative to the official
  baseline*. Representative-case selection, the deterministic fallback case
  list and the actual `collect_cannbench_profile` call all use that same
  candidate report root and run id. If the run directory or its official report
  is missing/unreadable the status is `unavailable` with the reason; if every
  sampling estimate exceeds the budget the status is
  `sampling_budget_insufficient`. Diagnostic timings are never formal scores.
* **Cache.** A profile is reused when source, wheel, task, device and runtime
  identities match the cached completed profile. A cache hit returns status
  `cached` and consumes no collection budget.
* **Budgets.** There is no run-wide profile count budget; the top-level
  `run_budget_seconds` bounds collection along with all other work. The
  per-planning budget `mcts.max_profile_collections_per_planning` bounds new
  collections for one planning batch (default `1`, no policy-level fallback).
  Budget records are keyed by the planning iteration and parent, not by the
  parent alone. Retrying or resuming the same batch shares its cap; a later
  batch can profile the same parent again. Admitted collection attempts,
  including failures, remain charged to keep retries bounded. Budget records
  are persisted by the adapter, so a restart cannot reset consumed usage.
* **Isolation and device safety.** Collection runs in the standard isolated
  evaluation runtime; the adapter keeps the global device lock, bounded timeout
  cleanup and disposable install layers, and validates the immutable
  source/wheel/task/runtime identity of the parent before profiting from its
  evidence. In a child with one visible NPU, the evaluator uses logical device 0;
  locks and profile provenance retain the requested physical device id, and the
  `profile_summary.json` records both physical and logical ids.
* **Failure status.** Every failure degrades to an explicit status carried into
  planning: `disabled` (auto-profile off), `unavailable`, `cached`,
  `collected`, `partial`, `sampling_budget_insufficient`, `device_busy`,
  `budget_exhausted`, `runtime_unavailable`, `infrastructure_error`, or an
  adapter failure status. The planner still plans from the parent source and
  formal per-case timings and marks the bottleneck as an inference. A profile
  failure never creates a failed node, changes a reward or stops the search.
* **Run artifacts.** The controller workspace is
  `<run-dir>/diagnostics/<parent-source-prefix>/`; the profile report path
  reported by the collector is recorded with the planning batch.

## Plan/source-location alignment check

`planning.check_plan_alignment` compares the plan's declared
`source_locations` with the actual paths changed (or removed) by the submitted
child source. The result is stored on the node as `plan_alignment`
(`planned`, `planned_touched`, `planned_untouched`, `changed_paths`,
`removed_paths`, `note`).

It is an **advisory omission check**: an untouched planned location can be
intentional, the programmer records deviations in `change_intent.json`, and the
official evaluator alone decides correctness/performance. Nothing is rejected
or graded because of alignment.

## What is not claimed

* No device/NPU run was performed for this change and no new model session was
  started. Profile collection, sampling adaptation, device locking and profiling
  output on real hardware are **future validation work**, not verified here.
  The only real-run check is a **read-only replay** of the paused ascend-910b2-host
  Cummin run's existing evidence: every SUCCESS candidate's adapter result
  normalized to its full 20/20 formal cases with timing and evaluation
  identity, the planner material persisted those 20 cases, and the profile
  collector resolved representative cases from the same candidate report root
  and run id — without a model call, NPU task or experiment resume. It does not
  produce new measurements and does not verify on-device profiling.
* The change verifies wiring and deterministic behavior (unit, entry and
  config-loading checks), not optimization quality, agent behavior or speedup.
  A plan is a hypothesis; the formal evaluator remains the only authority on
  correctness and performance.
* Old checkpoint/portfolio state is not migrated. Runs created under a previous
  protocol must use a new run directory.
* Prompt-content and planner-output changes are not A/B tested experiments:
  they change the comparison conditions and must be reported as such (see
  [AGENTS.md](../AGENTS.md) INV-06).


Planner delivery contract: the final response must be one complete JSON object,
with only `families` (initial) or `plans` (optimization), containing a nonempty
array. Malformed JSON, nested wrappers and invalid selected plans fail the call;
the controller's existing bounded retry/fallback policy handles failure. Raw
responses and `response-error.json` remain in each planning workspace. Fallbacks
remain explicitly marked; parsing never manufactures a default plan.

Codex uses native `exec --output-schema` for planner calls and
`--output-last-message` for every session. The latter artifact, rather than
intermediate agent status messages, supplies the response; an absent or
empty artifact fails with `missing_final_response`. Codex 0.165.0 can write a
commentary-only message into this artifact and omits its phase from JSONL.
Planner JSON validation rejects prose commentary, but this mechanism cannot
prove that every executor response was emitted with final-answer phase. This requires a CLI exposing
both flags (locally checked with Codex 0.165.0); the configured model provider
must also support structured outputs. Other existing backends retain their
prompt-based delivery and undergo the same local planner validation; native
schema enforcement is currently wired only for Codex. No silent downgrade is
performed if Codex/provider rejects structured output.


The configured relay was checked on 2026-11-03 with Codex 0.162.1. A loopback
transport check confirmed transmission of `text.format` with strict JSON Schema.
A real relay probe relying on schema alone returned incompatible JSON and was
rejected; a subsequent real PlanningService call with the complete Exp initial
prompt delivered a valid plan in 135.7 seconds. These establish transport wiring
and that specific prompt-based delivery, not strict decoding support by the
relay. Keep local validation and bounded failure handling enabled; do not assume
all configured providers enforce the supplied schema.
