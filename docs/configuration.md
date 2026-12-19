# Experiment configuration

`control_plane/config/experiment.json` configures agents and CannBench controllers.
Kernel-bench runtime settings live separately in `kernelbench_eval/config/suite.json`
(`KERNELBENCH_CONFIG` selects a machine-specific copy). It is untracked; the templates are the reference.

## Config file sections

The config is intentionally untracked: copy a template once and adapt the
machine-specific sections (`deployment`, `cannbench.runtime`):

```bash
# generic starting point (placeholder registry/devices/seeds)
cp control_plane/config/experiment.json.example control_plane/config/experiment.json
```

Start with [Getting started](getting-started.md) to generate a complete MCTS/host
machine config, download tasks and prepare the evaluator. The checked-in template
has no machine paths and omits `controller.kind` (code fallback: `mcts`); MCTS is
the only supported controller. CannBench isolation currently requires Codex and
host evaluation. Slurm/container files are transport references.

The unified planner protocol, controller-side profile collection, plan schema
and persistence rules are documented in [planning.md](planning.md). The optional
mechanism ledger, independent search profile and ablations are in
[mechanism-alignment.md](mechanism-alignment.md).

`agent` (backend-wide):

| key | meaning |
|-----|---------|
| `backend` | `codex` or `claude_code` (aliases accepted) |
| `model` | passed as CLI `--model` to the backend, overrides `~/.codex/config.toml` |
| `subagent_model` | `CLAUDE_CODE_SUBAGENT_MODEL` for claude subagents |
| `effort` | reasoning effort (`model_reasoning_effort` for codex); must be supported by the model catalog |
| `disable_thinking` | suppress the effort flag |
| `codex_binary` / `claude_binary` | explicit CLI binary (env: `ASCEND_EXP_CODEX_BIN`, `ASCEND_EXP_CLAUDE_BIN`) |
| `codex_home` | base `CODEX_HOME` (default `~/.codex`); isolation copies provider routing, `auth.json`, and explicitly selected model metadata / web-search policy, then appends sandbox + MCP config; see below |
| `codex_sandbox` / `codex_approve_for_me` / `codex_dangerously_bypass` | codex approval/sandbox policy |
| `codex_mcp_preflight` | MCP availability check; skipped when the isolated runtime is configured (the outer wrapper enforces the boundary) |
| `codex_require_mcp_calls` | template-only key, not read by the controller |
| `session_persistence` / `codex_session_persistence` | `--ephemeral` control |
| `session_timeout_seconds` | per-LLM-session timeout |
| `permission_mode`, `workspace_guard` | claude-side policy |
| `allow_subagents` | `false` disables Claude subagent tools and Codex `multi_agent`/`multi_agent_v2`; omitted preserves backend defaults |

## Frozen SDK reference material

`cannbench.api_reference_manifest` explicitly selects a frozen official SDK
header snapshot. It is `null` in the template; absent/null means no
`task/cann_api/` is supplied. Paths resolve against the project root, like the
other CannBench filesystem settings. The old implicit `vendor/cann_headers`
injection is removed: that tree may describe a different SDK than the runtime.
Both planner task material and programmer workspaces use the same profile
selection. No harness/substrate setting chooses CANN headers.

On the machine containing the compilation SDK, capture a new snapshot:

```bash
python scripts/extract_cann_headers.py \
  --source /absolute/sdk/ascendc/include \
  --sdk-root /absolute/sdk \
  --compiler /absolute/sdk/compiler/bin/bisheng \
  --sdk-version VERSION \
  --version-file /absolute/sdk/version.cfg \
  --output /absolute/new-sdk-snapshot
```

Use actual installation paths and version evidence; the command only reads
files and runs `compiler --version`. It preserves the installed relative
header layout, resolves links only inside the declared SDK root, rejects link
cycles/binary artifacts, and refuses to replace an existing output. The
previous Docker-specific `--image`/`--force` interface and default vendor output
are removed. A container SDK can be captured inside its environment using the
same explicit source/output contract; this does not add a supported runtime.

Set `cannbench.api_reference_manifest` to the resulting `manifest.json`. The
manifest schema is `schema_version: 1`, `kind: ascendc_api_reference`, a relative
`headers_root`, an exact `files_sha256` map, and `source` containing
`kind: installed_sdk`, `host`, `sdk_version`, `source_root`, plus compiler and
version-file identities. Configured missing, malformed, changed, extra-file or
symlink-containing snapshots fail before workspace replacement; there is no
fallback to vendor material. The copied header bytes, original manifest SHA,
source provenance and projected manifest are recorded under `task/`.

Snapshot integrity establishes which material was supplied, not that the SDK
matches evaluation. Freeze/launch validation must separately compare the
manifest's headers, compiler and version identities with the actual
compilation environment, and stop on drift. Re-freeze both arms after changing
material; do not update one active arm or import earlier candidate fixes as
fresh input. Existing internal `task/knowledge/` guides remain separately
declared, version-scoped knowledge; this setting does not convert them into
official SDK documentation or make a run Z0.

## Unified run budget

`run_budget_seconds` (top level, default 21600 in training templates) is the
single training budget. It starts when the task actually begins executing and
is an absolute wall-clock deadline; restart and resume keep the original
deadline and downtime counts. At the deadline no new generation, planning,
profile, smoke, probe, research check or new-candidate evaluation starts.
A formal evaluation transaction that already started before the deadline may
finish with its normal evaluator timeout and bounded same-source retries; a
delivered source that never started evaluation is reported as unstarted, not
evaluated late. The supervisor's extra allowance is only a scheduling envelope
for the in-flight evaluation plus cleanup, not additional training time.

Each formal attempt has its own persisted deadline. Resuming an interrupted
attempt uses its remaining time; a normal same-source retry after a recorded
result advances the attempt number and receives the normal evaluation timeout.
Both belong to the same already-started transaction and consume its bounded
retry allowance.

Kernel-bench's direct controller and batch scheduler share budget state under
`artifacts/kernelbench_budgets/<condition-and-round>/<operator>.json`.
Missing, stale or incomplete child results do not delete that state. Repeating
an entrypoint or passing `--rerun` does not replenish time or reopen a completed
task; use an explicit new `--round` for a new experiment. A task that expires
without new evaluation records its budget stop separately from any existing
formal result.

Legacy `mcts.max_wall_time_seconds`, `mcts.evaluation_closeout_seconds`,
`mcts.max_iterations`, `mcts.max_candidates`, `mcts.max_llm_sessions`,
`mcts.max_profile_collections`, `mcts.max_probe_sessions`,
`performance_optimization.max_total_wall_time_seconds`,
`performance_optimization.max_agent_sessions`,
`performance_optimization.max_no_progress_sessions`,
`performance_optimization.max_unique_candidates`, and
`performance_optimization.max_profile_collections` are rejected with an
explicit error. `controller.kind=linear` was removed.

`mcts` (search controller policies; no global count budgets):

| key | default | meaning |
|-----|---------|---------|
| `candidates_per_iteration` | 1 | candidate batch size below ROOT; ROOT always expands one planned INITIAL slot per iteration |
| `max_children_per_node` | 6 | descendant progressive widening cap; ROOT uses the accepted initial-architecture count instead and is not gated by this cap |
| `max_depth` | 4 | tree depth cap |
| `min_family_candidates` | 3 | minimum candidates per initial architecture branch (ROOT child): one INITIAL slot plus up to two further coverage candidates in round-robin before UCT resumes. Coverage follows ancestry, so planner family renames do not reset it; `1` disables the coverage phase |
| `planner_max_families` | 3 | maximum initial architectures requested from the planner (1–3) |
| `max_profile_collections_per_planning` | 1 | collection attempts per optimization planning batch; this is a planning-shape contract, not a run-wide budget |
| `max_measurement_retries` | 2 | bounded same-source re-measurements after a measurement-unknown verdict (sampling timeout, incomplete coverage, evaluation budget exhausted, or a retryable stage/infrastructure cause). A retry spends no generation attempt and stays inside the started formal-evaluation transaction |
| `mechanism_ledger_enabled` | false | derived current-run mechanisms, case comparisons, repeated implementation hints and unresolved timeouts |
| `virtual_child_policy` | mean | `mean` (mean-plus-bonus surrogate) or `uct` (mean prior with fair-share effective visits); requires virtual_child_enabled |
| `reward_mode` | bounded | preserve current correctness-priority reward, or explicitly select paper_log (ln speedup / incorrect -2 / other failures -3) |
| `max_infra_failures` | 5 | consecutive infra failures -> exit 75 |
| `target_speedup` | 0 (off) | early-stop once reached |
| `virtual_child_enabled` / `virtual_child_bonus` | false / 0.0 | virtual-child policy |
| `failed_terminal_min_repair_children` | 3 | debug expansion floor for failed nodes |
| `probe_enabled` | true | expose `probe_perf` in optimize mode; there is no run-wide probe count budget |
| `max_probes_per_session` | 6 | per-session probe safety cap; reserve a call for final-source feedback |
| `source_query_enabled` | true | expose `read_node_source` to the programmer; false withdraws the MCP tool while keeping result queries and inherited parent source |
| `probe_timeout_seconds` | 300 | controller-owned single probe timeout; absent from probe_perf schema |
| `feedback_tool_timeout_seconds` | 900 | whole smoke-job budget including preparation; MCP smoke calls wait for terminal evidence by default, with a bounded cleanup grace |
| `reward_failed` / `reward_incorrect` | -2 / -1 | piecewise reward floors |
| `reward_correct_lambda` / `reward_correct_tau` | 1.0 / 1.0 | correct reward = 1 + lambda * tanh(ln(speedup)/tau) |
| `reward_incumbent_lambda` | 0.5 | incumbent-relative reward resolution |
| `select_beta` / `select_gamma` | 0.4 / 0.4 | composite selection value weights |
| `exploit_best_fraction` | 0.4 | exploit reservation for the best SUCCESS node (or best CORRECT_PERF_PARTIAL when no SUCCESS exists) |
| `epoch_depth_enabled` | true | epoch-relative depth capping |
| `c_pw_partial` | 3.0 | progressive-widening coefficient for `CORRECT_PERF_PARTIAL` nodes |
| `reward_partial_margin` | 0.05 | distance below the measured-correct reward floor; must keep `max_incorrect < partial < min_success` or configuration loading fails |

CannBench programmer `smoke_evaluate` and `smoke_result` now wait for terminal
evidence by default, using the job's existing whole-batch deadline plus five
seconds for worker cleanup. `wait_seconds=0` preserves immediate asynchronous
start/status replies; an explicit positive `wait_seconds` bounds only that call's
wait and returns `running` with the same job ID and any partial evidence. Resume
with `smoke_result(job_id)` rather than launching another batch. Waiting never
resets the job budget. MCP request cancellation and `cancel_smoke` interrupt an
active wait; service EOF cleans only the jobs owned by that service. The MCP
client timeout is at least 7320 seconds to cover the schema's maximum 7200-second
job budget plus cleanup and response delivery; this does not increase a job's
execution budget.

For Codex sessions exposing `cannbench_feedback`, the backend also adds that
namespace to `features.code_mode.direct_only_tool_namespaces`. This keeps the
feedback call native, so its terminal wait does not become a code-mode
`exec`/`wait` polling loop. Existing direct-only namespaces and explicit code-mode
enabled/disabled settings are preserved; sessions without this feedback server
are unchanged. This uses the [Codex configuration contract](https://learn.chatgpt.com/docs/config-file/config-reference)
and was transport-tested with Codex CLI 0.165.0. Before deploying with another
CLI version, run the optional loopback check:
`ASCEND_EXP_TEST_CODEX_CLI=1 python -m unittest tests.integration.test_codex_feedback_wait`.
It drives the real CLI and MCP service with fixed local responses, without a
model API or NPU; it proves routing and waiting, not actual model compliance or
request savings. Applying either waiting change to a new run changes its tool
workflow and should be recorded when comparing experiments.

`performance_optimization` no longer supplies training wall-clock, session,
candidate or profile-count budgets. Those are rejected with guidance; use the
top-level `run_budget_seconds` and `mcts` structural keys instead. Values are
read as written; `0` means unlimited only where explicitly stated, never
"zero cost".

`conditions` selects per-run capabilities:

| key | meaning |
|-----|---------|
| `memory` | enable memory tools/reads/publication for the condition |
| `interactive_evaluator` | expose the evaluator MCP tool to the agent (Kernel-bench stack) |
| `auto_profile` | allow the controller to collect one internal diagnostic profile before optimization planning |
| `track_performance` | write per-candidate performance history |
| `codebank` | enable the Kernel-bench solution-bank materialization/commit for the condition (read by `kernelbench_eval/controller.py`) |

The templates provide two named capability combinations: `baseline` disables
the condition-level capabilities above; `full` enables all of them. These are
editable configurations, not controller modes. In particular, `full` means the
template's complete capability combination, not every MCP tool in the project.
The former `arch_memory_performance_evaluator` condition had no additional
architecture behavior compared with `memory_performance_evaluator`; both are
replaced by `full` in the templates and launch examples. Existing machine configs
must update their condition entries and launch arguments together; historical
run directories keep their original condition names.

For CannBench MCTS, the programmer's compile/smoke/query/review tools are
controlled by `mcts.programmer_feedback_tools` (`basic` by default; `off`
disables them), `mcts.probe_enabled`, and `mcts.source_query_enabled`.
Changing the condition name to `baseline` does not disable those MCTS tools.
Profiling is internal to the controller (`auto_profile`), not an agent MCP tool.
Condition prompt text does not enable capabilities or prescribe a fixed tool list;
the session's actual tool configuration and assigned plan determine the workflow.

`cannbench.runtime.evaluation_timeout_seconds` is the single monotonic deadline
for one candidate's whole evaluation flow (default 1800 seconds): environment
preflight, compile, full correctness, optional gate, full performance and report
merge all draw on the same remaining budget. Device-lock waits, retries and
cleanup also consume it; `termination_reserve_seconds` is kept back so the
launcher process group can always be killed and drained inside the deadline.
It is separate from model/probe timeouts and the search wall-clock budget.
Changing the deadline does not change warmup, repeat, correctness checks or
performance aggregation.

| key | default | meaning |
|-----|---------|---------|
| `evaluation_timeout_seconds` | 1800 | one candidate's whole evaluation flow (single monotonic deadline) |
| `correctness_process_timeout_seconds` | 300 | inner per-case budget for the official correctness stage, forwarded to the launcher as `--correctness-timeout-per-case` (and the legacy `--timeout-per-process` fallback) |
| `performance_process_timeout_seconds` | 300 | inner per-case budget for the performance/gate stages, forwarded as `--performance-timeout-per-case` |
| `termination_reserve_seconds` | 15 | reserved out of the candidate deadline for process-group kill/drain |

The inner budgets are explicit: a stage's effective deadline is the smaller of
its configured budget and the candidate's remaining budget minus the reserve, so
a new stage never regains a full budget. The harness TaskUnit timeout is
`cases x per-case budget`; the candidate deadline still caps the stage.

With `performance_gate_enabled=true` the flow is one compile, one full official
correctness pass, one single-case performance gate, and only for a fast gate a
full performance pass plus merge. Compilation and verified correctness evidence
are reused by later measurement attempts of the same source (identity checked on
source tree, wheel hash, task hash, profiler level, sampling method, device and
runtime fingerprint).

`cannbench.runtime.performance_gate_*` controls the optional gate (default
`performance_gate_enabled=false`):

| key | default | meaning |
|-----|---------|---------|
| `performance_gate_enabled` | false | run the bounded per-case gate |
| `performance_gate_threshold_us` | 1000000 | a measured case slower than this is "extremely slow" |
| `performance_gate_timeout_seconds` | 120 | gate performance-sampling budget only (compile/correctness are not inside it); a timeout without a valid timing is classified by cause, never as extremely slow |
| `performance_gate_warmup` / `performance_gate_repeat` | 1 / 1 | bounded gate sampling |
| `performance_gate_case` | null | explicit public case number; null selects the largest-shape case from `cases.yaml` |

Size the gate budget for launcher overhead, not only the sampled case: a
host-mode gate invocation includes runtime preflight, wheel installation and
profiler startup before the single sampled case. Measured overhead was
2-4.5 minutes per gate on ascend-910b2-host, so a budget close to that floor has little
headroom even when the kernel itself is fast (e.g. cummin case 5 measured
0.223 s inside a 271 s gate). Use an operator-specific budget; do not copy one
operator's gate timeout to every operator. The gate timing is taken from the
official performance-stage report the gate writes; per-case stdout timing is
only a fallback for a killed gate that left no report, and the measurement
method is recorded with the evidence.

A measured gate case over the absolute threshold or the 50x baseline ratio is
`extremely_slow`: correctness evidence is kept and the candidate becomes
`correct_perf_partial` with the measured per-case evidence and **no aggregate
speedup**. A gate that times out without a valid timing is `sampling_timeout`
(the stage is known by construction); it never asserts that the algorithm is
slow, so planner/programmer feedback explicitly treats the bottleneck as
unknown. A fast gate falls through to the full performance pass. A broken gate
evidence chain falls back to the full evaluation with its existing
infrastructure semantics. Complete correctness with incomplete performance is
always `correct_perf_partial` with no aggregate speedup; the cause
(`performance_incomplete`, `sampling_timeout`, `evaluation_budget_exhausted`, or
a stage timeout) is preserved in the verdict and evaluation-stage evidence.

`experiment` is the unified isolated execution policy. `experiment.mode` has been
removed. CannBench MCTS runs require all three runtime paths:

| key | meaning |
|-----|---------|
| `evaluation_runtime_root` | Python environment with torch + torch_npu; candidate installs use disposable layers |
| `evaluation_harness_root` | CannBench repository containing the current evaluation code and tasks; evaluation resources are read-only to candidates |
| `isolation_launcher` | enforcing launcher (`scripts/isolated_agent.py`, Linux Landlock, no unrestricted fallback) |
| `runtime_read_roots` | explicitly permitted runtime/toolchain resources, never historical candidate repositories |
| `memory_ids` | explicit allowed cross-run lesson IDs; default `[]` imports none |

The **Skillbook** backend (`memory.backend=skillbook`, see
`control_plane/config/memory-skillbook.json.example`) keeps a file-backed shared
library under `memory.skillbook.memory_root` with no Codex ReMe plugin or HTTP
service. Legacy ReMe settings are rejected at configuration load.
`experiment.memory_ids` applies to the canonical backend only.

An omitted `memory.backend` selects Skillbook, matching `experiment.json.example`. Memory tools and publication are enabled by the condition's `memory` flag together with `memory.backend`. CannBench and KernelBench both use that switch: they attach the route's MCP tools and pass the formal result to the route's extract function. Their use does not relax filesystem isolation. Empty `experiment.memory_ids` mean no prior canonical lessons are loaded even when the canonical route is enabled. `memory_data/canonical.jsonl` belongs to the canonical route, not to one evaluation stack. When the backend is `skillbook`,
planner and programmer sessions query it through
`mcp__experience__recall_experience(query=...)`, using agent-generated capability
needs. The legacy pre-session query and fallback have been removed. Exact
hardware remains mandatory in both channels; computation-pattern scope applies to
candidate summaries, while knowledge can cross patterns with explicit provenance.
Local Skillbook scoring determines ordering; KOPE historical reward/effect no longer
reranks retrieval. New publications also stop KOPE graph/reward propagation;
historical files, parent relations and MCTS search rewards remain unchanged.
Each session allows `max_recall_calls` (default 4) summary calls, including failures, within shared
`memory.skillbook.recall_max_chars` (default 32000; inherits `memory.injection_max_chars` when `null`).
`recall_top_k` defaults to 5; setting it to zero disables only candidate summaries.
A zero summary character budget disables the entire channel. Knowledge (verified hardware
repair rules and cross-pattern capability leads) has a `curated_max_chars` (default 8000) /
`curated_top_k` (default 4) allocation and retains unverified labels on agent claims.
With `curation_mode="curated"` (default; `"raw"` keeps unpruned publications), Skillbook
automatically maintains Tier 1 hardware rules (`hw-rule:<hw>:*`), attaches 25–45 line
`.cpp`/`.h` `code_snippet` extracts, keeps the best `positive_recipe` per
`(run_id, normalized_operator)`, and deduplicates/bounds `negative_pitfall` records
per `(normalized_operator, failure_signature_hash)`. Skillbook recall is always
cross-run-only (excluding current-run Tier 2 records and self-run Tier 1 source
reads) and expands cross-pattern positive fallback when fewer than `recall_top_k`
distinct positive operators exist in-pattern.
The trusted journal records actual queries and exact responses;
`task/experience_recall_calls/` and `task/experience_recall.json` expose bounded copies.

`mcp__experience__read_experience_source(record_id, paths?)` separately allows `max_source_calls`
(default 4; set `0` to disable source calls) charged source calls per session, each at most 128,000 source characters. It verifies
archives under current/explicitly authorized donor runs. Omitting `paths` returns
all archived files; `paths=[]` returns only the verified manifest and is exempt from the
source call quota. Exact file selections retain the full manifest and are
marked partial. Source reads do not consume knowledge's summary budget and
already delivered selections return a result reference. Existing note
`source_excerpt` is never used as a source fallback. Neither call exposes arbitrary
historical filesystem access or benchmark gold implementations.

Branch Search Memory remains independent of the Skillbook MCP channel. See
[Skillbook](skillbook.md) for configuration, source authorization, and empty-library
setup.

The run's policy manifest records the actual memory IDs and runtime roots.
Existing manifest inputs are checked on resume; version numbers and checkpoint
presence are not gates. If no manifest exists, the current input configuration is
recorded. Old `mode` settings do not select an execution branch. Hardware
evaluation randomness (`seed` in case manifests) is independent of memory reuse
and is unchanged.

The existing enforced combination is Linux + Codex + host_staged_eval. Missing
runtime paths, unsupported model backends or container evaluation fail explicitly;
removing the old mode names does not expand platform support. Examples contain
null runtime paths to be filled with the machine's Python environment and CannBench repository.

## Roles and backends

MCTS defaults to `programmer` for initial/debug/optimize including diagnosis.
One `planner` role handles both initial architecture planning and
optimization planning; there is no separate profiler/analyst role and no
separate profile-analysis session.
Per-role switching (`roles` maps `programmer` / `planner`
to named entries in `backends`; overrides understood in `backends.*`:
`model`, `effort`, `session_timeout_seconds`, `permission_mode`, `env`
— `env` is injected into the CLI child process):

```json
{
  "controller": {"kind": "mcts"},
  "roles": {
    "programmer": {"backend": "codex-main"},
    "planner": {"backend": "planner"}
  },
  "backends": {
    "codex-main": {"kind": "codex_cli"},
    "planner": {"kind": "codex_cli", "session_timeout_seconds": 3600}
  }
}
```

The planner resolves its backend through `roles.planner` exactly like the
other roles; when the entry is absent it inherits the global `agent` backend.
It is a read-only role (Read/Glob/Grep, no MCP servers, no device calls). A
bounded `session_timeout_seconds` is recommended: the initial call is a single
long streaming call, and a hung session only falls back to the deterministic
default architecture set once its timeout expires. Plan IDs, assignment and
persistence are controller-owned.

## Backend configuration

Two configuration layers select the LLM backend. Current isolated CannBench
runs require Codex for both active roles; the existence of a Claude backend
implementation does not make that deployment combination supported:

1. **Default session backend (`agent.backend`).** When `roles` / `backends` are
   omitted (or as the fallback for unmapped roles), `agent.backend` sets the
   backend (`"codex"` or `"claude_code"`, with `"claude"` / `"claude-code"`
   accepted as aliases).

2. **Per-role switching (`roles` / `backends`).** Maps `programmer` and
   `planner` to named entries in `backends` whose `kind` is `"codex"` /
   `"codex_cli"` or `"claude_code"` / `"claude_code_cli"` (see the MCTS
   example above).

Backend behaviour notes:

* **Claude Code** uses an Anthropic-compatible endpoint. The CLI must be
  logged in (or receive credentials via `env`). Sessions pass a generated
  settings file that must keep both `permissions` and `mcpServers` keys —
  recent claude CLI versions reject settings missing either key.
* **Codex** runs with an isolated per-session `CODEX_HOME`
  (`workspaces/codex_home/<candidate>/config.toml`), so credentials and state
  are never shared between runs. Under the isolated runtime only the
  `model_provider` routing (`[model_providers.*]`) and `auth.json` are copied
  from the base home; sandbox and MCP servers are then appended. An explicit
  top-level `web_search` policy (`disabled`, `cached`, or `live`) is retained;
  omission preserves the CLI default. Select the model/effort in the experiment config (`agent.model` / `agent.effort`, or
  per-role `backends.*`) — the model is passed as `--model` and the effort as
  `--config model_reasoning_effort`. Resolve the binary via
  `ASCEND_EXP_CODEX_BIN` or `agent.codex_binary`.

  For a custom provider, place a reviewed model catalog inside the dedicated
  base home and set top-level `model_catalog_json = "/absolute/provider-home/models.json"`
  in its `config.toml`. Relative paths resolve against that base home, not the
  controller working directory; symlinks escaping the base home are rejected.
  The JSON must contain a nonempty `models` array with unique `slug` values,
  including the active role's model. Missing/invalid files fail before an LLM
  invocation. The original bytes are copied into the session as `models.json`,
  and a source path / SHA-256 / slug identity is recorded. Each invocation also
  saves `.model-catalog.json` and `.model-catalog-identity.json` beside its trace.
  Catalogs can contain system instruction templates: review and freeze them as
  static experiment input, and keep both comparison arms on the same catalog.
  Other base-home instructions, sessions, plugins and extra MCP servers remain
  excluded. No catalog is inferred from a file merely named `models.json`.

  [DeepSeek's Codex integration](https://api-docs.deepseek.com/quick_start/agent_integrations/codex/)
  uses this catalog mechanism and `wire_api = "responses"`; Flash also requires
  `web_search = "disabled"`. Configure the intended gateway URL and credentials
  in the provider section rather than running an installer over an experiment
  home. Metadata validation does not prove that a gateway serves the selected
  model or supports its tool calls: verify the actual CLI/MCP chain before a run.

## Workspace materials and controller policies

CannBench controllers inject `task/feedback_summary.json` as the programmer's
default feedback entry: fixed parent identities, the assigned plan (plan ID,
target cases, concrete change, source locations, validation focus), key failure
or performance evidence and history references. The complete search tree,
mechanism ledger and raw reports stay in run artifacts as on-demand read-only
references rather than default prompt material. `check_candidate` reports
delivery gaps inside the active session without creating a formal verdict.
`mcts_report.llm_sessions_used` includes programmer and planner invocations.

Compact node queries retain formal verdicts, coverage, source/wheel/task
identities, timing values and executed output-check states. They summarize
runtime identity and diagnostic excerpts; `detail=full` returns the environment
inventory and complete diagnostics. This changes presentation, not grades or
skipped-check semantics.

Controller-side profile collection (MCTS) runs one representative case per
planning event by default and reports its sampling plan with effective
counts, estimate identity, margin and feasibility; unknown cost is explicit.
Cache identity includes sampling version/counts and runtime provenance must
match. Old diagnostic artifacts remain analyzable with their original
provenance. No caller timeout is reintroduced; collection retains a 1800s
execution deadline and the controller waits for the structured result. Formal
sampling is unchanged. See [planning.md](planning.md).

Both CLI backends enforce the session monotonic deadline when provided;
invocations without that deadline retain their configured timeout
behavior. Single-active-call diagnostic samples report stability as unknown.
Container/Slurm diagnostic images must include the updated vendored runtime
before accepting adaptive sampling arguments; this release is validated on the
isolated host runtime.

A tool allow-list controls what the agent can call. Controller policies control
when diagnosis runs, collection/search budgets, reward and termination; exposing
the feedback tools alone does not configure those decisions. Performance history
records formal evidence even when an agent cannot call an evaluator. Provenance
records permitted initial inputs and isolation, independently of available tools.

Every CannBench run uses the same isolation and clean-runtime policy. Model
children cannot read source/artifacts from sibling runs; current task/reference
material and current-run parents remain permitted. Cross-run lessons enter only
through trusted memory inputs: canonical IDs, the MCTS experience index and,
when enabled, Skillbook. Record the actual input corpus for comparisons.
Tool availability controls capabilities; the runtime policy controls the file
boundary, so adding memory/feedback tools never grants historical filesystem access.

These decisions need explicit resolved values, but not necessarily separate config
files or sections. Default policies can stay in code; only experimental choices and
machine-specific values need overrides. Provenance records actual prompt and
evidence-material hashes.

The canonical route keeps one `memory_data/canonical.jsonl` for the runs that select `memory.backend=canonical`. There is no condition namespace in that store. Pending writes remain per-run. Sharing storage does not automatically select historical input: `experiment.memory_ids` still controls imports, and successful lessons retain source-run/operator provenance. A skillbook run does not read or write that file.


Structured `probe_perf` uses the same official `Evaluator` and Level1
`KernelDetailsStrategy` as formal performance evaluation. Its `elapsed_us` is
`kernel_details.total_kernel_us` (sum of per-kernel, per-step medians), not an
NPU event range. The checked wheel is reused, exact requested cases run official
output checks, and missing CSV/target kernels/incomplete sampled steps make
`metrics_valid=false`. Results remain advisory and do not award a full-suite score.
Default sampling is 3 warmups/5 active calls. The bounded sampling planner can
reduce explicitly requested counts; `sampling_matches_official=false` flags a
sampling difference. Compare only matching task/case, device, runtime and sampling.
Legacy event-range probe results are excluded from current probe timing estimates.
The timeout lower bound is case wall time including validation and profiler work,
not a lower bound on one kernel's latency.

The default per-session probe count is six; explicit experiment configs override
it. There is no run-level probe count budget: `mcts.probe_enabled` exposes the
tool and the top-level `run_budget_seconds` bounds the run. Profiler
capture/export costs more than event timing: allow a measured bounded timeout
(initially 300 seconds for one to three cases) and retain the task deadline.
Enabling a tool does not start or resume a run.

### Recalled source authorization

`memory.skillbook.source_run_dirs` optionally declares an exact list of absolute
controller run directories whose `sources/<sha256>` archives may accompany
recalled skills. Use `[]` for current-run sources only. Omission retains the
standard `artifacts/mcts/*/*/<run-directory>` layout. The directory's
`memory_identity.json` supplies its memory run ID; legacy donors without that
file retain their directory-name identity. Custom `--run-dir` training
archives require explicit entries; no machine-specific paths are inferred.
The current run remains available. Run identity and archive digest must match
the skill; duplicate matching paths are rejected as ambiguous. Symlinks and
corrupt archives fail closed. The trusted recall service reads these archives;
this does not add them to candidate shell filesystem permissions.

The explicit list is recorded in `experiment.json`; changing it on resume is
rejected as an input change. Existing Markdown records need no rewriting: their
run ID and digest already identify sources. An authorized repair of a running
experiment must preserve its prior manifest and record the changed source input
boundary before resuming; do not silently widen roots or rewrite old evidence.


统一预算没有单独的 closeout 配置。`run_budget_seconds` 到点后禁止新规划、
生成、profile、smoke、probe、研究检查和新候选正式评测；截止前已经实际开始
的正式评测事务按 runtime 的 `evaluation_timeout_seconds` 与有界同源码重试
继续，事务结束后立即停止训练。交付源码但尚未开始评测的候选不会被补评。
结果记录 `run_budget_seconds`、`formal_drain_seconds`、`cleanup_seconds` 和
`total_elapsed_seconds`；resume 使用原 deadline，停机时间计入。外层 supervisor
的额外等待只是容纳在途评测与清理的调度资源包络，不是新的训练预算。
