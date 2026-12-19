# Trusted feedback loop

## Experiment provenance

CannBench uses one isolated execution policy. There is no fresh/with_memory
runtime switch. Runs use the configured Python environment and current CannBench
repository. Model processes are isolated and candidate installation layers are
disposable. Input selection is independent: `experiment.memory_ids` permits
specific lesson records; its default loads none. The MCTS experience index is a separate input, read independently of condition
memory flags; optional Skillbook (`memory.backend=skillbook`) provides a shared live library. Record or restore
the actual input corpus. `auto_profile` controls whether the controller may
collect diagnostic profiles.

```json
{
  "experiment": {
    "isolation_launcher": "/absolute/project/scripts/isolated_agent.py",
    "evaluation_runtime_root": "/absolute/eval-python",
    "evaluation_harness_root": "/absolute/cann-bench",
    "runtime_read_roots": [],
    "memory_ids": []
  }
}
```

The runtime uses the configured clean environment and ignores an inherited interpreter
setting. The harness exposes only `VERSION`, `src`, `scripts` and `tasks`, keeping
checkout reports, examples and Git history outside the readable view.
Each invocation installs candidate wheels into its own layer; previous
candidates cannot pollute the dependency base. Environment acceptance remains an
explicit integration/device test, rather than an experiment startup fixture gate.

The model reads its current task/reference material and current-run parent source.
Sibling run archives, raw trajectories and persistent memory files are outside its
filesystem policy; explicitly selected memory lessons are delivered by the trusted
controller/services. Those lessons may include a bounded excerpt of the agent's
own earlier candidate source; it arrives only as prompt text and stays unverified
teaching material, not a reference solution or correctness evidence.
Linux Landlock also restricts
shell descendants. The broker keeps actual MCP services outside the model boundary,
while candidate-controlled build/eval/probe subprocesses receive restricted runtime
views. This controls local filesystem access, not network egress.

Currently full enforcement requires Linux/Codex/host evaluation. Unsupported
combinations fail explicitly. The run's policy manifest records actual input
selection. Resume compares those inputs, without version or missing-manifest
checkpoint gates; old `mode` keys do not select an execution branch.
Runs importing earlier lessons must disclose those inputs when
comparing generation mechanisms. They are not independent from-zero trials.
Resume requires the current supported checkpoint protocol and the same frozen
inputs; use a new run directory for a different protocol or input corpus.

## Feedback contracts

- The official merged `final` report supplies the candidate verdict, including
  precision failures found during performance rechecks. Earlier stage reports
  remain available as stage evidence. When final is absent, retain an available
  stage verdict; an empty report supplies no candidate verdict.
- The adapter preserves official failure types and maps them to search statuses.
  Coverage and timing checks govern evidence/performance availability; they do
  not replace a known official failure with `missing_official_verdict`.
  Unclassified execution failures remain infrastructure diagnostics rather than
  candidate runtime/compile failures inferred from log text.
- Passed/failed/cascade/not-run are distinct; zero is not treated as missing.
- Skipped elementwise index comparison is labelled skipped, not exact match.
  Gather validation remains governed by the task contract and official report.
- Host official eval, smoke and probe source `host_runtime_env.sh`. A 30-second
  known allocation/synchronization preflight runs before candidate execution.
- An initialization failure stops the smoke batch; it is not a candidate
  correctness failure and is not cached. A fault after a candidate starts
  remains candidate evidence, with later cases unexecuted.
- Feedback caches include the source and runtime fingerprint. Timeouts and
  infrastructure/no-evidence results are not reused.
- Agent-facing compile, smoke and performance-probe replies use a compact
  projection. It preserves status, source/wheel identity, coverage, validity,
  sampling and measured values; repeated runtime/environment inventories and
  duplicate log tails are not injected into every tool reply. Compiler failures
  expose the primary diagnostic first. Smoke replies keep per-case verdicts,
  counts and the bounded repair feedback; the complete per-case outputs move
  out of the default reply. A `details_ref` under the current workspace's
  `task/feedback_details/` holds the full diagnostic or case evidence for a
  specific follow-up question. Service/worker PIDs and internal result paths are
  not part of the public view. Complete original replies remain in trusted
  per-candidate `feedback-delivery/<candidate>/<sha256>.json` files under the
  report root, independent of this projection; caches and formal evaluator
  evidence are unchanged.
- `smoke_evaluate(case_ids=[...])` with explicit IDs is exact (1–12 public
  cases per call; invalid IDs are rejected). When `case_ids` is omitted, the
  bounded hint batch is capped at three cases chosen from the assigned plan's
  target cases (prefilled in `change_intent.json`), the failed parent's case IDs
  (`feedback_cases.json`) and the first/middle/last public cases. There is no
  agent-supplied intent gate or scope-validation step. Full official validation
  remains necessary; smoke does not provide a final reward.
- Batch limits are also stated in the tool descriptions and candidate prompt:
  smoke accepts at most 12 IDs and probe accepts at most 3. Schema errors report
  the actual count and limit, for example `received=20, maxItems=3`; rejected
  requests do not start device work or silently truncate the requested cases.
- `cancel_smoke(job_id)` stops a known active smoke job without stopping the
  feedback service. It checks the trusted worker identity, cleans up its owned
  descendants, preserves completed cases, and reports `cleanup_complete`.
  Cancellation is a terminal job state, not a candidate correctness failure or
  reusable failure cache. A surviving worker can be recovered after service
  restart on Linux using its recorded boot/start identity; an unverifiable or
  reused PID is never signalled. Agents must use the job API rather than shell
  `kill`, and wait for cleanup before starting another device check.

## Workspace materials

The programmer's default feedback entry is `task/feedback_summary.json`
(schema_version 2): the fixed parent identity (node, archive/source-tree/wheel
hashes, evaluation run id, status, speedup), the complete controller-assigned
plan (plan ID, family, target cases, bottleneck kind/basis and inference flag,
concrete change, source locations, work partition, resource limits, validation
focus, hardware risk), a `case_matrix` of every public case's observed state,
timing and layout, a bounded `failures` detail list for repair, and compact
`history_refs` for on-demand queries. Full per-case results, the complete search
tree, the mechanism ledger and raw reports stay in run
artifacts as **on-demand read-only references** through the current-run query
service instead of being injected by default. Plans are assigned by the
controller: a programmer session receives exactly one plan and cannot choose
among alternatives.

`change_intent.json` in the candidate workspace is prefilled by the controller
from the assigned plan and completed by the programmer; it records what was
actually implemented. It is provenance and advisory alignment evidence, not a
gate, and it never replaces formal evaluation:

```json
{
  "plan_id": "plan-000007",
  "family_id": "output-tiled-vector",
  "case_ids": [13],
  "planned_source_locations": ["csrc/ops/cummin/op_kernel/kernel.cpp"],
  "source_locations": ["csrc/ops/cummin/op_kernel/kernel.cpp"],
  "deviations": []
}
```

`planned_source_locations` comes from the plan; `source_locations` should list
the files actually touched; `deviations` records intentional differences from
the plan. The controller's advisory plan/source alignment check reads the
submitted tree against the plan and records planned locations that were not
touched; it rejects nothing and grades nothing. Plan IDs are `plan-000001…` in
MCTS runs (historical retired linear runs used `plan-linear-0001…`).

## Performance and persistence

Each evaluated child with a measured parent gets `parent_comparison.json` with
all shared case durations, source digests, report provenance and regression
flags. A >10% regression is reported as historical measurement evidence.
The controller does not launch additional parent/child evaluations. Existing
reports remain advisory comparisons and do not replace the official reward.

Planner output is recorded as plans and agent descriptions as unverified
mechanisms/hypotheses in search memory; a correctness pass verifies the program,
not every explanation the model gives for its performance. A controller-collected
profile is non-scoring diagnostic evidence bound to the immutable parent
source/wheel/task/runtime; its timings and diagnoses never become formal scores
or rewards.

Run ownership records prevent concurrent resume. A 64 KiB metadata reserve is
released after write failure, allowing interrupted status to be saved without
advancing the checkpoint cursor. Journal events replay exactly once. After an
uncatchable kill, `RunStore.load_run_meta()` reports a dead local owner as
interrupted; the raw JSON alone is not a liveness probe. Remote-host ownership
requires checking that host and is not guessed dead from a local PID.

## Acceptance

Historical source/trace fixtures used by maintenance tests are separate from agent
search inputs. Tests cover actual file/symlink/child-shell isolation, evaluator
isolation through `/proc/self/root`, targeted smoke, first-init-error stop,
zero-pass cascade summaries, skipped comparisons, parent/child regressions and
checkpoint/event recovery after ENOSPC. Selecting memory lessons does not expose
raw traces. Deterministic planner/collector checks establish wiring; they do not
validate device profiling or claim behavior/performance improvement.
