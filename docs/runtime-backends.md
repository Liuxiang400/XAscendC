# Runtime backends

For the complete supported setup, follow [Getting started](getting-started.md).
Current isolated CannBench execution requires Linux, Codex and
`host_staged_eval`. Evaluation and diagnostic collection have separate settings;
Docker/Slurm transport implementations are references, not additional validated
controller combinations.

Throughout this document and the config keys, **harness** means the CannBench
evaluation harness — the external `cann-bench` checkout's scoring machinery
(`scripts/run_evaluation.sh`, the `kernel_eval` package, tasks, submission
scaffold). It is not the agent-harness sense (the code driving LLM sessions);
that lives in the top-level `substrate/` package and is assembled by the control
plane (see `docs/architecture.md`).

## Evaluation backend

`cannbench.runtime.backend` selects how the staged evaluation reaches the NPU:

| value | behaviour |
|-------|-----------|
| `official_docker_staged_eval` | transport implementation; rejected by the current unified isolated controller path |
| `host_staged_eval` (checked-in template) | supported host launcher for the prepared CANN runtime |

### Host runtime environment

Host mode needs an interpreter with `torch>=2.3` + `torch_npu` (the harness
imports `torch.uint16/32/64`) and a `cann-bench` checkout. Formal
`host_staged_eval` evaluation derives its isolated interpreter, harness and
`ASCEND_RT_VISIBLE_DEVICES` per evaluation call from `experiment.*` in the
experiment config. The controller-spawned probe and the controller-internal
profile collection are different: they read the **controller process
environment**, and their host launchers fall back to the system interpreter when
it is absent. Export all four variables in the shell that starts the controller,
with values consistent with the configured release:

| variable | used by | fallback when unset |
|----------|---------|---------------------|
| `ASCEND_EXP_EVAL_LAUNCHER` | host evaluator launcher, probe host companion, profile smoke | `resolve_launcher()` default for the configured backend |
| `ASCEND_EXP_EVAL_PYTHON` | `host_eval_launcher.sh`, `host_probe_launcher.sh`, isolated runtime checks | `python3` |
| `ASCEND_EXP_CANN_BENCH_REPO` | host launchers importing `kernel_eval` | `<project>/../cann-bench` |
| `ASCEND_EXP_PROFILER_PYTHON` | `host_profiler_launcher.sh` | `ASCEND_EXP_EVAL_PYTHON`, then `python3` |

```bash
export ASCEND_EXP_EVAL_LAUNCHER="$PWD/scripts/host_eval_launcher.sh"
export ASCEND_EXP_EVAL_PYTHON="$EXP_RELEASE/python/bin/python3"
export ASCEND_EXP_CANN_BENCH_REPO="$EXP_RELEASE/harness"
export ASCEND_EXP_PROFILER_PYTHON="$ASCEND_EXP_EVAL_PYTHON"
```

Omitting them is not a hard failure: formal evaluation can still succeed because
it is re-pinned per isolated call, but the in-session probe has no host launcher
(its budget is refunded) and host profile collection falls back to a `python3`
without `torch_npu` (explicit missing-profile status). Both are advisory paths, so
the run continues with weaker feedback rather than failing a candidate.

## Internal diagnostic collection runtime

`cannbench.runtime.profiler_backend` selects the same two shapes for the
non-scoring diagnostic profiler. Collection is an internal Python path: the
controller calls `control_plane.adapters.cannbench_profile.CannBenchProfileCollector`,
which calls `cannbench_adapter.profiler.collect_cannbench_profile`. There is no
profiler MCP service, socket bridge or separate profiler LLM role; the adapter
keeps the native collector, parser, cache, identity checks, device lock,
timeout cleanup and runtime isolation.

| value | behaviour |
|-------|-----------|
| `official_docker_staged_eval` | Docker diagnostic transport reference |
| `host_staged_eval` | no container runtime: `scripts/host_profiler_launcher.sh` runs the pinned profiler against the local CANN toolkit |

Unknown values are rejected at config load — a misspelled backend name fails
loudly instead of silently falling back to the container runtime.

Cluster profiles that want profiler collection to go through the Slurm container
wrapper set the transport explicitly with
`cannbench.runtime.profiler_transport` (`docker` / `host` / `slurm`); the
transport is what actually selects the command. `ASCEND_EXP_PROFILER_RUNTIME`
pins it from the job environment and wins over the config, which is how the
Slurm job scripts select the cluster wrapper. Host profiling needs `msprof` on
PATH plus the same checkout and interpreter:

```bash
export ASCEND_EXP_PROFILER_LAUNCHER="$PWD/scripts/host_profiler_launcher.sh"  # default
export ASCEND_EXP_PROFILER_PYTHON="$ASCEND_EXP_EVAL_PYTHON"
```

The controller forwards `ASCEND_EXP_EVAL_LAUNCHER`, `ASCEND_EXP_EVAL_PYTHON`,
`ASCEND_EXP_CANN_BENCH_REPO`, `ASCEND_EXP_PROBE_LAUNCHER` and `LD_LIBRARY_PATH`
into every MCP tool-service child it spawns (probe/smoke/evaluator tools).
Internal profiler collection runs inside the controller process, so it inherits
the rest of the controller environment directly, including
`ASCEND_EXP_PROFILER_PYTHON`. The evaluator and profiler backend kinds are read
from the experiment config; the environment only overrides launcher/python pins.

Collection identity is bound to the immutable source/wheel/task/runtime of the
parent's formal evaluation: identical identities reuse the cached completed
profile (a cache hit consumes no collection budget), and a mismatch fails
explicitly rather than returning evidence for different source. If collection is
unavailable, the planning step records an explicit missing-profile status and
proceeds from the parent source and formal per-case timings only. See
[planning.md](planning.md).

## Planner backend role

The unified `planner` is a read-only LLM backend role: it runs through the
configured Codex/Claude backend selected by `roles.planner` / `backends`, in a
controller-materialized ephemeral workspace (task contract, parent source,
formal report brief, profile report, history), with a read-only tool policy
(`Read`/`Glob`/`Grep`) and authorized experience MCP queries when memory is
enabled; the Codex path additionally runs
in a read-only sandbox. It never evaluates, never receives device access and
never writes into a candidate workspace. Its output is a JSON plan payload that
the controller parses, assigns IDs to and persists; the planner cannot read or
change search state. A bounded `session_timeout_seconds` is recommended because
planning is a single long streaming call.

## Probe channel

`probe_perf` is advisory and never blocks a candidate. Launcher resolution order:

1. `ASCEND_EXP_PROBE_LAUNCHER` — explicit wrapper (set `ASCEND_EXP_PROBE_SUDO=1`
   only when that wrapper needs `sudo -n`);
2. the host companion `scripts/host_probe_launcher.sh`, used when
   `ASCEND_EXP_EVAL_LAUNCHER` names `host_eval_launcher.sh` (host-direct
   machines; no container runtime needed);
3. `slurm-docker-run` on PATH (cluster; invoked with `sudo -n`);
4. `docker` on PATH (container-host / local; no sudo).

If none resolve, the probe reports that it is unavailable; set
`mcts.probe_enabled: false` when the machine has neither a host launcher pin nor
a container runtime.

## Where the harness comes from

`cannbench.repository` points at the pinned source checkout, including its Git
history and teaching scaffold. For this release use the `ascendc-exp` fork at
`ba5d7f9b740de83286cd54e0cfa17c301c817590` from [Getting started](getting-started.md).
Run `tests/integration/prepare_runtime.py` to create a separate dependency/harness
release; `experiment.evaluation_harness_root` and the host environment variables
point at that release. Source checkout and evaluator release have different roles.

Even when both backends are `host_staged_eval`, `cannbench.runtime.docker_image`
and `cannbench.runtime.profiler_image` remain required config keys: the profile
parser and the probe command shape read them for bookkeeping and the probe's
image argument, while the host launchers ignore them as container images.

The non-scoring profiler package is not distributed here. Supply a separately obtained compatible package with permission to use it. Pass its `profiler` directory to `tests/integration/prepare_runtime.py --profiler-runtime`; omit it to prepare without diagnostic profiling. For direct host launch set `ASCEND_EXP_DIAGNOSTIC_PROFILER_ROOT` to the parent `kernel_eval` directory. Record the external package identity; no equivalence to previous profiler measurements is implied.

## Unified isolation and explicit environment checks

CannBench MCTS execution uses the configured Python environment and the
evaluation code in the current CannBench repository. The environment is
read-only to candidates; the harness
exposes only `VERSION`, `src`, `scripts` and `tasks`, excluding reports, examples
and Git history. Required evaluation resources must still be present. Diagnostic
profiling also requires the user-supplied profiler package in `src/kernel_eval/profiler`
and the appropriate CPU/NPU trace configuration in the chosen harness.

The workflow does not evaluate a trusted fixture at
experiment startup or resume. No admission receipt, admission environment variable
or fixture path is consumed by the controller, evaluator or internal collector.

The experiment config records isolation inputs and optional memory selection:

```json
{
  "experiment": {
    "evaluation_runtime_root": "/path/to/eval-python",
    "evaluation_harness_root": "/path/to/cann-bench",
    "isolation_launcher": "/path/to/AscendC_Exp/scripts/isolated_agent.py",
    "runtime_read_roots": [],
    "memory_ids": []
  }
}
```

After deploying or changing the runtime/harness, run a full-chain acceptance
check explicitly on the supported Linux/NPU environment:

```bash
python3 tests/integration/check_environment.py \
  --config /path/to/experiment.json --operator Cummin --device 0 \
  --fixture /path/to/trusted-fixtures/cummin/submission \
  --output /path/to/environment-check
```

`--device` is the physical device visible to the host launcher. The fixture must
stay outside candidate-readable runtime roots. The check audits dependencies,
executes the isolated device preflight, builds and installs the fixture, requires
complete official correctness/performance and an identified wheel, and verifies
that runtime identity stayed constant. `--correctness-only` explicitly omits
performance acceptance. Exit status is 0 on pass and 1 on failure; details are in
`environment_check.json`, `fixture_result.json`, `runtime_selfcheck.json` and the
official reports. These are test evidence, never search nodes or experiment gates.

The same real check is available as an opt-in unittest with
`ASCEND_EXP_RUN_DEVICE_TESTS=1`, `ASCEND_EXP_DEVICE_CONFIG`,
`ASCEND_EXP_DEVICE_OPERATOR`, `ASCEND_EXP_DEVICE_FIXTURE`, and optional
`ASCEND_EXP_DEVICE`. Ordinary CI skips it; mocks do not replace device acceptance.

Each candidate call still uses a disposable installation layer over the read-only
dependency environment. Inherited Python/Pip configuration is removed, pip works
offline, and historical source/artifacts are outside the permitted read roots.
Missing resources and unsupported isolation combinations fail explicitly.

Runtime, source, task and wheel identities remain in formal evidence. Formal
execution refreshes the runtime fingerprint; profiler cache identities track
mutable harness, task and launcher changes. Large dependency files use filesystem
metadata. Keep dependencies and evaluation logic stable during a run; perform
environment updates between runs and verify the affected behavior. Identity
recording does not certify hardware availability.

At controller startup and resume, the dependency tree is scanned once and its
identity is published in the controller-owned `experiment.json`. Fresh feedback
workers reuse that identity while still checking mutable harness, task, launcher
and framework inputs. The policy is outside candidate write roots; the trusted
MCP service supplies its path, and candidate arguments cannot supply a digest.
Processes without a controller publication retain the full scan. Publication
does not share Python imports, installation layers or device state between jobs.

Treat the published dependency base as immutable for the controller's lifetime.
Root metadata only detects replacement or top-level changes; it cannot detect a
nested package edit. Administrators must stop the controller before changing any
dependency, verify the new environment, then start/resume to publish a new
identity (prefer a new release directory for updates). Formal evaluation still
performs a full tree scan and rejects a changed published release as a runtime
infrastructure failure. Do not bypass that check or use root mtime alone as proof
that nested files are unchanged.

Actual evaluation failures retain the existing candidate/infrastructure distinction.
Device initialization, missing dependencies or incomplete evidence stop or retry
according to infrastructure policy without manufacturing a candidate failure.
Candidate compiler errors and correctness failures remain candidate outcomes.
Experiment isolation paths are immutable on resume; use a new run directory to
change them. Source/trace artifacts and current checkpoints remain intact.
