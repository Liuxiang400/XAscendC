# XAscendC

Ascend C operator generation, repair and optimization with controller-owned
budgets and formal evaluation. The supported CannBench deployment is
**Linux + Codex + host evaluation + Landlock**, with the MCTS controller.
MCTS uses a read-only planner and a programmer; diagnostic profiling runs inside
the controller. Optional Skillbook provides shared cross-run memory.

**Release status:** This is a fresh public snapshot; prior tags and historical measurements do not validate this exact tree. Diagnostic profiling requires a separately supplied package. See [release status](docs/release-status.md).

## Start here

Follow **[Getting started: from a clean checkout to the first run](docs/getting-started.md)**.
It covers installation, model authentication, the pinned CannBench dependency,
NPU runtime preparation, task restore, configuration, memory restore, checks,
a bounded first run and result inspection. No previous experiment directory or
machine-local config is required.

| Path | Purpose |
| --- | --- |
| [Getting started](docs/getting-started.md) | Complete setup and first CannBench run |
| [Skillbook](docs/skillbook.md) | File-backed cross-run experience store (ReMe retired) |
| [Configuration](docs/configuration.md) / [CLI](docs/cli.md) | Current settings and command reference |
| [Runtime](docs/runtime-backends.md) / [Launch and resume](docs/cluster.md) | Isolation, evaluation environment and device ownership |
| [Architecture](docs/architecture.md) / [Planning](docs/planning.md) | Controllers, roles and evidence flow |
| [Artifacts](docs/artifacts.md) / [Tests](tests/README.md) | Results, traces, exit codes and validation |
| [Research bundle](docs/research-bundle.md) / [Usage ledger](docs/usage-ledger.md) / [Evidence corrections](docs/evidence-corrections.md) | Export selected reviewed evidence, account for observed usage and audit corrected facts offline |
| [Release status](docs/release-status.md) / [manifest](release-manifest.json) | Current dependency identity, validation scope and publication gaps |
| [Historical release validation](docs/release-validation.md) | Earlier checks with their original source/environment scope |
| [Contributing](CONTRIBUTING.md) / [Citation](CITATION.cff) | Development, issue reports and how to cite an exact revision |
| [LLM4AscendC subset](kernelbench_eval/README.md) | Separate 20-task, six-part artifact evaluation stack |

## Reproducible inputs

- **CannBench harness:** use the [staged fork](https://github.com/Liuxiang400/cann-bench)
  at `ba5d7f9b740de83286cd54e0cfa17c301c817590` with the [ArgMax checker patch](release/cannbench-argmax-index.patch).
  The [setup recipe](docs/getting-started.md#2-clone-the-project-and-the-supported-harness)
  verifies the combined source tree. CPU controls and task preparation cover
  this exact combination. The seven historical ArgMax device measurements used
  a private staged runtime with matching checker bytes. See [release identities](release-manifest.json)
  and [validation scope](docs/release-status.md).
- **Tasks:** [frozen `official-tasks@1.1.2` lock](cannbench_tasks/README.md),
  53 operators and 1,060 cases; restore the verified snapshot offline. The
  upstream Season2 protocol differs.
- **AscendC API material:** select an installed-SDK snapshot explicitly with
  `cannbench.api_reference_manifest`. The
  [snapshot export and configuration recipe](docs/configuration.md#frozen-sdk-reference-material)
  preserves the SDK's directory layout and records its source and file hashes.
  Both planner and programmer receive the selected snapshot under `task/cann_api/`;
  `task/cann_api_manifest.json` records its identity. The retained
  `vendor/cann_headers/` tree is no longer injected by default, and exporting a
  snapshot does not overwrite it. Missing/null configuration provides no API
  snapshot; invalid configured material fails explicitly. Verify the snapshot
  against the actual compilation SDK before an experiment. Historical project
  notes remain a separate input and are not certified by this byte comparison.
- **[Local reference timings](cannbench_local_ref/README.md):** measurements on
  ascend-910b2-host / Ascend 910B2, CANN 8.3.RC2, torch/torch_npu 2.10.0. There are 1,047
  valid timings and 13 failed/unmeasurable cases. The data is for analysis;
  it does not replace the official evaluator baseline or MCTS reward.
  [Usage and collection](docs/local-baseline-collection.md).
- **Skillbook store:** active MCTS experiments use a fresh `memory.skillbook.memory_root` directory.

For CannBench MCTS, shared recall requires `memory.backend=skillbook` and the
condition's memory flag. Use a fresh, empty Skillbook `memory_root` for an
**empty initial memory** arm that can still learn within the run; use separate
writable roots for comparison arms. A memory-disabled arm is a different
condition. Recall returns bounded summaries; authorized source files are read
separately on demand. See [Skillbook](docs/skillbook.md).

Formal evaluation alone establishes candidate correctness and performance.
Unit tests, compilation, probes and memory summaries establish their respective
checks. Preserve generated operator source and its original trace, including
failed candidates. A memory snapshot supplies initial context; it is separate
from candidate source, evaluation evidence and run checkpoints.

## License and sharing

The framework follows its existing MIT declaration; see [LICENSE](LICENSE).
Third-party code, benchmark inputs, memory snapshots and experiment artifacts
have separate provenance and sharing scope described in
[Third-party and artifact notices](docs/third-party-and-artifact-notices.md).
Do not publish an entire session home; it may contain authentication and
provider configuration. Preserve private originals when preparing public traces.
