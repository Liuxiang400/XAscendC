# Release identities and acceptance

**XAscendC public snapshot:** This fresh history has no inherited release tag. Earlier source identities, dates, and validations below are historical references only and do not establish this snapshot's device or end-to-end correctness. Diagnostic profiler code is not distributed; supply it independently as documented in [runtime backends](runtime-backends.md).

[Machine-readable manifest](../release-manifest.json) · [installation guide](getting-started.md)
· [historical checks](release-validation.md). The historical source release target was tagged
`v0.3.0` (`2026-11-21`, Skillbook-first, ReMe-retired, MCTS-only). The framework
base prior to this release-metadata/documentation update is
`2bafad352b75c1b05942264b8b95d91756f6a5a7`. Record this snapshot's actual `git rev-parse HEAD` and the prepared evaluator tree for each installation. Linux/910B2 formal evaluation and interruption/resume on
`v0.3.0` remain follow-up receiving-host acceptance checks.

| Component | Identity / scope |
| --- | --- |
| Staged CannBench evaluator | Anonymous fresh clone of the public `ascendc-exp` fork, checked out at `ba5d7f9b740de83286cd54e0cfa17c301c817590`. The upstream Git tree is `1b943d652133f081ad06041150c9f5a2748ad182`. |
| Local reproducible combination | The [two-file patch](../release/NOTICE.md) applied to that clean checkout produces Git tree `abe5fc01e392fde412a5baf4e4db950f479e07e5`. The locally verified combination is identified by its tree and patch hash. The maintainer can publish a combined commit/tag after target-host acceptance. |
| Historical device measurement (`v0.2.0`) | The private staged runtime used on rl-eval (`2026-11-05`) contained the same verified checker bytes. Its full runtime tree has a separate identity and predates `v0.3.0`. |
| Task data | `official-tasks@1.1.2`, 53 operators and 1,060 cases, prepared offline from [task manifest](../cannbench_tasks/manifest.json). |
| Optional experience | Active CannBench MCTS experiments use file-backed [Skillbook](skillbook.md) (`memory.backend=skillbook`, default when `memory.backend` is omitted) or `canonical`. The legacy ReMe HTTP service, Codex ReMe plugin, and historical `reme_memory/snapshot-20261022.tar.gz` bundle are retired and absent in `v0.3.0`. Start a fresh Skillbook campaign from an empty `memory.skillbook.memory_root`. |
| Deployment target | Linux/aarch64 + 910B2, host evaluation, Landlock, Codex; CannBench MCTS only (`controller.kind=linear` removed). Skillbook applies to CannBench MCTS/Codex (ReMe plugin/HTTP retired). The independent six-part stack has its own [guide](../kernelbench_eval/README.md) and scoring. |

### Historical `v0.2.0` checks (`2026-11-05`)

The checks recorded below were executed on `2026-11-05` against the `v0.2.0`
release base (`7b5856cb52b279bd59a050ffa689045f6e2cf0fe`) and are preserved as
historical reference only; they do not validate the `v0.3.0` source tree.

#### Local checks completed on 2026-11-05

On macOS arm64, a new local `v0.2.0` framework clone at the audited base with
the release metadata/docs overlay installed as `.[dev]` into a fresh Python
3.11.14 environment from cached wheels. The documented config generation and
real `check-config`, frozen `restore-tasks`, `catalog` (53 operators / 1,060
cases), and `prepare Exp` produced the expected workspace. The harness used in
that **device-free task-materialization** check was a clean local clone at
`dfbb251`, not the public staged pin. No evaluator was invoked. The historical
ReMe bundle tested at that time (`reme_memory/snapshot-20261022.tar.gz`) is
retired and absent in `v0.3.0`.

#### ArgMax checker (`2026-11-05` historical measurement)

The 2026-11-05 posthoc evaluation re-used seven retained ArgMax candidate sources
on rl-eval / 910B2 (physical cards 2/3) with a separate staged harness and the
corrected `src/kernel_eval/eval/index_check.py`. The checker was identified by
its bytes in that runtime, not only a Git label. Candidate 7 passed all 20 cases
with complete speedup 0.134526233×. The other six did not pass all cases.
These are posthoc measurements of existing source; they neither rerun the search
nor validate a pristine `dfbb251` checkout as a staged fork.

The [installation recipe](getting-started.md#2-clone-the-project-and-the-supported-harness) applies the original repair diff to the public split-stage fork. In a fresh clone, the base checker matched the expected preimage SHA-256 `4e4376bfc1ee211d68da4dadb50e58c07bf9ac9a7ac596e1cb5d0c8bc768aa8b`. The comparison utility already matched the repair source. The evaluator invokes `apply_index_checks` on its normal and fresh-input retry paths. The resulting checker and tests matched the repair commit byte for byte. Check the prepared runtime after step 4:

```bash
(cd "$EXP_RELEASE/harness" && printf '%s  %s\n' '6593c92f3a1ba219154c006a6a6cdd463d2b52a7f3aadbe0f449b2343fddbba6' 'src/kernel_eval/eval/index_check.py' | sha256sum -c -)
```

On macOS arm64 with Python 3.11.14 and torch 2.10.0 CPU, the same 48 index regression tests gave 28 passes and 20 failures on the base checker, then 48 passes with the repair. A broader set of 131 CPU checks passed on the independently cloned and patched public tree. The frozen case 15 shape `(11,13,17,67,67)`, FP16, dimension 2, was checked with local deterministic mixed-NaN input. PyTorch's argmax passed structure/range/gather and all-zero indices failed gather. The staged CLI imported and advertised `--stage`, `--handoff-dir`, `--wheel`, `--case-ids`, `--stage-progress` and `--no-merge`. The real controller-side CLI restored the frozen catalog (53 operators / 1,060 cases) and prepared both Exp and ArgMax using this public tree.

To repeat the CPU regression controls from the patched fork using a Python environment with `torch==2.10.0`, `pytest`, `PyYAML` and `numpy`:

```bash
cd "$EXP_CANN"
PYTHONPATH=src python -m pytest -q tests/ut/test_index_check.py tests/ut/test_compare.py tests/ut/test_checkers.py tests/ut/test_accuracy_format.py tests/ut/test_checker_result_dedup.py
PYTHONPATH=src python -m kernel_eval.staged_eval --help
```

Formal NPU evaluation and recovery on the local composite tree remain receiving-host checks. Preserve its post-prepare `release.json`, including launcher, runtime and harness identities, when measuring device results.

### Receiving-host acceptance

1. Freeze the framework and staged harness revision, prepared runtime identities,
   task lock and machine config. Verify a new checkout can obtain each exact revision.
   Record any local changes, the model/effort, prompt and tool schema identities,
   physical device, memory sources, and all finite budget limits.
2. Run the [device-free setup](getting-started.md#5-generate-your-machine-config-and-restore-the-task-lock)
   and check task counts and input hashes. A catalog/prepare pass verifies input wiring.
3. On an authorized target host check runtime imports, isolation and device preflight,
   then run the [bounded first candidate](getting-started.md#8-run-one-operator-and-inspect-the-result).
   Record formal per-case coverage, candidate/source/wheel identity, result and raw trace.
   Distinguish infrastructure failure, search exhaustion, partial performance and MS1.
4. Verify one controlled interruption/resume on that host and ensure no double charging,
   duplicate node or overwritten source/trace. If the run enables Skillbook, audit
   `task/experience_recall_calls/`, `task/experience_recall.json`, attempt limits,
   and retained `experience_publication.json` records.
5. Publish an evidence subset only after reviewing [material-specific notices](third-party-and-artifact-notices.md).
   Record the release commit and the results for each tested host, and keep prior
   measurements attached to their original revisions.
