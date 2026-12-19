# Controller CLI reference

## Frozen official tasks

```bash
python scripts/cannbench.py --config control_plane/config/experiment.json \
  restore-tasks cannbench_tasks/manifest.json
```

Checks the archive, original lock, task/metadata hashes and profile counts
before restoring a new state directory. An identical intact release is
idempotent; a modified or partial one is rejected. It contacts no service.
The [included 1.1.2 snapshot](../cannbench_tasks/README.md) avoids relying on
the live API's moving default. Online `sync` retains strict version checks.

## Host-direct workflows

Single MCTS session (`control_plane/controllers/run_mcts_session.py`):

| argument | default | meaning |
|----------|---------|---------|
| `--condition` | `mcts` | experiment condition (must exist in config `conditions`) |
| `--operator` | required | CannBench catalog name (e.g. `Cummin`) |
| `--device` | `0` | logical device index, resolved to a physical NPU via `deployment.experiment.physical_devices` |
| `--config` | bundled default | experiment config (also enables `ASCEND_EXP_CONFIG` env override) |
| `--profile` | `--config` | profile path (locks, docker image) |
| `--lock` | profile default | CannBench lock file |
| `--run-dir` | auto under `artifacts/mcts/...` | explicit run dir (pass an existing one to resume) |

MCTS writes its final JSON to `<run-dir>/result.json` and its package to
`<run-dir>/packages/<slug>.zip`. Use distinct run directories for parallel
searches of the same condition/operator; workspace and profile caches are
scoped to that directory too.

Linear session (`control_plane/controllers/run_cannbench_session.py`):
`--condition` (required), `--operator` (required), `--device`,
`--config`, `--profile`, `--lock`.

Batch driver over (condition, operator, device) triples
(`scripts/run_cannbench_conditions.py`):

| argument | default | meaning |
|----------|---------|---------|
| `--conditions` | `baseline full` | one or more conditions |
| `--operators` | all catalog operators | subset to run |
| `--devices` | `0 1 2 3` | unique logical device pool |
| `--rerun` | flag | re-run even if a formal result exists |
| `--resume` | flag | skip sessions with a completed official evaluation (mutually exclusive with `--rerun`) |
| `--config` / `--profile` / `--lock` | as above | |

The batch driver owns a device pool with per-device locking, spawns one
session subprocess per (condition, operator) pair, and stops the whole
batch on exit code 75 (infrastructure failure).
