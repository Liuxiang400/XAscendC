# Launch, device ownership and resume

Complete [Getting started](getting-started.md) first. The supported CannBench
runtime is Linux/Codex/host evaluation with Landlock. A model endpoint may be
local or remote; this repository does not deploy a model server.

## Direct host launch (no Slurm)

Use the frozen config and runtime environment from Getting started. The CLI's
`--device` is a logical index into `deployment.experiment.physical_devices`:

```json
{"deployment": {"experiment": {"physical_devices": [0, 1]}}}
```

Logical device 0 selects runtime-visible card 0 in this example, and logical
1 selects card 1. Check the host/container mapping with `npu-smi info`; numeric
IDs can differ between host and container. The environment check's `--device`
instead takes the physical ID visible to its host launcher.

Use distinct idle cards for concurrent runs. The per-device lock serializes
colliding evaluation/profile work, but shared cards still distort timing and
consume wall time. Record any concurrent device use in the launch protocol.

## Keep launch inputs

Before starting a new run, freeze the config in the new run directory and record:

- Project and CannBench commits, task-lock hash and prepared `release.json`.
- Operator, condition, model/effort and all candidate/LLM/profile/probe/wall budgets.
- Runtime paths, physical/logical device mapping and environment overrides.
- Memory backend configuration (`memory.backend` = `skillbook` or `canonical`):
  Skillbook `memory_root`, `curation_mode`, initial `skills.json` hash, and
  authorized `source_run_dirs`; or canonical `experiment.memory_ids` and
  `memory_data/canonical.jsonl` inputs.

Use a timestamped new directory for each fresh run. Keep `controller.log`, the
frozen config, generated sources, original traces and normal controller artifacts.
[Artifacts](artifacts.md) describes the current layout and exit codes.

## Monitor and stop

```bash
tail -f "$EXP_RUN/controller.log"
tail -f "$EXP_RUN/events.jsonl"
```

A foreground `Ctrl-C` interrupts the owning controller. For unattended work,
use a supervisor that tracks the run's controller process group, enforces the
same wall deadline and cleans up descendants on shutdown. Detach that supervisor
under your site's process manager or tmux. A bare background shell or tmux
session is not a deadline/descendant-cleanup mechanism by itself.

Do not use a broad `pkill` or infer ownership from a process name. Record the
specific supervisor/controller PID when launching, then stop that owner through
the chosen process manager. Keep the failed/interrupted run's sources and traces.

## Resume

Use the same frozen config, runtime, memory endpoint and existing run directory:

```bash
python -m control_plane.cli run --condition full --operator Exp --device 0 \
  --config "$EXP_RUN/launch-config.json" --run-dir "$EXP_RUN" \
  >> "$EXP_RUN/controller.log" 2>&1
```

An existing run directory resumes its checkpoint; it is not a fresh launch.
The current protocol checks input/search-shape consistency and holds a single
run-owner lease. Use a new run directory for a changed model, runtime, memory
backend/input or search policy. A copied knowledge snapshot does not replace a
checkpoint, source store or native plugin queue.

## Slurm transport references

The repository includes `control_plane/config/experiment.slurm.example` as a
site-adaptable reference. Review its paths, device ACLs, images/launchers and
ownership handling before submission; no external shared-storage wrapper is
required by Getting started.

The unified isolated CannBench path currently rejects container evaluation.
Having Docker/Slurm transport code or a template does not validate that whole
combination. Validate a site's chosen runtime explicitly rather than copying a
previous machine's paths or device assumptions. Scheduler wall time and
controller wall time must agree, and resume must point at an existing checkpoint.
