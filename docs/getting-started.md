# Getting started

This guide sets up CannBench MCTS on a new Linux Ascend host. Start in **Bash**
and keep the exported variables in the same shell. Machine paths are created below; provide your own model access and
choose an idle NPU. Nothing reads an old run directory or machine config.

## 1. Host prerequisites

The reference environment is Linux/aarch64, Python 3.11, Ascend 910B2, CANN
8.3.RC2, torch/torch_npu 2.10.0, Node.js 22 and Codex CLI 0.162.1. Driver, CANN
and torch_npu versions must be compatible. Install the hardware stack using
[Ascend's documentation](https://www.hiascend.com/document), then load its shell
environment. Landlock must be enabled in the kernel; unsupported isolation
fails explicitly. macOS/CPU machines can run unit tests and copy memory, but
cannot run this NPU evaluation path.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
command -v git python3.11 node npm cmake g++ msopgen msprof
npu-smi info
```

## 2. Clone the project and the supported harness

Use a source checkout that includes the release manifest and the [reviewed patch](../release/NOTICE.md).
Start in a new workspace. The public staged harness and the two-file ArgMax
repair have separate identities recorded in [release-manifest.json](../release-manifest.json).

```bash
mkdir -p "$HOME/ascendc-work"
cd "$HOME/ascendc-work"
git clone https://github.com/Liuxiang400/XAscendC.git
cd XAscendC
export EXP_PROJECT="$(pwd -P)"
export EXP_WORK="$(dirname "$EXP_PROJECT")"
export EXP_CANN="$EXP_WORK/cann-bench"
export EXP_EVAL="$EXP_WORK/cannbench-eval"
export EXP_RELEASE="$EXP_WORK/cannbench-runtime"
export EXP_TOOLS="$EXP_WORK/tools"

git clone --branch ascendc-exp https://github.com/Liuxiang400/cann-bench.git "$EXP_CANN"
git -C "$EXP_CANN" checkout --detach ba5d7f9b740de83286cd54e0cfa17c301c817590
(
  set -eu
  cd "$EXP_CANN"
  test -z "$(git status --porcelain)"
  test "$(git rev-parse HEAD)" = 'ba5d7f9b740de83286cd54e0cfa17c301c817590'
  repair="$EXP_PROJECT/release/cannbench-argmax-index.patch"
  printf '%s  %s\n' '35e1a9455eba7f3712d56c25de834e8a385133830a973051dd215c59d2994e79' "$repair" | sha256sum -c -
  git apply --check --index "$repair"
  git apply --index "$repair"
  test "$(git write-tree)" = 'abe5fc01e392fde412a5baf4e4db950f479e07e5'
)

```

Record project/harness `git rev-parse HEAD`, `git status --porcelain`, and the
patch or a reviewed content manifest for a dirty tree. A git commit by itself
does not identify the generated runtime copy. Keep its `release.json` after
step 4. This recipe uses a source checkout; a standalone wheel containing all
runtime resources has not been accepted.

The clone now has two intentional staged changes. Keep the base commit, patch
SHA-256 and combined tree hash with your run. Prepare the evaluation runtime
from **this checkout**. Verify the checker digest and run the controls described
in the [ArgMax acceptance record](release-status.md#argmax-checker). This setup
has been reproduced through CPU checks and workspace preparation. Target-host
acceptance also requires step 7 and a real bounded candidate run.

## 3. Install controller, model CLI and authentication

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
mkdir -p "$EXP_TOOLS"
npm install --prefix "$EXP_TOOLS/codex" @openai/codex@0.162.1
export EXP_CODEX="$EXP_TOOLS/codex/node_modules/.bin/codex"
export EXP_CODEX_HOME="$EXP_WORK/codex-provider"
mkdir -p "$EXP_CODEX_HOME"
```

For a **new provider home**, create `config.toml` containing:

```toml
cli_auth_credentials_store = "file"
```

Use `CODEX_HOME="$EXP_CODEX_HOME" "$EXP_CODEX" login`, or the API-key login
from the [official authentication guide](https://learn.chatgpt.com/docs/auth).
The framework copies `auth.json` into each isolated session; an OS-keyring-only
login is insufficient for that copy. See [Codex CLI installation](https://learn.chatgpt.com/docs/codex/cli).

For a custom Responses-compatible provider, also put its routing in that home:

```toml
model_provider = "experiment"
[model_providers.experiment]
name = "Experiment provider"
base_url = "https://YOUR_PROVIDER/v1"
env_key = "ASCEND_LLM_API_KEY"
wire_api = "responses"
```

Export `ASCEND_LLM_API_KEY` in the launching shell using your own secret source.
Choose a model and effort the provider actually supports; the template's model
is not an account entitlement. Credentials stay outside Git/config artifacts.
Provider routing and auth are copied; unrelated base Codex settings are not.

```bash
"$EXP_CODEX" --version
CODEX_HOME="$EXP_CODEX_HOME" "$EXP_CODEX" login status
export EXP_MODEL='replace-with-a-model-you-can-use'
export EXP_EFFORT='high'
export EXP_DEVICE=0  # choose an idle runtime-visible physical device
```

Before using the NPU, verify your own model access with a small read-only CLI
request in an empty directory. This invokes the model and consumes usage:

```bash
mkdir "$EXP_WORK/model-check"
cd "$EXP_WORK/model-check"
CODEX_HOME="$EXP_CODEX_HOME" "$EXP_CODEX" exec --skip-git-repo-check \
  --sandbox read-only --model "$EXP_MODEL" -c "model_reasoning_effort=\"$EXP_EFFORT\"" \
  'Reply with READY only.'
cd "$EXP_PROJECT"
```

## 4. Prepare the separate evaluation runtime

The controller needs PyYAML; the evaluator needs the full CANN/PyTorch/build
stack. Do not install generated candidate wheels into this base environment.
The harness requirements select its published package mirror; adapt the mirror
only if needed for your network while retaining compatible package versions.

```bash
python3.11 -m venv "$EXP_EVAL"
"$EXP_EVAL/bin/python" -m pip install \
  'pip==26.2.1' 'setuptools==83.0.0' 'wheel==0.47.0' 'pybind11==3.1.0'
"$EXP_EVAL/bin/python" -m pip install -r "$EXP_CANN/requirements.txt"
"$EXP_EVAL/bin/python" -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__)'
python tests/integration/prepare_runtime.py \
  --python-root "$EXP_EVAL" --harness "$EXP_CANN" --destination "$EXP_RELEASE"
```

`EXP_RELEASE` must be new and have enough space for a copy of the dependency
environment. This command removes installed candidate packages from the copy,
audits it and adds CPU/NPU correlation setup,
and writes `release.json`. It leaves the source environment and checkout intact.
Diagnostic profiling is unavailable unless you separately obtain a compatible profiler package and pass `--profiler-runtime /path/to/kernel_eval/profiler`. See [runtime backends](runtime-backends.md). Do not move or update this release during a run.

## 5. Generate your machine config and restore the task lock

The following creates the untracked machine config only when it does not exist.
It selects MCTS explicitly and gives the first run a **one-candidate / three-LLM-
session / one-hour** cap. This is an installation check budget, not a research
result or a production search policy. Wall time can end the run before a
candidate completes; a budget ending does not prove success.

```bash
python - <<'PY'
import json, os, shutil
from pathlib import Path
root = Path(os.environ['EXP_PROJECT'])
config = json.loads((root / 'control_plane/config/experiment.json.example').read_text())
config['controller'] = {'kind': 'mcts'}
config['agent'].update(
    backend='codex', python=str(root / '.venv/bin/python'),
    codex_binary=os.environ['EXP_CODEX'], codex_home=os.environ['EXP_CODEX_HOME'],
    model=os.environ['EXP_MODEL'], effort=os.environ['EXP_EFFORT'],
    session_timeout_seconds=900, allow_subagents=False,
)
config['backends']['planner']['session_timeout_seconds'] = 300
config['cannbench'].update(repository=os.environ['EXP_CANN'], state_root=str(root / 'cannbench_state'))
config['cannbench']['runtime'].update(
    backend='host_staged_eval', profiler_backend='host_staged_eval', profiler_transport='host',
    docker_image='host-staged-eval', profiler_image='host-diagnostic-profiler',
)
config['deployment']['experiment']['physical_devices'] = [int(os.environ['EXP_DEVICE'])]
node_root = str(Path(shutil.which('node')).resolve().parent.parent)
config['experiment'].update(
    isolation_launcher=str(root / 'scripts/isolated_agent.py'),
    evaluation_runtime_root=os.environ['EXP_RELEASE'] + '/python',
    evaluation_harness_root=os.environ['EXP_RELEASE'] + '/harness',
    runtime_read_roots=[str(root / '.venv'), node_root, os.environ['EXP_TOOLS'] + '/codex/node_modules'],
    memory_ids=[],
)
config['memory']['backend'] = 'skillbook'
config['memory'].setdefault('skillbook', {})['memory_root'] = str(root / 'skillbook_memory')
config['run_budget_seconds'] = 3600
config['mcts'].update(
    planner_max_families=1, min_family_candidates=1,
    probe_enabled=True, max_probes_per_session=1,
    max_profile_collections_per_planning=1,
)
path = root / 'control_plane/config/experiment.json'
with path.open('x') as stream:
    json.dump(config, stream, indent=2)
print(path)
PY
python -m control_plane.cli check-config --config control_plane/config/experiment.json --condition full --device 0
python scripts/cannbench.py --config control_plane/config/experiment.json restore-tasks cannbench_tasks/manifest.json
python scripts/cannbench.py --config control_plane/config/experiment.json catalog
python scripts/cannbench.py --config control_plane/config/experiment.json prepare Exp "$EXP_WORK/exp-workspace-check"
```

Expected: config selects MCTS/Codex/host; catalog has **53 operators and 1,060
cases**; preparation creates `submission/`, `task/` and a pinned teaching
reference. These commands use no LLM or NPU. Config inspection checks routing
and schema; it is not a runtime availability check. Restore checks the included
[official 1.1.2 snapshot](../cannbench_tasks/README.md) and preserves its original
lock under `cannbench_state/official-tasks/1.1.2/`. This step is offline and
idempotent for an identical intact installation. The live API now defaults to
2.0.0, so online `sync` intentionally rejects this pinned profile. Use the
explicit snapshot for this release; do not adopt a different season or rewrite
hashes to bypass that check.

## 6. Configure Skillbook memory

The example config selects `memory.backend="skillbook"`. Replace
`memory.skillbook.memory_root` with a fresh empty directory before a run that
has the condition `memory` flag on. Each campaign should use its own
`memory_root`. See [Skillbook](skillbook.md). `memory.backend="canonical"`
selects the JSONL route instead.

No credentials or external memory services are required. Legacy `memory.backend=reme`
is retired; use `memory.backend=skillbook` with CannBench MCTS/Codex.

## 7. Verify runtime and isolation

Export the same release to every feedback path, including probe/profile:

```bash
export ASCEND_EXP_EVAL_LAUNCHER="$EXP_PROJECT/scripts/host_eval_launcher.sh"
export ASCEND_EXP_EVAL_PYTHON="$EXP_RELEASE/python/bin/python3"
export ASCEND_EXP_CANN_BENCH_REPO="$EXP_RELEASE/harness"
export ASCEND_EXP_PROFILER_PYTHON="$ASCEND_EXP_EVAL_PYTHON"
bash scripts/host_eval_launcher.sh --check-imports
ASCEND_RT_VISIBLE_DEVICES="$EXP_DEVICE" bash scripts/host_eval_launcher.sh --preflight
python -m unittest discover -s tests -t . -p 'test_*.py' -q
python scripts/import_smoke.py
ruff check --select F821 cannbench_adapter control_plane kernelbench_eval scripts tests tool_services
python scripts/check_undefined_names.py
```

`--preflight` allocates/synchronizes a tiny tensor on the selected card, so first
confirm it is idle. It checks device initialization, not operator correctness.
Unit tests also exercise the Linux isolation boundary; ordinary discovery skips
explicit device acceptance. An optional [full-chain device check](runtime-backends.md#unified-isolation-and-explicit-environment-checks)
requires a trusted submission supplied by you; that fixture is not a hidden
requirement for the first controller run. Do not claim full NPU acceptance from
imports/unit tests alone.

## 8. Run one operator and inspect the result

This command invokes your model and the selected NPU within the configured
budget. `--device 0` is the logical index into `[EXP_DEVICE]`, not necessarily
physical card 0. Use a new run directory for a fresh run:

```bash
export EXP_RUN="$EXP_PROJECT/artifacts/mcts/full/exp/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$EXP_RUN"
cp control_plane/config/experiment.json "$EXP_RUN/launch-config.json"
python -m control_plane.cli run --condition full --operator Exp --device 0 \
  --config "$EXP_RUN/launch-config.json" --run-dir "$EXP_RUN" \
  > "$EXP_RUN/controller.log" 2>&1
```

Exit codes are `0` pass, `2` candidate/task failure and `75` infrastructure
failure. Read `controller.log`, `events.jsonl`, `evaluations/`, `workspaces/`
and the result in `artifacts/cannbench/results/full/exp.json`. Incomplete
performance remains partial; a memory note or agent claim does not make it a
formal pass. Keep all candidate source and original traces, including failures.
[Artifact paths](artifacts.md) explain the reports and identity fields.

For more search, create a new config/run with an explicit top-level
`run_budget_seconds`; search shape and tool enablement are separate policies.
Some `0` values mean unlimited only where [configuration](configuration.md)
says so. MCTS is the only CannBench controller; `controller.kind=linear` is
rejected. Device/runtime setup remains the same.

## 9. Stop, resume, or use the independent subset stack

Resume with the same frozen config and existing `--run-dir`; it restores the
checkpoint rather than starting fresh. Change model, memory endpoint, runtime
or search policy only in a new run. For long detached runs, use a supervisor
that owns the process group; [launch and resume](cluster.md) explains device
ownership and shutdown. Do not kill unrelated processes or delete source/traces.

The [LLM4AscendC subset guide](../kernelbench_eval/README.md) covers the separate
20-task evaluator, its own runtime config and six-part `.txt` submission format.
Its results and Skillbook support must not be inferred from a working CannBench run.
