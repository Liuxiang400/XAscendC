# LLM4AscendC subset stack

This independent stack supports a **20-task LLM4AscendC quick-mode
subset** using six-part CANN custom-op `.txt` files. It is not official
KernelBench coverage/scoring and does not use the CannBench submission tree or
ReMe adapter. [NOTICE.md](NOTICE.md) records source identity and input differences.
Reference task source is not distributed. Before running, obtain an LLM4AscendC checkout under suitable terms and run `python -m kernelbench_eval.import_task_specs /path/to/LLM4AscendC`; generated local specs are ignored by Git. Record the exact upstream revision and source hashes.

## Install and configure

Use the project/controller installation and model authentication from
[Getting started](../docs/getting-started.md#3-install-controller-model-cli-and-authentication).
The evaluator has a **separate** NPU Python environment and suite config. Its
recorded requirements use torch 2.1.0 / torch_npu 2.1.0.post12, unlike CannBench's
2.10.0 reference environment. Install a compatible CANN/driver/wheel combination
for your machine; do not replace an existing CannBench runtime in place.

```bash
export KB_EVAL="$EXP_WORK/kernelbench-eval"
python3.11 -m venv "$KB_EVAL"
"$KB_EVAL/bin/python" -m pip install -r kernelbench_eval/requirements.txt
export KERNELBENCH_CONFIG="$EXP_PROJECT/artifacts/configs/kernelbench-suite.json"
export KB_AGENT_CONFIG="$EXP_PROJECT/artifacts/configs/kernelbench-agent.json"
mkdir -p "$EXP_PROJECT/artifacts/configs"
python - <<'PY'
import json, os
from pathlib import Path
suite = json.loads(Path('kernelbench_eval/config/suite.json').read_text())
suite['eval_python'] = os.environ['KB_EVAL'] + '/bin/python'
suite['hardware']['cann_home'] = '/usr/local/Ascend/ascend-toolkit/latest'
with Path(os.environ['KERNELBENCH_CONFIG']).open('x') as stream:
    json.dump(suite, stream, indent=2)
config = json.loads(Path('control_plane/config/experiment.json').read_text())
config['controller'] = {'kind': 'linear'}
config['memory']['backend'] = 'canonical'
config['memory'].pop('reme', None)
config['performance_optimization'].update(max_agent_sessions=1, max_total_wall_time_seconds=1800)
with Path(os.environ['KB_AGENT_CONFIG']).open('x') as stream:
    json.dump(config, stream, indent=2)
PY
```

Adjust `cann_home` to the actual toolkit. `ASCENDC_EVAL_PYTHON`, when set, overrides
the suite's `eval_python`; unset a stale override before validation. Keep
`KERNELBENCH_CONFIG` exported so tool-service children inherit the chosen suite.
The generic agent config supplies the model, condition flags and budgets;
`kernelbench_eval/config/suite.json` separately owns NPU runtime settings.

## Validate and run

Inspect the bundled task names in `kernelbench_eval/config/operators.json`.
The batch planner can be checked without model/device work; pass condition names
explicitly because the historical batch default is not the current template:

```bash
python -m kernelbench_eval.run_batch --config "$KB_AGENT_CONFIG" \
  --conditions baseline full --devices "$EXP_DEVICE" --dry-run
python -m kernelbench_eval.controller --help
```

A single run uses the model and an idle runtime-visible physical NPU ID:

```bash
python -m kernelbench_eval.controller --condition full --operator softplus \
  --device "$EXP_DEVICE" --config "$KB_AGENT_CONFIG" --round first
```

This controller's device argument is passed directly to the subset runtime;
it is separate from CannBench's logical-device mapping. Check the selected card
before launching. Exit codes are 0 pass, 2 failure and 75 infrastructure failure.
Results are written under `artifacts/results/`, workspaces under
`artifacts/workspaces/`, and evaluation/profile evidence under
`artifacts/evaluations/` / `artifacts/profiles/`. Preserve source and raw traces.
A successful CannBench run does not validate this distinct evaluator.

`eval_ops.py` / `eval_core/` implement building and quick/profile evaluation
against the bundled `eval_manifests/`. `vendor/` contains pinned correctness and
profiler helpers. ReMe knowledge snapshots are not imported into this stack.
