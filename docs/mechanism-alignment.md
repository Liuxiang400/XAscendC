# Optional diagnostic and search mechanism experiments

This protocol applies only to CannBench MCTS. The unified planner flow, the
plan schema and controller-side profile collection are the baseline described in
[planning.md](planning.md); this document covers the remaining **opt-in**
mechanisms: the current-run mechanism ledger, the independent kernelpro search
profile and the controlled ablations. Default configs without these keys keep
the default search and no ledger. Do not change the mechanism protocol on
resume; use a new run. The controller writes the resolved
choices once to
`<run-dir>/mechanism_protocol.json`
(`{"mechanism_ledger_enabled", "search":
{virtual_child_enabled, virtual_child_policy, virtual_child_bonus, reward_mode,
reward_failed, reward_incorrect, select_beta, select_gamma, exploit_best_fraction,
repair_best_fraction, epoch_depth_enabled}}`), rejects a changed protocol on
resume and refuses to let an existing run without a protocol file acquire new
feedback mechanisms. Search state stays in the existing checkpoint.

## 1. Current-run mechanism ledger

Set `mcts.mechanism_ledger_enabled` to true. `mechanism_ledger.json` is rebuilt
from the current tree, immutable sources, controller-assigned plans and tool
trials at candidate boundaries and at run end. It records claimed changes,
formal parent/child case ratios, case-specific best observed sources across
branches, repeat hints and censored timeout observations. Failed candidates'
passed cases are clearly marked partial. Timing comparisons are historical, not
paired A/B; mechanism claims and timeout causes are not promoted to facts, and
agent/planner bottleneck statements stay inference-labelled.

The ledger is an **on-demand artifact**, not default prompt material: the
programmer's default feedback entry is `task/feedback_summary.json`, while the
search tree and the ledger remain available as
read-only references. Source/result references use the existing current-run
query service; the unified isolation policy denies raw historical source files,
while explicitly selected lessons remain permitted. A lesson may include a
bounded excerpt of the agent's own earlier candidate source through the audited
experience index; that excerpt is recall text only, not filesystem access.
C++ comments/spacing and
Python AST signatures identify likely repeated implementations. These
signatures are advisory and never replace exact archive deduplication or formal
grades. Delivery review reports `repeated_implementation_refs`; when the final
implementation repeats a known signature it asks for a new implementation or a
reasoned deviation (the reference is not a semantic-equivalence proof).
Final source retention stays unchanged.

## 2. Independent search profile and ablations

[mcts-kernelpro.json.example](../control_plane/config/mcts-kernelpro.json.example)
is a machine-independent **MCTS section fragment**, not a complete launch config.
Its search parameters are explicit JSON values; the controller does not select
defaults by profile name. Existing configs that used `search_preset` must remove
that field and copy the desired search parameters from this example.
Materialize a separate complete config using your existing machine configuration:

```sh
python3 - <<'PY'
import json
from pathlib import Path
base = json.loads(Path('control_plane/config/experiment.json').read_text())
profile = json.loads(Path('control_plane/config/mcts-kernelpro.json.example').read_text())
base['mcts'] = {**base.get('mcts', {}), **profile['mcts']}
target = Path('control_plane/config/experiment.kernelpro.json')
if target.exists():
    raise SystemExit('choose a new target; refusing to overwrite an existing config')
target.write_text(json.dumps(base, indent=2) + '\n')
PY
```

Pass that complete file through the normal `--config` / `--profile` entrypoints
and use a new run directory. Select empty memory IDs for an independent
from-zero comparison; machine runtime/environment check requirements still
apply. This materialization does not start a run.

The profile enables pure mean UCT, progressive widening
(root/failed C=2, success C=3, alpha=.5), a virtual child, and failed-child
pruning. It disables composite selection weights, incumbent/repair slot
reservations and hard depth/child caps. ROOT keeps the fixed initial-plan
behaviour in every profile: one candidate per planner-accepted architecture
slot, filled before coverage/UCT, and no ROOT expansion after those slots. The
manuscript specifies a mean prior and fair share of
visits but no exact virtual-child formula. This implementation records the
explicit convention `max(1, parent_visits/(children+1))`; it competes only
inside widening bounds. The author-identical arithmetic is therefore unresolved.
The uct virtual-child policy rechecks widening and remaining budgets at each
candidate slot; batches can be shorter than the configured ceiling. Current
default batch behavior remains unchanged. Planner calls are charged to the same
LLM session budget; profile collection keeps its own persisted budgets (see
[planning.md](planning.md)).

The default reward remains `bounded`. `reward_mode=paper_log` is a separate
opt-in ablation; absent explicit overrides it uses ln(speedup), incorrect -2 and
other candidate failures -3. At .00623x the valid reward is about -5.08, below
a compile failure, so changing rewards can materially change exploration.
Infrastructure failures remain void attempts in both modes. Reward and UCT
formulas themselves are unchanged by the planner/profiling refactor.

Run independent ablations with task, model, isolation/input policy, tool/workflow
versions, runtime/device, wall/LLM/candidate/collection/probe budgets and the
initial planning configuration fixed:

| Comparison | Change only |
|---|---|
| Ledger reuse | mechanism_ledger_enabled; profiling/search fixed |
| Virtual child | virtual_child_enabled; root and pure mean selection fixed |
| Selection policy | current composite/reservations versus pure mean UCT; other choices fixed |
| Reward | bounded versus paper_log; selection and expansion fixed |

Report generation/planner/profile-collection calls separately, case
regressions, repeat rate, ledger findings, cumulative best speedup at matched
resource checkpoints. Do not attribute a combined change to one knob. A
planner/prompt change is itself a change of comparison conditions (INV-06).

## 3. Removed mechanisms

The following mechanisms were deleted by the unified-planner change and are not
ablations any more:

* the mandatory `minimal_experiment`/`falsification` protocol in plans — each
  plan now carries one concrete change, target cases, validation focus and a
  short hardware risk; bottleneck statements are inference-labelled, not
  falsifiability paperwork;
* the separate profiler LLM role and the merged/separate role modes — profiling
  is controller-internal evidence and the unified planner owns diagnosis;
* the reactive/proactive diagnostic modes and `task/diagnostic_feedback.json`
  material — the controller collects a profile before optimization planning and
  the planner reads it; missing/failed collection is an explicit status;
* per-session profile-analysis budgets — replaced by the persisted run-level and
  per-planning collection budgets;
* saved-portfolio seed mode (`mcts.portfolio_seed_path`) — saved portfolio files
  and pre-planner checkpoints are rejected, not migrated;
* ROOT re-expansion (`mcts.root_reexpansion_enabled`) — removed because the
  opt-in mode produced no measured benefit (the paused reference run only ever
  reached two ROOT children and generated no re-expanded node), while it
  competed with the more useful rule that ROOT's planner-accepted initial-plan
  slots are filled first. The initial-slot priority is now the only behaviour:
  one candidate per planned slot before coverage/UCT, independent of progressive
  widening or `max_children_per_node`, and no ROOT expansion afterwards. There
  is no replacement key. A config that still sets the key is rejected with
  delete-the-key / new-run-directory guidance; a paused run whose protocol
  carried it must use a new run directory.

These are mechanism adaptations of [KernelPro v2](https://arxiv.org/html/2606.26453v2),
not a reproduction claim for its CUDA benchmark. Its CUDA profilers and SASS,
background LLM memory, online library retrieval, baseline roofline stage and
published experimental conditions are not all implemented here. Successful
unit tests, evidence replay and tool reads establish wiring, not improved agent
behavior or NPU speedup; those require subsequent controlled real runs.
