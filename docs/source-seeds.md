# Source seed evaluation

`scripts/run_source_seed.py` is a maintenance entry for evaluating a supplied
submission through the existing MCTS controller and formal evaluation service.
It imports no verdict or historical score. The input is explicitly recorded as
`maintenance_assisted_source_seed`, rather than a fresh autonomous search.

```sh
python scripts/run_source_seed.py \
  --source-dir /absolute/path/to/submission \
  --provenance /absolute/path/to/provenance.json \
  --trace /absolute/path/to/original-programmer.jsonl \
  --operator GroupedMatmul --condition full \
  --config /absolute/path/to/launch-config.json --device 1 \
  --run-dir /absolute/path/to/new-run \
  --family cube-expert-tiled-gemm \
  --budget-seconds 3600 --max-measurement-retries 1
```

The provenance JSON requires a nonempty `reference` string and a `changes`
array of strings; additional source identity fields are retained. `--trace`
can be repeated to preserve raw origin or maintenance traces. `--source-dir`
contains the complete submission tree, including build and registration files.
The standard deterministic source packer excludes build products and rejects
symlinks. Archive and source-tree hashes are recorded separately.

The entry delivers at most one candidate, performs no model calls and keeps
candidate accounting distinct from actual LLM usage. The wall budget must be
positive and at most 7200 seconds; measurement retries are bounded to 0–3 and
use the same source. Formal failure remains a failure. A controller `SUCCESS`
may still have speedup ≤ 1; this entry exits 0 only for the existing formal
report contract's speedup > 1 result, 2 otherwise, or 75 for infrastructure
failure. A hardware-path claim still needs source and runtime evidence.

Run artifacts include `source_seed_manifest.json`, immutable source/trace
copies under `seed/`, source-delivery records under `sessions/`, normal
controller events/checkpoints/CAS/evaluations and `source_seed_result.json`.
The manifest binds task, lock, config, profile, device, provenance and budgets.
Use the same inputs and run directory to resume; changed inputs are rejected.
The normal run ownership guard and checkpoint/event replay stay active.

When the selected condition enables memory (`memory.backend=skillbook`, or
omitted), `scripts/run_source_seed.py` initializes `ExperiencePublisher` so
formal node observations and digest-verified implementation excerpts are
recorded in `experience_publication.json` (and mirrored under
`"experience_publication"` in `source_seed_result.json`; when `canonical` is
configured instead, `Skillbook` publication is inactive). Check
`experience_publication.json` and actual recall separately. The entry does not
override security decisions or turn incomplete performance into success.
