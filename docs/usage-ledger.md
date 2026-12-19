# Observed model usage: offline receipt ledger

`scripts/usage_ledger.py` counts actual `token_usage_record` entries in retained **Codex provider rollouts**. It reads a local snapshot only; it does not make requests, start or stop experiments, access machine credentials, estimate prices, or backfill missing usage. This is an LLM token ledger, not a measurement of NPU time, tool waits, electricity or a complete bill.

```sh
python3 scripts/usage_ledger.py --run-dir /path/to/stopped-mcts-run --output /tmp/new-ledger.json
```

Discovery uses `run.json:run_id`, known `sessions/candidate-*.json` identities, and `workspaces/candidate-*/codex_home/sessions/YYYY/MM/DD/rollout-*.jsonl` plus the corresponding `planning_workspaces/<phase>-<number>/...` path. An identified session without provider receipts is listed with `observed_tokens: null`. Basic discovery deliberately does not recursively inspect global or shared Codex homes. For detached historical copies, other workspace layouts, or ReMe native **provider receipt streams in the same record format**, pass explicit role/session associations and verify their identity from session metadata and the experiment manifest:

```sh
python3 scripts/usage_ledger.py --run-id my-historical-run \
  --rollout planner optimize-0006 /offline/copy/rollout-001.jsonl \
  --rollout programmer candidate-0007 /offline/copy/rollout-002.jsonl \
  --output /tmp/new-historical-ledger.json
```

`--rollout` can also supplement `--run-dir`. Supported roles: `planner`, `programmer`, `reme-native`. Treat these associations as caller-supplied for explicit inputs; a copied filename alone does not prove the attribution. Do not mix independent runs. Outputs are exclusively created, never overwritten. Omitting `--output` prints the ledger to stdout. Absolute paths, prompts, tool arguments and tool outputs are not included.

For each receipt, the ledger records the role/session, response ID, file index, line and numeric counters; each file has its content SHA-256 and native session ID if present. Duplicate response IDs within this run count once; conflicting usage or ownership is refused. Native cumulative `event_msg/token_count` is an independent, per-file cross-check on fields actually present. It is **never added** to provider usage. `false` can indicate incomplete copied history or mixed measurement scope: inspect before using the sum. Malformed JSONL lines are counted (usage on such lines remains unknown).

- **Input** includes cached input. Uncached input is input minus cached; output includes reasoning. Cache-write and reasoning counts are reported separately, never added to input+output. Explicit zero is preserved.
- A missing counter in any observed receipt makes that counter's aggregate `null`; no receipts gives `observed_tokens: null`. `observed_responses: 0` means zero *identified receipts*, not zero calls. Missing ReMe native usage, retries without receipts, interrupted sessions, unknown providers and unretained rollouts are not assigned zeros.
- `coverage` counts identified role/session pairs in the selected scope, not all calls made. The complete system total is always unknown from these files alone. Grouping helpers must not pass full-system savings off as observed planner/programmer savings.
- `--run-dir` expects the current workspace layout, not heterogeneous historical folders. Keep the file list, role/session assignment and hashes with the experiment. Raw rollouts can contain private session data and are retained at source; the ledger is a derivative. Review identifiers before sharing it.
