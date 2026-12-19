# Skillbook: cross-run experience store

CannBench MCTS cross-run experience uses a file-backed **Skillbook** under
`memory.skillbook.memory_root`. Same-run branch facts still use Search Memory
via `MemoryService` (controller injection). The legacy ReMe HTTP service and
Codex ReMe plugin path are retired.

## Configure

```json
{
  "memory": {
    "backend": "skillbook",
    "skillbook": {
      "memory_root": "/absolute/path/to/shared-skillbook",
      "recall_max_chars": 32000,
      "recall_top_k": 5,
      "curated_max_chars": 8000,
      "curated_top_k": 4,
      "max_recall_calls": 4,
      "max_source_calls": 4,
      "curation_mode": "curated",
      "source_run_dirs": []
    }
  }
}
```

Example: [memory-skillbook.json.example](../control_plane/config/memory-skillbook.json.example).

- Default policy (`curation_mode="curated"`, `max_source_calls=4`): maintains Tier 1 hardware rules (`hw-rule:<hw>:*`) and verified repair rules (`hw-repair:<hw>:*`), attaches 25–45 line `.cpp`/`.h` `code_snippet` windows online even when full `source_excerpt` exceeds size limits, keeps the highest-ranked `positive_recipe` per `(run_id, normalized_operator)`, and deduplicates/bounds `negative_pitfall` records by `(normalized_operator, failure_signature_hash)` (`"raw"` disables online curation).
- Cross-run-only recall: Skillbook always excludes current-run Tier 2 records and suppresses current-run Tier 1 `source_options`, expanding across pattern families and compute patterns when fewer than `top_k` distinct positive operators appear in-pattern.
- Empty library: create a new empty `memory_root` directory (store writes `skills.json` and `HANDBOOK.md` on first publish).
- Optional LLM-assisted curation & embeddings (see [memory-skillbook.json.example](../control_plane/config/memory-skillbook.json.example)): `SkillbookConfig` accepts `timeout_seconds` (`[1, 120]`, default `20`), `reflector_model`, `curator_model`, `openai_base_url`, `reflector_reasoning_effort` / `curator_reasoning_effort` (`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max` or `null`), `reflector_temperature` (`[0.0, 2.0]` or `null`), `curator_max_requests` (`[1, 32]`, default `8`), `embedding_enabled` (default `false`), and `embedding_model` (default `"text-embedding-3-small"`). When `OPENAI_API_KEY` or `ACE_OPENAI_API_KEY` is present and a model resolves, `AscendHandbookDistiller` distills entries via the configured OpenAI-compatible endpoint (`openai_base_url`, falling back to `OPENAI_BASE_URL` / `OPENAI_API_BASE` / code default); otherwise it falls back deterministically.
- Continual training: keep one shared `memory_root` across train21 tasks; grow `source_run_dirs` with campaign run directories only.
- `memory.reme` / `agent.reme` keys are rejected at config load.

## Write / recall

| Path | Owner |
|---|---|
| Controller `ExperiencePublisher.sync` / `finish` | Structured skills from evaluator/controller facts → `skills.json` |
| Agent MCP `recall_experience` / `read_experience_source` | Bounded search + authorized source reads (`max_source_calls` in `[0, 8]`, `0` disables source loading) |
| Journal | `run_dir/experience_publication.json` |
| Offline curation helper | `python3 scripts/curate_skillbook.py --campaign-root ... --output-curated ...` |

## Train batch

`scripts/train_batch.py prepare` sets `initial_state=shared_continual_training`,
`memory.skillbook.memory_root` from `--memory-root`, `curation_mode="curated"`,
and `max_source_calls=4` (Skillbook recall is always cross-run-only). Do not pass historical
`--source-run-dir` for a from-zero Skillbook campaign.
