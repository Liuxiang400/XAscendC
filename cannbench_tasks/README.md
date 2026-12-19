# Frozen CannBench tasks: official-tasks 1.1.2 / 910b2

This snapshot supplies the **53 operators and 1,060 cases** used by this
release. It contains the original `lock.json` and its checked `tasks/` tree,
including the original official baseline metadata. It contains no candidates,
experiment checkpoints or machine configuration.

The live API now defaults to Season2 / 2.0.0. Keep the existing online `sync`
version checks; restore this explicitly frozen input for this release:

```bash
python scripts/cannbench.py --config control_plane/config/experiment.json \
  restore-tasks cannbench_tasks/manifest.json
python scripts/cannbench.py --config control_plane/config/experiment.json catalog
```

Restore is offline. It checks archive and original lock SHA-256, task-tree and
metadata hashes, profile identity, operator count and parsed case count. A new
state directory is published only after validation. An identical intact
installation is idempotent; a different, modified or partial one is rejected.
Archive links and unsafe paths are rejected. See [Getting started](../docs/getting-started.md).

## Provenance

The original ascend-910b2-host lock was preserved alongside the 2026-10-20 baseline
collection. On 2026-10-22, the official
[version-specific reference download](https://cannbench.com/api/benchmarks/official-tasks/reference?version=1.1.2)
and `tasks/metadata/910b2.json` from upstream commit
`6027d1131cbf18bd5d89c8f542a6ba13bd34c9e7` reproduced its hashes exactly:

| Input | SHA-256 |
| --- | --- |
| Task tree | `07e2101ec7bc64925c23e880ab73e843868b206b04bff9327c7597543fc43be1` |
| Hardware metadata | `e6d942f1900c21ee700d9727ae894b0421c92f4a9fe66310175f515782c6e678` |

The original lock bytes and task bytes are unchanged. Downloaded ZIP container
bytes differ from the original ZIP hash recorded in that lock; the manifest
records the new download and the portable archive hashes separately. Archive
identity and task-tree identity have different meanings.

This freezes the original evaluation input. It does not upgrade the framework
to Season2 or guarantee future online submission acceptance. The source tasks
remain under the [CannBench upstream license](https://github.com/Liuxiang400/cann-bench/blob/ba5d7f9b740de83286cd54e0cfa17c301c817590/LICENSE).
