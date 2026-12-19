# Source and artifact notices

The root [MIT license](../LICENSE) records the framework license declared by the
project. Check the notices for each input when preparing a distribution; the root
license does not grant additional rights to third-party or separately generated material.

| Material | Provenance and release treatment |
| --- | --- |
| Frozen CannBench tasks | [Snapshot provenance](../cannbench_tasks/README.md) and [included license](../cannbench_tasks/LICENSE). Keep the original notices and the input hashes. |
| External CannBench evaluator | Separate [fork](https://github.com/Liuxiang400/cann-bench); use the evaluator repository's own license/notices. The [release manifest](../release-manifest.json) records the staged pin and combined tree. The [ArgMax patch notice](../release/NOTICE.md) identifies its unchanged repair diff and CANN license. |
| Diagnostic profiler | Not included. Users must separately obtain a compatible package and verify its terms; see [runtime backends](runtime-backends.md). |
| CANN headers | `vendor/cann_headers/` contains Huawei files under the [CANN Open Software License v2](../cannbench_tasks/LICENSE), subject to its Huawei AI processor/software use restrictions. Preserve file notices. The root MIT license applies only to framework-owned code. |
| Six-part resources | See [subset scope](../kernelbench_eval/NOTICE.md) and [vendor provenance](../kernelbench_eval/vendor/README.md). Vendored Python files retain [Apache-2.0 notices and license](../kernelbench_eval/vendor/LICENSE-APACHE-2.0); LLM4AscendC reference source is not distributed; users must provide their own checkout under applicable terms. |
| Historical memory snapshot | Historical snapshots (if archived separately offline) contain experimental notes and historical references, not a blanket license for candidate source or conversations. Do not treat scores or unverified model interpretations as transferable facts. |
| Generated candidates, traces and results | Record source, authorship/provenance, allowed recipients and transformation history for the particular bundle. Keep private originals separate. Export only reviewed material; remove secrets and private provider/session configuration. Publish original/derived hashes distinctly. |

Cite the software using [CITATION.cff](../CITATION.cff), plus the exact revision,
evaluator, task lock, environment and measurement protocol for an empirical result.
