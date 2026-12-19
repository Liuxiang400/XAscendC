# CannBench ArgMax index checker patch

`cannbench-argmax-index.patch` is the unchanged two-file diff from the separate CannBench repair commit `dfbb2510c85e4c498b09682fc7a10c1b7dcdbf5f` against its parent `3f6310c812cb4bf5d38ec9923294191d8a1e2bff`. It updates `src/kernel_eval/eval/index_check.py` and `tests/ut/test_index_check.py` to validate index-only outputs, including `value_reduce=amax`. It applies to the clean [staged evaluator source](https://github.com/Liuxiang400/cann-bench/tree/ba5d7f9b740de83286cd54e0cfa17c301c817590).

The source files bear the notice **Copyright (c) 2026 Huawei Technologies Co., Ltd.** and the CANN Open Software License Agreement Version 2.0. The repair commit records **ilya** as its author. Distribute the patch with these notices and the [CANN license text](../cannbench_tasks/LICENSE), which matches the staged fork's LICENSE byte for byte. The framework's own license applies separately.

Patch SHA-256 `35e1a9455eba7f3712d56c25de834e8a385133830a973051dd215c59d2994e79`. The [setup recipe](../docs/getting-started.md#2-clone-the-project-and-the-supported-harness) checks the entire resulting Git tree as well as the patch bytes.
