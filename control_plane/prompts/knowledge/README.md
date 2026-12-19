# Device correctness knowledge
Revision: 20261028.1. This is declared generic task material, without historical candidate solutions.

Correctness begins with exclusive physical output ownership, a legal data path, synchronization and bounded live resources. Scalar GM writes may share 64-byte DCache lines across logically distinct elements. Skipped elementwise indices checks prove no equality; absent gather/range records remain unknown.

Read the relevant entry before editing: gm-cache.md (scalar GM), axis-ownership.md (non-last axis), dma-tail.md (alignment/tails), ub-sync.md (capacity/queues), dtype-api.md (API/product limits), c220-api-cheatsheet.md (primary dav_c220 signature and dtype lookup before grepping SDK headers), c220-vec-math-cheatsheet.md (dav_c220 reduce/broadcast/math/RoundMode/DataCopy unit lookup), patterns.md (supplied Add/Sqrt), matmul-cube.md (Cube/Matmul host tiling + kernel skeleton), cube-vector-fusion.md (MIX_AIC vs separate dispatch, CO1 writeback boundaries, MultiCoreMatmulTiling workspace), vector-micro-idioms.md (two-level reduce, UB micro-reordering, fp32 promotion, UB-resident state streaming), host-tiling-patterns.md (former/tail balance, PlatformAscendC queries, 2D stripe splitting). Each entry states applicability and a verification method. Documentation versions differ from the runtime; check c220-api-cheatsheet.md and c220-vec-math-cheatsheet.md first, then verify local headers if needed and record runtime identity. UB/DMA is an available data path, not a mandatory design for every kernel. A nominal Cube architecture needs the Matmul API wired into the dispatched launch; an unwired branch is a scalar kernel.
For optimize turns and vector bottlenecks, also read vector-perf.md (dav_c220 PipeBarrier batching, scalar sync avoidance, AI_VECTOR_CORE/Block Dim dispatch, regime-aware single-launch fusion).

Self-check reminders before compile/smoke:
- Non-contiguous or strided tensors: verify element vs 32B-block (`DataCopy`) vs byte (`DataCopyPad`) stride units and tail write bounds.
- Accumulation outputs: explicitly zero-initialize output GM (host/kernel clear) before any `SetAtomicAdd` or multi-pass accumulation.
- Precision: promote `half`/`bfloat16_t` inputs to `float` (`Cast(..., RoundMode::CAST_NONE, count)`) for reductions, divisions, and transcendental chains.
