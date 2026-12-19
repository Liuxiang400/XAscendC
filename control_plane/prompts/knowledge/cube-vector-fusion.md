# Cube/Vector Fusion and MIX_AIC Rules (dav_c220 / 910B2)
Revision: 20261129.1; `dav_c220` (`__NPU_ARCH__==2201`, Ascend 910B2: 24 AIC, 48 AIV, 1:2 Cube-to-Vector ratio). Verify `Accelerator Core` and `Block Dim` via `probe_perf`, and combine with `matmul-cube.md`.

1. **Dispatch selection (`AI_VECTOR_CORE` vs `AI_CUBE` vs `MIX_AIC`)**:
   - Pure vector kernels must carry `__global__ __aicore__ __vector__` so runtime dispatches `AI_VECTOR_CORE` (up to 48 AIV blocks) rather than `MIX_AIC`, which reduces effective vector concurrency and adds synchronization overhead.
   - Pure contraction kernels without vector epilogues should stay Cube-only; use `MIX_AIC` (`KERNEL_TYPE_MIX_AIC_1_2` / `CrossCoreSetFlag` + `CrossCoreWaitFlag`) only when fusing substantial elementwise/reduction post-processing that outweighs a second launch or avoids writing a large intermediate matrix to GM.
   - If the vector epilogue is tiny or intermediate buffers are small, compare fused `MIX_AIC` against separate `AIC + AIV` launches via `probe_perf` (`aic_mac_ratio`, `aic_mte1_ratio`, `aic_fixpipe_ratio`, `aiv_vec_ratio`).

2. **Cube `CO1 -> GM` writeback alignment and boundaries**:
   - `Matmul` accumulates in `CO1` (L0C) and writes out via Fixpipe (`IterateAll` or `Iterate` + `GetTensorC`) in `CubeFormat::ND` or `NZ`.
   - Always clamp edge tiles with `SetTail(singleM, singleN, singleK)` so non-multiple `M/N/K` shapes never overwrite adjacent GM output rows/columns.
   - Align per-core/per-subblock GM staging slices to 64B cache-line (or 512B Fixpipe) boundaries and verify exclusive `M x N` tile ownership across `GetBlockIdx()` and `GetSubBlockIdx()`.
   - Never let AIV consume `CO1 -> GM` intermediate data before the corresponding `CrossCoreSetFlag` / `CrossCoreWaitFlag` or `GetTensorC` completion barrier.

3. **Host `MultiCoreMatmulTiling` workspace in Direct Launch**:
   - Direct Launch provides no framework-managed temporary workspace: compute tiling on host with `MultiCoreMatmulTiling tilingApi(*ascendcPlatform)` (`SetDim`, `SetAType`, `SetBType`, `SetCType`, `SetOrgShape`, `SetShape`, `SetBias`, `SetBufferSpace(-1, -1, -1)`, `GetTiling(tilingData)`).
   - Query `MultiCoreMatmulGetTmpBufSizeV2(tilingData, bufSize)` and `ascendcPlatform->GetLibApiWorkSpaceSize()`; allocate any required device scratch with `at::empty(...)` in `op_plugin` and pass its `GM_ADDR` explicitly into the kernel launch.
   - On device, pass a mutable local `AscendC::tiling::TCubeTiling` (never `constexpr`/`const TCubeTiling*`) to `Matmul::Init(&tiling, &pipe)`.
