# Vector pipeline and multi-launch performance (dav_c220 / 910B2)
Revision: 20261127.1; `dav_c220` (`__NPU_ARCH__==2201`, 910B2). Verify `Accelerator Core`, `Block Dim`, `Wait Time(us)` and `aiv_scalar_ratio`, `launch_count` via `probe_perf`.

1. **PipeBarrier discipline.** `PipeBarrier<PIPE_V>()` serializes `PIPE_V` and stalls issue inside tight loops.
   - Insert `PipeBarrier<PIPE_V>()` only at true RAW/WAW/WAR hazards on the same UB buffer; use separate `TBuf`/`LocalTensor` slices and batch independent ops (`Compare`, `Select`, `Min`, `Max`, `Adds`, `Cast`).

2. **Avoid scalar-pipe sync inside tile loops.** `ReduceSum` + `V_S` sync + `GetValue()` in inner loops stalls `PIPE_V` (`aiv_scalar_ratio`, `Wait Time(us)`).
   - Keep inner scan/reduction/selection on vector pipes (`Compare`, `Select`, `Min`/`Max`, `Sort32`, `MrgSort`; see `c220-api-cheatsheet.md`). Hoist scalar offsets or overlap via double-buffered `TQue`.

3. **Pure-vector dispatch (`AI_VECTOR_CORE`) & block utilization.**
   - Annotate pure vector kernels `__global__ __aicore__ __vector__` (unless Cube/Matmul; see `matmul-cube.md`).
   - Verify `AI_VECTOR_CORE` (not `MIX_AIC`) and target `Block Dim == 48` when independent work exists.

4. **Regime-aware single-launch fusion (`inner == 1` vs non-last-axis).**
   - **Last-axis (`inner == 1`)**: contiguous vector scan/reduction; avoid redundant `PipeBarrier<PIPE_V>()` and inner-loop `V_S` sync.
   - **Non-last-axis large contiguous inner (`inner >= 32`)**: partition across contiguous inner stripes of width `W`, stream sequentially along the reduction/scan axis keeping state vectors resident in UB, in a **single kernel launch** (forbid `Transpose -> Compute -> InverseTranspose` GM round-trips or large-stride `DataCopyPad` column-gathering loops across rows on large matrices). **Adaptive stripe width**: when `outer * ceil(inner / W) < 48`, shrink aligned `W` (`256 -> 64` or `32`) to saturate `48` AIV cores; keep exclusive ownership (`axis-ownership.md`, `dma-tail.md`).
   - **Small non-last inner (`1 < inner < 32`)**: batch consecutive rows/lanes into aligned UB tiles or micro-transpose inside UB to avoid narrow-vector underutilization.
