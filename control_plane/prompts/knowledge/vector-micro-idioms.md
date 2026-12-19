# Vector Micro-Idioms (dav_c220 / 910B2)
Revision: 20261129.1; generic `dav_c220` UB dataflow patterns. Check exact signatures in `c220-api-cheatsheet.md` and `c220-vec-math-cheatsheet.md`.

## 1. Two-level vector reduction without inner-loop `V_S`
Keep reduction and broadcast on `PIPE_V`; avoid `SetFlag/WaitFlag<HardEvent::V_S>` + `GetValue()` inside loops:
```cpp
// Stage 1: per-repeat reduction over aligned chunk (256B = 64 floats)
WholeReduceMax(chunkVal, tileFp32, mask, repeatTime, 1, 1, 8);
PipeBarrier<PIPE_V>();
// Stage 2: final tree collapse to lane 0, then broadcast back to vector width
WholeReduceMax(finalVal, chunkVal, repeatTime, 1, 1, 1, 8);
PipeBarrier<PIPE_V>();
Brcb(bcastBuf, finalVal, 1, BrcbRepeatParams{1, 8}); // or Duplicate after single outer sync
```
Use `ReduceMax`/`ReduceMin`/`ReduceSum` with `sharedTmpBuffer` when a single vector-length collapse suffices, and insert `PipeBarrier<PIPE_V>()` only between dependent stages.

## 2. UB small-tile micro-reordering (`1 < inner < 32`)
When the trailing contiguous dimension `inner` is narrower than one 32B block, avoid multi-launch `Transpose -> Compute -> Transpose` GM round-trips (`launch_count >= 3`):
- Load `R` consecutive rows (`R * inner` elements) into UB with `DataCopyPad` (`DataCopyExtParams` with `blockLen = inner * sizeof(T)` and `dstStride = 0` or packed UB stride) so each row starts 32B-aligned inside UB (`stride32B`).
- Reorder/gather lanes inside UB across the `R`-row tile so the compute axis becomes contiguous in UB registers/buffers, execute vector ops at full vector width, and write back in one launch.

## 3. `bfloat16_t` / `half` -> `float` two-stage compute & accumulation
On `dav_c220`, `bfloat16_t` lacks native vector arithmetic, and `half` accumulates rounding error in reductions/transcendentals:
```cpp
LocalTensor<float> work = calcBuf.Get<float>(); // separate TBuf; never alias src/dst across widths
Cast(work, inLow, RoundMode::CAST_NONE, count);
PipeBarrier<PIPE_V>();
// Run arithmetic / Exp / Ln / Sqrt / ReduceSum / Axpy in float on `work`
...
PipeBarrier<PIPE_V>();
Cast(outLow, work, RoundMode::CAST_RINT, count); // verify RoundMode in installed headers
```

## 4. Single-launch UB-resident state streaming across long tiles
For sequential updates across an axis of length `L` when `inner >= 32` is contiguous:
- Assign each core an exclusive aligned inner stripe `[s0, s0 + W)` (shrink aligned `W` if `outer * ceil(inner / W) < 48`).
- Keep running state `LocalTensor<float> state` resident in a `TBuf` across `t = 0 .. L - 1`:
  1. `DataCopyPad` slice `t` (`W * sizeof(T)` bytes) into double-buffered `TQue` `inQueue`.
  2. `DeQue` slice, promote to `float` if needed, update `state` and `outSlice` with `PIPE_V`.
  3. `EnQue`/`DeQue` `outQueue` and `DataCopyPad` `outSlice` to GM (`blockLen = validW * sizeof(T)`).
