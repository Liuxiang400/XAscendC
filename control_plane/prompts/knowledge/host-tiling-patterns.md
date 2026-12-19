# Host Tiling Patterns (dav_c220 / 910B2)
Revision: 20261129.1; generic Direct Launch host tiling (`op_plugin` / `platform_ascendc::PlatformAscendC`). Verify bounds in `ub-sync.md`, `axis-ownership.md`, and `dma-tail.md`.

1. **Query hardware capacity and core counts on host**:
   - Obtain `auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();` (or from `ge::PlatformInfo`).
   - Query `uint32_t aivNum = ascendcPlatform->GetCoreNumAiv();` (`48` on 910B2), `uint32_t aicNum = ascendcPlatform->GetCoreNumAic();` (`24` on 910B2), and `uint64_t ubSize = 0; ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);` (`~192 KB` on 910B2).
   - Budget total live UB bytes on host: sum every `TQue` (`depth * alignedTileBytes`, `depth=2` for double buffering) plus all `TBuf` scratchpads (`fp32` promotion buffers, `Reduce*`/`Tanh`/`Sigmoid` tmp buffers) and ensure `totalLiveUbBytes <= ubSize`.

2. **Generic `formerNum / tailNum` balanced partition**:
   - Given `totalUnits` independent work items and `usedCores = std::min<uint32_t>(totalUnits, aivNum)`:
     ```cpp
     uint32_t formerNum = totalUnits % usedCores;
     uint32_t tailLen = totalUnits / usedCores;
     uint32_t formerLen = tailLen + 1;
     // On device:
     uint32_t blk = GetBlockIdx();
     uint32_t count = (blk < formerNum) ? formerLen : tailLen;
     uint32_t start = (blk < formerNum) ? (blk * formerLen)
                                        : (formerNum * formerLen + (blk - formerNum) * tailLen);
     ```
   - Launch `usedCores` blocks (only `1` if `totalUnits == 1`) so every active core gets balanced work with disjoint `[start, start + count)` ownership.

3. **2D `(outer * aligned inner stripe)` splitting when `outer < 48`**:
   - When `outer < aivNum` (e.g., few batches/heads/rows) and `inner` is large enough (`inner >= 32`), splitting only `outer` leaves most of the `48` AIV cores idle.
   - Choose an aligned stripe width `W` (multiple of `alignElems = 32 / sizeof(T)`, e.g. start at `256` and halve `256 -> 128 -> 64 -> 32` while `outer * ceil(inner / W) < aivNum` and `W >= alignElems`):
     ```cpp
     uint32_t numStripes = (inner + W - 1) / W;
     uint32_t totalTasks = outer * numStripes;
     // Partition totalTasks across usedCores via formerNum/tailNum;
     // task id t maps to (outerIdx = t / numStripes, stripeIdx = t % numStripes),
     // colStart = stripeIdx * W, validCols = min(W, inner - colStart).
     ```
   - Each stripe owns a contiguous 32B-aligned inner slice `[colStart, colStart + validCols)`; use `DataCopyPad` (`DataCopyExtParams` in bytes) for the tail stripe when `validCols * sizeof(T)` is not a 32B multiple.
