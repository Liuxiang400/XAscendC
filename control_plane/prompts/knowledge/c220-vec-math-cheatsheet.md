# AscendC dav_c220 Vec/Math/Reduce API Cheatsheet
Extracted from `basic_api/` & `adv_api/`; `LT<T>`=`LocalTensor<T>`, `URP`=`UnaryRepeatParams`, `L0(URP)`=`uint64_t mask[]|mask, uint8_t repeatTime, URP repeatParams`.

- ReduceMax/ReduceMin: `ReduceMax/ReduceMin(LT<T> dst, LT<T> src, LT<T> tmp, uint64_t mask[]|mask, int32_t repeatTime, int32_t srcRepStride, bool calIndex=0); ReduceMax/ReduceMin(LT<T> dst, LT<T> src, LT<T> tmp, int32_t count, bool calIndex=0)`
- ReduceSum: `ReduceSum(LT<T> dst, LT<T> src, LT<T> tmp, {uint64_t mask[]|mask, int32_t repeatTime, int32_t srcRepStride|int32_t count})`
- WholeReduceMax/WholeReduceMin: `WholeReduceMax/WholeReduceMin(LT<T> dst, LT<T> src, uint64_t mask[]|mask, int32_t repeatTime, int32_t dstRepStride, int32_t srcBlkStride, int32_t srcRepStride, ReduceOrder order=ORDER_VALUE_INDEX)`
- WholeReduceSum: `WholeReduceSum(LT<T> dst, LT<T> src, uint64_t mask[]|mask, int32_t repeatTime, int32_t dstRepStride, int32_t srcBlkStride, int32_t srcRepStride)`
- BlockReduceMax/BlockReduceSum: `BlockReduceMax/BlockReduceSum(LT<T> dst, LT<T> src, int32_t repeatTime, uint64_t mask[]|mask, int32_t dstRepStride, int32_t srcBlkStride, int32_t srcRepStride)`
- CreateVecIndex: `CreateVecIndex(LT<T> dst, T firstValue, {uint64_t mask[]|mask, uint8_t repeatTime, uint16_t dstBlkStride, uint8_t dstRepStride|uint32_t count})`
- Duplicate: `Duplicate(LT<T> dst, T scalarValue, {uint64_t mask[]|mask, uint8_t repeatTime, uint16_t dstBlockStride, uint8_t dstRepeatStride|int32_t count})`
- Brcb: `Brcb(LT<T> dst, LT<T> src0, uint8_t repeatTime, BrcbRepeatParams repeatParams)`
  - `BrcbRepeatParams: uint32_t blockNumber, uint16_t dstRepStride, uint16_t dstBlkStride, uint8_t src0BlkStride`
- Exp/Ln/Sqrt/Rsqrt/Reciprocal/Abs: `Exp/Ln/Sqrt/Rsqrt/Reciprocal/Abs(LT<T> dst, LT<T> src, {L0(URP)|int32_t count})`
- Axpy: `Axpy<T, U>(LT<T> dst, LT<U> src, U scalarValue, {L0(URP)|int32_t count})`
- Tanh: `Tanh<T>(LT<T> dstTensor, LT<T> srcTensor, {LT<uint8_t> tmp|LT<uint8_t> tmp, uint32_t calCount|uint32_t calCount})`
- Sigmoid: `Sigmoid<T>(LT<T> dstTensor, LT<T> srcTensor, {LT<uint8_t> tmp, uint32_t calCount|uint32_t calCount|LT<uint8_t> tmp})`
- ClampMax/ClampMin: `ClampMax/ClampMin<T>(LT<T> dstTensor, LT<T> srcTensor, LT<uint8_t> tmp, T scalar, uint32_t calCount); ClampMax/ClampMin<T>(LT<T> dstTensor, LT<T> srcTensor, T scalar, uint32_t calCount)`
- Cast RoundMode: header tokens `CAST_NONE/CAST_RINT` (common: `CAST_NONE` promote/default, `CAST_RINT`/`CAST_ROUND`/`CAST_FLOOR`/`CAST_CEIL`/`CAST_TRUNC` float->int/narrow; verify installed enum).
- DataCopy vs DataCopyPad units: `DataCopy` (`DataCopyParams`: `blockCount, blockLen, srcGap/srcStride, dstGap/dstStride`) uses **32B blocks** (`L2`: `count` elems, 32B aligned); `DataCopyPad` (`DataCopyExtParams`: `uint16_t blockCount, uint32_t blockLen, uint32_t srcStride, uint32_t dstStride`) uses **bytes** for `blockLen` and GM gap (`srcStride`/`dstStride`).
