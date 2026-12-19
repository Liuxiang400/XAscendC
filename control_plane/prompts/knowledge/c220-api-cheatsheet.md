# AscendC dav_c220 (910B) API Cheatsheet
From `basic_api/interface/` & `impl/dav_c220/` (`__NPU_ARCH__==2201`); check before grepping.
Args `const&` unless mutable; `LT<T>`=`LocalTensor<T>`; `GT<T>`=`GlobalTensor<T>`; `BRP`=`BinaryRepeatParams`; `URP`=`UnaryRepeatParams`; `L0(P)`=`uint64_t mask[]|mask, uint8_t repeatTime, P repeatParams` (`isSetMask=true`).

- Compare [src:half/float/int32_t;dst:int8_t/uint8_t; int32_t:CMPMODE::EQ]: `Compare<T, U>(LT<U> dst, LT<T> src0, LT<T> src1, CMPMODE cmpMode, {L0(BRP)|uint32_t count}); Compare(LT<T> src0, LT<T> src1, CMPMODE cmpMode, uint64_t mask[]|mask, BRP repeatParams)`
- CompareScalar [src:half/float/int32_t;dst:uint8_t; int32_t:CMPMODE::EQ]: `CompareScalar<T, U>(LT<U> dst, LT<T> src0, T src1Scalar, CMPMODE cmpMode, {L0(URP)|uint32_t count})`
- Select [T:half/float; U:uint8_t/uint16_t/uint32_t/uint64_t]: `Select<T, U>(LT<T> dst, LT<U> selMask, LT<T> src0, (LT<T>|T) src1, SELMODE selMode, {L0(BRP)|uint32_t count}); Select<T, SELMODE selMode>(LT<T> dst, LT<T> src0, LT<T> src1, uint8_t repeatTime, BRP repeatParams); Select<T, U>(LT<T> dst, LT<U> selMask, LT<T> src0, uint8_t repeatTime, BRP repeatParams)`
- Gather [T:half/bfloat16_t/uint16_t/int16_t/float/uint32_t/int32_t]: `Gather(LT<T> dst, LT<T> src, LT<uint32_t> srcOffset, uint32_t srcBaseAddr, {uint64_t mask[]|mask, uint8_t repeatTime, uint16_t dstRepStride|uint32_t count})`
- GatherMask [T:half/bfloat16_t/uint16_t/int16_t/float/uint32_t/int32_t; pattern uint16_t->16b T; uint32_t->32b T; scalar pattern 1..7]: `GatherMask<T, [U,] GatherMaskMode mode=defaultGatherMaskMode>(LT<T> dst, LT<T> src0, (LT<U>|uint8_t) src1Pattern, bool reduceMode, uint32_t mask, GatherMaskParams gatherMaskParams, uint64_t& rsvdCnt)`
- Sort32 [T:half/float]: `Sort32(LT<T> dst, LT<T> src0, LT<uint32_t> src1, int32_t repeatTime)`
- MrgSort [T:half/float; validBit in {3,7,15}]: `MrgSort(LT<T> dst, MrgSortSrcList<T> src, MrgSort4Info params); MrgSort<T, bool isExhaustedSuspension=false>(LT<T> dst, MrgSortSrcList<T> sortList, uint16_t elementCountList[4], uint32_t sortedNum[4], uint16_t validBit, int32_t repeatTime)`
  - `MrgSortSrcList: LT<T> src1, LT<T> src2, LT<T> src3, LT<T> src4`
  - `MrgSort4Info: uint16_t elementLengths[MRG_SORT_ELEMENT_LEN], bool ifExhaustedSuspension, uint16_t validBit, uint8_t repeatTimes`
- MrgSort4 [dav_c220 unsupported; use MrgSort]: `MrgSort4(LT<T> dst, MrgSortSrcList<T> src, MrgSort4Info params)`
- DataCopyPad [GM<->UB only;L1/A1/B1/C1 unsupported]: `DataCopyPad(LT<T> dst, GT<T> src, DataCopy[Ext]Params dataCopyParams, DataCopyPad[Ext]Params<T> padParams); DataCopyPad(GT<T> dst, LT<T> src, DataCopy[Ext]Params dataCopyParams); DataCopyPad(LT<T> dst, LT<T> src, DataCopy[Ext]Params dataCopyParams, Nd2NzParams nd2nzParams)`
  - `DataCopyExtParams: uint16_t blockCount, uint32_t blockLen, uint32_t srcStride, uint32_t dstStride, uint32_t rsv`
  - `DataCopyPadExtParams: bool isPad, uint8_t leftPadding, uint8_t rightPadding, T paddingValue`
- Cast [bfloat16_t->{float,int32_t};float->{half,int32_t,float,bfloat16_t,int64_t,int16_t};half->{float,int32_t,int8_t,uint8_t,int16_t,int4b_t};int16_t->{half,float};int32_t->{half,float,int16_t,int64_t};int4b_t->{half};int64_t->{float,int32_t};int8_t->{half};uint8_t->{half}]: `Cast<T, U>(LT<T> dst, LT<U> src, RoundMode roundMode, {L0(URP)|uint32_t count})`
- Min/Max [T:half/float/int16_t/int32_t]: `Min/Max(LT<T> dst, LT<T> src0, LT<T> src1, {L0(BRP)|int32_t count})`
- ShiftLeft [T:uint16_t/uint32_t/int16_t/int32_t]: `ShiftLeft(LT<T> dst, LT<T> src, T scalarValue, {L0(URP)|int32_t count})`
- ShiftRight [T:int16_t/uint16_t/int32_t/uint32_t]: `ShiftRight(LT<T> dst, LT<T> src, T scalarValue, {L0(URP), bool roundEn=false|int32_t count})`
- And/Or [T:L0:int16_t/uint16_t;L2:+uint32_t/int32_t]: `And/Or(LT<T> dst, LT<T> src0, LT<T> src1, {L0(BRP)|int32_t count})`
- Xor [MicroAPI only;no AscendC::LocalTensor]
- Not [T:int16_t/uint16_t]: `Not(LT<T> dst, LT<T> src, {L0(URP)|int32_t count})`
- Adds/Muls [T:half/float/int16_t/int32_t]: `Adds/Muls(LT<T> dst, LT<T> src, T scalarValue, {L0(URP)|int32_t count})`
