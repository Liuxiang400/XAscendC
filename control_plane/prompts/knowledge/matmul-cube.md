# Matmul / Cube path (Ascend C 8.3.RC2)

Scope: writing a kernel that actually executes on the Cube unit through the
Matmul high-level API. This entry is distilled from the official sample
`ascend/samples: operator/ascendc/tutorials/MatmulCustomSample/KernelLaunch/MatmulInvocationNeo`
(`matmul_custom.cpp`, `matmul_custom_tiling.cpp`, Apache-2.0) and from the local
headers `/usr/local/Ascend/latest/compiler/tikcpp/tikcfw/lib/matmul_intf.h`.
Documentation versions differ from the runtime: compile-check every kernel you
copy from here and record the runtime identity.

## 1. Tiling: host tiling or compile-time tiling

This runtime supports both; pick one and stay consistent.

**Compile-time tiling.** `GetMatmulApiTiling` returns a `constexpr` tiling
description; fill a *mutable* local `TCubeTiling` from it and pass that address
to `Init`.

```cpp
__aicore__ constexpr MatmulConfig cfg = GetNormalConfig();
constexpr auto base = AscendC::GetMatmulApiTiling<AType, BType, CType, BiasType>(cfg);

AscendC::tiling::TCubeTiling t{};
t.usedCoreNum = 1;
t.M = M; t.N = N; t.Ka = K; t.Kb = K;
t.singleCoreM = M; t.singleCoreN = N; t.singleCoreK = K;
t.baseM = base.baseM; t.baseN = base.baseN; t.baseK = base.baseK;
t.depthA1 = base.depthA1; t.depthB1 = base.depthB1;
t.stepM = base.stepM; t.stepN = base.stepN; t.stepKa = base.stepKa; t.stepKb = base.stepKb;

AscendC::Matmul<AType, BType, CType, BiasType, base> mm;
mm.Init(&t, &pipe);
mm.SetTensorA(aGm);          // GlobalTensor overload: GM operands work directly
mm.SetTensorB(bGm);
mm.IterateAll(cGm);
```

**Host tiling (from `matmul_custom_tiling.cpp`).** Compute on the host and pass
the blob to the kernel through a GM buffer you allocate yourself — the Direct
Launch ABI provides no framework workspace.

```cpp
optiling::TCubeTiling tilingData;
MultiCoreMatmulTiling tilingApi(*ascendcPlatform);
tilingApi.SetDim(usedCoreNum);
tilingApi.SetAType(leftPosition, leftFormat, leftDtype, isTransA);
tilingApi.SetBType(rightPosition, rightFormat, rightDtype, isTransB);
tilingApi.SetCType(resultPosition, resultFormat, resultDtype);
tilingApi.SetOrgShape(M, N, K);
tilingApi.SetShape(M, N, K);
tilingApi.SetBias(isBias);
tilingApi.SetBufferSpace(-1, -1, -1);
int64_t res = tilingApi.GetTiling(tilingData);   // 0 on success
```

Do not pass a `constexpr`/`const` `TCubeTiling*` where the API wants a mutable
one (`cannot initialize a parameter of type 'TCubeTiling *' with an rvalue of
type 'const TCubeTiling *'`). Building a mutable local `TCubeTiling` from
compile-time values is fine.

## 2. Two ways to feed operands

- **GM positions (recommended first)**: `MatmulType<TPosition::GM, CubeFormat::ND, T>`
  lets Matmul move GM -> L1 -> L0 itself. You only compute per-core offsets and
  tails (`CalcGMOffset` in the sample). Start here.
- **UB panels (`SetTensorA` on `LocalTensor`)**: you allocate tiles, run your own
  `DataCopy`, then `SetTensorA`/`SetTensorB`/`Iterate`/`GetTensorC`. This is what
  a hand-written im2col producer tends to do, and it is where
  `/MPU/`/budget errors usually come from: the extra staging competes with the
  Matmul object's own L1/L0 usage. Only go here after the GM-position path works.

`IterateAll` runs the whole K loop for one core tile; `Iterate(clear)` +
`GetTensorC` is the manual loop. Do not mix the two styles in one kernel.

## 3. Mapping Conv2D onto Matmul

A dense Conv2D is a GEMM `C[M, N] = A[M, K] * B[K, N]` with

- `M = Cout`, `N = N_batch * Oh * Ow`, `K = Cin * Kh * Kw`;
- `A = filter` (already in this layout), `B = im2col(input)`.

The filter side needs no copy. The input side is the whole problem:

- **Host im2col**: materialize `N*K*P` elements in GM, then one Matmul. Simple
  and correct, but the scratch is large and the lower pass is bandwidth-bound;
  a scalar gather makes the lowering pathologically slow.
- **On-the-fly staging**: gather one K-panel per output tile into UB inside the
  kernel, then `SetTensorA`. Saves the GM scratch, but every element is still
  moved by your code; use `DataCopyPad` with masks and move whole contiguous
  runs rather than `GetValue`/`SetValue`.
- **Tiling shape**: the Matmul N dimension is `Oh*Ow`, so `singleCoreN` and
  `baseN` must respect both the tile and the output tail. Prime `Oh*Ow` (e.g.
  `32*32 = 1024`, `conv_2d_18`-style tails) is where `SetTail` matters.

## 4. Pitfalls seen in this project

- `const TCubeTiling*` mismatch: see section 1; never pass a `constexpr` tiling.
- Half-precision operations inside an AIV (`__aicore__`) scalar path are
  rejected by BiSheng (`half precision operation is not allowed in aicore
  function`). Convert to `float`/`bfloat16_t` explicitly or keep the op on the
  Cube side.
- Compile failures from the Cube path can surface as a bare
  `ERR99999 UNKNOWN application exception` after the real `error:` lines;
  search the log for `: error:` first.
- A Cube kernel that compiles can still fail device validation with MPU or
  budget errors when UB/L1 staging is hand-rolled. Reduce tile size, use the
  GM-position path, or fall back to `SetLocalWorkspace` only on 310P.
- Correctness first: an unwired Cube branch behind a `constexpr false` flag is
  still a scalar kernel. Check that the dispatch actually calls the Cube launch
  before claiming the architecture.

## 5. Verification

1. Host tiling returns 0 and the 64-bit `localMemSize` matches the workspace you
   allocate.
2. Compile with the project's `compile_check`; grep the log for `: error:`.
3. One-case smoke with a K that is a multiple of `baseK`, then a prime tail.
4. Compare against the scalar path on the same source hash; record both timings.
