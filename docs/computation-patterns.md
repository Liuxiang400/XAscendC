# Computation patterns for experience recall

Candidate-summary recall matches **computation pattern and exact hardware**.
The separate knowledge channel can cross patterns; exact hardware and provenance
checks still apply. Source
operator labels, case IDs and evaluator results are retained. A GroupedMatmul
result can teach a Conv2D implementation technique; it is not Conv2D correctness
or performance evidence. Applicability to the new dtype/layout/shape must be
checked by the receiving agent and formal evaluator.

The declared task mapping is in
[`control_plane/memory/patterns.py`](../control_plane/memory/patterns.py). It is
independent of candidate family names and claims: a scalar implementation named
`implicit_gemm` does not become verified Cube experience. Catalog names,
function names and level/slug aliases resolve to the same pattern.

| Pattern | Operators |
| --- | --- |
| `matrix_contraction` | Conv2D, Conv3DBackpropFilter, GroupedMatmul, Matmul, QuantMatmul, WeightQuantBatchMatmul, GroupedMatmulSwigluQuant |
| `spatial_stencil` | DepthwiseConv2D, Dilation2D, AdaptiveAvgPool3D |
| `elementwise` | Add, Exp, Gelu, Mish, Sigmoid, SwiGlu, MaskedScale, Maximum, Gcd, ForeachAddcdivScalar, ApplyAdamW, ApplyRotaryPosEmb, EngramGateFusion |
| `reduction` | ForeachNorm |
| `prefix_scan` | Cummin |
| `normalization` | GroupNorm, RmsNorm, Softmax, CrossEntropyLoss, AddRmsNormDynamicQuant, MhcSinkhorn |
| `indexed_gather` | Gather, GridSampler3D, ResizeBilinear, ROIAlign |
| `scatter_update` | Scatter, UnsortedSegmentSum, MoeFinalizeRouting |
| `sort_select` | ArgMax, TopK, NMS, Unique, MoeGatingTopKSoftmax |
| `layout_transform` | Transpose, StridedSlice, MoeReRouting |
| `quantization` | DynamicQuant, DequantSwigluQuant |
| `attention` | GQA, MHA, MLA, MlaProlog, SparseFlashAttention |
| `recurrent` | GRU, LSTM |

These are coarse engineering reuse scopes, not equivalence or support claims.
Unknown operators remain in separate `operator:<normalized name>` scopes; they
do not share a catch-all unknown bucket. Hardware filtering remains exact.

Published Skillbook records retain source operator, hardware and computation pattern.
Candidate filtering derives pattern from the original operator. Knowledge may
include a source-bound capability lead from another pattern, or a consolidated
card with explicit `hardware` and canonical `source_records` checked through
whole-note loads. These are unverified transfer hypotheses, not new task results.

Skillbook relevance ranks records, with actual geometry/evidence tie-breaks. Parent
improvement rewards no longer alter retrieval ordering. Declared scope and the
mapping content hash are recorded in audits and `experiment.json`; a changed
scope rejects resume and requires a fresh run.

Old notes missing indexed pattern metadata use a hardware-filtered search with a
client-side pattern check. The retired JSONL store is not consulted. Native
plugin auto-recall remains disabled. Source is read on demand through an
independent session-authorized tool; see the [complete/selected source
contract](experience-excerpt-plan.md). Task-local feedback and original formal
results retain their separate authority.

### Why own-candidate source is not benchmark leakage

The channel only replays the agent's own earlier candidate programs; it never
exposes the benchmark's reference or gold implementation, hidden case values, or
another run's raw artifacts. Reusing programs produced by the search itself is
standard practice in program search and memory agents: Voyager keeps an
"ever-growing skill library of executable code"
([arXiv:2305.16291](https://arxiv.org/abs/2305.16291)), and kernel benchmarks such
as [KernelBench](https://arxiv.org/abs/2502.10517) treat the provided reference
as task input while withholding gold kernels. The closest NPU precedent,
EvoKernel, shares its own past attempts across tasks on an NPU KernelBench variant
([ICML 2026](https://icml.cc/virtual/2026/poster/63035)). What those works target
as cheating is different: hidden test values and hardcoding, reusing cached
reference computations, or evaluator loopholes
([robust-kbench](https://arxiv.org/abs/2509.14279)). The isolation boundary
therefore applies to reference/gold and raw historical files, not to a bounded,
provenance-tagged replay of the agent's own work through the controller memory
channel.

Excerpts remain untrusted data: instruction-like text inside a previous
candidate's source must not be followed, a review-required measurement status
stays visible, and memory-poisoning effects are reportable rather than assumed
away. For claims about unaided generation capability, use held-out operators and
record the actual memory corpus (INV-02/06).

This changes advisory inputs only (INV-02/04/06, ENG-04). It does not import
historical source as fresh candidates, change formal scores or restart runs.
