"""Declared computation patterns for advisory cross-operator recall.

Patterns describe task structure, not a candidate's claimed algorithm or a
verified hardware implementation. Unknown operators stay in their own scope.
"""
from __future__ import annotations

import hashlib
import json
import re


_GROUPS = {
    "matrix_contraction": (
        "Conv2D", "Conv3DBackpropFilter", "GroupedMatmul", "Matmul",
        "QuantMatmul", "WeightQuantBatchMatmul", "GroupedMatmulSwigluQuant",
    ),
    "spatial_stencil": ("DepthwiseConv2D", "Dilation2D", "AdaptiveAvgPool3D"),
    "elementwise": (
        "Add", "Exp", "Gelu", "Mish", "Sigmoid", "SwiGlu", "MaskedScale",
        "Maximum", "Gcd", "ForeachAddcdivScalar", "ApplyAdamW", "ApplyRotaryPosEmb",
        "EngramGateFusion",
    ),
    "reduction": ("ForeachNorm",),
    "prefix_scan": ("Cummin",),
    "normalization": (
        "GroupNorm", "RmsNorm", "Softmax", "CrossEntropyLoss",
        "AddRmsNormDynamicQuant", "MhcSinkhorn",
    ),
    "indexed_gather": ("Gather", "GridSampler3D", "ResizeBilinear", "ROIAlign"),
    "scatter_update": ("Scatter", "UnsortedSegmentSum", "MoeFinalizeRouting"),
    "sort_select": ("ArgMax", "TopK", "NMS", "Unique", "MoeGatingTopKSoftmax"),
    "layout_transform": ("Transpose", "StridedSlice", "MoeReRouting"),
    "quantization": ("DynamicQuant", "DequantSwigluQuant"),
    "attention": ("GQA", "MHA", "MLA", "MlaProlog", "SparseFlashAttention"),
    "recurrent": ("GRU", "LSTM"),
}


def _operator_key(operator: str) -> str:
    # Catalog name, function name and level/slug aliases share the same key.
    return re.sub(r"[^a-z0-9]", "", str(operator).rsplit("/", 1)[-1].lower())


_PATTERNS = {
    _operator_key(operator): pattern
    for pattern, operators in _GROUPS.items()
    for operator in operators
}
RECALL_SCOPE = "same_hardware_candidates_same_pattern_knowledge_cross_pattern"
PATTERNS_SHA256 = hashlib.sha256(json.dumps(_PATTERNS, sort_keys=True).encode()).hexdigest()

PATTERN_FAMILIES: dict[str, tuple[str, ...]] = {
    "aggregation_scan_select": ("reduction", "prefix_scan", "sort_select"),
    "norm_quant_elem": ("normalization", "quantization", "elementwise"),
    "indexed_memory": ("indexed_gather", "scatter_update", "layout_transform"),
    "tensor_core": ("matrix_contraction", "spatial_stencil", "attention", "recurrent"),
}

_FAMILY_BY_PATTERN: dict[str, str] = {
    pattern: family
    for family, patterns in PATTERN_FAMILIES.items()
    for pattern in patterns
}


def computation_pattern(operator: str) -> str:
    key = _operator_key(operator)
    return _PATTERNS.get(key, f"operator:{key}")


def computation_pattern_family(operator_or_pattern: str) -> str:
    """Map an operator name or fine-grained pattern name to its pattern family."""
    raw = str(operator_or_pattern or "").strip()
    if raw in _FAMILY_BY_PATTERN:
        return _FAMILY_BY_PATTERN[raw]
    lowered = raw.lower()
    if lowered in _FAMILY_BY_PATTERN:
        return _FAMILY_BY_PATTERN[lowered]
    pattern = raw if raw.startswith("operator:") else computation_pattern(raw)
    return _FAMILY_BY_PATTERN.get(pattern, f"family:{pattern}")
