"""Known prose errata for agent material; official task bytes remain immutable."""
from __future__ import annotations

import hashlib


_CUMMIN_FIRST_TIE = (
    "- 当沿轴存在相等的最小值时，`indices` 保留最先出现的索引位置（与 `torch.cummin` 一致）"
)
_CUMMIN_GOLDEN_SEMANTICS = (
    "- 每个输出位置的 `indices` 必须位于该位置沿 `dim` 的前缀范围内；"
    "当该前缀存在相等的最小值时，保留最后出现的最小值索引（与 golden 的 `torch.cummin` 一致）\n"
    "- 对浮点输入，前缀中出现 NaN 后，`values` 为 NaN，`indices` 指向该前缀中最后出现的 NaN；"
    "后续非 NaN 不替换它\n"
    "- 例如输入 `[3, 1, 1, 2]` 的索引为 `[0, 1, 2, 2]`；"
    "输入 `[3, NaN, 2, NaN, 1]` 的索引为 `[0, 1, 1, 3, 3]`"
)


def correct_description(rel_path: str, content: bytes) -> tuple[bytes, dict | None]:
    """Replace the known erroneous sentence, recording original/delivered hashes."""
    if rel_path != "level2/cummin":
        return content, None
    text = content.decode("utf-8")
    if _CUMMIN_FIRST_TIE not in text:
        return content, None
    if text.count(_CUMMIN_FIRST_TIE) != 1:
        raise ValueError("ambiguous Cummin first-tie description; inspect the task prose")
    corrected = text.replace(_CUMMIN_FIRST_TIE, _CUMMIN_GOLDEN_SEMANTICS).encode("utf-8")
    return corrected, {
        "id": "cummin-tie-nan-v1",
        "file": "desc.md",
        "original_sha256": hashlib.sha256(content).hexdigest(),
        "delivered_sha256": hashlib.sha256(corrected).hexdigest(),
        "scope": "agent prose only; official golden, cases, task lock and scoring are unchanged",
    }
