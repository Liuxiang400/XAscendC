"""Recall request and audit helpers shared by roles and workspace adapters."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any


@dataclass
class RecallQuery:
    role: str
    phase: str
    operator: str
    hardware: str
    target_cases: tuple[int, ...] = ()
    failure_kind: str = ""
    budget_chars: int = 8000
    top_k: int = 5


def recall_payload_from_text(text: str, *, source: str = "provided_excerpt") -> dict[str, Any]:
    """Audit payload for an excerpt supplied without a full recall result."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return {}
    return {
        "records": [],
        "skipped": [],
        "budget": {"soft": 0, "used": len(cleaned), "overflow": 0, "top1_forced": False},
        "audit": {"source": source},
        "text": cleaned,
        "text_sha256": hashlib.sha256(cleaned.encode("utf-8")).hexdigest(),
        "source": source,
    }
