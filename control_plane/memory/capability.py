"""Source-bound, advisory descriptions shared by publication and backfill.

The three descriptive fields come from an agent. Formal outcomes remain in the
controller's record and are never inferred from these descriptions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from cannbench_adapter.fsutil import atomic_write_json, read_json

CAPABILITY_MARKER = "CAPABILITY_JSON:"
CAPABILITY_FIELDS = ("capability", "applicability", "key_steps")
CAPABILITY_AUTHORITY = "agent_description_unverified"


def normalize_capability(value: Any) -> dict[str, Any] | None:
    """Accept one bounded three-field description, never an outcome verdict."""
    if not isinstance(value, Mapping):
        return None
    result: dict[str, Any] = {}
    for key, limit in (("capability", 300), ("applicability", 500)):
        text = value.get(key)
        if not isinstance(text, str) or not text.strip() or len(text.strip()) > limit:
            return None
        result[key] = text.strip()
    steps = value.get("key_steps")
    if (not isinstance(steps, list) or not 1 <= len(steps) <= 8
            or any(not isinstance(step, str) or not step.strip()
                   or len(step.strip()) > 180 for step in steps)):
        return None
    result["key_steps"] = [step.strip() for step in steps]
    return result


def capability_input_hash(source_ref: str, input_text: str) -> str:
    payload = {"source_ref": str(source_ref), "input_text": str(input_text)}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def bind_capability(value: Any, source_ref: str, *, input_text: str = "") -> dict[str, Any] | None:
    """Bind agent prose to exact source and summarization/extraction input."""
    normalized = normalize_capability(value)
    source_ref = str(source_ref or "").strip()
    if normalized is None or not source_ref:
        return None
    return {**normalized, "source_ref": source_ref,
            "input_sha256": capability_input_hash(source_ref, input_text),
            "authority": CAPABILITY_AUTHORITY}


def extract_capability(summary: str, source_ref: str) -> dict[str, Any] | None:
    """Parse the final candidate's explicit capability JSON, not free narration."""
    summary = str(summary or "")
    marker = summary.rfind(CAPABILITY_MARKER)
    if marker < 0:
        return None
    text = summary[marker + len(CAPABILITY_MARKER):].strip()
    if text.startswith("```json"):
        text = text[len("```json"):].lstrip()
    try:
        value, _ = json.JSONDecoder().raw_decode(text)
    except (ValueError, TypeError):
        return None
    result = bind_capability(value, source_ref, input_text=summary)
    if result is not None:
        result["origin"] = "candidate_summary"
    return result


def strip_capability_block(text: str) -> str:
    """Drop the explicit JSON block already rendered as a capability description."""
    value = str(text or "")
    marker = value.rfind(CAPABILITY_MARKER)
    return (value[:marker] if marker >= 0 else value).strip()


def capability_cache_path(run_dir: Path, source_ref: str) -> Path:
    # run_dir scopes the source to its task/hardware; hashing prevents unsafe paths.
    key = hashlib.sha256(str(source_ref).encode("utf-8")).hexdigest()
    return Path(run_dir) / "capability_descriptions" / f"{key}.json"


def load_capability(run_dir: Path, source_ref: str) -> dict[str, Any] | None:
    """Load a source-matching cache without coupling it to changing KOPE rewards."""
    value = read_json(capability_cache_path(run_dir, source_ref))
    if (not isinstance(value, Mapping) or value.get("source_ref") != source_ref
            or value.get("authority") != CAPABILITY_AUTHORITY
            or normalize_capability(value) is None):
        return None
    return dict(value)


def save_capability(run_dir: Path, value: Mapping[str, Any]) -> None:
    if (normalize_capability(value) is None or not value.get("source_ref")
            or value.get("authority") != CAPABILITY_AUTHORITY):
        raise ValueError("capability description must be normalized and source-bound")
    path = capability_cache_path(run_dir, str(value["source_ref"]))
    if read_json(path) != dict(value):
        atomic_write_json(path, dict(value))


def render_capability(record: Mapping[str, Any], *, heading: bool = True) -> str:
    """Render the same description for indexing and bounded recall context."""
    value = record.get("capability_description")
    normalized = normalize_capability(value)
    if (normalized is None or not isinstance(value, Mapping)
            or value.get("source_ref") != record.get("source_ref")
            or value.get("authority") != CAPABILITY_AUTHORITY):
        return ""
    status = str(record.get("status") or "")
    label = ("Implementation capability" if status in {"SUCCESS", "CORRECT_PERF_PARTIAL"}
             else "Attempted capability — candidate did not establish full correctness")
    lines = [f"## {label} (agent description; unverified)"] if heading else []
    lines += [f"Capability: {normalized['capability']}",
              f"Applicability: {normalized['applicability']}",
              "Key steps: " + "; ".join(normalized["key_steps"])]
    return "\n".join(lines)
