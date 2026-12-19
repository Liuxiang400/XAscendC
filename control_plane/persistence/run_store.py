"""Per-run durable storage: run.json, events.jsonl, checkpoint, CAS sources.

Directory layout (see the MCTS plan, section 8):

    <run_dir>/
    ├── run.json
    ├── events.jsonl
    ├── checkpoints/latest.json
    ├── sources/<source_sha256>
    ├── initial_plans.json
    └── planning/<parent_node_id>.json

All writes are atomic (tmp file + fsync + rename).  ``load_events`` repairs
a torn trailing line left behind by a mid-write crash.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from cannbench_adapter.fsutil import atomic_write_text, owner_alive, utc_now

from .artifacts import ContentAddressedStore


STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_ABORTED = "aborted"
STATUS_INTERRUPTED = "interrupted"


class RunStore:
    def __init__(self, run_dir) -> None:
        self.run_dir = Path(run_dir)
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.sources = ContentAddressedStore(self.run_dir / "sources")
        self.meta_path = self.run_dir / "run.json"
        self.events_path = self.run_dir / "events.jsonl"
        self.checkpoint_path = self.run_dir / "checkpoints" / "latest.json"

    @property
    def run_id(self) -> str:
        return self.run_dir.name

    def ensure_run_meta(self, config_payload: Mapping[str, Any]) -> Dict[str, Any]:
        existing = self.load_run_meta()
        if existing is not None:
            return existing
        meta: Dict[str, Any] = {
            "run_id": self.run_id,
            "status": STATUS_RUNNING,
            "created_at": utc_now(),
            "config": dict(config_payload),
        }
        claim = self.run_dir / ".running.json"
        if claim.exists():
            meta["owner"] = json.loads(claim.read_text())
        atomic_write_text(
            self.meta_path, json.dumps(meta, ensure_ascii=False, indent=2) + "\n", durable=True
        )
        return meta

    def load_run_meta(self) -> Optional[Dict[str, Any]]:
        if not self.meta_path.exists():
            return None
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        if meta.get("status") == "running" and meta.get("owner"):
            if owner_alive(meta["owner"]) is False:
                meta.update(status="interrupted", resumable=True, error="owner process exited")
        return meta

    def finish_run(
        self,
        status: str,
        stop_reason: str,
        report: Mapping[str, Any],
    ) -> Dict[str, Any]:
        meta = self.load_run_meta() or {}
        meta.update(
            {
                "status": status,
                "stop_reason": stop_reason,
                "finished_at": utc_now(),
                "report": dict(report),
            }
        )
        atomic_write_text(
            self.meta_path, json.dumps(meta, ensure_ascii=False, indent=2) + "\n", durable=True
        )
        return meta

    def write_checkpoint(self, state: Mapping[str, Any]) -> None:
        atomic_write_text(
            self.checkpoint_path,
            json.dumps(state, ensure_ascii=False) + "\n",
            durable=True,
        )

    def load_checkpoint(self) -> Optional[Dict[str, Any]]:
        if not self.checkpoint_path.exists():
            return None
        return json.loads(self.checkpoint_path.read_text(encoding="utf-8"))

    def load_events(self, repair: bool = True) -> List[Dict[str, Any]]:
        if not self.events_path.exists():
            return []
        events: List[Dict[str, Any]] = []
        lines = self.events_path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                if repair and index == len(lines) - 1:
                    # A torn trailing line from a mid-write crash: drop it.
                    repaired = "".join(
                        json.dumps(event, ensure_ascii=False) + "\n"
                        for event in events
                    )
                    self.events_path.write_text(repaired, encoding="utf-8")
                    break
                raise
        for position, event in enumerate(events, start=1):
            if event.get("sequence") != position:
                raise ValueError(
                    f"event sequence broken at position {position}: "
                    f"found {event.get('sequence')!r}"
                )
        return events

    def save_source(self, data: bytes) -> str:
        return self.sources.put(data)

    def source_ref(self, digest: str) -> str:
        return f"sources/{digest}"

    def load_source(self, digest: str) -> bytes:
        return self.sources.get(digest)
