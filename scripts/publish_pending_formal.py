#!/usr/bin/env python3
"""Admit formal nodes left unpublished when the task budget had already expired.

The controller skips ExperiencePublisher.finish after the deadline so formal
drain does not start more memory-model work. Those nodes stay in
experience_pending.json. This closeout step publishes only the missing formal
nodes into the shared Skillbook, then clears the pending marker.

publish_posthoc.py cannot do this job: it requires the node to already be in
the publication journal and a separate posthoc measurement bundle.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.fsutil import atomic_write_json, read_json
from control_plane.adapters.cannbench_experience import finish_observed
from control_plane.memory.skillbook import ExperiencePublisher, SkillbookConfig
from control_plane.persistence.lifecycle import exclusive_run_lock, owner_alive


def _formal_nodes(run: Path) -> list[dict]:
    checkpoint = read_json(run / "checkpoints/latest.json")
    if not checkpoint or not isinstance(checkpoint.get("nodes"), list):
        raise ValueError("run checkpoint unavailable")
    nodes = []
    for node in checkpoint["nodes"]:
        if node.get("status") in {None, "ROOT"}:
            continue
        item = dict(node)
        digest = str(item.get("source_sha256") or "")
        raw_path = run / "evaluations/reports" / digest[:16] / "adapter_result.json" if digest else None
        item["raw_result"] = read_json(raw_path) if raw_path is not None and raw_path.is_file() else {}
        item["agent_claim"] = str(item.get("agent_claim") or item.get("strategy_summary") or "")
        nodes.append(item)
    nodes.sort(key=lambda node: str(node.get("node_id") or ""))
    return nodes


def publish_pending(config: Path, run: Path, *, apply: bool = False, memory_root: Path | None = None) -> dict:
    run = Path(run).resolve(strict=True)
    settings_doc = json.loads(Path(config).read_text())
    skillbook = dict((settings_doc.get("memory") or {}).get("skillbook") or {})
    if memory_root is not None:
        skillbook["memory_root"] = str(Path(memory_root).resolve())
    pending_path = run / "experience_pending.json"
    pending = read_json(pending_path) if pending_path.is_file() else None
    if pending is not None and pending.get("state") != "publication_pending":
        raise ValueError("unrecognized pending memory publication state")
    nodes = _formal_nodes(run)
    journal = read_json(run / "experience_publication.json") or {"published": {}, "errors": {}}
    published = set((journal.get("published") or {}))
    skipped_status = {"GENERATION_ERROR", "STATIC_INVALID"}
    unpublished = [
        node for node in nodes
        if node["node_id"] not in published and node.get("status") not in skipped_status
    ]
    missing = [node["node_id"] for node in unpublished if node.get("raw_result")]
    blocked = [node["node_id"] for node in unpublished if not node.get("raw_result")]
    report = {
        "run_dir": str(run),
        "pending": pending is not None,
        "missing": missing,
        "blocked_without_formal_report": blocked,
        "apply": apply,
    }
    if blocked:
        raise ValueError("formal node has no adapter result: " + ",".join(blocked))
    if not missing:
        if apply and pending_path.is_file():
            pending_path.unlink()
        report["published"] = []
        return report
    if not apply:
        return report
    with exclusive_run_lock(run):
        claim = run / ".running.json"
        if claim.exists() and owner_alive(json.loads(claim.read_text())) is not False:
            raise ValueError("refuse to publish into an active or remote run")
        settings = SkillbookConfig.parse(skillbook)
        operator = next(
            (node["raw_result"].get("operator") for node in nodes if (node.get("raw_result") or {}).get("operator")),
            None,
        )
        hardware = (settings_doc.get("cannbench") or {}).get("hardware")
        if not operator or not hardware:
            raise ValueError("operator/hardware identity unavailable for pending publication")
        publisher = ExperiencePublisher(
            settings, run, operator, hardware,
            source_loader=lambda sha, run=run: (run / "sources" / sha).read_bytes(),
        )
        wanted = set(missing)
        original = publisher._publish

        def gated(key, record, **kwargs):
            if key not in wanted:
                return None
            return original(key, record, **kwargs)

        publisher._publish = gated
        finish_observed(publisher, nodes)
        failures = {
            key: value for key, value in publisher.state["errors"].items()
            if key in wanted or key in {"finalization", "projection"}
        }
        admitted = [key for key in missing if key in publisher.state["published"]]
        report.update({"published": admitted, "errors": failures, "memory_root": settings.memory_root})
        atomic_write_json(run / "formal-drain-publish.json", report)
        if failures or set(admitted) != set(missing):
            raise RuntimeError(json.dumps(report, ensure_ascii=False))
        pending_path.unlink(missing_ok=True)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--memory-root", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps(
        publish_pending(args.config, args.run_dir, apply=args.apply, memory_root=args.memory_root),
        ensure_ascii=False, indent=2,
    ))


if __name__ == "__main__":
    main()
