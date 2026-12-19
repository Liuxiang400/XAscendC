#!/usr/bin/env python3
"""Reconcile selected formal nodes without reevaluation or model calls.

Runtime core dumps in old archives are excluded in an explicitly linked source
projection. The original evaluated archive, checkpoint and results are kept.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.fsutil import atomic_write_json, read_json
from cannbench_adapter.source_archive import is_source_path
from control_plane.adapters.cannbench_experience import sync_observed
from control_plane.memory.skillbook import ExperiencePublisher, SkillbookConfig
from control_plane.memory.source_excerpt import complete_source
from control_plane.persistence.lifecycle import exclusive_run_lock, owner_alive


def project_source(run: Path, digest: str, *, apply: bool = False) -> dict:
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid source digest")
    path = run / "sources" / digest
    if path.is_symlink() or path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("unsafe or oversized original archive")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("original archive digest mismatch")
    kept, excluded, seen = [], [], set()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if (not member.isfile() or name.is_absolute() or ".." in name.parts
                    or member.name in seen):
                raise ValueError("unsafe archive member")
            seen.add(member.name)
            payload = archive.extractfile(member).read()
            if re.fullmatch(r"core(?:\.\d+)?", name.name):
                if not payload.startswith(b"\x7fELF"):
                    raise ValueError("refuse to exclude a non-ELF core-named file")
                excluded.append({"path": member.name, "bytes": len(payload),
                                 "sha256": hashlib.sha256(payload).hexdigest(),
                                 "reason": "ELF runtime core dump, not implementation source"})
            elif not is_source_path(member.name):
                raise ValueError("unexpected non-source member; manual review required")
            else:
                kept.append((copy.copy(member), payload))
    if not excluded:
        source = complete_source(data, digest, paths=[])
        return {"original_archive_sha256": digest, "source_archive_sha256": digest,
                "source_bytes": source["total_bytes"], "files": len(source["files"]),
                "excluded_files": []}
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for member, payload in sorted(kept, key=lambda pair: pair[0].name):
            archive.addfile(member, io.BytesIO(payload))
    clean = buffer.getvalue()
    projected = hashlib.sha256(clean).hexdigest()
    source = complete_source(clean, projected)
    manifest = {"original_archive_sha256": digest, "source_archive_sha256": projected,
                "source_chars": len(source["text"]), "files": len(source["files"]),
                "excluded_files": excluded,
                "authority": "controller verified source projection; formal evidence belongs to original archive"}
    if apply:
        target = run / "sources" / projected
        if target.exists() and target.read_bytes() != clean:
            raise ValueError("projection CAS collision")
        if not target.exists():
            target.write_bytes(clean)
        atomic_write_json(run / "source_projections" / f"{digest}.json", manifest)
    return manifest


def reconcile(config: Path, run: Path, wanted: set[str], *, apply: bool = False) -> dict:
    run = Path(run).resolve(strict=True)
    if not apply:
        return _reconcile(config, run, wanted, apply=False)
    # Hold the same OS lock as the controller for ALL maintenance mutations.
    # A separate PID check cannot prevent a controller starting after the check.
    with exclusive_run_lock(run):
        claim = run / ".running.json"
        if claim.exists() and owner_alive(json.loads(claim.read_text())) is not False:
            raise ValueError("refuse maintenance reconciliation of an active or remote run")
        return _reconcile(config, run, wanted, apply=True)


def _task_identity(run, nodes, settings):
    """Require matching formal task evidence before projecting or publishing."""
    operator = None
    for node in nodes:
        report = run / "evaluations/reports" / node["source_sha256"][:16] / "adapter_result.json"
        raw = read_json(report) or {}
        name = raw.get("operator")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"formal operator identity unavailable: {report}")
        if operator is not None and name != operator:
            raise ValueError("formal reports disagree on operator identity")
        operator = name
        node["raw_result"] = raw
    hardware = (settings.get("cannbench") or {}).get("hardware")
    if not isinstance(hardware, str) or not hardware.strip():
        raise ValueError("configuration hardware identity unavailable")
    result = read_json(run / "result.json") or {}
    if ((result.get("operator") and result["operator"] != operator)
            or (result.get("hardware") and result["hardware"] != hardware)):
        raise ValueError("run result and reconciliation inputs disagree on task identity")
    return operator, hardware


def _reconcile(config: Path, run: Path, wanted: set[str], *, apply: bool) -> dict:
    settings = json.loads(config.read_text())
    checkpoint = read_json(run / "checkpoints/latest.json")
    if not checkpoint:
        raise ValueError("run checkpoint unavailable")
    nodes = [dict(node) for node in checkpoint["nodes"] if node["status"] != "ROOT"]
    if not wanted or wanted - {node["node_id"] for node in nodes}:
        raise ValueError("select existing formal nodes explicitly")
    operator, hardware = _task_identity(run, nodes, settings)
    projections = {node["node_id"]: project_source(run, node["source_sha256"], apply=apply)
                   for node in nodes if node["node_id"] in wanted}
    if not apply:
        return {"apply": False, "operator": operator, "hardware": hardware,
                "projections": projections}
    sessions = [read_json(path) or {} for path in sorted((run / "sessions").glob("*.json"))]
    for node in nodes:
        node["agent_claim"] = node.get("strategy_summary", "")
        bound = [s for s in sessions if s.get("node_id") == node["node_id"]
                 and s.get("node_archive_sha256") == node["source_sha256"]]
        if bound:
            node["agent_claim"] = bound[-1].get("agent_claim") or node["agent_claim"]
    publisher = ExperiencePublisher(
        SkillbookConfig.parse(settings["memory"]["skillbook"]), run,
        operator, hardware,
        source_loader=lambda sha: (run / "sources" / sha).read_bytes())
    publish = publisher._publish
    publisher._publish = lambda key, record, **kwargs: publish(key, record, **kwargs) if key in wanted else None
    publisher.scene = next((record["scene"] for record in publisher.state["published"].values()
                            if record.get("scene")), [])
    sync_observed(publisher, nodes, sessions=sessions)
    failures = {key: value for key, value in publisher.state["errors"].items()
                if key in wanted or key == "projection"}
    if failures:
        raise RuntimeError(json.dumps(failures, ensure_ascii=False))
    return {"apply": True, "projections": projections,
            "published": {key: {"source_ref": publisher.state["published"][key]["source_ref"],
                                 "source_chars": len(publisher.state["published"][key].get("source_excerpt") or "")}
                          for key in sorted(wanted)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--nodes", nargs="+", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps(reconcile(args.config, args.run_dir, set(args.nodes), apply=args.apply),
                     ensure_ascii=False, indent=2))
