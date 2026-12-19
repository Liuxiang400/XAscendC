"""Evaluate one provenance-bound source seed through the real MCTS controller.

This maintenance entry imports source, never verdicts or historical scores.
It performs no model calls. Formal evaluation, source CAS, node/reward updates,
measurement retries and crash recovery remain owned by the existing services.
The run is explicitly labelled maintenance_assisted_source_seed (INV-01/02/04/06).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.catalog import CannBenchCatalog
from cannbench_adapter.config import load_profile
from cannbench_adapter.fsutil import atomic_write_json, read_json
from cannbench_adapter.source_archive import archive_files, pack_source, tree_digest
from control_plane.assembly import assemble_services
from control_plane.configuration import ResolvedConfig, condition_config, load_config
from control_plane.contracts.candidate import CandidateOutput
from control_plane.contracts.planning import INITIAL, Plan
from control_plane.controllers.mcts.config import MCTSConfig, budgets_from_config
from control_plane.controllers.mcts.controller import MctsController
from control_plane.controllers.mcts.report import report_to_run_result
from control_plane.experiment_policy import prepare_experiment
from control_plane.adapters.cannbench_experience import finish_observed
from control_plane.memory.skillbook import enable_skillbook
from control_plane.persistence.checkpoint import node_to_dict


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class SourceSeedController(MctsController):
    def _llm_sessions_used(self):
        # The normal controller uses generation attempts as programmer LLM
        # calls. Source delivery and deterministic planning use no LLMs.
        return 0


class SourceSeedProgrammer:
    calls = 0

    def __init__(self, source: bytes, run_dir: Path, provenance: dict):
        self.source = source
        self.run_dir = Path(run_dir)
        self.provenance = provenance
        self.deliveries = 0

    def generate(self, request):
        self.deliveries += 1
        session_id = f"source-seed-{self.deliveries:06d}-{uuid.uuid4().hex[:8]}"
        record = {"kind": "maintenance_assisted_source_seed", "model_calls": 0,
                  "session_id": session_id, "source_sha256": sha256(self.source),
                  "provenance": self.provenance, "request": asdict(request)}
        directory = self.run_dir / "sessions"
        directory.mkdir(parents=True, exist_ok=True)
        atomic_write_json(directory / f"{session_id}.json", record)
        return CandidateOutput(
            source=self.source,
            strategy_summary=("Maintenance-assisted source seed; formal evaluation pending. "
                              + self.provenance["reference"]),
            session_id=session_id,
            change_intent={"plan_id": request.extra.get("plan_id", ""),
                           "family_id": request.extra.get("plan_family", ""),
                           "deviations": []},
        )

    def get_state(self):
        return {"deliveries": self.deliveries, "source_sha256": sha256(self.source)}

    def restore_state(self, state):
        if state.get("source_sha256") != sha256(self.source):
            raise ValueError("seed source changed on resume")
        self.deliveries = int(state.get("deliveries", 0))


class SourceSeedPlanner:
    llm_calls = 0

    def __init__(self, family: str, reference: str):
        self.family, self.reference = family, reference

    def plan(self, request):
        if request.phase != INITIAL:
            raise ValueError("a source seed run does not generate optimization plans")
        return [Plan(
            plan_id="", phase=INITIAL, family_id=self.family,
            title="Formally evaluate one maintenance-assisted source seed",
            bottleneck_kind="unknown", bottleneck_basis=self.reference,
            bottleneck_is_inference=True, target_cases=(),
            change="Evaluate the supplied immutable source over the complete official task.",
            validation_focus="Complete correctness, comparable performance and security eligibility.",
        )]


def run_source_seed(args):
    source_dir = args.source_dir.expanduser().resolve()
    source = pack_source(source_dir) if source_dir.is_dir() else None
    if not source:
        raise ValueError("source-dir must contain a nonempty submission source tree")
    provenance = json.loads(args.provenance.read_text())
    if (not isinstance(provenance, dict)
            or not isinstance(provenance.get("reference"), str)
            or not provenance["reference"].strip()
            or not isinstance(provenance.get("changes"), list)
            or any(not isinstance(row, str) for row in provenance["changes"])):
        raise ValueError("provenance requires a reference string and a changes string list")
    if not 0 < args.budget_seconds <= 7200:
        raise ValueError("budget-seconds must be in (0, 7200]")
    if not 0 <= args.max_measurement_retries <= 3:
        raise ValueError("max-measurement-retries must be in [0, 3]")
    run_dir = args.run_dir.expanduser().resolve()
    source_sha = sha256(source)
    traces = [{"path": str(path.expanduser().resolve()),
               "sha256": sha256(path.expanduser().read_bytes())} for path in args.trace]
    config = load_config(args.config)
    condition_config(config, args.condition)
    config.setdefault("controller", {})["kind"] = "mcts"
    config["run_budget_seconds"] = float(args.budget_seconds)
    config.setdefault("mcts", {}).update(
        candidates_per_iteration=1, max_children_per_node=1, max_depth=1,
        min_family_candidates=1, planner_max_families=1,
        max_measurement_retries=args.max_measurement_retries,
        max_infra_failures=3,
        target_speedup=math.nextafter(1.0, math.inf),
    )
    budgets = budgets_from_config(config)
    profile_path = args.profile or args.config
    profile = load_profile(profile_path)
    catalog = CannBenchCatalog(args.lock or profile.lock_path,
                               expected_count=profile.expected_operators)
    task = catalog.get(args.operator)
    resolved = ResolvedConfig.resolve(config, condition=args.condition,
                                      logical_device=args.device)
    manifest = {
        "kind": "maintenance_assisted_source_seed", "operator": task.name,
        "condition": args.condition, "hardware": profile.hardware,
        "task_sha256": task.task_sha256, "case_count": task.case_count,
        "lock_sha256": sha256(catalog.lock_path.read_bytes()),
        "logical_device": args.device, "physical_device": resolved.physical_device,
        "source_sha256": source_sha,
        "source_tree_sha256": tree_digest(archive_files(source, source_sha)),
        "provenance": provenance, "traces": traces, "family": args.family,
        "config_sha256": sha256(args.config.read_bytes()),
        "profile_sha256": sha256(profile_path.read_bytes()), "budgets": budgets,
        "actual_model_calls": 0,
    }
    manifest_path = run_dir / "source_seed_manifest.json"
    previous = read_json(manifest_path)
    if previous is not None and previous != manifest:
        raise ValueError("source seed inputs changed; use a new run directory")
    if previous is None and (run_dir / "checkpoints/latest.json").exists():
        raise ValueError("cannot add a source seed to an existing non-seed run")
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(manifest_path, manifest)
    seed_dir = run_dir / "seed"
    seed_dir.mkdir(exist_ok=True)
    snapshot = seed_dir / "source-archive"
    if snapshot.exists() and snapshot.read_bytes() != source:
        raise ValueError("stored source seed snapshot differs from input")
    snapshot.write_bytes(source)
    for index, trace in enumerate(traces):
        target = seed_dir / f"origin-trace-{index:03d}"
        if target.exists() and sha256(target.read_bytes()) != trace["sha256"]:
            raise ValueError("stored origin trace differs from input")
        shutil.copyfile(trace["path"], target)
    skillbook = enable_skillbook(config, args.condition)
    prepare_experiment(config, run_dir, profile=profile)
    services = assemble_services(
        resolved_config=resolved, run_dir=run_dir, operator=task.name,
        catalog=catalog, profile=profile, task=task,
        config_path=args.config, profile_path=profile_path, skillbook=skillbook,
    )
    mcts_values = {field.name: budgets[field.name] for field in fields(MCTSConfig)
                   if field.name in budgets}
    controller = SourceSeedController(
        config=MCTSConfig(**mcts_values),
        programmer=SourceSeedProgrammer(source, run_dir, provenance),
        evaluator=services.evaluation_service, store=services.run_store,
        planner=SourceSeedPlanner(args.family, provenance["reference"]),
        memory_service=services.memory_service, operator=task.name,
        hardware=profile.hardware, task_material_dir=services.task_material_dir,
    )
    try:
        report = controller.run_search()
    finally:
        if services.experience_memory is not None:
            finish_observed(services.experience_memory, [
                {**node_to_dict(node), "agent_claim": node.strategy_summary,
                 "raw_result": services.evaluation_service.load_raw_result(node.source_sha256) or {}}
                for node in controller.tree.nodes() if not node.is_root
            ])
    result = report_to_run_result(report)
    summary = {"kind": manifest["kind"], "model_calls": 0,
               "source_sha256": source_sha, "mcts_report": asdict(report),
               "result": asdict(result), "seed_manifest": str(manifest_path),
               "experience_publication": services.experience_memory.state
               if services.experience_memory is not None else None}
    atomic_write_json(run_dir / "source_seed_result.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return result.exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--trace", type=Path, action="append", default=[])
    parser.add_argument("--operator", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--family", default="source-seed-unverified")
    parser.add_argument("--budget-seconds", type=float, default=3600)
    parser.add_argument("--max-measurement-retries", type=int, default=1)
    return run_source_seed(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
