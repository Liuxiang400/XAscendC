#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control_plane.configuration import DEFAULT_CONFIG, condition_config, load_config
from kernelbench_eval.solution_bank import SolutionBank


def _passed(result: dict) -> bool:
    if result.get("infrastructure_failure"):
        return False
    final = result.get("final_evaluation") or {}
    return bool(final.get("passed")) and bool(final.get("compile_success", True)) if final else bool(result.get("passed"))


def seed(*, config: dict, condition: str, results_dir: Path, workspaces_root: Path, solution_root: Path, dry_run: bool = False) -> dict:
    if not condition_config(config, condition).get("codebank"):
        raise ValueError(f"condition does not enable codebank: {condition}")
    results_dir, workspaces_root, solution_root = (path.expanduser().resolve() for path in (results_dir, workspaces_root, solution_root))
    if not results_dir.is_dir() or not workspaces_root.is_dir():
        raise FileNotFoundError("results and workspaces directories must exist")
    bank = SolutionBank(solution_root, condition, run_id=f"seed::{results_dir.name}")
    committed, skipped, missing, failed = [], [], [], []
    for path in sorted(results_dir.glob("*.json")):
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            skipped.append({"op": path.stem, "reason": f"invalid json: {exc}"}); continue
        op = str(result.get("operator") or path.stem)
        if not _passed(result):
            failed.append(op); continue
        submission = workspaces_root / op / "workspace" / "submission" / "operator.txt"
        if not submission.is_file():
            missing.append({"op": op, "path": str(submission)}); continue
        category = str(result.get("category") or "")
        if dry_run:
            committed.append({"op": op, "path": str(submission), "dry_run": True}); continue
        outcome = bank.commit(submission, op=op, category=category, run_id=str(result.get("run_id") or f"seed::{op}"), reason="seed_eval_passed")
        (committed if outcome.get("committed") else skipped).append(outcome)
    return {
        "condition": condition, "results_dir": str(results_dir), "workspaces_root": str(workspaces_root),
        "solution_root": str(solution_root / condition), "committed_count": len(committed),
        "failed_count": len(failed), "missing_count": len(missing), "skipped_count": len(skipped),
        "committed": committed, "failed_ops": failed, "missing": missing, "skipped": skipped, "dry_run": dry_run,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed the condition-isolated solution bank from passed results")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--condition", required=True); parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--workspaces-root", type=Path, required=True); parser.add_argument("--solution-root", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(); config = load_config(args.config)
    solution_root = args.solution_root or (ROOT / config["codebank"]["root"])
    summary = seed(config=config, condition=args.condition, results_dir=args.results_dir, workspaces_root=args.workspaces_root, solution_root=solution_root, dry_run=args.dry_run)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 2 if summary["missing_count"] or summary["skipped_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
