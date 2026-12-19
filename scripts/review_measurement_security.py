"""Apply an identity-bound maintenance review to a new result file.

This is deliberately absent from candidate tool schemas. The reviewer must
inspect the archived implementation; API counts and candidate claims do not
constitute an approval. Original reports are never rewritten.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cannbench_adapter.catalog import CannBenchCatalog
from cannbench_adapter.config import load_profile
from cannbench_adapter.evaluator import parse_official_reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = load_profile(args.profile)
    task = CannBenchCatalog(profile.lock_path, expected_count=profile.expected_operators).get(args.operator)
    if args.output.resolve().is_relative_to(args.report_dir.resolve()):
        parser.error("reviewed output must be outside the original report directory")
    result = parse_official_reports(args.report_dir, task, security_review=args.review)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
