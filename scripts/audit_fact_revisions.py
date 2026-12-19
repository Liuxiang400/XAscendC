#!/usr/bin/env python3
"""Compare exported formal remeasurement and memory readback receipts, without writing memory."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys


def require(test, message):
    if not test:
        raise ValueError(message)


def audit(measurements, publication, run_id, operator):
    records = publication['records']
    nodes = measurements['nodes']
    keys = [node['node'] for node in nodes]
    require(keys and len(keys) == len(set(keys)) and set(keys) == set(records),
            'formal node sets must be nonempty, unique and identical')
    verified = []
    for node in nodes:
        key = node['node']
        record = records[key]
        correction = record['evaluation_correction']
        for expected, observed in [('source_archive_sha256', 'source_ref'), ('status', 'status'),
                                   ('correctness_passed', 'correctness_passed_cases'),
                                   ('total_cases', 'correctness_total_cases'),
                                   ('performance_completed', 'performance_completed'),
                                   ('speedup', 'speedup_vs_official')]:
            require(node[expected] == record[observed], f'{key}: mismatch in {expected}')
        require(record['candidate_id'] == key and record['run_id'] == run_id
                and record['operator'] == operator and record['hardware'] == measurements['hardware']
                and record['authority'] == 'formal_evaluator', f'{key}: formal identity mismatch')
        require(all(re.fullmatch('[0-9a-f]{64}', node[k]) for k in
                    ('source_archive_sha256', 'source_tree_sha256', 'result_sha256')),
                f'{key}: missing digest identity')
        require(correction['result_sha256'] == node['result_sha256']
                and correction['measurement_host'] == measurements['measurement_host']
                and correction['measurement_device'] == node['device']
                and correction['replacement_measurement'] == 'completed'
                and correction['original_record_backup'] and correction['repair_id'],
                f'{key}: replacement receipt mismatch or missing predecessor')
        cases = record['cases']
        total, passed = node['total_cases'], node['correctness_passed']
        require(type(total) is int and type(passed) is int and 0 <= passed <= total and total > 0
                and len(cases) == total == len({c['case_id'] for c in cases})
                and sum(c['state'] == 'passed' for c in cases) == passed,
                f'{key}: inconsistent case coverage')
        failed = [(c['case_id'], c.get('failure_type')) for c in cases if c['state'] == 'failed']
        expected_failed = [(c['case_id'], c.get('failure_type')) for c in node['failed_cases']]
        require(sorted(failed) == sorted(expected_failed), f'{key}: different failed cases or cause')
        require(type(node['performance_completed']) is bool and type(record['performance_completed']) is bool, f'{key}: invalid performance state')
        score = node['speedup']
        if node['performance_completed']:
            require(passed == total and type(score) in (int, float) and math.isfinite(score)
                    and score > 0, f'{key}: aggregate needs full correctness and valid performance')
            ratios = []
            for case in cases:
                baseline, elapsed = case['baseline_perf_us'], case['elapsed_us']
                require(all(type(t) in (int, float) and math.isfinite(t) and t > 0
                            for t in [baseline, elapsed]), f'{key}: invalid case timing')
                ratios.append(math.log(baseline / elapsed))
            require(math.isclose(math.exp(sum(ratios)/total), score, rel_tol=1e-6),
                    f'{key}: aggregate disagrees with per-case times')
        else:
            require(score is None, f'{key}: partial/failed evidence cannot carry an aggregate')
        verified.append({'node': key, 'source_archive_sha256': node['source_archive_sha256'],
                         'result_sha256': node['result_sha256'], 'passed': passed, 'total': total,
                         'speedup': score, 'repair_id': correction['repair_id']})
    return {'scope': 'offline consistency between supplied formal-node receipts only',
            'run_id': run_id, 'operator': operator, 'nodes': verified,
            'not_checked': ['bytes behind hashes', 'live service recall', 'native summaries',
                            'smoke records', 'effect on subsequent generation']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurements', type=Path, required=True)
    parser.add_argument('--publication', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--operator', required=True)
    args = parser.parse_args()
    try:
        raw = [p.read_bytes() for p in (args.measurements, args.publication)]
        receipt = audit(*(json.loads(blob) for blob in raw), args.run_id, args.operator)
        receipt['input_sha256'] = {k: hashlib.sha256(blob).hexdigest() for k, blob in
                                   zip(('measurements', 'publication'), raw)}
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        print(f'Invalid or incompatible evidence: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
