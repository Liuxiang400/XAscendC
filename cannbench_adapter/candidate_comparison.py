"""Per-case parent/child comparisons; never turn a timing hypothesis into fact."""
from __future__ import annotations
import math

from .correctness import extract_correctness_evidence


def case_times(report):
    return {str(c["case_id"]): float(c["elapsed_us"])
            for op in report.get("operators", []) for c in op.get("cases", [])
            if c.get("status") == "success" and isinstance(c.get("elapsed_us"), (int, float))
            and math.isfinite(c["elapsed_us"]) and c["elapsed_us"] > 0}


def compare_reports(parent, child, *, threshold=0.10):
    a, b = case_times(parent), case_times(child)
    rows = [{"case_id": k, "parent_us": a[k], "child_us": b[k],
             "latency_ratio": b[k] / a[k], "regression": b[k] > a[k] * (1 + threshold)}
            for k in sorted(a.keys() & b.keys())]
    parent_env = parent.get("setup_info", {}).get("environment")
    child_env = child.get("setup_info", {}).get("environment")
    environment_equal = bool(parent_env and child_env and parent_env == child_env)
    return {"schema_version": 1, "evidence_kind": "measurement", "cases": rows,
            "missing_parent_cases": sorted(b.keys() - a.keys()), "missing_child_cases": sorted(a.keys() - b.keys()),
            "environment_equal": environment_equal, "regression_threshold": threshold,
            "interpretation": "Historical measurements; not a matched parent/child experiment."}


def compare_correctness_reports(parent, child):
    """Compare observed correctness on shared public cases, without inventing missing results."""
    a = extract_correctness_evidence(parent, max_cases=10000)
    b = extract_correctness_evidence(child, max_cases=10000)
    def indexed(evidence):
        return {(c['operator'], str(c['case_id'])): c for c in evidence['cases']}
    pa, cb = indexed(a), indexed(b)
    rows = []
    for key in sorted(pa.keys() & cb.keys()):
        p, c = pa[key], cb[key]
        def mismatch(case):
            return {o.get('name'): o.get('mismatch_count') for o in case.get('outputs', [])
                    if o.get('comparison') != 'skipped' and o.get('mismatch_count') is not None}
        rows.append({'operator': key[0], 'case_id': c['case_id'],
                     'parent_passed': p['passed'], 'child_passed': c['passed'],
                     'transition': ('unchanged_pass' if c['passed'] else 'unchanged_failure')
                                   if p['passed'] == c['passed'] else 'fixed' if c['passed'] else 'regressed',
                     'parent_mismatches': mismatch(p), 'child_mismatches': mismatch(c),
                     'parent_failure_type': p.get('failure_type'), 'child_failure_type': c.get('failure_type'),
                     'parent_accuracy_error': p.get('accuracy_error'), 'child_accuracy_error': c.get('accuracy_error')})
    return {'schema_version': 2, 'evidence_kind': 'correctness', 'cases': rows,
            'parent_passed_cases': a['passed_cases'], 'child_passed_cases': b['passed_cases'],
            'parent_total_cases': a['total_cases'], 'child_total_cases': b['total_cases'],
            'fixed_cases': [r['case_id'] for r in rows if r['transition'] == 'fixed'],
            'regressed_cases': [r['case_id'] for r in rows if r['transition'] == 'regressed'],
            'missing_parent_cases': [k[1] for k in sorted(cb.keys() - pa.keys())],
            'missing_child_cases': [k[1] for k in sorted(pa.keys() - cb.keys())]}
