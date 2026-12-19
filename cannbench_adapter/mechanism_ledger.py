"""Derived current-run experiment ledger; never a second owner of tree state.

Byte identities and raw traces remain authoritative. Normalized code signatures
are advisory hints about repeated implementations, not semantic equivalence.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re

from .correctness import case_state
from .source_archive import archive_files
from .fsutil import atomic_write_json, read_json

VERSION = 1
_TOKENS = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_]\w*|\d+(?:\.\d+)?|[^\s]', re.S)


def implementation_signature(files):
    """Ignore C++ comments/spacing and Python formatting, retaining literals."""
    records = []
    for name, data in sorted(files.items()):
        path = Path(name)
        if path.parts[0].startswith('build') or path.suffix not in {'.cpp', '.cc', '.cxx', '.h', '.hpp', '.py', '.sh', '.cmake', '.txt'}:
            continue
        text = data.decode('utf-8', errors='replace')
        if path.suffix == '.py':
            try:
                normalized = ast.dump(ast.parse(text), include_attributes=False)
            except SyntaxError:
                normalized = text
        elif path.suffix in {'.cpp', '.cc', '.cxx', '.h', '.hpp'}:
            normalized = [m[0] for m in _TOKENS.finditer(text) if not m[0].startswith(('//', '/*'))]
        else:
            normalized = text  # Whitespace in shell/build configuration may be semantic.
        records.append((name, normalized))
    return hashlib.sha256(json.dumps(records, ensure_ascii=False).encode()).hexdigest()


def _number(case):
    return int(str(case['case_id']).rsplit('_', 1)[-1])


def _trial_observation(trial):
    result = trial.get('result') or {}
    cases = result.get('cases') or (result.get('evidence') or {}).get('cases') or []
    timeout = result.get('status') in {'timeout', 'budget_exhausted', 'interrupted'} or any(
        'timeout' in str(c.get('failure_type', '')) or 'timeout' in str(c.get('error', '')).lower() for c in cases)
    return {'ref': 'trial:' + trial['trial_id'], 'tool': trial.get('tool'),
            'mechanism_claim': (trial.get('request') or {}).get('agent_claim') or {},
            'claim_is_verified': False,
            'source_tree_sha256': trial.get('source_tree_sha256'),
            'status': result.get('status', trial.get('status')),
            'case_ids': (trial.get('request') or {}).get('case_ids') or [],
            'metrics_valid': result.get('metrics_valid'),
            'interpretation': 'time_budget_censored; cause unresolved' if timeout else 'observed tool outcome; mechanism not causally verified',
            'failure_types': [c.get('failure_type') for c in cases if c.get('failure_type')],
            'error': result.get('error'), 'phase_timings': result.get('phase_timings')}


def build_ledger(objects, tree_nodes, sessions, *, load_source, run_id):
    """Rebuild from the registered current-run objects at each candidate boundary."""
    entries, best_cases, best_correct, signatures = [], {}, {}, {}
    for node in tree_nodes:
        node_id, parent_id = node['node_id'], node.get('parent_id')
        obj = objects[node_id]
        digest = obj.get('archive_sha256')
        if not digest:
            continue
        files = archive_files(load_source(digest), digest)
        signature = implementation_signature(files)
        previous = signatures.setdefault(signature, [])
        result = obj['result']
        parent = (objects.get(parent_id) or {}).get('result') or {}
        parent_cases = {_number(c): c for c in parent.get('cases', [])}
        comparisons = []
        for case in result.get('cases', []):
            number = _number(case)
            before = parent_cases.get(number, {})
            a, b = before.get('elapsed_us'), case.get('elapsed_us')
            if case_state(case) == 'passed' and b is not None and b > 0:
                observation = {'case_id': number, 'node_id': node_id,
                        'source_tree_sha256': obj.get('source_tree_sha256'), 'elapsed_us': b,
                        'baseline_perf_us': case.get('baseline_perf_us'), 'result_ref': node_id,
                        'node_status': node['status'], 'candidate_fully_correct': node['status'] == 'SUCCESS'}
                for pool in ([best_cases, best_correct] if node['status'] == 'SUCCESS' else [best_cases]):
                    if number not in pool or b < pool[number]['elapsed_us']:
                        pool[number] = observation
            if a is not None and b is not None and a > 0 and b > 0 and case_state(before) == case_state(case) == 'passed':
                comparisons.append({'case_id': number, 'parent_us': a, 'child_us': b,
                                    'latency_ratio': b / a, 'comparison_kind': 'historical_not_paired'})
        intent = next((s.get('intent') for s in sessions if s.get('node_id') == node_id
                       and s.get('node_archive_sha256') == digest and s.get('intent')), {})
        entries.append({'node_id': node_id, 'parent_id': parent_id, 'status': node['status'],
            'archive_sha256': digest, 'source_tree_sha256': obj.get('source_tree_sha256'),
            'implementation_signature': signature, 'similar_implementation_refs': list(previous),
            'mechanism_claim': intent.get('hypothesis') or obj.get('agent_claim'), 'claim_is_verified': False,
            'affected_case_ids': intent.get('case_ids') or [], 'layout_parallelism_claim': intent.get('layout_parallelism'),
            'observed_case_comparisons': comparisons,
            'improved_case_ids': [c['case_id'] for c in comparisons if c['latency_ratio'] < 1],
            'regressed_case_ids': [c['case_id'] for c in comparisons if c['latency_ratio'] > 1],
            'trials': [_trial_observation(t) for t in obj.get('trials', [])],
            'source_regions': [p for p in files if p.startswith('csrc/') and Path(p).suffix in {'.cpp', '.h'}],
            'result_ref': node_id, 'source_ref': node_id})
        previous.append(node_id)
    # Include duplicate and infrastructure-interrupted sessions without promoting
    # them into evaluated tree nodes or fabricating performance observations.
    attempts = [{'session_id': s.get('session_id'), 'node_id': s.get('node_id'),
                 'status': s.get('status'), 'delivery_status': s.get('delivery_status'),
                 'archive_sha256': s.get('archive_sha256'), 'parent_id': s.get('parent_node_id'),
                 'mechanism_claim': s.get('intent') or s.get('agent_claim'), 'claim_is_verified': False,
                 'trials': [_trial_observation(t) for t in objects.get('session:' + str(s.get('session_id')), {}).get('trials', [])]}
                for s in sessions]
    return {'schema_version': VERSION, 'scope': 'current_run_only', 'run_id': run_id,
            'advisory_only': True, 'entries': entries, 'best_observed_by_case': list(best_cases.values()),
            'best_fully_correct_by_case': list(best_correct.values()),
            'attempts': attempts, 'note': 'Normalized signatures suggest repeated implementations; they never replace archive/tree identities, deduplication, formal evaluation or rewards. Historical timings and timeouts do not establish causes.'}


def compact_ledger(ledger, parent_id):
    """Prioritize cross-branch opportunities and recent failures within a bound."""
    entries = ledger['entries']
    wanted = {parent_id} | {c['node_id'] for c in ledger['best_observed_by_case'] + ledger['best_fully_correct_by_case']}
    selected = [e for e in entries if e['node_id'] in wanted]
    selected += [e for e in entries[-4:] if e['node_id'] not in wanted]
    def comparisons(entry):
        rows = entry['observed_case_comparisons']
        improved = sorted((r for r in rows if r['latency_ratio'] < 1), key=lambda r: r['latency_ratio'])[:3]
        regressed = sorted((r for r in rows if r['latency_ratio'] > 1), key=lambda r: r['latency_ratio'], reverse=True)[:3]
        return improved + regressed
    return {**{k: ledger[k] for k in ('schema_version', 'scope', 'run_id', 'note', 'best_fully_correct_by_case')},
            'best_partial_by_case': [c for c in ledger['best_observed_by_case'] if not c['candidate_fully_correct']],
            'parent_id': parent_id,
            'entries': [{**{k: e[k] for k in ('node_id', 'parent_id', 'status', 'source_tree_sha256',
                'similar_implementation_refs', 'affected_case_ids', 'improved_case_ids', 'regressed_case_ids', 'result_ref', 'source_ref')},
                'mechanism_claim': str(e.get('mechanism_claim') or '')[:400], 'claim_is_verified': False,
                'observed_case_comparisons': comparisons(e), 'comparisons_truncated': len(e['observed_case_comparisons']) > len(comparisons(e)),
                'trials': [{**{k: t[k] for k in ('ref', 'tool', 'status', 'case_ids', 'metrics_valid', 'interpretation', 'failure_types', 'source_tree_sha256')},
                           'mechanism_claim': str(t['mechanism_claim'])[:200], 'claim_is_verified': False,
                           'error': str(t.get('error') or '')[:160]} for t in e['trials'][-3:]]} for e in selected],
            'repeat_hints': [{'node_id': e['node_id'], 'previous_refs': e['similar_implementation_refs']}
                             for e in entries if e['similar_implementation_refs']][-8:],
            'recent_attempts': [{**{k: s[k] for k in ('session_id', 'node_id', 'status', 'delivery_status', 'parent_id')},
                                 'mechanism_claim': str(s.get('mechanism_claim') or '')[:200], 'claim_is_verified': False,
                                 'trial_refs': [t['ref'] for t in s['trials']]} for s in ledger['attempts'][-8:]],
            'full_ledger_path': 'task/mechanism_ledger.full.json'}


def repeated_implementation(files, ledger):
    signature = implementation_signature(files)
    return [e['node_id'] for e in ledger.get('entries', []) if e['implementation_signature'] == signature]


def refresh_run_ledger(run_root, tree_nodes, *, load_source, objects=None, sessions=None):
    """Materialize a derived snapshot at candidate boundaries and at run end."""
    from .node_query import formal_result
    root = Path(run_root)
    if sessions is None:
        sessions = [read_json(p) or {} for p in sorted((root / 'sessions').glob('*.json'))]
    if objects is None:
        trials = [read_json(p) or {} for p in sorted((root / 'trials').glob('*/*.json'))]
        objects = {}
        for node in tree_nodes:
            matched = [s['session_id'] for s in sessions if s.get('node_id') == node['node_id']
                       and s.get('node_archive_sha256') == node.get('source_sha256')]
            objects[node['node_id']] = {'archive_sha256': node.get('source_sha256'),
                'source_tree_sha256': node.get('source_tree_sha256'),
                'agent_claim': node.get('agent_claim'),
                'result': formal_result(node.get('raw_result') or {}, node['status']),
                'trials': [t for t in trials if t.get('session_id') in matched]}
            if node.get('source_sha256'):
                from .source_archive import tree_digest
                objects[node['node_id']]['source_tree_sha256'] = tree_digest(archive_files(load_source(node['source_sha256']), node['source_sha256']))
        for session in sessions:
            objects['session:' + str(session.get('session_id'))] = {'trials': [t for t in trials if t.get('session_id') == session.get('session_id')]}
    ledger = build_ledger(objects, tree_nodes, sessions, load_source=load_source, run_id=root.name)
    atomic_write_json(root / 'mechanism_ledger.json', ledger)
    return ledger
