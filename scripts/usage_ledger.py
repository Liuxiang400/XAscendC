#!/usr/bin/env python3
"""Build a local, receipt-only token ledger from Codex JSONL rollouts.

No model, runtime or network dependencies. See docs/usage-ledger.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
import sys

FIELDS = ('input_tokens', 'cached_input_tokens', 'cache_write_input_tokens',
          'output_tokens', 'reasoning_output_tokens')
ROLES = ('planner', 'programmer', 'reme-native')


def counters(usage: dict) -> dict:
    if not isinstance(usage, dict):
        raise ValueError('invalid receipt usage')
    result = {field: usage.get(field) for field in FIELDS}
    for key, value in {**result, 'total_tokens': usage.get('total_tokens')}.items():
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f'invalid {key} counter')
    i, c, o, r = (result[k] for k in ('input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_output_tokens'))
    if (i is not None and c is not None and c > i) or (o is not None and r is not None and r > o):
        raise ValueError('subset token counter exceeds its parent')
    result['uncached_input_tokens'] = i-c if i is not None and c is not None else None
    result['total_tokens'] = i+o if i is not None and o is not None else usage.get('total_tokens')
    if usage.get('total_tokens') is not None and result['total_tokens'] != usage['total_tokens']:
        raise ValueError('provider total does not match input+output')
    return result


def aggregate(receipts: list) -> dict | None:
    if not receipts:
        return None
    return {key: (sum(row['usage'][key] for row in receipts)
                  if all(row['usage'][key] is not None for row in receipts) else None)
            for key in (*FIELDS, 'uncached_input_tokens', 'total_tokens')}


def discover(run: Path):
    run = run.resolve(strict=True)
    metadata = run / 'run.json'
    if metadata.is_symlink() or not metadata.is_file():
        raise ValueError('run directory requires a regular run.json')
    run_id = json.loads(metadata.read_text())['run_id']
    assignments = []
    expected = {('programmer', p.stem) for p in (run / 'sessions').glob('candidate-*.json')}
    for group, role, prefix in [('workspaces', 'programmer', 'candidate-*'),
                                ('planning_workspaces', 'planner', '*')]:
        for workspace in sorted((run / group).glob(prefix)):
            if (not workspace.is_dir() or workspace.is_symlink()
                    or not re.fullmatch(r"[a-z][a-z-]*-\d+", workspace.name)):
                continue
            expected.add((role, workspace.name))
            for p in sorted(workspace.glob('codex_home/sessions/*/*/*/rollout-*.jsonl')):
                if not p.resolve().is_relative_to(workspace.resolve()) or p.is_symlink():
                    raise ValueError('rollout escapes its workspace or is a symlink')
                assignments.append((role, workspace.name, p))
    return run_id, assignments, expected


def ledger(run_id, assignments, expected=()) -> dict:
    if not isinstance(run_id, str) or not run_id:
        raise ValueError('missing run identity')
    seen = {}
    files, duplicates = [], []
    rows_by_session = {tuple(key): [] for key in expected}
    for role, session, path in assignments:
        if role not in ROLES or not session:
            raise ValueError('unrecognized role or missing session ID')
        path = Path(path)
        if path.is_symlink() or not path.is_file() or path.suffix != '.jsonl':
            raise ValueError('supply a regular JSONL rollout')
        owner = role, session
        rows_by_session.setdefault(owner, [])
        h = hashlib.sha256(); local = {}; native = None; malformed = 0; native_session = None; size = 0
        with path.open('rb') as f:
            for number, line in enumerate(f, 1):
                h.update(line); size += len(line)
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    malformed += 1; continue
                if not isinstance(row, dict):
                    malformed += 1; continue
                kind = row.get('type'); payload = row.get('payload')
                if not isinstance(payload, dict):
                    if kind == 'token_usage_record':
                        raise ValueError(f'invalid usage receipt at line {number}')
                    continue
                if kind == 'session_meta':
                    native_session = payload.get('id')
                elif kind == 'event_msg' and payload.get('type') == 'token_count':
                    info = payload.get('info')
                    totals = info.get('total_token_usage') if isinstance(info, dict) else None
                    if isinstance(totals, dict):
                        native = counters(totals)
                elif kind == 'token_usage_record':
                    rid = payload.get('response_id')
                    if not isinstance(rid, str) or not rid or not isinstance(payload.get('usage'), dict):
                        raise ValueError(f'unattributable usage receipt at line {number}')
                    usage = counters(payload['usage'])
                    item = {'response_id': rid, 'role': role, 'session_id': session, 'file_index': len(files),
                            'line': number, 'usage': usage, 'usage_sha256': hashlib.sha256(json.dumps(
                                payload['usage'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()}
                    if rid in seen:
                        previous = seen[rid]
                        if (previous['role'], previous['session_id'], previous['usage_sha256']) != (*owner, item['usage_sha256']):
                            raise ValueError(f'conflicting duplicate receipt or owner at line {number}')
                        duplicates.append({k: item[k] for k in ('response_id', 'file_index', 'line')})
                    else:
                        seen[rid] = item; rows_by_session[owner].append(item)
                    local[rid] = item
        observed = aggregate(list(local.values()))
        common = [k for k in FIELDS if native and observed and native[k] is not None and observed[k] is not None]
        files.append({'name': path.name, 'sha256': h.hexdigest(), 'bytes': size, 'role': role, 'session_id': session,
                      'native_session_id': native_session, 'malformed_lines': malformed,
                      'unique_receipts_in_file': len(local), 'last_native_cumulative': native,
                      'native_matches_observed_on_fields': all(native[k] == observed[k] for k in common) if common else None,
                      'compared_fields': common})
    rows = list(seen.values())
    sessions = [{'role': role, 'session_id': sid, 'observed_responses': len(group), 'observed_tokens': aggregate(group)}
                for (role, sid), group in sorted(rows_by_session.items())]
    coverage = sum(s['observed_responses'] > 0 for s in sessions)
    return {'schema_version': 1, 'run_id': run_id, 'scope': 'selected/discovered provider receipts, not a complete system bill',
            'observed_responses': len(rows), 'observed_tokens': aggregate(rows), 'complete_system_tokens': None,
            'by_role': {role: aggregate([row for row in rows if row['role'] == role]) for role in ROLES},
            'sessions': sessions, 'coverage': {'identified_sessions': len(sessions), 'sessions_with_receipts': coverage},
            'files': files, 'duplicates_removed': duplicates, 'receipts': rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    identity = parser.add_mutually_exclusive_group(required=True)
    identity.add_argument('--run-dir', type=Path, help='discover standard stopped MCTS role workspaces')
    identity.add_argument('--run-id', help='historical run ID for explicit offline assignments')
    parser.add_argument('--rollout', nargs=3, action='append', default=[], metavar=('ROLE','SESSION','JSONL'),
                        help='assign a selected raw provider rollout to a role/session; repeatable')
    parser.add_argument('--output', type=Path, help='create a new local JSON file (otherwise stdout)')
    args = parser.parse_args()
    try:
        run_id, files, expected = discover(args.run_dir) if args.run_dir else (args.run_id, [], set())
        if not args.run_dir and not args.rollout:
            raise ValueError('--run-id requires at least one explicit --rollout')
        result = ledger(run_id, [*files, *args.rollout], expected)
        data = json.dumps(result, indent=2, ensure_ascii=False) + '\n'
        if args.output:
            with args.output.open('x', encoding='utf-8') as handle:
                handle.write(data)
        else:
            print(data, end='')
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f'Ledger refused: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
