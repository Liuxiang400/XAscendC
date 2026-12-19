#!/usr/bin/env python3
"""Plan the frozen training split, or execute an explicitly prepared campaign.

The manifest's per-task supervisor owns controller/descendant cleanup, device,
memory and closeout gates. This scheduler never resumes a task automatically.
"""
from __future__ import annotations

import argparse
import copy
import sys
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / 'experiments/train_20261103/split.json'
RUN_BUDGET_SECONDS = 21600
VALID_LEVELS = ('level1', 'level2', 'level3', 'level4')
DEFAULT_LEVEL_BUDGETS = {
    'level1': 9000,
    'level2': 14400,
    'level3': 21600,
    'level4': 25200,
}
# Logical device ids passed to ASCEND_RT_VISIBLE_DEVICES (0..N-1 on this host).
PARALLEL_DEVICES = (0, 1, 2, 3)
BATCH_SIZE = len(PARALLEL_DEVICES)
# ACE curation of formal-drain nodes runs after the supervisor exits.
PENDING_PUBLISH_TIMEOUT_SECONDS = 3600


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process_birth(pid):
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def _positive_seconds(raw_val, label: str):
    if isinstance(raw_val, bool):
        raise ValueError(f'Invalid {label} budget: {raw_val!r}')
    try:
        val = float(raw_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid {label} budget: {raw_val!r}') from exc
    if not (val > 0) or val != val or val == float('inf'):
        raise ValueError(f'{label} budget must be positive finite seconds: {raw_val!r}')
    return int(val) if val.is_integer() else val


def parse_level_budgets(raw: str | None, *, tiered: bool = False, default_budget=RUN_BUDGET_SECONDS):
    """Resolve optional per-level budgets dict (level1..level4 -> seconds) or None."""
    if not tiered and not raw:
        return None
    budgets = (
        dict(DEFAULT_LEVEL_BUDGETS)
        if tiered
        else {lvl: default_budget for lvl in VALID_LEVELS}
    )
    if raw:
        seen = set()
        for entry in str(raw).split(','):
            item = entry.strip()
            if not item or '=' not in item:
                raise ValueError(f'Expected levelK=seconds in --level-budgets, got {entry!r}')
            lvl, val_str = item.split('=', 1)
            lvl = lvl.strip()
            if lvl not in VALID_LEVELS:
                raise ValueError(f'Invalid level key {lvl!r}; expected one of {VALID_LEVELS}')
            if lvl in seen:
                raise ValueError(f'Duplicate level key {lvl!r} in --level-budgets')
            seen.add(lvl)
            budgets[lvl] = _positive_seconds(val_str.strip(), lvl)
    return budgets


def normalize_manifest_level_budgets(raw):
    """Validate and normalize manifest['level_budgets'] when present."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw.keys()) != set(VALID_LEVELS):
        raise ValueError('manifest level_budgets must define level1..level4')
    return {lvl: _positive_seconds(raw[lvl], lvl) for lvl in VALID_LEVELS}


def budget_for_task(task_slug: str, level_budgets):
    if level_budgets is None:
        return RUN_BUDGET_SECONDS
    level = task_slug.split('/', 1)[0] if '/' in task_slug else ''
    if level not in level_budgets:
        raise ValueError(f'Task {task_slug!r} does not map to a configured level budget')
    return level_budgets[level]


def plan(skip_tasks=(), level_budgets=None):
    split = json.loads(SPLIT.read_text())
    tasks = split['train']
    if len(tasks) != len(set(tasks)) or len(tasks) != 24:
        raise ValueError('Train split must contain exactly 24 unique tasks')
    if set(tasks) & set(split['test']):
        raise ValueError('Train and test splits must be disjoint')
    skip_tasks = list(skip_tasks)
    if len(skip_tasks) != len(set(skip_tasks)) or not set(skip_tasks) <= set(tasks):
        raise ValueError('Skipped tasks must be unique members of frozen train set')
    training_tasks = list(tasks)
    tasks = [task for task in tasks if task not in skip_tasks]
    result = {
        'training_tasks': training_tasks, 'skipped_tasks': skip_tasks, 'queued_count': len(tasks),
        'split_sha256': digest(SPLIT), 'run_budget_seconds_per_task': RUN_BUDGET_SECONDS,
        'level_counts': {f'level{i}': sum(t.startswith(f'level{i}/') for t in tasks)
                         for i in range(1, 5)},
        'training_level_counts': {f'level{i}': sum(t.startswith(f'level{i}/') for t in training_tasks) for i in range(1, 5)},
        'batches': [
            [
                {
                    'task': task,
                    'physical_device': PARALLEL_DEVICES[slot],
                    **({'run_budget_seconds': budget_for_task(task, level_budgets)} if level_budgets is not None else {}),
                }
                for slot, task in enumerate(tasks[i:i + BATCH_SIZE])
            ]
            for i in range(0, len(tasks), BATCH_SIZE)
        ],
    }
    if level_budgets is not None:
        result['level_budgets'] = dict(level_budgets)
    return result


def verify_skips(skipped, evidence):
    if set(evidence) != set(skipped):
        raise ValueError('Each skipped task requires exactly one explicit prior-run receipt')
    for task, record in evidence.items():
        if not record.get('reason') or not Path(record['run_dir']).is_dir() or not record.get('evidence'):
            raise ValueError('Skipped task requires reason, existing run_dir and evidence hashes: ' + task)
        if any(digest(path) != expected for path, expected in record['evidence'].items()):
            raise ValueError('Skipped prior-run evidence changed: ' + task)


def verify_framework(path, root):
    framework = json.loads(Path(path).read_text())
    if len(framework.get('commit', '')) != 40 or not framework.get('files'):
        raise ValueError('Reviewed framework manifest must contain commit and files mapping')
    root = Path(root).resolve()
    for relative, expected in framework['files'].items():
        target = (root / relative).resolve()
        if not target.is_relative_to(root) or digest(target) != expected:
            raise ValueError('Reviewed framework source differs: ' + relative)
    return framework


def validate(manifest):
    level_budgets = normalize_manifest_level_budgets(manifest.get('level_budgets'))
    expected = plan(manifest.get('skipped_tasks', []), level_budgets=level_budgets)
    if manifest.get('skipped_tasks'):
        verify_skips(manifest['skipped_tasks'], manifest['skip_evidence'])
    verify_framework(manifest['framework_manifest'], manifest['cwd'])
    if manifest['split_sha256'] != expected['split_sha256']:
        raise ValueError('Frozen training split identity differs')
    rows = [row for batch in expected['batches'] for row in batch]
    if [(r['task'], r['physical_device']) for r in manifest['tasks']] != [
            (r['task'], r['physical_device']) for r in rows]:
        raise ValueError('Tasks/order/physical devices differ from frozen plan')
    if manifest['hostname'] != socket.gethostname():
        raise ValueError('Wrong host')
    if not manifest.get('launch_authorized'):
        raise ValueError('Prepared manifest does not authorize launch')
    for row in manifest['tasks']:
        if float(row.get('run_budget_seconds') or 0) <= 0:
            raise ValueError('Expected a positive unified run budget')
        expected_budget = float(budget_for_task(row['task'], level_budgets))
        if float(row.get('run_budget_seconds')) != expected_budget:
            raise ValueError('Training queue task budget must match the queue contract')
        for key in ('command', 'preflight_command', 'completion_command'):
            if not row.get(key) or not all(isinstance(v, str) for v in row[key]):
                raise ValueError('Expected argv array: ' + key)
        if not row['identities'] or any(digest(p) != h for p, h in row['identities'].items()):
            raise ValueError('Prepared source/config/memory identity changed')
    return expected


def checked(command, cwd, log, timeout):
    # A bounded preflight must itself clean any descendants before returning.
    with log.open('ab', buffering=0) as stream:
        subprocess.run(command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=stream,
                       stderr=stream, timeout=timeout, check=True)


def run(manifest_path, output):
    manifest = json.loads(manifest_path.read_text())
    expected = validate(manifest)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = output / 'queue.json'
        identity = digest(manifest_path)
        state = json.loads(state_path.read_text()) if state_path.exists() else {
            'manifest_sha256': identity, 'tasks': {}}
        if state['manifest_sha256'] != identity:
            raise ValueError('Cannot change manifest while continuing queue')
        if any(r['status'] != 'completed' for r in state['tasks'].values()):
            raise ValueError('Interrupted/failed task needs explicit audited recovery; no automatic restart')
        children = []
        try:
            for batch in expected['batches']:
                pending = [manifest['tasks'][i] for i in range(len(manifest['tasks']))
                           if manifest['tasks'][i]['task'] in {r['task'] for r in batch}
                           and manifest['tasks'][i]['task'] not in state['tasks']]
                if not pending:
                    continue
                validate(manifest)
                for row in pending:
                    if not (Path(row['run_dir']) / '.fresh-training-run').is_file() or any(
                            p.name != '.fresh-training-run' for p in Path(row['run_dir']).iterdir()):
                        raise ValueError('Refuse non-fresh run directory: ' + row['run_dir'])
                    checked(row['preflight_command'], manifest['cwd'],
                            output / (row['task'].replace('/', '-') + '-preflight.log'), 600)
                children = []
                for row in pending:
                    name = row['task'].replace('/', '-')
                    # Persist starting before spawning: a crash cannot trigger blind relaunch.
                    task_budget = float(row.get('run_budget_seconds') or RUN_BUDGET_SECONDS)
                    receipt = {'status': 'starting', 'started_unix': time.time(),
                               'run_budget_seconds': task_budget,
                               'command': row['command']}
                    state['tasks'][row['task']] = receipt
                    save(state_path, state)
                    (Path(row['run_dir']) / '.fresh-training-run').unlink()
                    with (output / (name + '.log')).open('ab', buffering=0) as stream:
                        child = subprocess.Popen(row['command'], cwd=manifest['cwd'],
                                                 stdin=subprocess.DEVNULL, stdout=stream,
                                                 stderr=stream, start_new_session=True)
                    children.append((row, child))
                    receipt.update(status='running', pid=child.pid,
                                   birth=process_birth(child.pid))
                    save(state_path, state)
                while any(child.poll() is None for _, child in children):
                    for row, child in children:
                        receipt = state['tasks'][row['task']]
                        envelope = float(row.get('formal_eval_envelope_seconds') or 1800.0)
                        task_budget = float(
                            receipt.get('run_budget_seconds')
                            or row.get('run_budget_seconds')
                            or RUN_BUDGET_SECONDS
                        )
                        if child.poll() is None and time.time() - receipt['started_unix'] > task_budget + envelope + 300:
                            raise RuntimeError('Supervisor exceeded scheduling envelope: ' + row['task'])
                    time.sleep(1)
                # Barrier includes completion/cleanup checks for every batch member.
                for row, child in children:
                    receipt = state['tasks'][row['task']]
                    receipt.update(exit_code=child.returncode, finished_unix=time.time())
                    if child.returncode != 0:
                        receipt['status'] = 'failed'
                        save(state_path, state)
                        raise RuntimeError('Task supervisor failed: ' + row['task'])
                    checked(row['completion_command'], manifest['cwd'],
                            output / (row['task'].replace('/', '-') + '-completion.log'), 300)
                    # Budget expiry skips in-process publication. Admit those
                    # formal nodes before the next batch can read the library.
                    name = row['task'].replace('/', '-')
                    pending_marker = Path(row['run_dir']) / 'experience_pending.json'
                    if row.get('config') or pending_marker.is_file():
                        if not row.get('config'):
                            raise KeyError('config')
                        checked(
                            [row.get('python') or sys.executable, str(ROOT / 'scripts/publish_pending_formal.py'),
                             '--config', row['config'], '--run-dir', row['run_dir'], '--apply'],
                            manifest['cwd'],
                            output / (name + '-publish.log'),
                            PENDING_PUBLISH_TIMEOUT_SECONDS,
                        )
                    receipt['status'] = 'completed'
                    save(state_path, state)
                children = []
        finally:
            for row, child in children:
                if child.poll() is None:
                    # Supervisor receives TERM to perform ownership-based descendant cleanup.
                    child.send_signal(signal.SIGTERM)
            for row, child in children:
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                receipt = state['tasks'][row['task']]
                if receipt['status'] != 'completed':
                    receipt.update(status='blocked', observed_exit_code=child.returncode,
                                   observed_elapsed_seconds=time.time() - receipt['started_unix'])
            save(state_path, state)


def prepare(args):
    """Materialize configs, never start services or controllers."""
    sys.path.insert(0, str(ROOT))
    from cannbench_adapter.config import load_profile
    from cannbench_adapter.catalog import CannBenchCatalog
    from control_plane.configuration import load_config
    from control_plane.run_budget import formal_eval_envelope_seconds
    output = args.output.resolve()
    if output.exists():
        raise ValueError('Preparation needs a fresh output directory')
    verify_framework(args.framework_manifest, ROOT)
    template = json.loads(args.template_config.read_text())
    load_config(args.template_config)
    profile = load_profile(args.template_config)
    catalog = CannBenchCatalog(profile.lock_path)
    frozen = json.loads(SPLIT.read_text())['benchmark']
    if any(catalog.lock.get(k) != frozen[k] for k in ('version', 'hardware', 'tasks_tree_sha256', 'metadata_sha256')):
        raise ValueError('Task lock differs from frozen training split')
    skipped = args.skip_task
    skip_evidence = json.loads(args.skip_evidence.read_text()) if args.skip_evidence else {}
    verify_skips(skipped, skip_evidence)
    level_budgets = parse_level_budgets(
        getattr(args, 'level_budgets', None),
        tiered=bool(getattr(args, 'tiered_budgets', False)),
    )
    rows = [r for batch in plan(skipped, level_budgets=level_budgets)['batches'] for r in batch]
    runs = [output / 'runs' / r['task'].replace('/', '-') for r in rows]
    source_dirs = list(dict.fromkeys([str(Path(p).resolve(strict=True)) for p in args.source_run_dir]
                                    + [str(Path(r['run_dir']).resolve(strict=True)) for r in skip_evidence.values()]
                                    + [str(p) for p in runs]))
    output.mkdir(parents=True)
    for run_dir in runs:
        run_dir.mkdir(parents=True)
        (run_dir / '.fresh-training-run').touch()
    prepared = []
    for row, run_dir in zip(rows, runs):
        task_budget = budget_for_task(row['task'], level_budgets)
        config = copy.deepcopy(template)
        memory = config.setdefault('memory', {})
        memory.pop('reme', None)
        (config.setdefault('agent', {})).pop('reme', None)
        memory['backend'] = 'skillbook'
        memory['initial_state'] = 'shared_continual_training'
        skillbook = memory.setdefault('skillbook', {})
        skillbook['memory_root'] = str(args.memory_root.resolve(strict=True))
        skillbook['source_run_dirs'] = source_dirs
        skillbook.setdefault('curation_mode', 'curated')
        skillbook.setdefault('max_source_calls', 4)
        config['deployment']['experiment']['physical_devices'] = [row['physical_device']]
        config['run_budget_seconds'] = task_budget
        config.setdefault('mcts', {})['target_speedup'] = 0.0
        folder = output / 'prepared' / row['task'].replace('/', '-')
        folder.mkdir(parents=True)
        config_path = folder / 'config.json'
        save(config_path, config)
        load_config(config_path)
        task = catalog.get(row['task'])
        task_path = folder / 'task.json'
        supervisor = ROOT / 'scripts/train_task.py'
        command = [os.path.abspath(args.python), str(supervisor), '--task', str(task_path)]
        identity_paths = [config_path, args.framework_manifest.resolve(),
                          Path(profile.lock_path), supervisor, ROOT / 'scripts/train_batch.py']
        identities = {str(p): digest(p) for p in identity_paths}
        task_row = {**row, 'operator': task.name, 'task_identity': task.to_dict(),
                    'run_dir': str(run_dir), 'config': str(config_path), 'condition': args.condition,
                    'memory_root': str(args.memory_root.resolve(strict=True)),
                    'python': os.path.abspath(args.python),
                    'cwd': str(ROOT), 'source_run_dirs': source_dirs,
                    'framework_manifest': str(args.framework_manifest.resolve()),
                    'run_budget_seconds': task_budget,
                    'formal_eval_envelope_seconds': formal_eval_envelope_seconds(
                        config
                    ),
                    'identities': identities,
                    'command': command + ['--run'], 'preflight_command': command + ['--check'],
                    'completion_command': command + ['--receipt']}
        save(task_path, task_row)
        task_row['identities'][str(task_path)] = digest(task_path)
        prepared.append(task_row)
    manifest = {'hostname': socket.gethostname(), 'cwd': str(ROOT),
                'framework_manifest': str(args.framework_manifest.resolve()),
                'skipped_tasks': skipped, 'skip_evidence': skip_evidence,
                'historical_source_run_dirs': [str(Path(p).resolve()) for p in args.source_run_dir],
                'split_sha256': digest(SPLIT), 'launch_authorized': True,
                'memory_policy': 'single shared continually growing Skillbook library',
                'tasks': prepared}
    if level_budgets is not None:
        manifest['level_budgets'] = dict(level_budgets)
    save(output / 'manifest.json', manifest)
    print(str(output / 'manifest.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--output', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare', action='store_true')
    parser.add_argument('--template-config', type=Path)
    parser.add_argument('--framework-manifest', type=Path)
    parser.add_argument('--service-config', type=Path, help='deprecated; ignored for Skillbook')
    parser.add_argument('--service-receipt', type=Path, help='deprecated; ignored for Skillbook')
    parser.add_argument('--endpoint', help='deprecated; ignored for Skillbook')
    parser.add_argument('--memory-root', type=Path)
    parser.add_argument('--source-run-dir', action='append', default=[])
    parser.add_argument('--skip-task', action='append', default=[])
    parser.add_argument('--skip-evidence', type=Path, help='JSON keyed by skipped task: reason,run_dir,evidence={absolute_file:sha256}')
    parser.add_argument('--condition', default='transfer_train')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument(
        '--tiered-budgets',
        action='store_true',
        help=f'use default per-level run budgets ({DEFAULT_LEVEL_BUDGETS})',
    )
    parser.add_argument(
        '--level-budgets',
        default=None,
        help='comma-separated per-level budgets, e.g. level1=9000,level2=14400,level3=21600,level4=25200',
    )
    mode.add_argument('--run', action='store_true', help='explicit opt-in; default prints plan only')
    args = parser.parse_args()
    if args.prepare:
        if not all((args.output, args.template_config, args.framework_manifest, args.memory_root)):
            parser.error('--prepare requires --output/template-config/framework-manifest/memory-root')
        prepare(args)
    elif args.run:
        if not args.manifest or not args.output:
            parser.error('--run requires --manifest and --output')
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        run(args.manifest.resolve(), args.output.resolve())
    else:
        level_budgets = parse_level_budgets(args.level_budgets, tiered=args.tiered_budgets)
        print(json.dumps(plan(args.skip_task, level_budgets=level_budgets), indent=2))


if __name__ == '__main__':
    main()
