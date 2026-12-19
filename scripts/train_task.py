#!/usr/bin/env python3
"""One prepared training task: production preflight, bounded controller, cleanup."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import uuid

if __package__:
    from .train_batch import digest, save, verify_framework
else:
    from train_batch import digest, save, verify_framework


def require(value, message):
    if not value:
        raise RuntimeError(message)


def processes():
    rows = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = path.read_text().rsplit(')', 1)[1].split()
            rows[int(path.parent.name)] = {'state': fields[0], 'ppid': int(fields[1]), 'birth': fields[19]}
        except (OSError, ValueError, IndexError):
            continue
    return rows


class OwnedProcesses:
    """Track descendants across setsid/reparenting using an inherited owner token."""
    def __init__(self, owner):
        self.owner = owner.encode()
        self.known = {}

    def refresh(self, root_pid=None):
        rows = processes()
        if root_pid in rows:
            self.known[root_pid] = rows[root_pid]['birth']
        parents = {pid for pid, birth in self.known.items() if rows.get(pid, {}).get('birth') == birth}
        changed = True
        while changed:
            changed = False
            for pid, row in rows.items():
                if row['ppid'] in parents and pid not in parents:
                    parents.add(pid)
                    self.known[pid] = row['birth']
                    changed = True
        marker = b'ASCEND_EXP_TRAIN_OWNER=' + self.owner
        for pid, row in rows.items():
            if pid in parents:
                continue
            try:
                owned = marker in Path('/proc', str(pid), 'environ').read_bytes().split(b'\0')
            except OSError:
                continue
            if owned:
                self.known[pid] = row['birth']
        return {pid: row for pid, row in rows.items()
                if self.known.get(pid) == row['birth'] and row['state'] != 'Z'}

    def kill(self):
        for _ in range(50):
            remaining = self.refresh()
            if not remaining:
                return
            for pid, row in remaining.items():
                try:
                    if processes().get(pid, {}).get('birth') == row['birth']:
                        os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            time.sleep(.1)
        require(not self.refresh(), 'Owned descendants remain after cleanup')


def device_gate(device):
    result = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True, timeout=20, check=True)
    in_table, busy = False, []
    for line in result.stdout.splitlines():
        if 'Process id' in line or 'Process ID' in line:
            in_table = True
        if in_table:
            columns = line.replace('|', ' ').split()
            if len(columns) >= 4 and all(v.isdigit() for v in columns[:3]) and int(columns[0]) == device:
                busy.append(int(columns[2]))
    require(in_table or 'No running processes' in result.stdout, 'Unrecognized npu-smi process table')
    require(not busy, f'Physical device {device} busy: {busy}')


def shared_gate(row):
    """Skillbook has no HTTP service; gate the shared file-backed library only."""
    root = Path(row['memory_root']).resolve()
    require(root.is_dir() and not root.is_symlink(), 'Shared Skillbook memory_root missing')
    require(os.access(root, os.R_OK | os.W_OK | os.X_OK), 'Shared Skillbook memory_root not writable')
    skills = root / 'skills.json'
    if skills.is_file():
        payload = json.loads(skills.read_text())
        require(isinstance(payload, dict) and isinstance(payload.get('skills'), dict),
                'Shared Skillbook skills.json is corrupt')
    lock = root / '.skillbook.lock'
    require(not lock.is_symlink(), 'Shared Skillbook lock must not be a symlink')


def preflight(row):
    verify_framework(row['framework_manifest'], row['cwd'])
    for path, expected in row['identities'].items():
        require(digest(path) == expected, 'Prepared identity changed: ' + path)
    sys.path.insert(0, row['cwd'])
    from control_plane.configuration import load_config
    from cannbench_adapter.config import load_profile, resolve_launcher
    from cannbench_adapter.catalog import CannBenchCatalog
    from cannbench_adapter.evaluator import probe_runtime
    from cannbench_adapter.runtime_guard import guarded_command
    config = load_config(Path(row['config']))
    raw = json.loads(Path(row['config']).read_text())
    require(float(raw.get('run_budget_seconds') or 0) > 0,
            'A positive top-level run_budget_seconds is required')
    require(float(raw.get('run_budget_seconds')) == float(row['run_budget_seconds']),
            'Supervisor and task run budget differ')
    require(raw['deployment']['experiment']['physical_devices'] == [row['physical_device']], 'Device mapping differs')
    require(raw['memory']['skillbook']['memory_root'] == row['memory_root'], 'Shared memory_root differs')
    require(raw['memory']['skillbook']['source_run_dirs'] == row['source_run_dirs'], 'Source authorization differs')
    require(all(Path(p).is_dir() and not Path(p).is_symlink() for p in row['source_run_dirs']), 'Invalid source run roots')
    profile = load_profile(Path(row['config']))
    task = CannBenchCatalog(profile.lock_path).get(row['task'])
    require(task.to_dict() == row['task_identity'] and task.case_count == 20, 'Task identity/coverage changed')
    from control_plane.memory.skillbook import enable_skillbook
    from control_plane.experiment_policy import prepare_experiment
    from substrate.isolation import wrap_command
    preflight_dir = Path(row['config']).parent / 'preflight'
    preflight_dir.mkdir(exist_ok=True)
    require(enable_skillbook(config, row['condition']) is not None, 'Skillbook condition must be enabled')
    prepare_experiment(config, preflight_dir, profile=profile)
    runtime = probe_runtime(profile)
    save(preflight_dir / 'runtime.json', runtime)
    require(runtime['available'], 'Formal runtime unavailable')
    shared_gate(row)
    device_gate(row['physical_device'])
    with tempfile.TemporaryDirectory(prefix='device-', dir=preflight_dir) as temp:
        argv, env = guarded_command(['bash', resolve_launcher(profile), '--preflight'], profile=profile,
                                    writable=[Path(temp)], environment={**os.environ, 'ASCEND_RT_VISIBLE_DEVICES': str(row['physical_device'])})
        check = subprocess.run(argv, cwd=profile.repository, env=env, timeout=180, capture_output=True, text=True)
        save(preflight_dir / 'device-runtime.json', {'returncode': check.returncode, 'stdout': check.stdout, 'stderr': check.stderr,
                                                  'policy': os.environ['ASCEND_EXP_EXPERIMENT_POLICY']})
        require(check.returncode == 0, 'Isolated device runtime preflight failed')
    workspace = preflight_dir / 'agent-workspace'
    (workspace / 'submission').mkdir(parents=True, exist_ok=True)
    donors = [str(Path(p) / 'checkpoints/latest.json') for p in row['source_run_dirs'] if (Path(p) / 'checkpoints/latest.json').is_file()]
    forbidden = [row['memory_root'], row['cwd'], str(Path(row['cwd']) / 'AGENTS.md'), *donors]
    require(all(Path(p).exists() for p in forbidden), 'Isolation targets must exist')
    code = "import pathlib,json; denied=[]\nfor name in " + repr(forbidden) + ":\n p=pathlib.Path(name)\n try:\n  list(p.iterdir()) if p.is_dir() else p.read_bytes()\n except PermissionError: denied.append(name)\n else: raise SystemExit('protected input readable: '+name)\nprint(json.dumps(denied))"
    with tempfile.TemporaryDirectory(prefix='agent-', dir=preflight_dir) as temp:
        private = Path(temp)
        (private / 'tmp').mkdir()
        argv, env = wrap_command(config, workspace, private, [row['python'], '-c', code], dict(os.environ))
        check = subprocess.run(argv, cwd=workspace, env=env, capture_output=True, text=True, timeout=30)
        save(preflight_dir / 'agent-isolation.json', {'returncode': check.returncode, 'stdout': check.stdout, 'stderr': check.stderr,
                                                   'protected': forbidden, 'boundary': 'filesystem; endpoint routing is not a network ACL'})
        require(check.returncode == 0, 'Agent filesystem isolation failed')
    # The trusted source loader behind the MCP source tool retains access.
    from control_plane.memory.recalled_source import RecalledSource
    loader = RecalledSource(Path(row['cwd']) / 'artifacts', workspace, row['source_run_dirs'])
    source_reads = []
    for donor in row['source_run_dirs']:
        journal = Path(donor) / 'experience_publication.json'
        if not journal.is_file():
            continue
        published = json.loads(journal.read_text()).get('published', {})
        record = next((r for r in published.values() if r.get('authority') == 'formal_evaluator' and r.get('source_ref') and r.get('run_id')), None)
        if record:
            source = loader(record, paths=[])
            require(source.get('files') and (source.get('evaluated_archive_sha256') or source['archive_sha256']) == record['source_ref'],
                    'Authorized source manifest must verify against the evaluated source')
            source_reads.append({'run_dir': donor, 'source_ref': record['source_ref'], 'archive_sha256': source['archive_sha256']})
    save(preflight_dir / 'authorized-sources.json', {'reads': source_reads, 'scope': 'trusted controller loader used by MCP; no candidate direct filesystem access'})
    # Parse condition through the actual assembly configuration contract.
    from control_plane.configuration import ResolvedConfig
    ResolvedConfig.resolve(config, condition=row['condition'], logical_device=0)


def audit_publication(run, expected_cases):
    """Check every attached formal node against its authoritative publication."""
    from cannbench_adapter.node_query import formal_result
    checkpoint = json.loads((run / 'checkpoints/latest.json').read_text())
    publication = json.loads((run / 'experience_publication.json').read_text())
    require(not publication.get('errors'), 'Controller memory publication errors')
    published = publication['published']
    for node in checkpoint['nodes']:
        status = node['status']
        if status in {'ROOT', 'GENERATION_ERROR', 'STATIC_INVALID'}:
            continue
        key = node['node_id']
        record = published.get(key)
        require(isinstance(record, dict), 'Missing formal-node publication: ' + key)
        source = node['source_sha256']
        require(record.get('source_ref') == source and digest(run / 'sources' / source) == source,
                'Publication/source archive identity differs: ' + key)
        require(record.get('status') == status and record.get('authority') == 'formal_evaluator',
                'Publication formal status/authority differs: ' + key)
        raw_path = run / 'evaluations/reports' / source[:16] / 'adapter_result.json'
        raw = json.loads(raw_path.read_text())
        result = formal_result(raw, status)
        if status == 'SUCCESS':
            speedup = node.get('speedup')
            require(type(speedup) in (int, float) and math.isfinite(speedup) and speedup > 0,
                    'SUCCESS lacks finite complete speedup: ' + key)
            coverage = result.get('coverage') or {}
            require(result.get('performance_completed') is True
                    and coverage.get('passed_cases') == coverage.get('total_cases') == expected_cases
                    and record.get('performance_completed') is True
                    and record.get('coverage') == coverage
                    and record.get('speedup_vs_official') == speedup,
                    'SUCCESS publication lacks full correctness/performance: ' + key)


def completion(row):
    run = Path(row['run_dir'])
    meta = json.loads((run / 'run.json').read_text())
    require(meta.get('status') == 'completed' and meta.get('infrastructure_failure') is False,
            'Task lacks completed non-infrastructure controller result')
    pending_path = run / 'experience_pending.json'
    memory_pending = pending_path.exists()
    if memory_pending:
        pending = json.loads(pending_path.read_text())
        require(pending.get('state') == 'publication_pending',
                'Unrecognized pending memory publication state')
    else:
        audit_publication(run, row['task_identity']['case_count'])
    shared_gate(row)
    skill_root = Path(row['memory_root'])
    require(skill_root.is_dir(), 'Shared Skillbook memory_root missing')
    skills = skill_root / 'skills.json'
    require(skills.is_file(), 'Shared Skillbook skills.json missing after run')
    payload = json.loads(skills.read_text())
    require(isinstance(payload.get('skills'), dict), 'Skillbook store is corrupt')
    save(run / 'batch-skillbook-audit.json', {
        'memory_root': str(skill_root),
        'skill_count': len(payload['skills']),
        'memory_pending': memory_pending,
        'publication_audited': not memory_pending,
    })
    device_gate(row['physical_device'])
    shared_gate(row)


def supervise(row):
    run = Path(row['run_dir'])
    require(not any(run.iterdir()), 'Controller run directory must be fresh and empty')
    owner = uuid.uuid4().hex
    owned = OwnedProcesses(owner)
    env = {**os.environ, 'ASCEND_EXP_TRAIN_OWNER': owner,
           'ASCEND_RT_VISIBLE_DEVICES': str(row['physical_device'])}
    command = [row['python'], '-m', 'control_plane.cli', 'run', '--condition', row['condition'],
               '--operator', row['operator'], '--device', '0', '--config', row['config'],
               '--profile', row['config'], '--run-dir', row['run_dir']]
    receipt_path = Path(row['config']).parent / 'supervisor.json'
    started_wall = time.time()
    run_budget = float(row['run_budget_seconds'])
    raw_config = json.loads(Path(row['config']).read_text())
    from control_plane.run_budget import formal_eval_envelope_seconds
    max_measurement_retries = int(
        (raw_config.get('mcts') or {}).get('max_measurement_retries', 2)
    )
    # Scheduling resource envelope only: the full normal formal transaction
    # (first attempt plus bounded same-source retries) and cleanup.  It never
    # extends the task's training budget.
    eval_envelope = formal_eval_envelope_seconds(raw_config)
    hard_deadline = started_wall + run_budget + eval_envelope + 120.0
    receipt = {
        'status': 'starting', 'command': command, 'owner': owner,
        'started_unix': started_wall, 'run_budget_seconds': run_budget,
        'deadline_unix': started_wall + run_budget,
        'formal_eval_envelope_seconds': eval_envelope,
        'max_measurement_retries': max_measurement_retries,
        'hard_deadline_unix': hard_deadline,
    }
    save(receipt_path, receipt)
    child = None
    child_exited_at = None
    try:
        child = subprocess.Popen(command, cwd=row['cwd'], env=env, start_new_session=True)
        receipt.update(status='running', pid=child.pid, birth=processes()[child.pid]['birth'])
        save(receipt_path, receipt)
        while True:
            owned.refresh(child.pid if child.poll() is None else None)
            # The controller owns deadline admission and finishes its own
            # cleanup.  The supervisor only enforces the finite formal-
            # evaluation resource envelope; it never sends SIGINT to a
            # controller that is shutting down normally.
            require(time.time() < hard_deadline,
                    'Controller exceeded the formal-evaluation resource envelope')
            if child.poll() is not None:
                child_exited_at = time.time()
                require(child.returncode in (0, 2),
                        f'Controller abnormal exit {child.returncode}')
                break
            time.sleep(1)
        while owned.refresh():
            require(time.time() < hard_deadline, 'Cleanup exceeded the scheduling envelope')
            time.sleep(1)
        signal.alarm(max(1, int(hard_deadline - time.time())))
        completion(row)
        signal.alarm(0)
        receipt.update(status='completed', exit_code=child.returncode)
    finally:
        signal.alarm(0)
        owned.kill()
        if child is not None:
            child.wait(timeout=10)
        finished = time.time()
        receipt.update(
            elapsed_seconds=finished - started_wall,
            formal_drain_seconds=max(0.0, (child_exited_at or finished) - float(receipt['deadline_unix'])),
            cleanup_seconds=max(0.0, finished - (child_exited_at or finished)),
            total_elapsed_seconds=finished - started_wall,
            finished_unix=finished,
        )
        if receipt['status'] != 'completed':
            receipt['status'] = 'blocked'
        save(receipt_path, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', action='store_true')
    group.add_argument('--run', action='store_true')
    group.add_argument('--completion', action='store_true')
    group.add_argument('--receipt', action='store_true')
    args = parser.parse_args()
    row = json.loads(args.task.read_text())
    sys.path.insert(0, row['cwd'])
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
        signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    if args.check:
        preflight(row)
    elif args.run:
        supervise(row)
    elif args.receipt:
        receipt = json.loads((Path(row['config']).parent / 'supervisor.json').read_text())
        require(receipt.get('status') == 'completed', 'Supervisor has no successful closeout receipt')
        device_gate(row['physical_device'])
    else:
        completion(row)


if __name__ == '__main__':
    main()
