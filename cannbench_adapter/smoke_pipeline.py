"""One-build smoke batches with per-case caching and phase-labelled partial evidence."""
from __future__ import annotations
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import uuid

from .bounded_process import run_bounded
from .correctness import case_counts, case_state, extract_correctness_evidence, render_correctness_feedback
from .fsutil import atomic_write_json, read_json, sha256_file
from .runtime_guard import guarded_command

VERSION = 10

_ACL_INIT_FAILURE_MARKERS = (
    "aclinit, error code is 507008",
    "failed to obtain the soc version",
    "init soc version failed",
)


def _acl_initialization_failure(stdout: str, stderr: str) -> bool:
    output = f"{stdout or ''}\n{stderr or ''}".lower()
    return any(marker in output for marker in _ACL_INIT_FAILURE_MARKERS)


def reusable_wheel(runner, base):
    for name in ('compile.json', 'smoke-build.json'):
        record = read_json(runner._root() / name) or {}
        if (record.get('status') not in ('passed', 'built')
                or record.get('source_sha256') != base['source_sha256']
                or record.get('runtime') != base.get('runtime')):
            continue
        path = Path(record.get('wheel') or '')
        if path.is_file() and sha256_file(path) == record.get('wheel_sha256'):
            return path
    return None


def cached_cases(runner, selected, base):
    cached = [read_json(runner._root()/'smoke-cases'/f'{i}.json') or {} for i in selected]
    if all(c.get('runtime') == base.get('runtime') and c.get('source_sha256') == base.get('source_sha256')
           and c.get('version') == VERSION for c in cached):
        return [c['case'] for c in cached]
    return None


def evaluate_batch(runner, case_ids, total_timeout, progress):
    started = time.monotonic()
    budget = runner.command_timeout if total_timeout is None else total_timeout
    deadline = started + budget
    base = runner._static_result()
    if not base['static_validation'].get('valid'):
        return {**base, 'tool': 'smoke_evaluate', 'status': 'static_invalid'}
    try:
        selected = runner._select_cases(case_ids)
    except ValueError as exc:
        return {**base, 'status': 'invalid_request', 'error': str(exc)}
    host_mode = bool(getattr(runner.profile, 'host_mode', False))
    case_cache = runner._root() / 'smoke-cases'
    cases = cached_cases(runner, selected, base)
    if cases is not None:
        return finish(base, selected, cases, selected, 'complete', started, cached=True)
    reports = runner._root() / 'smoke-runs' / uuid.uuid4().hex
    reports.mkdir(parents=True)
    state = {'phase': 'preparation', 'completed_case_ids': []}
    cases = []
    status = 'complete'
    error = None
    stdout = stderr = ''
    timings = {'validation_seconds': time.monotonic()-started}
    done = threading.Event()
    last_progress_stamp = None

    def collect():
        nonlocal state, cases, last_progress_stamp
        progress_file = reports / 'progress.json'
        if not progress_file.exists():
            return
        stamp = progress_file.stat().st_mtime_ns
        if stamp == last_progress_stamp:
            return
        value = read_json(progress_file)
        if value:
            last_progress_stamp = stamp
            state = value
            payload = latest_report(reports)
            measured = extract_correctness_evidence(payload, max_cases=len(selected)).get('cases') or []
            if len(measured) >= len(cases):
                cases = measured
            if progress:
                progress({'status': 'running', 'phase': state['phase'], 'case_ids': selected,
                    'completed_case_ids': state['completed_case_ids'], 'cases': cases,
                    'phase_timings': {**timings, **state.get('phase_timings', {})}})

    def watch():
        while not done.wait(.5):
            collect()

    try:
        with tempfile.TemporaryDirectory(prefix='cannbench-smoke-batch-') as temp:
            snapshot = runner._snapshot(Path(temp))
            runner._begin_trial(snapshot, 'smoke_evaluate', {'case_ids': selected, 'timeout_seconds': budget}, base['source_sha256'])
            script = snapshot / '.cannbench_smoke.py'
            shutil.copy2(Path(__file__).with_name('smoke_runtime.py'), script)
            wheel = reusable_wheel(runner, base)
            wheel_record = None
            if wheel:
                (snapshot / 'dist').mkdir(exist_ok=True)
                shutil.copy2(wheel, snapshot / 'dist' / wheel.name)
                wheel_record = {'name': wheel.name, 'sha256': sha256_file(wheel)}
            request = {'case_ids': selected, 'device': str(runner.device),
                'task_dir': (str(runner.profile.lock_path.parent / 'tasks') if host_mode
                             else '/opt/cann-bench/tasks'),
                'reports_dir': str(reports) if host_mode else '/reports',
                'wheel': wheel_record}
            atomic_write_json(snapshot / '.smoke-request.json', request)
            command = (runner._smoke_command(snapshot, script) if host_mode else
                       runner._smoke_command(snapshot, script, reports=reports))
            t = time.monotonic()
            command, env = guarded_command(command, profile=runner.profile,
                writable=[Path(temp), reports], environment={**os.environ,
                    'ASCEND_RT_VISIBLE_DEVICES': str(runner.device)})
            timings['guard_seconds'] = time.monotonic()-t
            if deadline <= time.monotonic():
                raise subprocess.TimeoutExpired('smoke preparation', budget)
            monitor = threading.Thread(target=watch, daemon=True)
            monitor.start()
            try:
                runner._mark_trial_execution(command)
                result = run_bounded(command, cwd=runner.profile.repository, env=env,
                    timeout=max(.01, deadline-time.monotonic()))
                stdout, stderr = result.stdout, result.stderr
                if _acl_initialization_failure(stdout, stderr):
                    status = 'infrastructure_error'
                    error = (
                        'NPU ACL initialization failed before kernel execution '
                        '(aclInit 507008 / SOC version)'
                    )
                elif result.returncode in (125, 126, 127):
                    status = 'infrastructure_error'
                elif result.returncode and not latest_report(reports):
                    status = 'no_evidence'
            finally:
                done.set(); monitor.join()
    except subprocess.TimeoutExpired as exc:
        status = 'budget_exhausted'; error = str(exc)
        stdout, stderr = exc.stdout or '', exc.stderr or ''
    except (OSError, ValueError, RuntimeError) as exc:
        status = 'infrastructure_error'; error = str(exc)
    collect()
    artifact = state.get('wheel')
    verified_wheel = None
    if artifact:
        wheel_path = reports / 'build' / artifact['name']
        if wheel_path.is_file() and sha256_file(wheel_path) == artifact['sha256']:
            verified_wheel = artifact['sha256']
            atomic_write_json(runner._root() / 'smoke-build.json', {**base, 'status': 'built',
                'wheel': str(wheel_path), 'wheel_sha256': artifact['sha256']})
    completed = state.get('completed_case_ids') or []
    if verified_wheel:
        for case in cases:
            case['wheel_sha256'] = verified_wheel
    result = finish(base, selected, cases, completed, status, started)
    result.update(phase=state['phase'], phase_timings={**timings, **state.get('phase_timings', {})},
        error=error or state.get('error'), diagnostic_refs={'kind': 'raw_runtime_logs',
            'stdout': str(reports / 'stdout.log'), 'stderr': str(reports / 'stderr.log')},
        report_dir=str(reports), preparation_in_budget=True)
    (reports / 'stdout.log').write_text(stdout, errors='replace')
    (reports / 'stderr.log').write_text(stderr, errors='replace')
    recorder = getattr(runner, 'trial_recorder', None)
    if recorder is not None and recorder.current is not None:
        for case in cases:
            case['trial_id'] = recorder.current['trial_id']
    for case in cases:
        if case_state(case) not in {'passed', 'failed'}:
            continue
        match = re.search(r'(\d+)$', str(case.get('case_id', '')))
        if not match or int(match[1]) not in completed:
            continue
        case_id = int(match[1])
        atomic_write_json(case_cache / f'{case_id}.json', {'version': VERSION,
            'source_sha256': base['source_sha256'], 'runtime': base.get('runtime'), 'case': case})
    if result["status"] in {"passed", "failed"}:
        atomic_write_json(runner._root() / 'smoke.json', result)
    return result


def latest_report(root):
    files = sorted(root.glob('*correctness*.json'), key=lambda p: p.stat().st_mtime_ns)
    return (read_json(files[-1]) or {}) if files else {}


def finish(base, selected, cases, completed, status, started, cached=False):
    counts = case_counts(cases)
    if status == 'complete':
        status = ('no_evidence' if not cases else 'partial'
                  if counts['passed_cases'] + counts['failed_cases'] != len(selected)
                  else 'failed' if counts['failed_cases'] else 'passed')
    evidence = {'cases': cases, **counts}
    trial_ids = sorted({c['trial_id'] for c in cases if c.get('trial_id')})
    result = {**base, **evidence, 'tool': 'smoke_evaluate', 'status': status,
        'smoke_classification_version': VERSION, 'case_ids': selected,
        'completed_case_ids': completed, 'not_run_case_ids': [i for i in selected if i not in completed],
        'elapsed_seconds': time.monotonic()-started, 'cached': cached,
        'evidence_trial_ids': trial_ids,
        'wheel_sha256': next(iter({c.get('wheel_sha256') for c in cases}))
            if cases and len({c.get('wheel_sha256') for c in cases}) == 1 else None,
        'feedback': render_correctness_feedback(evidence)}
    if len(trial_ids) == 1:
        result['trial_id'] = trial_ids[0]
    return result
