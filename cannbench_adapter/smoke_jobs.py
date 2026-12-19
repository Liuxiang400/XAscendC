"""Persistent smoke jobs with immutable inputs and bounded interruptible waits."""
from __future__ import annotations

import os
import json
import re
import signal
import subprocess
import time
import threading
import uuid
from pathlib import Path

from .fsutil import atomic_write_json, read_json


class SmokeJobs:
    def __init__(self, runner, worker_command):
        self.runner = runner
        self.worker_command = worker_command
        self.root = runner.workspace / '.smoke_jobs'
        self.processes = {}
        self.last_results = {}

    def active(self):
        job_ids = set(self.processes) | {p.parent.name for p in self.root.glob('*/request.json')}
        for job_id in sorted(job_ids):
            value = read_json(self.root / job_id / 'result.json')
            if value is None or value.get('status') == 'running':
                value = self.result(job_id)
                if value.get('status') == 'running':
                    return value
        return None

    def start(self, case_ids=None, timeout_seconds=None):
        # Only one device check per candidate. Repeated calls reuse the active ID.
        for process in self.processes.values():
            process.poll()  # reap completed workers before launching another check
        active = self.active()
        if active:
            return {**active, 'note': 'An existing smoke job is active; query it before starting another batch.'}
        try:
            selected = self.runner._select_cases(case_ids)
        except ValueError as exc:
            return {'status': 'invalid_request', 'error': str(exc)}
        job_id = uuid.uuid4().hex
        directory = self.root / job_id
        frozen = directory / 'workspace'
        frozen.mkdir(parents=True)
        digest = self.runner.source_digest
        self.runner._snapshot(frozen)
        from .packaging import source_hash
        if source_hash(frozen / 'submission') != digest:
            return {'status': 'infrastructure_error', 'error': 'source changed while freezing smoke input'}
        budget = timeout_seconds or self.runner.command_timeout
        manifest = {'job_id': job_id, 'source_sha256': digest, 'case_ids': selected,
                    'timeout_seconds': budget, 'started_monotonic': time.monotonic(),
                    'case_plan': self.runner.case_plan(), 'service_pid': os.getpid(),
                    'service_birth': _process_birth(os.getpid())}
        atomic_write_json(directory / 'request.json', manifest)
        value = {**manifest, 'status': 'running', 'cases': [], 'completed_case_ids': [],
                 'recommended_timeout_seconds': self.runner.command_timeout,
                 'budget_note': 'The whole budget includes validation, build/install, runtime initialization and case checks. '
                                'Use the default budget unless measured phase timings justify a shorter one.',
                 'result_path': str(directory / 'result.json'),
                 'next_action': 'Call smoke_result(job_id) to wait for evidence; use cancel_smoke(job_id) to stop this job.'}
        atomic_write_json(directory / 'result.json', value)
        cached = self.runner.cached_smoke(selected)
        if cached is not None:
            value.update(cached)
            atomic_write_json(directory / 'result.json', value)
            return value
        try:
            with (directory / 'worker.log').open('w') as log:
                process = subprocess.Popen(self.worker_command(frozen, directory), stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=log, start_new_session=os.name != 'nt')
        except OSError as exc:
            value.update(status='infrastructure_error', error=str(exc))
            atomic_write_json(directory / 'result.json', value)
            return value
        self.processes[job_id] = process
        atomic_write_json(directory / 'owner.json', {'pid': process.pid, 'birth': _process_birth(process.pid)})
        return value

    def cancel(self, job_id, *, reason='Cancelled by agent request'):
        """Cancel only this job's identity-checked worker and descendants.

        Ownership is durable so a restarted MCP server can cancel a surviving
        worker. PID reuse or unverifiable ownership never authorizes a signal.
        """
        if not re.fullmatch(r'[0-9a-f]{32}', job_id):
            return {'status': 'invalid_request', 'error': 'Invalid smoke job ID'}
        directory = self.root / job_id
        if not (directory / 'request.json').is_file():
            return {'status': 'invalid_request', 'error': 'Unknown smoke job ID'}
        value = read_json(directory / 'result.json') or dict(self.last_results.get(job_id) or {})
        if value.get('status') not in {None, 'running'}:
            value['source_matches_current'] = value.get('source_sha256') == self.runner.source_digest
            return value
        owner = read_json(directory / 'owner.json') or {}
        pid, birth = owner.get('pid'), owner.get('birth')
        process = self.processes.get(job_id)
        # An unreaped direct Popen child cannot have its PID reused. This also
        # supports local non-Linux verification without /proc; after service
        # restart, durable birth identity is required instead.
        direct = process if process and process.pid == pid and not birth else None
        if pid == os.getpid() or not _owned_alive(pid, birth, direct):
            return {**value, 'job_id': job_id, 'status': 'cancellation_blocked',
                    'cleanup_complete': False, '_mcp_is_error': True,
                    'error': 'Cannot verify smoke worker ownership; no process was signalled.',
                    'next_action': 'Query smoke_result for terminal state; do not use shell kill.'}
        atomic_write_json(directory / 'cancel-request.json', {'reason': reason, 'requested_at': time.time()})
        owned = {pid: birth, **_descendants(pid, birth)}
        _signal_owned({pid: birth}, signal.SIGTERM, direct)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and any(_owned_alive(p, b, direct) for p, b in owned.items()):
            owned.update(_descendants(pid, birth))
            process = self.processes.get(job_id)
            if process:
                process.poll()
            time.sleep(.05)
        _signal_owned(owned, signal.SIGKILL, direct)
        process = self.processes.get(job_id)
        if process:
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline and any(_owned_alive(p, b, direct) for p, b in owned.items()):
            time.sleep(.05)
        clean = not any(_owned_alive(p, b, direct) for p, b in owned.items())
        # The worker may have published additional completed cases while
        # shutting down. Read only after cleanup, then preserve that evidence.
        value = read_json(directory / 'result.json') or value
        value.update(job_id=job_id, status='cancelled' if clean else 'running',
                     phase='cancelled' if clean else 'cancelling', error=reason,
                     cleanup_complete=clean)
        request = read_json(directory / 'request.json') or {}
        completed = value.get('completed_case_ids') or []
        value['not_run_case_ids'] = [i for i in request.get('case_ids', []) if i not in completed]
        value['next_action'] = ('Start a new smoke job when needed.' if clean else
                                'Retry cancel_smoke(job_id); cleanup is not yet complete.')
        atomic_write_json(directory / 'result.json', value)
        value['source_matches_current'] = value.get('source_sha256') == self.runner.source_digest
        return value

    def result(self, job_id, wait_seconds=0, *, interrupt=None):
        if not re.fullmatch(r'[0-9a-f]{32}', job_id):
            return {'status': 'invalid_request', 'error': 'Invalid smoke job ID'}
        path = self.root / job_id / 'result.json'
        request = read_json(path.parent / 'request.json') or {}
        # The worker owns the whole-batch deadline, including preparation.
        # A bounded cleanup grace lets its watchdog publish terminal evidence.
        until_terminal = wait_seconds is None
        deadline = (request.get('started_monotonic', time.monotonic())
                    + request.get('timeout_seconds', self.runner.command_timeout) + 5
                    if until_terminal else time.monotonic() + min(7200, max(0, wait_seconds)))
        while True:
            try:
                value = json.loads(path.read_text())
                if not isinstance(value, dict):
                    raise ValueError('Smoke result must be an object')
            except (OSError, ValueError) as exc:
                known = job_id in self.processes or (path.parent / 'request.json').exists()
                if isinstance(exc, FileNotFoundError) and not known:
                    return {'status': 'invalid_request', 'error': 'Unknown smoke job ID'}
                # A known job with an unreadable result is a service/storage problem,
                # never a caller-ID error. Preserve the previous partial evidence.
                manifest = read_json(path.parent / 'request.json') or {'job_id': job_id}
                value = dict(self.last_results.get(job_id) or manifest)
                pid = (read_json(path.parent / 'owner.json') or {}).get('pid')
                process = self.processes.get(job_id)
                alive = process.poll() is None if process else _alive(pid)
                value.update(status='running' if alive else 'infrastructure_error',
                    phase='result_read', result_read_error=f'{type(exc).__name__}: {exc}', retryable=alive)
                with (path.parent / 'read-errors.jsonl').open('a') as stream:
                    stream.write(json.dumps({'error': value['result_read_error'], 'time': time.time()})+'\n')
                value['source_matches_current'] = value.get('source_sha256') == self.runner.source_digest
                return value
            self.last_results[job_id] = value
            process = self.processes.get(job_id)
            if process:
                process.poll()
            if value.get('status') == 'running':
                process = self.processes.get(job_id)
                pid = (read_json(path.parent / 'owner.json') or {}).get('pid')
                alive = process.poll() is None if process else _alive(pid)
                if not alive:
                    value.update(status='infrastructure_error', error='Smoke worker exited without a final result')
                    atomic_write_json(path, value)
            if (value.get('status') != 'running' or time.monotonic() >= deadline
                    or (interrupt is not None and interrupt.is_set())):
                value = dict(value)
                if (value.get('status') == 'running' and until_terminal
                        and time.monotonic() >= deadline):
                    value = self.cancel(job_id, reason='Whole smoke budget exhausted; worker exceeded cleanup grace')
                    if value.get('status') == 'cancelled' and value.get('cleanup_complete'):
                        value.update(status='budget_exhausted', phase='budget_exhausted')
                        atomic_write_json(path, value)
                elif value.get('status') == 'running' and wait_seconds:
                    value['wait_expired'] = time.monotonic() >= deadline
                    value['next_action'] = 'Call smoke_result with this job_id to continue waiting; do not start a duplicate job.'
                value['source_matches_current'] = value.get('source_sha256') == self.runner.source_digest
                return value
            delay = min(.2, max(0, deadline - time.monotonic()))
            if interrupt is not None:
                interrupt.wait(delay)
            else:
                time.sleep(delay)

    def close(self):
        # Agent EOF must not leave device work overlapping the controller evaluator.
        owned_jobs = set(self.processes)
        for path in self.root.glob('*/request.json'):
            request = read_json(path) or {}
            if (request.get('service_pid') == os.getpid()
                    and (not request.get('service_birth')
                         or _same_process(os.getpid(), request['service_birth']))):
                owned_jobs.add(path.parent.name)
        # Another live MCP connection may share this candidate workspace. Its
        # EOF must not cancel jobs owned by that other service process.
        for job_id in owned_jobs:
            self.cancel(job_id, reason='Agent feedback service closed')
            process = self.processes.get(job_id)
            if process:
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    owner = read_json(self.root / job_id / 'owner.json') or {}
                    if owner.get('pid') == process.pid:
                        birth = owner.get('birth')
                        owned = {process.pid: birth, **_descendants(process.pid, birth)}
                        _signal_owned(owned, signal.SIGKILL, process if not birth else None)
                        try:
                            process.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            pass


def _process_birth(pid):
    if type(pid) is not int or pid <= 1:
        return None
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        return f'linux:{boot}:{fields[19]}'
    except (OSError, IndexError):
        return None


def _same_process(pid, birth):
    return bool(birth) and _process_birth(pid) == birth


def _owned_alive(pid, birth, direct=None):
    return (direct.poll() is None if direct is not None and direct.pid == pid
            else _same_process(pid, birth))


def _descendants(pid, birth):
    if not Path('/proc').is_dir() or not _same_process(pid, birth):
        return {}
    from .bounded_process import _linux_processes
    processes = _linux_processes()
    if not _same_process(pid, birth):
        return {}
    prefix = birth.rsplit(':', 1)[0]
    found, pending = {}, [pid]
    while pending:
        parent = pending.pop()
        for child, (ppid, started) in processes.items():
            if ppid == parent and child not in found and child != pid:
                found[child] = f'{prefix}:{started}'
                pending.append(child)
    return found


def _signal_owned(owned, sig, direct=None):
    for pid, birth in reversed(list(owned.items())):
        if pid != os.getpid() and _owned_alive(pid, birth, direct):
            try:
                if direct is not None and direct.pid == pid:
                    direct.send_signal(sig)
                else:
                    os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass


def _alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class SmokeCancelled(Exception):
    pass


class SmokeBudgetExpired(Exception):
    pass


def run_smoke_job(runner, directory):
    directory = Path(directory)
    request = read_json(directory / 'request.json')
    runner._trial_job_ref = {'job_id': request['job_id'], 'job_ref': str(directory)}
    path = directory / 'result.json'

    def publish(value):
        recorder = getattr(runner, 'trial_recorder', None)
        if recorder is not None and recorder.current is not None:
            value = {**value, 'trial_id': recorder.current['trial_id']}
        atomic_write_json(path, {**request, **value, 'job_id': request['job_id'],
                                 'result_path': str(path)})

    budget_expired = threading.Event()
    started = request.get('started_monotonic', time.monotonic())
    budget = request['timeout_seconds']

    def cancel(signum, frame):
        if budget_expired.is_set():
            raise SmokeBudgetExpired('Whole smoke budget exhausted, including preparation')
        requested = read_json(directory / 'cancel-request.json') or {}
        raise SmokeCancelled(requested.get('reason') or 'Agent feedback service closed')

    signal.signal(signal.SIGTERM, cancel)
    done = threading.Event()
    def watch_service():
        while not done.wait(.1):
            if time.monotonic() - started >= budget:
                budget_expired.set()
                os.kill(os.getpid(), signal.SIGTERM)
                return
            if not (_same_process(request['service_pid'], request['service_birth'])
                    if request.get('service_birth') else _alive(request['service_pid'])):
                os.kill(os.getpid(), signal.SIGTERM)
                return
    threading.Thread(target=watch_service, daemon=True).start()
    try:
        if runner.source_digest != request['source_sha256']:
            raise ValueError('Smoke snapshot hash does not match requested source')
        value = runner.smoke_evaluate(request['case_ids'], total_timeout=request['timeout_seconds'], progress=publish)
    except SmokeBudgetExpired as exc:
        value = {**(read_json(path) or {}), 'status': 'budget_exhausted', 'error': str(exc),
                 'elapsed_seconds': time.monotonic()-started}
        completed = value.get('completed_case_ids') or []
        value['not_run_case_ids'] = [i for i in request['case_ids'] if i not in completed]
        value.setdefault('phase', 'preparation')
    except SmokeCancelled as exc:
        value = {**(read_json(path) or {}), 'status': 'cancelled', 'error': str(exc)}
    except Exception as exc:
        value = {**(read_json(path) or {}), 'status': 'infrastructure_error',
                 'error': f'{type(exc).__name__}: {exc}'}
    done.set()
    if getattr(runner, "_trial_last", None):
        value = {**value, **runner._trial_last}
    publish(value)
