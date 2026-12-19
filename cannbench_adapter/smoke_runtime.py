"""Run an exact correctness batch through the installed official harness.

Copied into the immutable snapshot; no generated operator code is changed.
The package is built/installed once and the selected cases run in one
official eval-child, matching the formal correctness grouping.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
import time
import traceback


def write_state(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False))
    os.replace(temp, path)


def run(source, operator):
    from kernel_eval import staged_eval as harness
    from kernel_eval.utils.path_resolver import resolve_task_dir
    request = json.loads((source / '.smoke-request.json').read_text())
    report = Path(request['reports_dir'])
    state = report / 'progress.json'
    started = time.monotonic()
    timings = {}
    completed = []
    phase = 'setup'
    artifact = None

    def publish(**extra):
        write_state(state, {'phase': phase, 'phase_timings': timings,
            'completed_case_ids': completed, 'elapsed_seconds': time.monotonic()-started, 'wheel': artifact, **extra})

    try:
        args = harness.create_parser().parse_args(['--task-dir', request['task_dir'],
            '--operator', operator, '--source-dir', str(source), '--device-id', request['device'],
            '--reports-dir', str(report), '--no-perf', '--no-iterative-compile',
            '--processes-per-card', '1', '--eval-seed', '0'])
        bench_root, prefix = resolve_task_dir(args.task_dir, harness.get_project_root())
        phase = 'build'; publish(); t = time.monotonic()
        wheel = request.get('wheel')
        if wheel:
            path = source / 'dist' / wheel['name']
            if hashlib.sha256(path.read_bytes()).hexdigest() != wheel['sha256']:
                raise ValueError('cached wheel identity changed')
            timings['build_reused'] = True
        elif harness._compile(args, bench_root) != 0:
            publish(status='build_failed')
            return 1
        timings['build_seconds'] = time.monotonic()-t
        built = sorted((source/'dist').glob('*.whl'))
        if len(built) != 1:
            raise ValueError('expected exactly one built wheel')
        artifact = {'name': built[0].name, 'sha256': hashlib.sha256(built[0].read_bytes()).hexdigest()}
        (report/'build').mkdir(exist_ok=True)
        shutil.copy2(built[0], report/'build'/built[0].name)
        phase = 'install'; publish(); t = time.monotonic()
        cfg = harness._make_config(args, bench_root, enable_profiler=False)
        matched = harness._install_or_scan(args, cfg)
        rel_paths = harness._operator_rel_paths(matched, bench_root, selected=None)
        all_cases = harness._load_cases(args, bench_root, rel_paths, filter_prefix=prefix)
        cases = {harness._case_num(case): case for case in all_cases}
        for case_id in request['case_ids']:
            if case_id not in cases:
                raise ValueError('official loader did not resolve every requested case')
        timings['install_seconds'] = time.monotonic()-t
        phase = 'runtime_initialization'; publish(); t = time.monotonic()
        import torch
        import torch_npu  # noqa: F401 - registers torch.npu
        torch.npu.set_device(0)
        torch.empty(1, device='npu')
        torch.npu.synchronize()
        timings['runtime_initialization_seconds'] = time.monotonic()-t
        phase = 'correctness'; publish(active_case_ids=request['case_ids']); t = time.monotonic()
        # One official eval-child evaluates the whole selected batch, matching
        # the formal correctness grouping. Per-case child processes would hide
        # buffer reuse and other state that only breaks on later invocations.
        results = harness._evaluate_cases(
            args, cfg, [cases[i] for i in request['case_ids']], enable_profiler=False,
        )
        harness._save_report(args, cfg, results, stage='correctness', contains_performance=False)
        completed.extend(request['case_ids'])
        timings['batch_seconds'] = time.monotonic()-t
        phase = 'complete'; publish(status='complete')
        return 0
    except Exception as exc:
        publish(status='error', error=f'{type(exc).__name__}: {exc}', exception_chain=traceback.format_exc())
        return 125 if phase in ('setup', 'runtime_initialization') else 1


def prepare_import_path(source, report):
    # The snapshot contains the package's Python files but not the installed
    # extension. It must not shadow the wheel in this process or child workers.
    sys.path[:] = [entry for entry in sys.path
                   if entry and not Path(entry).resolve().is_relative_to(source.resolve())]
    os.chdir(report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--submission', type=Path, required=True)
    parser.add_argument('--operator', required=True)
    args = parser.parse_args()
    source = args.submission.resolve()
    request = json.loads((source/".smoke-request.json").read_text())
    prepare_import_path(source, Path(request["reports_dir"]))
    return run(source, args.operator)


if __name__ == '__main__':
    raise SystemExit(main())
