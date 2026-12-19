#!/usr/bin/env python3
"""Measure all locked CannBench cases, without changing published baselines.

Linux/NPU runner. Each measurement gets a fresh forked process; the parent
preloads torch but never initializes NPU. Profile data stays in the run folder.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.util
import importlib.metadata
import inspect
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.fsutil import write_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_collector(repo):
    os.environ['ASCEND_LAUNCH_MODE'] = 'ACL'
    sys.path.insert(0, str(Path(repo) / 'scripts'))
    import collect_baseline
    if collect_baseline.bench_inputs.torch.npu.is_initialized():
        raise RuntimeError('Parent must not initialize NPU before forking')
    return collect_baseline


def call_golden(golden, input_names, inputs, attrs):
    """Bind tensor slots by schema name; attributes may be interleaved."""
    if len(inputs) > len(input_names):
        raise ValueError('More input tensors than proto input names')
    parameters = dict(zip(input_names, inputs))
    for name, value in attrs.items():
        if name in parameters:
            if value is None and parameters[name] is None:
                continue
            raise ValueError(f'Conflicting tensor and attribute for {name}')
        parameters[name] = value
    inspect.signature(golden).bind(**parameters)
    return golden(**parameters)


def load_golden(spec):
    path = Path(spec['task_dir']) / 'golden.py'
    module_spec = importlib.util.spec_from_file_location('baseline_golden', path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, spec['function_name'])


def verify_reference(ref, spec, collector, *, collect):
    """Use CannBench's checker and CPU golden outside the timed region."""
    c = collect
    torch = c.bench_inputs.torch
    raw = spec['raw']
    attrs = c._normalize_attrs(raw.get('attrs') or {})
    cpu = c.bench_inputs.build_inputs(raw['input_shape'], raw['dtype'],
                                    raw.get('value_range'), spec['case_id'], op_key=spec['op_path'])
    from kernel_eval.utils.tensor_utils import tensors_to_fp64_cpu
    from kernel_eval.eval.accuracy_eval import AccuracyEvaluator
    import kernel_eval.checkers  # noqa: F401 -- registers the supplied checkers
    golden = load_golden(spec)
    with torch.no_grad():
        native_cpu = call_golden(golden, spec['input_names'], cpu, attrs)
        expected = call_golden(golden, spec['input_names'], tensors_to_fp64_cpu(cpu), attrs)
        npu = c.bench_inputs.to_device(cpu, collector.device_manager.get_device())
        npu = c.bench_inputs.apply_npu_op_aliases(npu, spec['op_path'], attrs)
        actual = ref(npu, attrs)
        torch.npu.synchronize()
    first = actual
    while isinstance(first, (tuple, list)) and first:
        first = first[0]
    if not isinstance(first, torch.Tensor) or first.device.type != 'npu':
        raise AssertionError('Reference returned no NPU tensor')
    checked = AccuracyEvaluator().evaluate(actual, expected, str(first.dtype).split('.')[-1],
                                           native_output=native_cpu)
    return dict(checked.to_dict(), method='CannBench relative_error checker, CPU FP64 golden and native CPU reference',
                scope='reference preflight; not a candidate formal evaluation')


def worker(spec, mode, directory, warmup, repeat, collect=None):
    """Only called in a clean child, never in the parent."""
    os.setsid()
    directory = Path(directory)
    log = open(directory / 'worker.log', 'w', buffering=1)
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    started = time.monotonic()
    result = {'op_path': spec['op_path'], 'case_id': spec['case_id'],
              'reference_kind': mode, 'status': 'error'}
    try:
        c = collect
        torch = c.bench_inputs.torch
        if mode == 'native':
            ref = c.ref_registry.get_ref(spec['op_path'])
            if ref is None:
                raise RuntimeError('No registered performance reference')
        else:
            golden = load_golden(spec)
            def ref(inputs, attrs):
                return call_golden(golden, spec['input_names'], inputs, attrs)
            # Packed scales are a native API representation, not golden inputs.
            c.bench_inputs.apply_npu_op_aliases = lambda inputs, *_: inputs
        reference_path = inspect.getsourcefile(ref if mode == 'native' else golden)
        result.update(reference_file=reference_path,
                      reference_sha256=digest(reference_path),
                      golden_sha256=digest(Path(spec['task_dir']) / 'golden.py'))
        def checked_ref(inputs, attrs):
            outputs = ref(inputs, attrs)
            def tensors(value):
                if isinstance(value, torch.Tensor):
                    return [value]
                if isinstance(value, dict):
                    return [t for v in value.values() for t in tensors(v)]
                if isinstance(value, (list, tuple)):
                    return [t for v in value for t in tensors(v)]
                return []
            found = tensors(outputs)
            if not found or any(t.device.type != 'npu' for t in found):
                raise RuntimeError('Reference returned no NPU tensor outputs')
            return outputs
        c.ref_registry.get_ref = lambda _: checked_ref
        config = c.Config(device_type='npu', device_id=0, enable_profiler=True,
                          profiler_level='Level1', warmup=warmup, repeat=repeat,
                          tasks_root=spec['tasks_root'], reports_dir=str(directory / 'reports'),
                          torch_op_guard_mode='off', enable_accuracy_retry=False, eval_seed=0,
                          enable_acl_launch_mode=True, enable_msprof_export=True,
                          perf_metric_strategy_override='msprof_summary')
        collector = c.BaselineCollector(config, Path(spec['tasks_root']), warmup, repeat)
        if spec.get('verify_reference'):
            result['reference_check'] = verify_reference(ref, spec, collector, collect=c)
            if not result['reference_check']['passed']:
                raise RuntimeError('Reference differs from CPU golden; see reference_check')
        measured = collector.collect_one_case(spec['op_path'], spec['case_id'], spec['raw'])
        result['measurement'] = measured
        if measured and measured.get('elapsed_us', 0) and measured['elapsed_us'] > 0:
            from kernel_eval.base.perf_strategy import parse_csv_kernels, _is_warmup_kernel
            paths = sorted((directory / 'reports').rglob('kernel_details.csv'))
            verified = []
            for path in paths:
                raw = path.read_bytes()
                if not raw or b'\x00' in raw:
                    continue
                rows = list(csv.DictReader(raw.decode().splitlines()))
                boundaries = [i for i, row in enumerate(rows)
                              if _is_warmup_kernel(row.get('Type', ''), row.get('Input Shapes', ''))]
                if len(boundaries) != repeat:
                    continue
                if any(end <= start + 1 for start, end in zip(boundaries, boundaries[1:] + [len(rows)])):
                    continue
                parsed = parse_csv_kernels(str(path))
                if parsed.get('total_kernel_us') == measured['elapsed_us']:
                    verified.append({'path': str(path.relative_to(directory)),
                                     'sha256': digest(path), 'measurement_steps': len(boundaries), 'parsed': parsed})
            if not verified:
                raise RuntimeError('No valid kernel_details.csv matches measured timing')
            result.update(status='measured', elapsed_us=measured['elapsed_us'], csv=verified)
        else:
            result['error'] = (measured or {}).get('error_msg', 'No measured time')
    except BaseException:
        result['error'] = traceback.format_exc()
    finally:
        result['wall_seconds'] = time.monotonic() - started
        write_json(directory / 'result.json', result)
        log.flush()


def run_attempt(ctx, spec, mode, directory, args, collect=None):
    directory.mkdir(parents=True, exist_ok=True)
    process = ctx.Process(target=worker, args=(spec, mode, str(directory), args.warmup, args.repeat, collect))
    started = time.monotonic()
    process.start()
    timed_out = False
    try:
        process.join(args.timeout)
        timed_out = process.is_alive()
    finally:
        # The child creates a new session before doing NPU work. Always clean
        # remaining profiler descendants, including on interruption or timeout.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        process.join(10)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if process.is_alive():
            process.kill()
        process.join()
    path = directory / 'result.json'
    if path.exists() and process.exitcode == 0 and not timed_out:
        return json.loads(path.read_text())
    result = {'status': 'infrastructure_error', 'reference_kind': mode,
              'error': f'Worker exit={process.exitcode}; timeout={timed_out}; no completed measurement',
              'wall_seconds': time.monotonic() - started}
    write_json(path, result)
    return result


def summarize(output, specs, manifest):
    rows, data, operators = [], {'_metadata': dict(manifest)}, []
    for spec in specs:
        path = output / 'cases' / spec['op_path'] / str(spec['case_id']) / 'case.json'
        result = json.loads(path.read_text()) if path.exists() else {'status': 'not_run'}
        measured = result.get('elapsed_us') if result['status'] == 'measured' else None
        published = spec['published_us']
        row = {'operator': spec['op_path'], 'case_id': spec['case_id'],
               'status': result['status'], 'reference_kind': result.get('reference_kind'),
               'measured_us': measured, 'published_us': published,
               'measured_over_published': measured / published if measured and published else None,
               'input_shape': json.dumps(spec['raw']['input_shape']),
               'dtype': json.dumps(spec['raw']['dtype']),
               'attrs': json.dumps(spec['raw'].get('attrs', {}), default=str),
               'error': result.get('error', '')}
        rows.append(row)
        if measured:
            level, slug = spec['op_path'].split('/')
            data.setdefault(level, {}).setdefault(slug, {})[str(spec['case_id'])] = {
                'baseline_perf_us': measured, 'reference_kind': result['reference_kind']}
    for op in sorted({r['operator'] for r in rows}):
        group = [r for r in rows if r['operator'] == op]
        valid = [r for r in group if r['measured_us']]
        ratios = [r['measured_over_published'] for r in valid if r['measured_over_published']]
        operators.append({'operator': op, 'expected': len(group), 'measured': len(valid),
                          'failed': sum(r['status'] not in ('measured', 'not_run') for r in group),
                          'not_run': sum(r['status'] == 'not_run' for r in group),
                          'complete': len(valid) == len(group),
                          'measured_over_published_geomean': math.exp(sum(map(math.log, ratios))/len(ratios)) if ratios else None})
    complete = all(r['status'] != 'not_run' for r in rows)
    progress = {'attempted_all': complete, 'all_measured': all(r['status'] == 'measured' for r in rows),
                'expected': len(rows), 'measured': sum(r['status'] == 'measured' for r in rows),
                'failed': sum(r['status'] not in ('measured', 'not_run') for r in rows),
                'not_run': sum(r['status'] == 'not_run' for r in rows), 'operators': operators}
    data['_metadata'].update(progress={k: v for k, v in progress.items() if k != 'operators'},
                             note='Raw local measurements; no cap, proxy or published fallback.')
    write_json(output / 'progress.json', progress)
    write_json(output / 'baseline.local.json', data)
    write_json(output / 'operators.json', operators)
    for filename, items in [('cases.csv', rows), ('operators.csv', operators)]:
        temporary = output / (filename + '.tmp')
        with temporary.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
        temporary.replace(output / filename)
    return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--tasks-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--op', help='Optional one-operator pilot; inventory still covers all 53')
    parser.add_argument('--cases', help='Optional comma-separated case IDs for pilot')
    parser.add_argument('--selection', type=Path, help='JSON list of {op_path, case_id} to measure')
    parser.add_argument('--verify-reference', action='store_true', help='Compare NPU outputs with task CPU golden before timing')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeat', type=int, default=20)
    parser.add_argument('--timeout', type=int, default=300)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if min(args.warmup, args.repeat, args.timeout) <= 0:
        parser.error('warmup, repeat and timeout must be positive')
    args.repo = args.repo.resolve()
    args.tasks_root = args.tasks_root.resolve()
    args.output = args.output.resolve()
    published_path = args.tasks_root / 'metadata/910b2.json'
    published = json.loads(published_path.read_text())
    specs, hashes = [], {}
    for cases_path in sorted(args.tasks_root.glob('level[1-4]/*/cases.yaml')):
        task = cases_path.parent
        op = task.relative_to(args.tasks_root).as_posix()
        proto = yaml.safe_load((task / 'proto.yaml').read_text())
        proto = proto.get('operator', proto)
        for name in ('cases.yaml', 'proto.yaml', 'golden.py', 'desc.md'):
            hashes[f'tasks/{op}/{name}'] = digest(task / name)
        level, slug = op.split('/')
        for raw in yaml.safe_load(cases_path.read_text())['cases']:
            cid = int(raw['case_id'])
            specs.append({'op_path': op, 'case_id': cid, 'task_dir': str(task),
                          'tasks_root': str(args.tasks_root), 'raw': raw,
                          'function_name': proto['schema'].split('(')[0].strip(),
                          'input_names': [item['name'] for item in proto['inputs']],
                          'verify_reference': args.verify_reference,
                          'published_us': published[level][slug][str(cid)]['baseline_perf_us']})
    if len({s['op_path'] for s in specs}) != 53 or len(specs) != 1060:
        raise RuntimeError('Expected locked official 53 operators / 1060 cases')
    if len({(s['op_path'], s['case_id']) for s in specs}) != len(specs):
        raise RuntimeError('Duplicate case identity')
    selected = [s for s in specs if not args.op or s['op_path'] == args.op]
    if args.selection:
        wanted = {(s['op_path'], int(s['case_id'])) for s in json.loads(args.selection.read_text())}
        selected = [s for s in selected if (s['op_path'], s['case_id']) in wanted]
        if {(s['op_path'], s['case_id']) for s in selected} != wanted:
            raise RuntimeError('Requested selection identities not found')
    if args.cases:
        ids = set(map(int, args.cases.split(',')))
        selected = [s for s in selected if s['case_id'] in ids]
        if {s['case_id'] for s in selected} != ids:
            raise RuntimeError('Requested case IDs not found')
    if not selected:
        raise RuntimeError('No matching operators/cases')
    for root in ('src/kernel_eval', 'scripts/baseline'):
        for path in sorted((args.repo / root).rglob('*.py')):
            hashes[str(path.relative_to(args.repo))] = digest(path)
    hashes['scripts/collect_baseline.py'] = digest(args.repo / 'scripts/collect_baseline.py')
    hashes['runner'] = digest(__file__)
    hashes['published'] = digest(published_path)
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    manifest = {'fingerprint': fingerprint, 'hashes': hashes, 'hardware': '910b2',
                'repo': str(args.repo), 'tasks_root': str(args.tasks_root),
                'warmup': args.warmup, 'repeat': args.repeat, 'timeout': args.timeout,
                'visible_devices': os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),
                'python': sys.executable, 'isolation': 'fresh_fork_without_parent_npu_init',
                'reference_policy': 'registered performance ref; separate golden NPU retry on failure',
                'expected_operators': len({s['op_path'] for s in selected}), 'expected_cases': len(selected),
                'catalog_operators': 53, 'catalog_cases': len(specs),
                'selected_cases': [[s['op_path'], s['case_id']] for s in selected],
                'verify_reference': args.verify_reference}
    manifest['packages'] = {name: importlib.metadata.version(name) for name in ('torch', 'torch-npu')}
    manifest['cann_version_sha256'] = digest('/usr/local/Ascend/ascend-toolkit/latest/version.cfg')
    manifest['repo_commit'] = subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip()
    if not args.dry_run and (not manifest['visible_devices'] or ',' in manifest['visible_devices']):
        raise RuntimeError('Set ASCEND_RT_VISIBLE_DEVICES to exactly one free physical runtime index')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = open(args.output / 'run.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if any(old.get(k) != v for k, v in manifest.items()):
            raise RuntimeError('Run identity changed; use a new output directory')
    else:
        write_json(manifest_path, manifest)
        write_json(args.output / 'inventory.json', selected)
        write_json(args.output / 'published.json', published)
    progress = summarize(args.output, selected, manifest)
    print(f'Inventory: 53 operators, {len(specs)} cases; selected {len(selected)}', flush=True)
    if args.dry_run:
        return
    if sys.platform != 'linux':
        raise RuntimeError('NPU measurement runner requires Linux')
    collect = load_collector(args.repo)
    ctx = mp.get_context('fork')
    for index, spec in enumerate(selected, 1):
        directory = args.output / 'cases' / spec['op_path'] / str(spec['case_id'])
        if (directory / 'case.json').exists():
            continue
        attempts = []
        for mode in ('native', 'golden'):
            result = run_attempt(ctx, spec, mode, directory / mode, args, collect=collect)
            attempts.append(result)
            if result['status'] == 'measured':
                break
        result = dict(result, attempts=attempts)
        write_json(directory / 'case.json', result)
        progress = summarize(args.output, selected, manifest)
        print(f"[{index}/{len(selected)}] {spec['op_path']}/{spec['case_id']} "
              f"{result['status']} {result.get('elapsed_us')}us ref={result.get('reference_kind')} "
              f"total={progress['measured']} measured/{progress['failed']} failed/{progress['not_run']} pending", flush=True)
    print(json.dumps({k: v for k, v in progress.items() if k != 'operators'}), flush=True)


if __name__ == '__main__':
    main()
