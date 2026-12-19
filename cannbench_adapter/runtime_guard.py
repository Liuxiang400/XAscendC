"""Isolated boundary for candidate-controlled build, evaluation and probe code."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from .isolated_runtime import IsolatedRuntimeError, runtime_settings, installation_layer, harness_inputs
from .bounded_process import remaining_timeout


def guarded_command(command, *, profile, writable, readable=(), environment=None,
                    deadline_monotonic=None):
    remaining_timeout(30, deadline_monotonic, command="prepare isolated runtime")
    env = dict(os.environ if environment is None else environment)
    config = runtime_settings(env)
    if config is None:
        return command, env
    if not profile.host_mode:
        raise IsolatedRuntimeError('isolated evaluator requires an isolated host runtime')
    root = Path(__file__).resolve().parents[1]
    runtime_root = Path(config['evaluation_runtime_root']).resolve(strict=True)
    if not config.get('evaluation_harness_root'):
        raise IsolatedRuntimeError('isolated execution requires evaluation_harness_root')
    harness = Path(config['evaluation_harness_root']).resolve(strict=True)
    if runtime_root == root or runtime_root in root.parents or runtime_root == Path('/'):
        raise IsolatedRuntimeError('evaluation_runtime_root must not contain the development repository')
    for resource in ('VERSION', 'tasks/metadata/VERSION', 'src/kernel_eval', 'scripts/run_evaluation.sh'):
        if not (harness / resource).exists():
            raise IsolatedRuntimeError(f'Harness missing {resource}: {harness}')
    writes = [Path(p).resolve() for p in writable]
    for p in writes:
        if not p.is_file():
            p.mkdir(parents=True, exist_ok=True)
    # Each invocation has independent installs, HOME and temp files. Calls are
    # sequential, so any private dir left under this root is stale.
    for stale in writes[0].glob('.runtime-*'):
        shutil.rmtree(stale, ignore_errors=True)
    private = Path(tempfile.mkdtemp(prefix='.runtime-', dir=writes[0]))
    layer = installation_layer(runtime_root, private, deadline_monotonic=deadline_monotonic)
    env['ASCEND_EXP_EVAL_PYTHON'] = str(layer / 'bin/python')
    env['ASCEND_EXP_CANN_BENCH_REPO'] = str(harness)
    env['ASCEND_EXP_ISOLATED_RUNTIME'] = '1'
    for key in list(env):
        if key.startswith(('PYTHON', 'PIP_')) or key in ('VIRTUAL_ENV', 'CONDA_PREFIX', 'SSH_AUTH_SOCK'):
            env.pop(key, None)
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PIP_CONFIG_FILE=os.devnull,
               PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_NO_INDEX='1',
               VIRTUAL_ENV=str(layer), HOME=str(private), TMPDIR=str(private),
               ASCEND_PROCESS_LOG_PATH=str(private / 'ascend-log'), ASCEND_WORK_PATH=str(private))
    reads = [p for p in ['/usr', '/bin', '/lib', '/lib64', '/etc', '/dev', '/proc', '/sys'] if Path(p).exists()]
    reads.append(str(Path(sys.base_prefix).resolve()))
    # Controller modules and wrappers, never the whole development repository.
    reads += [str(root / p) for p in ('cannbench_adapter', 'control_plane', 'tool_services', 'scripts')]
    if hasattr(profile, 'lock_path'):
        task_root = profile.lock_path.parent / 'tasks'
        if task_root.exists():
            reads.append(str(task_root.resolve()))
    # A checkout may also contain old reports, submissions and Git history.
    # Expose only the repository's evaluation inputs.
    reads += [str(p) for p in harness_inputs(harness)]
    reads += [str(runtime_root), str(Path(config['isolation_launcher']).resolve())]
    reads += config.get('runtime_read_roots', [])
    reads += [str(Path(p).resolve(strict=True)) for p in readable]
    policy = {'read_roots': reads, 'write_roots': [str(p) for p in writes] + ['/dev']}
    file = private / 'policy.json'
    file.write_text(json.dumps(policy))
    remaining_timeout(30, deadline_monotonic, command="finish isolated runtime preparation")
    return [sys.executable, config['isolation_launcher'], '--policy', str(file), '--', *command], env
