"""Validate a clean dependency base and create disposable installation layers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid

from .bounded_process import remaining_timeout, run_bounded


class IsolatedRuntimeError(RuntimeError):
    """A deterministic environment failure; search must stop without a reward."""


def runtime_settings(environment=None):
    env = os.environ if environment is None else environment
    path = env.get('ASCEND_EXP_EXPERIMENT_POLICY')
    if not path:
        return None
    settings = json.loads(Path(path).read_text())
    if settings.get("isolated") is not True:
        raise IsolatedRuntimeError("execution policy must enable isolation")
    return settings


def python_path(root):
    root = Path(root)
    for name in ('python3', 'python'):
        if (root / 'bin' / name).is_file():
            return root / 'bin' / name
    raise IsolatedRuntimeError(f'No Python interpreter in {root}')


def harness_inputs(root):
    """Evaluation code and task resources in the CannBench repository."""
    root = Path(root).resolve(strict=True)
    return [root / name for name in ('VERSION', 'src', 'scripts', 'tasks')
            if (root / name).exists()]


def tree_stamp(root):
    """Identity of all installed files, including additions and symlink targets.

    The dependency base is read-only to candidates. mtime/ctime/size detect
    administrator changes between environment checks without rehashing GBs of libraries.
    """
    root = Path(root).resolve(strict=True)
    digest = hashlib.sha256()
    for folder, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(dirs + files):
            path = Path(folder) / name
            if (path.is_dir() and not path.is_symlink()) or '__pycache__' in path.parts or path.suffix == '.pyc':
                continue
            st = path.lstat()
            record = [str(path.relative_to(root)), st.st_size, st.st_mtime_ns, st.st_ctime_ns,
                      os.readlink(path) if path.is_symlink() else '']
            digest.update(json.dumps(record).encode())
            if path.is_file() and not path.is_symlink() and st.st_size <= 1024 * 1024:
                digest.update(path.read_bytes())
    return digest.hexdigest()


def _dependency_location(settings):
    path = Path(settings['evaluation_runtime_root']).resolve(strict=True)
    st = path.stat()
    return [str(path), st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns]


def dependency_release(settings):
    """Controller-only publication for a dependency base frozen during a run.

    This is stored in the trusted policy, never accepted as a candidate argument.
    Root metadata is a replacement guard, NOT a nested-mutation detector; formal
    boundaries still scan the complete tree. Administrators must not edit a
    published release in place while its controller is running.
    """
    location = _dependency_location(settings)
    stamp = tree_stamp(settings['evaluation_runtime_root'])
    if location != _dependency_location(settings):
        raise IsolatedRuntimeError('Dependency release changed during publication')
    return {'location': location, 'tree_stamp': stamp}


def _published_dependency(settings):
    release = settings.get('dependency_release')
    if release is None:
        return None
    if (not isinstance(release, dict)
            or release.get('location') != _dependency_location(settings)
            or not isinstance(release.get('tree_stamp'), str)
            or len(release['tree_stamp']) != 64
            or any(c not in '0123456789abcdef' for c in release['tree_stamp'])):
        raise IsolatedRuntimeError('Invalid or replaced controller dependency release; restart controller')
    return release['tree_stamp']


def _runtime_fingerprint(settings, profile, dependency_stamp):
    root = Path(__file__).resolve().parents[1]
    paths = [*harness_inputs(settings['evaluation_harness_root'])]
    # Runtime code, task inputs and wrapper changes change runtime evidence identity.
    paths += [root / p for p in ('cannbench_adapter', 'scripts', 'control_plane/experiment_policy.py')]
    if hasattr(profile, 'lock_path'):
        paths.append(profile.lock_path.parent / 'tasks')
    records = {str(Path(settings['evaluation_runtime_root']).resolve()): dependency_stamp}
    for path in paths:
        if path.is_dir():
            records[str(path.resolve())] = tree_stamp(path)
        elif path.is_file():
            records[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            raise IsolatedRuntimeError(f'Missing runtime input: {path}')
    launcher = Path(settings['isolation_launcher'])
    records['isolation_launcher'] = hashlib.sha256(launcher.read_bytes()).hexdigest()
    # Publication is an acceleration record, not a different runtime identity.
    records['settings'] = {k: v for k, v in settings.items() if k != 'dependency_release'}
    fingerprint = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    remember_runtime_fingerprint(settings, profile, fingerprint)
    return fingerprint


def runtime_fingerprint(settings, profile):
    """Full verification at formal boundaries, even with a published release."""
    published = _published_dependency(settings)
    stamp = tree_stamp(settings['evaluation_runtime_root'])
    if published is not None and stamp != published:
        raise IsolatedRuntimeError('Dependency release changed during run; restart controller after environment verification')
    return _runtime_fingerprint(settings, profile, stamp)


_fingerprint_cache = {}


def _fingerprint_key(settings, profile):
    return json.dumps(settings, sort_keys=True) + '|' + str(getattr(profile, 'lock_path', ''))


def remember_runtime_fingerprint(settings, profile, fingerprint):
    """Share an already computed full fingerprint with provenance consumers."""
    _fingerprint_cache[_fingerprint_key(settings, profile)] = (runtime_session_revision(settings, profile), fingerprint)


def runtime_session_revision(settings, profile):
    """Fast identity for mutable code/task inputs used by profile caches.

    The dependency environment is read-only to candidates and is verified at
    environment integration checks and formal evaluation boundaries. Avoid walking its entire
    installed package tree on each profile/cache lookup.
    """
    root = Path(__file__).resolve().parents[1]
    paths = [root / 'cannbench_adapter', root / 'scripts',
             root / 'control_plane/experiment_policy.py',
             *harness_inputs(settings['evaluation_harness_root']), Path(settings['isolation_launcher'])]
    if hasattr(profile, 'lock_path'):
        paths.append(profile.lock_path.parent / 'tasks')
    records = {'settings': settings}
    for path in paths:
        records[str(path.resolve())] = tree_stamp(path) if path.is_dir() else hashlib.sha256(path.read_bytes()).hexdigest()
    dependency = Path(settings['evaluation_runtime_root']).resolve(strict=True)
    st = dependency.stat()
    records['dependency_release'] = [str(dependency), st.st_ino, st.st_mtime_ns, st.st_ctime_ns]
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def cached_runtime_fingerprint(settings, profile):
    """Cache a provenance fingerprint until its runtime inputs change."""
    key = _fingerprint_key(settings, profile)
    revision = runtime_session_revision(settings, profile)
    cached = _fingerprint_cache.get(key)
    if cached is None or cached[0] != revision:
        published = _published_dependency(settings)
        fingerprint = (runtime_fingerprint(settings, profile) if published is None
                       else _runtime_fingerprint(settings, profile, published))
        _fingerprint_cache[key] = (revision, fingerprint)
        return fingerprint
    return cached[1]


def installation_layer(base, private, *, deadline_monotonic=None):
    """A new venv sees read-only base packages; installs stay in its own site.

    Unlike copying/symlinking package metadata into the venv, this lets pip
    recognize base packages as outside its environment and never uninstall them.
    """
    base = Path(base).resolve()
    private = Path(private)
    layer = private / ('python-' + uuid.uuid4().hex)
    command = [str(python_path(base)), '-I', '-m', 'venv', '--without-pip', str(layer)]
    timeout = remaining_timeout(30, deadline_monotonic, command=command)
    if deadline_monotonic is None:
        process = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    else:
        process = run_bounded(command, cwd=None, env=None, timeout=timeout)
    if process.returncode:
        raise IsolatedRuntimeError('Cannot create installation layer: ' + process.stderr[-2000:])
    remaining_timeout(30, deadline_monotonic, command="prepare installation layer")
    sites = sorted(set(p.resolve() for p in base.glob('lib/python*/site-packages')))
    target = next(layer.glob('lib/python*/site-packages'))
    # Controlled paths only; no inherited PYTHONPATH or arbitrary .pth hooks.
    (target / 'isolated-base.pth').write_text('\n'.join(map(str, sites)) + '\n')
    for name in ('pip', 'pip3'):
        script = layer / 'bin' / name
        script.write_text('#!' + str(layer / 'bin/python') + '\nfrom pip._internal.cli.main import main\nraise SystemExit(main())\n')
        script.chmod(0o755)
    return layer
