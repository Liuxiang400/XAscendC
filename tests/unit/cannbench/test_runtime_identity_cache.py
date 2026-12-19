"""Evidence identity refreshes independently of environment acceptance."""

from pathlib import Path
import tempfile
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cannbench_adapter import isolated_runtime


class RuntimeIdentityCacheTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for relative, content in (
            ("runtime/lib/dependency.py", "version=1"),
            ("harness/VERSION", "1"),
            ("state/tasks/golden.py", "case=1"),
            ("isolate.py", "pass"),
        ):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        self.settings = {
            "isolated": True,
            "evaluation_runtime_root": str(self.root / "runtime"),
            "evaluation_harness_root": str(self.root / "harness"),
            "isolation_launcher": str(self.root / "isolate.py"),
        }
        self.profile = SimpleNamespace(lock_path=self.root / "state/lock.json")
        cache = patch.dict(isolated_runtime._fingerprint_cache, {}, clear=True)
        cache.start()
        self.addCleanup(cache.stop)

    def test_unchanged_runtime_is_hashed_once(self):
        with patch.object(
            isolated_runtime,
            "runtime_fingerprint",
            wraps=isolated_runtime.runtime_fingerprint,
        ) as scan:
            isolated_runtime.cached_runtime_fingerprint(self.settings, self.profile)
            isolated_runtime.cached_runtime_fingerprint(self.settings, self.profile)
            self.assertEqual(scan.call_count, 1)

    def test_source_tree_harness_or_launcher_changes_refresh_cached_identity(self):
        with self.subTest(case="task_changes"):
            previous = isolated_runtime.cached_runtime_fingerprint(
                self.settings, self.profile
            )
            (self.root / "state/tasks/golden.py").write_text("case=2")
            self.assertNotEqual(
                isolated_runtime.cached_runtime_fingerprint(self.settings, self.profile),
                previous,
            )
        with self.subTest(case="harness_changes"):
            previous = isolated_runtime.cached_runtime_fingerprint(
                self.settings, self.profile
            )
            (self.root / "harness/VERSION").write_text("2")
            self.assertNotEqual(
                isolated_runtime.cached_runtime_fingerprint(self.settings, self.profile),
                previous,
            )
        with self.subTest(case="launcher_changes"):
            previous = isolated_runtime.cached_runtime_fingerprint(
                self.settings, self.profile
            )
            (self.root / "isolate.py").write_text("changed")
            self.assertNotEqual(
                isolated_runtime.cached_runtime_fingerprint(self.settings, self.profile),
                previous,
            )

    def test_checkout_reports_do_not_change_evaluation_identity(self):
        previous = isolated_runtime.cached_runtime_fingerprint(self.settings, self.profile)
        report = self.root / 'harness/reports/old-result.json'
        report.parent.mkdir()
        report.write_text('{"status": "historical"}')
        self.assertEqual(
            isolated_runtime.cached_runtime_fingerprint(self.settings, self.profile), previous
        )
        self.assertEqual(isolated_runtime.runtime_fingerprint(self.settings, self.profile), previous)

    def test_formal_refresh_updates_dependency_identity_for_later_tools(self):
        isolated_runtime.cached_runtime_fingerprint(self.settings, self.profile)
        (self.root / "runtime/lib/dependency.py").write_text("version=2")
        formal = isolated_runtime.runtime_fingerprint(self.settings, self.profile)
        self.assertEqual(
            isolated_runtime.cached_runtime_fingerprint(self.settings, self.profile),
            formal,
        )

    def test_controller_publication_skips_dependency_scan_in_fresh_workers(self):
        from control_plane.experiment_policy import prepare_experiment
        self.profile.host_mode = True
        config = {'experiment': {k: v for k, v in self.settings.items() if k != 'isolated'}}
        # The controller must generate its own record, ignoring config claims.
        config['experiment']['dependency_release'] = {'tree_stamp': '0' * 64}
        with patch.dict(os.environ):
            manifest = prepare_experiment(config, self.root / 'run', profile=self.profile)
            self.assertEqual(manifest, json.loads((self.root / 'run/experiment.json').read_text()))
            # Memory defaults are real identity inputs; use the published policy
            # for the formal identity to compare to worker evidence.
            expected = isolated_runtime.runtime_fingerprint(manifest, self.profile)
            without_publication = {k: v for k, v in manifest.items() if k != 'dependency_release'}
            self.assertEqual(expected, isolated_runtime.runtime_fingerprint(without_publication, self.profile))
            for _ in range(2):
                isolated_runtime._fingerprint_cache.clear()
                with patch.object(isolated_runtime, 'tree_stamp', wraps=isolated_runtime.tree_stamp) as scan:
                    self.assertEqual(isolated_runtime.cached_runtime_fingerprint(manifest, self.profile), expected)
                    self.assertNotIn(self.root / 'runtime', [Path(c.args[0]) for c in scan.call_args_list])
            (self.root / 'harness/VERSION').write_text('2')
            changed = isolated_runtime.cached_runtime_fingerprint(manifest, self.profile)
            self.assertNotEqual(changed, expected)
            self.assertEqual(changed, isolated_runtime.runtime_fingerprint(manifest, self.profile))

    def test_published_nested_dependency_change_fails_formal_verification(self):
        self.settings['dependency_release'] = isolated_runtime.dependency_release(self.settings)
        before = isolated_runtime.cached_runtime_fingerprint(self.settings, self.profile)
        (self.root / 'runtime/lib/dependency.py').write_text('version=2')
        # Root metadata does not detect an edit below lib. This is why the
        # release is immutable during a session and formal checks remain full.
        self.assertEqual(isolated_runtime.cached_runtime_fingerprint(self.settings, self.profile), before)
        with self.assertRaisesRegex(isolated_runtime.IsolatedRuntimeError, 'changed during run'):
            isolated_runtime.runtime_fingerprint(self.settings, self.profile)
        self.settings['dependency_release'] = isolated_runtime.dependency_release(self.settings)
        self.assertNotEqual(isolated_runtime.cached_runtime_fingerprint(self.settings, self.profile), before)

    def test_replaced_release_is_rejected_before_worker_cache_use(self):
        self.settings['dependency_release'] = isolated_runtime.dependency_release(self.settings)
        isolated_runtime.cached_runtime_fingerprint(self.settings, self.profile)
        (self.root / 'runtime/new-package').write_text('new')
        with self.assertRaisesRegex(isolated_runtime.IsolatedRuntimeError, 'replaced controller'):
            isolated_runtime.cached_runtime_fingerprint(self.settings, self.profile)
