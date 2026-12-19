"""Profile cache reuse and invalidation at runtime identity boundaries."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cannbench_adapter import profiler_transport


class ProbeReuseTests(unittest.TestCase):
    def setUp(self):
        self.cache = patch.dict(profiler_transport._successful_probes, {}, clear=True)
        self.cache.start()

    def tearDown(self):
        self.cache.stop()

    def test_only_success_is_cached_and_explicit_failure_invalidates_it(self):
        with patch(
            "cannbench_adapter.profiler_transport._probe_profiler_transport_uncached",
            side_effect=[
                {"available": False},
                {"available": True},
                {"available": True},
            ],
        ) as probe:
            a = profiler_transport.probe_profiler_transport(
                "host", "image", cache_identity="release:0"
            )
            b = profiler_transport.probe_profiler_transport(
                "host", "image", cache_identity="release:0"
            )
            c = profiler_transport.probe_profiler_transport(
                "host", "image", cache_identity="release:0"
            )
            self.assertFalse(a["available"])
            self.assertFalse(b["probe_cached"])
            self.assertTrue(c["probe_cached"])
            self.assertEqual(probe.call_count, 2)
            profiler_transport.invalidate_profiler_probe("release:0")
            self.assertFalse(
                profiler_transport.probe_profiler_transport(
                    "host", "image", cache_identity="release:0"
                )["probe_cached"]
            )
            self.assertEqual(probe.call_count, 3)

    def test_release_device_environment_and_launcher_change_cache_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            launcher = Path(temp) / "launch.sh"
            launcher.write_text("old")
            with (
                patch(
                    "cannbench_adapter.profiler_transport._host_profiler_launcher",
                    return_value=launcher,
                ),
                patch(
                    "cannbench_adapter.profiler_transport._probe_profiler_transport_uncached",
                    return_value={"available": True},
                ) as probe,
            ):
                for identity in [
                    "release:0",
                    "release:0",
                    "release:1",
                    "new-release:1",
                ]:
                    profiler_transport.probe_profiler_transport(
                        "host", "image", cache_identity=identity
                    )
                self.assertEqual(probe.call_count, 3)
                launcher.write_text("new")
                profiler_transport.probe_profiler_transport(
                    "host", "image", cache_identity="new-release:1"
                )
                with patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "other"}):
                    profiler_transport.probe_profiler_transport(
                        "host", "image", cache_identity="new-release:1"
                    )
                self.assertEqual(probe.call_count, 5)
