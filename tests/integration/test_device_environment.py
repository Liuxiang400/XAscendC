"""Real NPU acceptance, explicitly enabled outside device-free CI."""

import os
from pathlib import Path
import tempfile
import unittest

from tests.integration.check_environment import check_environment


@unittest.skipUnless(
    os.environ.get("ASCEND_EXP_RUN_DEVICE_TESTS") == "1",
    "explicit NPU test opt-in required",
)
class DeviceEnvironmentTests(unittest.TestCase):
    def test_isolated_fixture_passes_the_official_chain(self):
        with tempfile.TemporaryDirectory(prefix="device-environment-test-") as output:
            result = check_environment(
                Path(os.environ["ASCEND_EXP_DEVICE_CONFIG"]),
                os.environ["ASCEND_EXP_DEVICE_OPERATOR"],
                int(os.environ.get("ASCEND_EXP_DEVICE", "0")),
                Path(os.environ["ASCEND_EXP_DEVICE_FIXTURE"]),
                output,
            )
            self.assertEqual(result["status"], "passed")
