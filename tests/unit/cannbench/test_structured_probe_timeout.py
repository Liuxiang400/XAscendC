from __future__ import annotations

import unittest

from cannbench_adapter.structured_probe import timeout_lower_bound


class TimeoutLowerBoundTest(unittest.TestCase):
    def test_reports_elapsed_time_of_the_case_still_running(self):
        partial = {"cases": [{"case_id": "level3/conv_2d_1", "metrics_valid": True}],
                   "current_case": "level3/conv_2d_4", "current_case_started": 100.0}
        bound = timeout_lower_bound(partial, now=142.5)
        self.assertEqual(bound["case_id"], "level3/conv_2d_4")
        self.assertEqual(bound["lower_bound_us"], 42_500_000)

    def test_no_bound_when_no_case_is_in_flight(self):
        self.assertIsNone(timeout_lower_bound({"cases": [], "current_case": None}, now=10.0))
        self.assertIsNone(timeout_lower_bound({"current_case": "x"}, now=10.0))
        self.assertIsNone(timeout_lower_bound(
            {"current_case": "x", "current_case_started": 20.0}, now=10.0))
