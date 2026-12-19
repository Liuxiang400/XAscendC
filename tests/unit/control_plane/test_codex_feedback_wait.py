"""Feedback routing preserves unrelated Codex code-mode configuration."""
import json
from pathlib import Path
import tempfile
import unittest

from substrate.codex import _feedback_direct_tool_overrides


class FeedbackRoutingTests(unittest.TestCase):
    def test_feedback_namespace_merges_without_changing_feature_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            for policy in (
                '[features.code_mode]\nenabled=true\ndirect_only_tool_namespaces=["existing"]\n',
                '[features]\ncode_mode=false\n',
            ):
                with self.subTest(policy=policy):
                    (home / 'config.toml').write_text(policy)
                    flags = _feedback_direct_tool_overrides(home, {'cannbench_feedback': {}})
                    namespaces = json.loads(flags[-1].split('=', 1)[1])
                    self.assertIn('mcp__cannbench_feedback', namespaces)
                    if 'existing' in policy:
                        self.assertIn('existing', namespaces)
                        self.assertFalse(any('enabled=' in value for value in flags))
                    else:
                        self.assertIn('features.code_mode.enabled=false', flags)

    def test_non_feedback_sessions_need_no_code_mode_override(self):
        self.assertEqual(_feedback_direct_tool_overrides(Path('/not-a-home'), {'experience': {}}), [])


class FinalResponseTests(unittest.TestCase):
    def test_intermediate_messages_do_not_substitute_for_missing_final(self):
        from substrate.codex import _require_final_response
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "final.txt"
            for text in (None, "", "  "):
                if text is not None:
                    path.write_text(text)
                metrics = {"claude_result": "I will inspect the task", "claude_is_error": False}
                _require_final_response(metrics, path)
                self.assertTrue(metrics["claude_is_error"])
                self.assertEqual(metrics["claude_error_type"], "missing_final_response")
            path.write_text('{"families": []}')
            metrics = {"claude_result": "status"}
            _require_final_response(metrics, path)
            self.assertEqual(metrics["claude_result"], '{"families": []}')
