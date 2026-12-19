"""One workspace permission decision per case."""

from pathlib import Path
import unittest

from substrate.workspace_guard import inspect


class WorkspaceGuardTests(unittest.TestCase):
    def test_workspace_access_matches_the_declared_boundary(self):
        workspace = Path("/tmp/experiment-workspace").resolve()
        cases = [
            ("Read", {"file_path": str(workspace / "a.txt")}, True),
            ("Read", {"file_path": "../secret"}, False),
            ("Bash", {"command": "cat /root/secret"}, False),
            ("Bash", {"command": "python -c 'print(open(\"/root/x\").read())'"}, False),
            ("Bash", {"command": "cmake --build build"}, True),
        ]
        for tool, inputs, allowed in cases:
            with self.subTest(tool=tool, inputs=inputs):
                self.assertEqual(
                    inspect({"tool_name": tool, "tool_input": inputs}, workspace)
                    is None,
                    allowed,
                )
