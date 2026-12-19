"""Derived current-run mechanism ledger: identity and cross-branch evidence."""

import hashlib
from pathlib import Path
import tempfile
import unittest

from cannbench_adapter.mechanism_ledger import (
    build_ledger,
    compact_ledger,
    implementation_signature,
)
from cannbench_adapter.source_archive import pack_source
from control_plane.contracts.evidence import SUCCESS


class LedgerTests(unittest.TestCase):
    def test_repeats_cross_branch_cases_and_timeout_remain_advisory(self):
        with tempfile.TemporaryDirectory() as temp:
            blobs, files = {}, {}
            for i, code in enumerate(
                (b"int x=1;", b"int x = 1; // same\n", b"int x=2;"), 1
            ):
                folder = Path(temp) / str(i)
                folder.mkdir()
                (folder / "kernel.cpp").write_bytes(code)
                blob = pack_source(folder)
                ref = hashlib.sha256(blob).hexdigest()
                blobs[ref] = blob
                files[str(i)] = ref
            nodes = [
                {
                    "node_id": str(i),
                    "parent_id": "root" if i < 3 else "1",
                    "status": SUCCESS,
                }
                for i in range(1, 4)
            ]
            objects = {
                str(i): {
                    "archive_sha256": files[str(i)],
                    "source_tree_sha256": str(i),
                    "result": {
                        "cases": [
                            {
                                "case_id": 1,
                                "status": "passed",
                                "passed": True,
                                "elapsed_us": latency,
                            }
                        ]
                    },
                    "trials": [],
                }
                for i, latency in ((1, 100), (2, 10), (3, 50))
            }
            objects["3"]["trials"] = [
                {
                    "trial_id": "t",
                    "request": {"case_ids": [2]},
                    "result": {"status": "timeout"},
                }
            ]
            ledger = build_ledger(
                objects, nodes, [], load_source=blobs.__getitem__, run_id="current"
            )
            self.assertEqual(ledger["entries"][1]["similar_implementation_refs"], ["1"])
            self.assertEqual(ledger["best_observed_by_case"][0]["node_id"], "2")
            self.assertEqual(ledger["entries"][2]["improved_case_ids"], [1])
            self.assertIn(
                "cause unresolved", ledger["entries"][2]["trials"][0]["interpretation"]
            )
            self.assertIn(
                "2", [e["node_id"] for e in compact_ledger(ledger, "3")["entries"]]
            )
            self.assertNotEqual(
                implementation_signature({"a.cpp": b"int x=1;"}),
                implementation_signature({"a.cpp": b"int x=2;"}),
            )


if __name__ == "__main__":
    unittest.main()
