"""Transactional memory behavior, independent of machine experiment config."""

from pathlib import Path
import tempfile
import unittest

from tool_services.memory_store import MemoryStore

NOTE = "When an elementwise tail is not block aligned, mask the final transfer and write only valid elements."


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def store(self, run="r1", operator="softplus"):
        return MemoryStore(self.root, run, operator, "activation")

    def test_empty_store_has_no_records(self):
        self.assertEqual(self.store().read("alignment")["count"], 0)

    def test_write_accepts_a_general_lesson(self):
        self.assertTrue(self.store().write(NOTE, ["alignment", "tail"])["accepted"])

    def test_second_write_is_rejected_within_one_run(self):
        store = self.store()
        store.write(NOTE)
        self.assertFalse(store.write("second write")["accepted"])

    def test_finalize_commits_pending_memory_only_after_success(self):
        committed = self.store(run="commit")
        committed.write(NOTE)
        with self.subTest("successful run commits one record"):
            self.assertEqual(
                len(committed.finalize(True, "compile_success")["committed_ids"]), 1
            )
        discarded = self.store(run="discard")
        discarded.write(NOTE)
        with self.subTest("failed run discards pending memory"):
            self.assertEqual(
                discarded.finalize(False, "compile_failed")["committed_ids"], []
            )

    def test_committed_memory_is_visible_to_a_later_run(self):
        store = self.store()
        store.write(NOTE, ["alignment", "tail"])
        store.finalize(True, "compile_success")
        self.assertEqual(
            self.store("r2", operator="log_softmax").read("unaligned tail transfer")[
                "count"
            ],
            1,
        )

    def test_memory_identity_does_not_depend_on_storage_directory(self):
        committed = []
        for name in ("first", "second"):
            store = MemoryStore(self.root / name, "run", "softplus", "activation")
            store.write(NOTE)
            committed.append(store.finalize(True, "compile_success")["committed_ids"])
        self.assertEqual(committed[0], committed[1])

    def test_source_and_absolute_paths_are_rejected(self):
        for text in (
            "kernel_src = complete implementation",
            "Copy /root/workspace/op.txt",
        ):
            with self.subTest(text=text):
                self.assertFalse(self.store().write(text)["accepted"])
