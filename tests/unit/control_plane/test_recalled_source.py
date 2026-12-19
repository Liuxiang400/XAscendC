"""Complete recalled code preserves wiring and fails closed on bad archives."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

from control_plane.memory.recalled_source import RecalledSource
from control_plane.memory.source_excerpt import MAX_SOURCE_ARCHIVE_BYTES
from scripts.reconcile_reme_run import project_source
from cannbench_adapter.source_archive import pack_source, archive_files


def packed(files):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        for name, payload in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return data.getvalue()


class RecalledSourceTests(unittest.TestCase):
    def test_exact_file_selection_keeps_full_verified_manifest_and_dependency_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, current, donor = self.layout(tmp)
            files = {"kernel.cpp": b"void kernel() {}\n", "host.cpp": b"void host() {}\n",
                     "build.sh": b"# wire kernel and host\n"}
            path, record = self.store(donor, files)
            reader = RecalledSource(root, current)
            manifest = reader(record, paths=[])
            self.assertEqual(manifest["text"], "")
            self.assertEqual(manifest["selected_paths"], [])
            self.assertFalse(manifest["complete"])
            self.assertEqual({row["path"] for row in manifest["files"]}, set(files))
            selected = reader(record, paths=["kernel.cpp"])
            self.assertFalse(selected["complete"])
            self.assertEqual(selected["selected_paths"], ["kernel.cpp"])
            self.assertEqual({row["path"] for row in selected["files"]}, set(files))
            self.assertIn("void kernel", selected["text"])
            self.assertNotIn("void host", selected["text"])
            self.assertEqual(selected["archive_sha256"], record["source_ref"])
            self.assertTrue(reader(record)["complete"])
            with self.assertRaisesRegex(ValueError, "unknown source paths"):
                reader(record, paths=["../kernel.cpp"])
            path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                reader(record, paths=["kernel.cpp"])

    def test_core_dump_projection_preserves_evaluated_identity_and_full_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, current, donor = self.layout(tmp)
            files = {"kernel.cpp": b"void kernel() {}\n", "plugin.cpp": b"void launch();\n",
                     "core.123": b"\x7fELF" + b"\0" * MAX_SOURCE_ARCHIVE_BYTES}
            path, record = self.store(donor, files)
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "4 MiB"):
                RecalledSource(root, current)(record)
            manifest = project_source(donor, record["source_ref"], apply=True)
            result = RecalledSource(root, current)(record)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(result["evaluated_archive_sha256"], record["source_ref"])
            self.assertEqual(result["archive_sha256"], manifest["source_archive_sha256"])
            self.assertEqual([x["path"] for x in result["files"]], ["kernel.cpp", "plugin.cpp"])
            self.assertIn("void kernel()", result["text"])
            self.assertIn("void launch()", result["text"])
            path.write_bytes(b"tampered evaluated archive")
            with self.assertRaisesRegex(ValueError, "original projected archive digest mismatch"):
                RecalledSource(root, current)(record)

    def test_new_archives_exclude_core_dumps_but_keep_core_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, data in {"core": b"\x7fELF", "core.123": b"\x7fELF",
                               "core.h": b"// header\n", "kernel.cpp": b"// source\n"}.items():
                (root / name).write_bytes(data)
            data = pack_source(root)
            self.assertEqual(set(archive_files(data, hashlib.sha256(data).hexdigest())),
                             {"core.h", "kernel.cpp"})

    def layout(self, tmp):
        root = Path(tmp) / "artifacts"
        current = root / "mcts/condition/conv_2d/current-run"
        donor = root / "mcts/condition/grouped_matmul/donor-run"
        current.mkdir(parents=True)
        donor.mkdir(parents=True)
        return root, current, donor

    @staticmethod
    def store(run, files):
        data = packed(files)
        digest = hashlib.sha256(data).hexdigest()
        path = run / "sources" / digest
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
        return path, {"run_id": run.name, "source_ref": digest}

    def test_complete_source_preserves_every_file_byte_and_large_wiring(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Publisher construction precedes directory creation on some paths.
            reader = RecalledSource(Path(tmp) / "artifacts",
                                    Path(tmp) / "artifacts/mcts/condition/conv_2d/current-run")
            root, current, donor = self.layout(tmp)
            files = {
                "csrc/op_kernel/kernel.cpp":
                    ("// padding before the indispensable entry\n" * 400
                     + "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);\n"
                     + "if ASCEND_IS_AIV { return; }\n"
                     + "kernel<<<count, nullptr, stream>>>(x);\n\n").encode(),
                "csrc/op_plugin/plugin.cpp": b"  // exact whitespace\r\nvoid launch();\r\n",
                "CMakeLists.txt": b"register_direct_launch_op(kernel.cpp plugin.cpp)",
                "empty.h": b"",
            }
            _, record = self.store(donor, files)
            result = reader(record)
            expected = "\n\n".join(f"// file: {name}\n" + payload.decode()
                                      for name, payload in sorted(files.items()))
            self.assertEqual(result["text"], expected)
            self.assertGreater(len(expected), 12000)
            self.assertTrue(result["complete"])
            self.assertEqual(result["archive_sha256"], record["source_ref"])
            self.assertEqual(result["content_sha256"], hashlib.sha256(expected.encode()).hexdigest())
            self.assertEqual(result["total_bytes"], sum(map(len, files.values())))
            self.assertEqual(result["files"], [
                {"path": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
                for name, payload in sorted(files.items())])
            _, same_run = self.store(current, {"current.cpp": b"void current() {}\n"})
            self.assertIn("void current()", RecalledSource(root, current)(same_run)["text"])

    def test_bad_identity_hash_path_and_symlinks_do_not_use_stored_excerpt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, current, donor = self.layout(tmp)
            path, record = self.store(donor, {"kernel.cpp": b"kernel body\n"})
            reader = RecalledSource(root, current)
            for changed in ({"run_id": "../donor-run"}, {"run_id": "donor*"},
                            {"source_ref": "../../outside"}, {"source_ref": "0" * 64}):
                with self.subTest(changed=changed), self.assertRaises((ValueError, FileNotFoundError)):
                    reader({**record, **changed, "source_excerpt": "must not be a fallback"})
            path.write_bytes(b"tampered source archive")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                reader(record)
            path.unlink()
            outside = Path(tmp) / "outside-source"
            outside.write_bytes(packed({"kernel.cpp": b"kernel body\n"}))
            path.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "symlink"):
                reader(record)
            path.unlink()
            path.write_bytes(outside.read_bytes())
            donor.rename(donor.with_name("real-donor"))
            donor.symlink_to(donor.with_name("real-donor"), target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                reader(record)

    def test_explicit_custom_runs_and_same_basename_are_digest_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            current = base / "new/softmax"
            donor = base / "training/softmax"
            other = base / "unrelated/softmax"
            for run in (current, donor, other):
                run.mkdir(parents=True)
            archive, record = self.store(donor, {"kernel.cpp": b"donor source"})
            self.store(current, {"kernel.cpp": b"current source"})
            reader = RecalledSource(base / "absent-artifacts", current, [str(donor)])
            self.assertIn("donor source", reader(record)["text"])
            with self.assertRaises(FileNotFoundError):
                RecalledSource(base / "absent-artifacts", current, [])(record)
            self.store(other, {"kernel.cpp": b"donor source"})
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                RecalledSource(base, current, [str(donor), str(other)])(record)
            archive.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                reader(record)
            alias = base / "alias"
            alias.symlink_to(donor, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                RecalledSource(base, current, [str(alias)])(record)

    def test_unsafe_members_binary_and_size_limits_are_explicit_errors(self):
        scenarios = [
            ({"../escape.cpp": b"void bad() {}"}, "unsafe/non-source"),
            ({"kernel.cpp": b"\xff\xfe"}, "not UTF-8"),
            ({"kernel.cpp": b"valid prefix\x00binary"}, "binary"),
            ({"kernel.cpp": b"x" * 128000}, "128000 characters"),
        ]
        for files, message in scenarios:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as tmp:
                root, current, donor = self.layout(tmp)
                _, record = self.store(donor, files)
                with self.assertRaisesRegex(ValueError, message):
                    RecalledSource(root, current)(record)
        with tempfile.TemporaryDirectory() as tmp:
            root, current, donor = self.layout(tmp)
            path, record = self.store(donor, {"kernel.cpp": b"source"})
            path.write_bytes(b"x" * (MAX_SOURCE_ARCHIVE_BYTES + 1))
            with self.assertRaisesRegex(ValueError, "4 MiB"):
                RecalledSource(root, current)(record)


if __name__ == "__main__":
    unittest.main()
