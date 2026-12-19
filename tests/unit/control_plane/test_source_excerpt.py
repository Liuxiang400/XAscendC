"""Full source replaces selective excerpts and rejects incomplete delivery."""

import hashlib
import tempfile
from pathlib import Path
import unittest

from cannbench_adapter.source_archive import pack_source
from control_plane.memory.source_excerpt import complete_source, excerpt_sha256, source_excerpt, SourceTextTooLarge


def submission(root: Path) -> bytes:
    kernel = root / "csrc/ops/demo/op_kernel/demo_kernel.cpp"
    kernel.parent.mkdir(parents=True)
    body = [
        '#include "kernel_operator.h"',
        '#include "demo_launch.h"',
        "using namespace AscendC;",
        "",
        "class DemoKernel {",
        " public:",
        "  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y) {",
        "    xGm.SetGlobalBuffer((__gm__ float*)x);",
        "    yGm.SetGlobalBuffer((__gm__ float*)y);",
        "    pipe.InitBuffer(queue, 1, 4096);",
        "  }",
        "  __aicore__ inline void Process() {",
        "    LocalTensor<float> local = queue.AllocTensor<float>();",
    ]
    body += [f"    // filler line {i} with tiling arithmetic" for i in range(80)]
    body += [
        "    AscendC::DataCopy(local, xGm, 128);",
        "    IterateAll(local);",
        "    AscendC::DataCopy(yGm, local, 128);",
        "    queue.FreeTensor(local);",
        "    End();",
        "  }",
        " private:",
        "  TPipe pipe;",
        "  TQue<QuePosition::VECIN, 1> queue;",
        "  GlobalTensor<float> xGm, yGm;",
        "};",
        "",
        'extern "C" __global__ __aicore__ void demo(GM_ADDR x, GM_ADDR y) {',
        "  DemoKernel op;",
        "  op.Init(x, y);",
        "  op.Process();",
        "}",
        "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);",
    ]
    kernel.write_text("\n".join(body) + "\n")
    launch = root / "csrc/ops/demo/op_kernel/demo_launch.h"
    launch.write_text(
        '#pragma once\n#include "kernel_operator.h"\n'
        "void demo_launch(uint8_t* x, uint8_t* y);\n"
    )
    plugin = root / "csrc/ops/demo/op_plugin/demo_plugin.cpp"
    plugin.parent.mkdir(parents=True)
    plugin.write_text(
        '#include "demo_launch.h"\n'
        'TORCH_LIBRARY(cann_bench, m) { m.def("demo(Tensor x) -> Tensor"); }\n'
        "Tensor demo(Tensor x) { return run_demo(x); }\n"
        "REGISTER_OPS(demo, demo);\n"
    )
    init = root / "cann_bench/__init__.py"
    init.parent.mkdir(parents=True)
    init.write_text(
        "import torch\n\n"
        "def demo(x):\n"
        "    return torch.ops.cann_bench.demo(x)\n"
    )
    data = pack_source(root)
    if data is None:
        raise AssertionError("submission produced no archive")
    return data


class SourceExcerptV2Test(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = submission(Path(self._tmp.name) / "submission")
        self.digest = hashlib.sha256(self.data).hexdigest()

    def test_keeps_includes_wiring_files_and_launch_tail(self):
        text = source_excerpt(self.data, self.digest)
        self.assertIn('#include "kernel_operator.h"', text)
        self.assertIn("IterateAll(local)", text)
        self.assertIn("End();", text)
        self.assertIn("extern \"C\" __global__ __aicore__ void demo", text)
        self.assertIn("KERNEL_TASK_TYPE_DEFAULT", text)
        self.assertIn("op_kernel/demo_launch.h", text)
        self.assertIn("op_plugin/demo_plugin.cpp", text)
        self.assertIn("cann_bench/__init__.py", text)
        self.assertIn("TORCH_LIBRARY", text)
        self.assertIn("def demo(x)", text)

    def test_large_generated_table_is_losslessly_pageable(self):
        root = Path(self._tmp.name) / "table"
        root.mkdir()
        source = "abcdefπ" * 100000
        (root / "table.h").write_text(source)
        (root / "main.cpp").write_text('#include "table.h"')
        archive = pack_source(root)
        sha = hashlib.sha256(archive).hexdigest()
        with self.assertRaises(SourceTextTooLarge) as failure:
            complete_source(archive, sha)
        self.assertEqual(failure.exception.manifest["files"], complete_source(archive, sha, paths=[])["files"])
        pages = []
        index = 0
        while index is not None:
            result = complete_source(archive, sha, paths=["table.h"], page=index)
            self.assertFalse(result["complete"])
            self.assertLessEqual(len(result["text"]), 128000)
            pages.append(result["text"])
            index = result["next_page"]
        self.assertEqual("".join(pages), source)
        self.assertIn('#include "table.h"', complete_source(archive, sha, paths=["main.cpp"])["text"])
        with self.assertRaisesRegex(ValueError, "out of range"):
            complete_source(archive, sha, paths=["table.h"], page=100)

    def test_full_source_is_deterministic_or_fails_instead_of_truncating(self):
        with self.assertRaisesRegex(ValueError, "no partial source"):
            source_excerpt(self.data, self.digest, limit=1200)
        text = source_excerpt(self.data, self.digest)
        self.assertIn("filler line 40", text)
        self.assertNotIn("omitted", text)
        self.assertEqual(text, source_excerpt(self.data, self.digest))
        self.assertEqual(excerpt_sha256(text), excerpt_sha256(source_excerpt(
            self.data, self.digest)))
        with self.assertRaises(ValueError):
            source_excerpt(self.data, "0" * 64)


if __name__ == "__main__":
    unittest.main()
