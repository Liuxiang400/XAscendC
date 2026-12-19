"""Framework trace preparation and isolated profiler execution."""

import json
import shlex
import sys
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.prepare_profiler_harness import (
    enable_framework_trace,
    prepare,
    snapshot_diagnostic_profiler,
)


PROFILE_SOURCE = """
def trace():
    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        record_shapes=False,
    ) as prof:
        fn()

def measure():
    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        experimental_config=config,
    ) as prof:
        fn()
"""


class FrameworkTracePatchTests(unittest.TestCase):
    def test_diagnostic_memory_pass_also_collects_framework_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = root / "runtime"
            runtime.mkdir()
            collector = runtime / "collector.py"
            collector.write_text("""class Collector:
    def run(self, name):
        if True:
            activities = [torch_npu.profiler.ProfilerActivity.NPU]
            if name == "pipe":
                activities.insert(0, torch_npu.profiler.ProfilerActivity.CPU)
            record_shapes = name == "pipe"
""")
            before = collector.read_bytes()
            release = root / "harness"
            (release / "src/kernel_eval").mkdir(parents=True)
            record = snapshot_diagnostic_profiler(release, runtime)
            fixed = (Path(record["path"]) / "collector.py").read_text()
            self.assertEqual(
                (
                    "activities = [torch_npu.profiler.ProfilerActivity.CPU," in fixed,
                    'record_shapes = name == "pipe"' in fixed,
                    "activities.insert" in fixed,
                    collector.read_bytes(),
                ),
                (True, True, False, before),
            )

    def test_two_contexts_preserve_configuration_and_are_idempotent(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "perf_eval.py"
            path.write_text(PROFILE_SOURCE)
            first = enable_framework_trace(path)
            fixed = path.read_text()
            second = enable_framework_trace(path)
            self.assertEqual(
                (
                    first["patched_contexts"],
                    fixed.count("ProfilerActivity.CPU"),
                    fixed.replace(
                        "            torch_npu.profiler.ProfilerActivity.CPU,\n", ""
                    ),
                    second["patched_contexts"],
                    first["after_sha256"] == second["after_sha256"],
                ),
                (2, 2, PROFILE_SOURCE, 0, True),
            )

    def test_new_release_preserves_source_and_task_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "old"
            perf = source / "src/kernel_eval/eval/perf_eval.py"
            perf.parent.mkdir(parents=True)
            perf.write_text(PROFILE_SOURCE)
            tasks = source / "tasks/cases.yaml"
            tasks.parent.mkdir()
            tasks.write_bytes(b"case: original\n")
            record = prepare(source, Path(temp) / "new")
            release = Path(record["evaluation_harness_root"])
            self.assertEqual(
                (
                    perf.read_text(),
                    (release / "tasks/cases.yaml").read_bytes(),
                    record["framework_trace_patch"]["contexts"],
                ),
                (PROFILE_SOURCE, tasks.read_bytes(), 2),
            )


@unittest.skipUnless((Path(__file__).resolve().parents[3] / "vendor/cannbench_profiler_runtime/kernel_eval/profiler/runtime.py").is_file(), "user-provided diagnostic profiler not present")
class FreshProfilerProbeTests(unittest.TestCase):
    def test_runtime_initializes_the_logical_device_without_changing_physical_identity(self):
        from vendor.cannbench_profiler_runtime.kernel_eval.profiler import runtime

        class ConfigurationCaptured(Exception):
            pass

        prefix = runtime.__package__.rsplit(".", 1)[0]
        for visible_count, expected in [(1, 0), (2, 1)]:
            with self.subTest(visible_count=visible_count), tempfile.TemporaryDirectory() as temp:
                captured = {}

                def config(captured=captured, **values):
                    captured.update(values)
                    raise ConfigurationCaptured

                modules = {
                    "torch": SimpleNamespace(
                        npu=SimpleNamespace(device_count=lambda count=visible_count: count)
                    ),
                    prefix + ".config": SimpleNamespace(
                        Config=config, get_project_root=lambda: temp, set_config=lambda cfg: None
                    ),
                    prefix + ".data.package_manager": SimpleNamespace(PackageManager=object),
                    prefix + ".eval.evaluator": SimpleNamespace(Evaluator=object),
                    prefix + ".utils.path_resolver": SimpleNamespace(
                        resolve_task_dir=lambda *args: (temp, "")
                    ),
                }
                args = SimpleNamespace(
                    output_dir=temp, case_ids=[1], wheel=None, source_dir=None,
                    expected_source_sha256=None, task_dir=temp, device_id=1, eval_seed=0,
                )
                with patch.dict(sys.modules, modules), self.assertRaises(ConfigurationCaptured):
                    runtime.run(args)
                self.assertEqual(captured["device_id"], expected)
                self.assertEqual(args.device_id, 1, "locks and evidence retain the physical device")

    def test_collection_passes_only_verified_inputs(self):
        import hashlib
        import subprocess
        from dataclasses import replace
        from tests.support.cannbench_profiler import (
            make_task,
            make_profile,
            write_final,
            RUN_ID,
        )
        from cannbench_adapter.packaging import source_hash
        from cannbench_adapter.profiler import collect_cannbench_profile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task = make_task(root, 1)
            profile = replace(
                make_profile(root),
                runtime_backend="host_staged_eval",
                profiler_backend="host_staged_eval",
            )
            evaluation = root / "evaluations"
            source_run = evaluation / "runs" / RUN_ID
            report = write_final(source_run, [10])
            wheel = source_run / "build/dist/fixture.whl"
            wheel.parent.mkdir(parents=True)
            wheel.write_bytes(b"wheel")
            workspace = root / "workspace"
            submission = workspace / "submission"
            submission.mkdir(parents=True)
            (submission / "kernel.cpp").write_text("same")
            (source_run / "evaluation_manifest.json").write_text(
                json.dumps(
                    dict(
                        completed=True,
                        evaluation_run_id=RUN_ID,
                        source_tree_sha256=source_hash(submission),
                        task_rel_path=task.rel_path,
                        task_sha256=task.task_sha256,
                        wheel="build/dist/fixture.whl",
                        wheel_sha256=hashlib.sha256(b"wheel").hexdigest(),
                    )
                )
            )
            output = root / "runs/empty/op_00/interactive_profiles"
            shared_lock = (root / "shared-device-locks/device-0.lock").resolve()

            def failed_launch(command, **kwargs):
                payload = json.dumps(
                    {"status": "failed", "error": "PermissionError: denied native lock"}
                )
                for name in ("profile_manifest.json", "profile_summary.json"):
                    (kwargs["cwd"] / name).write_text(payload)
                return subprocess.CompletedProcess(command, 3, "", "denied native lock")

            with (
                patch("cannbench_adapter.profiler.device_work_lock_path", return_value=shared_lock),
                patch(
                    "cannbench_adapter.profiler.runtime_settings",
                    return_value={"isolated": True},
                ),
                patch(
                    "cannbench_adapter.profiler.cached_runtime_fingerprint",
                    return_value="new-runtime",
                ),
                patch(
                    "cannbench_adapter.profiler.probe_profiler_transport",
                    return_value={"available": True, "docker": "host"},
                ),
                patch(
                    "cannbench_adapter.profiler.guarded_command",
                    return_value=(["isolated"], {"private": "env"}),
                ) as guard,
                patch(
                    "cannbench_adapter.profiler.run_bounded", side_effect=failed_launch
                ) as run,
                patch("cannbench_adapter.profiler.subprocess.run") as ordinary,
            ):
                result = collect_cannbench_profile(
                    profile=profile,
                    task=task,
                    evaluation_root=evaluation,
                    profile_root=output,
                    workspace=workspace,
                    condition="evaluator",
                    case_ids=[1],
                    profiler_image="pinned",
                    execute=True,
                )
                locks = guard.call_args.kwargs["writable"][1]
                command = guard.call_args.args[0]
                manifest = json.loads(
                    (
                        Path(result["reports"]["profile_run_dir"])
                        / "adapter_manifest.json"
                    ).read_text()
                )
                actual = {
                    "outcome": (result["status"], result["error"]),
                    "readable": guard.call_args.kwargs["readable"],
                    "environment": run.call_args.kwargs["env"],
                    "working_directory": run.call_args.kwargs["cwd"],
                    "locks": locks,
                    "lock_argument": command[command.index("--lock-dir") + 1],
                    "unguarded_calls": ordinary.call_count,
                    "runtime_identity": manifest["runtime_fingerprint"],
                    "private_directory_retained": run.call_args.kwargs["cwd"].exists(),
                }
                self.assertEqual(
                    actual,
                    {
                        "outcome": (
                            "profile_incomplete",
                            "PermissionError: denied native lock",
                        ),
                        "readable": [wheel, report, submission],
                        "environment": {"private": "env"},
                        "working_directory": guard.call_args.kwargs["writable"][0],
                        "locks": (
                            shared_lock.parent / "native-profiler"
                        ).resolve(),
                        "lock_argument": str(locks.resolve()),
                        "unguarded_calls": 0,
                        "runtime_identity": "new-runtime",
                        "private_directory_retained": False,
                    },
                )

            # If transport preparation consumes the deadline, no collection
            # process or installation phase may start afterward.
            now = [0.0]

            def spent_probe(*args, **kwargs):
                self.assertEqual(kwargs["deadline_monotonic"], 100.0)
                now[0] = 101.0
                return {"available": True, "docker": "host"}

            with (
                patch("cannbench_adapter.profiler.time.monotonic", side_effect=lambda: now[0]),
                patch("cannbench_adapter.profiler.runtime_settings", return_value=None),
                patch("cannbench_adapter.profiler.probe_profiler_transport", side_effect=spent_probe),
                patch("cannbench_adapter.profiler.guarded_command") as guard,
                patch("cannbench_adapter.profiler.run_bounded") as run,
                patch("cannbench_adapter.profiler.subprocess.run") as ordinary,
            ):
                expired = collect_cannbench_profile(
                    profile=profile, task=task, evaluation_root=evaluation,
                    profile_root=output, workspace=workspace, condition="evaluator",
                    case_ids=[1], profiler_image="pinned", execute=True,
                    deadline_monotonic=100.0,
                )
            self.assertEqual(expired["status"], "budget_exhausted")
            guard.assert_not_called()
            run.assert_not_called()
            ordinary.assert_not_called()

    @unittest.skipIf(sys.platform == "win32", "POSIX process-group cleanup")
    def test_host_probe_deadline_stops_its_process_group_and_rejects_expired_start(self):
        from cannbench_adapter.profiler_transport import probe_profiler_transport

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            marker = root / "late-child"
            spawned = root / "child-spawned"
            launcher = root / "probe"
            launcher.write_text(
                "#!/bin/sh\n"
                f"(sleep 1.2; touch {shlex.quote(str(marker))}) &\n"
                f"touch {shlex.quote(str(spawned))}\nsleep 3\n"
            )
            launcher.chmod(0o755)
            with patch("cannbench_adapter.profiler_transport._host_profiler_launcher", return_value=launcher):
                started = time.monotonic()
                result = probe_profiler_transport("host", "fixture", deadline_monotonic=started + 1)
                self.assertEqual(result["status"], "budget_exhausted")
                self.assertFalse(result["available"])
                self.assertLess(time.monotonic() - started, 2.0)
                self.assertTrue(spawned.exists())
                # A killed launcher must not leave a child writing later.
                time.sleep(1.3)
                self.assertFalse(marker.exists())
                launcher.write_text(f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(marker)!r}).touch()\n")
                result = probe_profiler_transport("host", "fixture", deadline_monotonic=time.monotonic() - 1)
                self.assertEqual(result["status"], "budget_exhausted")
                self.assertFalse(marker.exists())

    def test_probe_uses_disposable_isolated_runtime(self):
        from cannbench_adapter.profiler_transport import probe_profiler_transport
        import subprocess

        with tempfile.TemporaryDirectory() as temp:
            launcher = Path(temp) / "launcher.sh"
            launcher.write_text("#!/bin/sh\nexit 0\n")
            launcher.chmod(0o755)
            profile = SimpleNamespace(host_mode=True)
            env = {"ASCEND_EXP_EVAL_PYTHON": "/private-layer/bin/python"}
            with (
                patch(
                    "cannbench_adapter.profiler_transport._host_profiler_launcher",
                    return_value=launcher,
                ),
                patch(
                    "cannbench_adapter.isolated_runtime.runtime_settings",
                    return_value={"isolated": True},
                ),
                patch(
                    "cannbench_adapter.runtime_guard.guarded_command",
                    return_value=(["isolated", "--probe"], env),
                ) as guard,
                patch(
                    "cannbench_adapter.bounded_process.run_bounded",
                    return_value=subprocess.CompletedProcess([], 0, "", ""),
                ) as run,
            ):
                result = probe_profiler_transport("host", "pinned", profile=profile)
                self.assertEqual(
                    (
                        result["available"],
                        guard.call_args.kwargs["profile"],
                        run.call_args.args[0],
                        run.call_args.kwargs["env"],
                    ),
                    (True, profile, ["isolated", "--probe"], env),
                )


class SourceWheelIdentityTests(unittest.TestCase):
    def fixture(self, root):
        import hashlib
        from tests.support.cannbench_profiler import make_task, make_profile, write_final, RUN_ID
        from cannbench_adapter.packaging import source_hash

        task = make_task(root, 1)
        profile = make_profile(root)
        evaluation = root / "evaluations"
        source_run = evaluation / "runs" / RUN_ID
        write_final(source_run, [10])
        workspace = root / "workspace"
        submission = workspace / "submission"
        submission.mkdir(parents=True)
        (submission / "kernel.cpp").write_text("source-bound kernel")
        manifest = dict(completed=True, evaluation_run_id=RUN_ID,
                        source_tree_sha256=source_hash(submission),
                        task_rel_path=task.rel_path, task_sha256=task.task_sha256,
                        wheel_sha256=hashlib.sha256(b"verified wheel").hexdigest())
        return task, profile, evaluation, source_run, workspace, manifest

    def collect(self, root, fixture, wheel):
        from cannbench_adapter.profiler import collect_cannbench_profile

        task, profile, evaluation, source_run, workspace, manifest = fixture
        (source_run / "evaluation_manifest.json").write_text(
            json.dumps({**manifest, "wheel": str(wheel)}))
        with patch("cannbench_adapter.profiler.runtime_settings", return_value=None):
            return collect_cannbench_profile(
                profile=profile, task=task, evaluation_root=evaluation,
                profile_root=root / "profiles", workspace=workspace,
                condition="fixture", case_ids=[1], profiler_image="pinned", execute=False,
            )

    def test_legacy_and_staged_wheels_reach_collection_with_matching_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture = self.fixture(root)
            evaluation, source_run = fixture[2:4]
            for recorded, actual in (
                (Path("build/dist/fixture.whl"), source_run / "build/dist/fixture.whl"),
                (evaluation / "measurement/attempt-0001/handoff/fixture.whl",
                 evaluation / "measurement/attempt-0001/handoff/fixture.whl"),
                (evaluation / "runs/20260808T000000Z-0000abcd/build/dist/fixture.whl",
                 evaluation / "runs/20260808T000000Z-0000abcd/build/dist/fixture.whl"),
            ):
                with self.subTest(wheel=str(recorded)):
                    actual.parent.mkdir(parents=True, exist_ok=True)
                    actual.write_bytes(b"verified wheel")
                    result = self.collect(root, fixture, recorded)
                    self.assertEqual(result["status"], "runtime_unavailable")
                    self.assertIn("collection is disabled", result["runtime_unavailable_reason"])
                    self.assertEqual(result["selected_case_ids"], [1])

    def test_scope_escape_and_content_changes_fail_before_collection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture = self.fixture(root)
            evaluation = fixture[2]
            handoff = evaluation / "measurement/attempt-0001/handoff"
            handoff.mkdir(parents=True)
            outside = root / "other-candidate/measurement/attempt-0001/handoff/fixture.whl"
            outside.parent.mkdir(parents=True)
            outside.write_bytes(b"verified wheel")
            escaped = handoff / "escaped.whl"
            escaped.symlink_to(outside)
            altered = handoff / "altered.whl"
            altered.write_bytes(b"changed wheel")
            for wheel in (outside, escaped, altered,
                          handoff / "../handoff/fixture.whl",
                          evaluation / "unrelated/fixture.whl",
                          Path("measurement/attempt-0001/handoff/fixture.whl")):
                with self.subTest(wheel=str(wheel)):
                    result = self.collect(root, fixture, wheel)
                    self.assertEqual(result["status"], "source_artifact_missing")
                    self.assertNotIn("selected_case_ids", result)
