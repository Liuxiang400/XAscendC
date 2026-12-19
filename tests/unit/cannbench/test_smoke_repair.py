"""Regression coverage for exact smoke batches, recoverable results and repair selection."""

import json
import os
import select
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cannbench_adapter.agent_feedback import MAX_SMOKE_CASES
from cannbench_adapter.candidate_comparison import compare_correctness_reports
from cannbench_adapter.correctness import (
    extract_correctness_evidence,
    render_correctness_feedback,
)
from cannbench_adapter.fsutil import atomic_write_json
from cannbench_adapter.smoke_jobs import SmokeJobs, SmokeCancelled, run_smoke_job, _process_birth
from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.controllers.mcts.controller import MctsController
from control_plane.persistence.checkpoint import node_from_dict, node_to_dict
from control_plane.controllers.mcts.reward import node_reward
from control_plane.contracts.evidence import INCORRECT, SUCCESS
from tests.support.feedback_tools import _StubRunner
from tests.support.mcts_fakes.fake_programmer import FakeProgrammer
from tests.support.mcts_fakes.fake_evaluator import FakeEvaluator
from tool_services.cannbench_feedback import _tool_specs

from tests.support.smoke_repair import report, JobRunner


class SmokeBatchTests(unittest.TestCase):
    def runner(self, root):
        runner = _StubRunner(root)
        runner.workspace = root
        runner.task = SimpleNamespace(name="Cummin", path=root, case_count=20)
        (root / "cases.yaml").write_text(
            "cases:\n" + "".join(f"  - case_id: {i}\n" for i in range(1, 21))
        )
        (root / "feedback_cases.json").write_text(
            json.dumps({"case_ids": list(range(1, 18))})
        )
        (root / "change_intent.json").write_text('{"case_ids":[20,19]}')
        return runner

    def test_one_explicit_case_stays_one_despite_seventeen_parent_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = self.runner(Path(temp))
            self.assertEqual(runner._select_cases([1]), [1])
            self.assertEqual(runner._select_cases(None), [20, 19, 1])
            self.assertEqual(len(runner.case_plan()["regression_case_ids"]), 17)
            for invalid in ([], [True], [1, 1], list(range(1, 14))):
                self.assertEqual(
                    runner.smoke_evaluate(invalid)["status"], "invalid_request"
                )
        smoke = next(t for t in _tool_specs(False) if t["name"] == "smoke_evaluate")
        self.assertEqual(
            smoke["inputSchema"]["properties"]["case_ids"]["maxItems"], MAX_SMOKE_CASES
        )

    def test_total_budget_and_timeout_are_not_cached_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = self.runner(Path(temp))
            budgets = []

            def launch(*args, **kwargs):
                budgets.append(kwargs["timeout"])
                raise subprocess.TimeoutExpired("test", kwargs["timeout"])

            with (
                patch(
                    "cannbench_adapter.smoke_pipeline.run_bounded", side_effect=launch
                ),
                patch(
                    "cannbench_adapter.smoke_pipeline.guarded_command",
                    side_effect=lambda command, **kwargs: (command, {}),
                ),
                patch.dict(
                    os.environ, {"ASCEND_EXP_COMPILE_LAUNCHER": "/launcher"}
                ),
            ):
                result = runner.smoke_evaluate(
                    [1, 2], total_timeout=10, progress=lambda _: None
                )
                self.assertEqual(result["status"], "budget_exhausted")
                self.assertEqual(result["not_run_case_ids"], [1, 2])
                self.assertEqual(len(budgets), 1)
                runner.smoke_evaluate([1, 2], total_timeout=10)
            self.assertEqual(len(budgets), 2)
            self.assertTrue(all(0 < budget <= 10 for budget in budgets))

    def test_cancelled_batch_does_not_become_cached_candidate_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = self.runner(Path(temp))
            with (
                patch("cannbench_adapter.smoke_pipeline.run_bounded", side_effect=SmokeCancelled("cancelled")),
                patch("cannbench_adapter.smoke_pipeline.guarded_command", side_effect=lambda command, **kwargs: (command, {})),
                patch.dict(os.environ, {"ASCEND_EXP_COMPILE_LAUNCHER": "/launcher"}),
            ):
                with self.assertRaises(SmokeCancelled):
                    runner.smoke_evaluate([1], total_timeout=30)
            self.assertFalse((runner._root() / "smoke.json").exists())
            self.assertFalse(list((runner._root() / "smoke-cases").glob("*.json")))


class SmokeJobTests(unittest.TestCase):
    def test_start_query_persist_and_hash_after_edits(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = JobRunner(Path(temp))

            def command(workspace, directory):
                code = (
                    "import json,time,pathlib; p=pathlib.Path("
                    + repr(str(directory / "result.json"))
                    + "); "
                    'time.sleep(.1); v=json.loads(p.read_text()); v.update(status="passed",cases=[{"case_id":1,"passed":True}]); '
                    "p.write_text(json.dumps(v))"
                )
                return [sys.executable, "-c", code]

            jobs = SmokeJobs(runner, command)
            try:
                started = time.monotonic()
                value = jobs.start([1])
                self.assertLess(time.monotonic() - started, 1)
                job_id = value["job_id"]
                self.assertEqual(value["status"], "running")
                self.assertEqual(jobs.start([2])["job_id"], job_id)
                (runner.workspace / "submission/source.cpp").write_text("changed")
                value = jobs.result(job_id, 2)
                self.assertEqual(value["status"], "passed")
                self.assertFalse(value["source_matches_current"])
                self.assertEqual(
                    (
                        jobs.root / job_id / "workspace/submission/source.cpp"
                    ).read_text(),
                    "immutable input",
                )
                reopened = SmokeJobs(runner, command)
                self.assertEqual(reopened.result(job_id)["cases"], value["cases"])
                self.assertEqual(jobs.result("../escape")["status"], "invalid_request")
            finally:
                jobs.close()

    def test_close_cancels_device_work_before_official_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            jobs = SmokeJobs(
                JobRunner(Path(temp)),
                lambda *args: [sys.executable, "-c", "import time; time.sleep(30)"],
            )
            value = jobs.start([1])
            jobs.close()
            self.assertEqual(jobs.result(value["job_id"])["status"], "cancelled")
            self.assertIsNotNone(jobs.processes[value["job_id"]].poll())

    def test_cancel_refuses_reused_pid_and_service_pid(self):
        with tempfile.TemporaryDirectory() as temp:
            jobs = SmokeJobs(JobRunner(Path(temp)), lambda *_: [sys.executable, "-c", "import time;time.sleep(30)"])
            job = jobs.start([1]);owner_path = jobs.root / job['job_id'] / 'owner.json'
            original = json.loads(owner_path.read_text())
            try:
                for owner in ({**original, 'birth': 'stale process identity'},
                              {'pid': os.getpid(), 'birth': _process_birth(os.getpid())}):
                    atomic_write_json(owner_path, owner)
                    with patch('cannbench_adapter.smoke_jobs.os.kill') as kill:
                        result = jobs.cancel(job['job_id'])
                    self.assertEqual(result['status'], 'cancellation_blocked')
                    self.assertFalse(result['cleanup_complete'])
                    kill.assert_not_called()
            finally:
                atomic_write_json(owner_path, original)
                jobs.close()

    @unittest.skipUnless(Path('/proc').is_dir(), 'Linux process birth/descendant recovery')
    def test_restarted_service_cancels_detached_descendants_and_retains_cases(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = JobRunner(Path(temp))

            def command(workspace, directory):
                code = (
                    'import json,pathlib,subprocess,sys,time; '
                    f'd=pathlib.Path({str(directory)!r}); '
                    "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True); "
                    "p=d/'result.json';v=json.loads(p.read_text());"
                    "v.update(cases=[{'case_id':1,'passed':True}],completed_case_ids=[1]);p.write_text(json.dumps(v));"
                    "(d/'child.json').write_text(json.dumps({'pid':child.pid}));time.sleep(30)"
                )
                return [sys.executable, '-c', code]

            original = SmokeJobs(runner, command)
            job = original.start([1, 2]);directory = original.root / job['job_id']
            try:
                deadline = time.monotonic() + 5
                while not (directory / 'child.json').exists() and time.monotonic() < deadline:
                    time.sleep(.05)
                child = json.loads((directory / 'child.json').read_text())['pid']
                child_birth = _process_birth(child)
                reopened = SmokeJobs(runner, command)
                result = reopened.cancel(job['job_id'])
                self.assertEqual(result['status'], 'cancelled')
                self.assertTrue(result['cleanup_complete'])
                self.assertEqual(result['completed_case_ids'], [1])
                self.assertEqual(result['not_run_case_ids'], [2])
                self.assertEqual(result['cases'], [{'case_id': 1, 'passed': True}])
                original.processes[job['job_id']].wait(timeout=2)
                self.assertNotEqual(_process_birth(child), child_birth)
                self.assertIsNone(reopened.active())
                self.assertEqual(reopened.cancel(job['job_id'])['status'], 'cancelled')
                self.assertEqual(reopened.cancel('a' * 32)['status'], 'invalid_request')
            finally:
                original.close()

    def test_worker_crash_preserves_partial_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            atomic_write_json(
                root / "request.json",
                {
                    "job_id": "a" * 32,
                    "case_ids": [1, 2],
                    "timeout_seconds": 30,
                    "source_sha256": "hash",
                    "service_pid": os.getpid(),
                },
            )

            def run(*args, **kwargs):
                kwargs["progress"](
                    {"status": "running", "cases": [{"case_id": 1, "passed": True}]}
                )
                raise RuntimeError("lost launcher")

            runner = SimpleNamespace(source_digest="hash", smoke_evaluate=run)
            run_smoke_job(runner, root)
            result = json.loads((root / "result.json").read_text())
            self.assertEqual(result["status"], "infrastructure_error")
            self.assertEqual(len(result["cases"]), 1)


class CorrectnessRepairTests(unittest.TestCase):
    def test_true_difference_and_gather_failure_are_visible(self):
        payload = report(["failed"])
        case = payload["operators"][0]["cases"][0]
        case["error_msg"] = "values passed; indices exact match"
        case["accuracy"]["error_msg"] = "index_gather: 31 mismatches"
        case["accuracy"]["output_results"][0].update(max_diff=1.9995, max_abs_diff=0)
        rendered = render_correctness_feedback(extract_correctness_evidence(payload))
        self.assertIn("max_diff=1.9995", rendered)
        self.assertIn("index_gather: 31", rendered)

    def test_parent_transitions_have_mismatch_evidence(self):
        result = compare_correctness_reports(
            report(["failed", "success", "failed"]),
            report(["success", "failed", "failed"]),
        )
        self.assertEqual(result["fixed_cases"], [1])
        self.assertEqual(result["regressed_cases"], [2])
        self.assertEqual(result["cases"][2]["parent_mismatches"], {"values": 100})

    def test_progress_reward_is_ordered_and_below_success(self):
        config = MCTSConfig()
        rewards = [
            node_reward(
                INCORRECT,
                None,
                config,
                correctness_evidence={"passed_cases": p, "total_cases": 20},
            )
            for p in (0, 5, 10, 19)
        ]
        self.assertEqual(rewards, sorted(set(rewards)))
        self.assertGreater(
            node_reward(SUCCESS, 1e-20, config, incumbent_speedup=100), max(rewards)
        )
        self.assertEqual(node_reward(INCORRECT, None, config), -1)

    def test_best_incorrect_gets_repair_slot_and_survives_checkpoint(self):
        controller = MctsController(
            config=MCTSConfig(repair_best_fraction=0.5),
            programmer=FakeProgrammer(),
            evaluator=FakeEvaluator(),
        )
        nodes = []
        for i, passed in enumerate((0, 5, 10)):
            node = controller.tree.add_node(
                parent_id=controller.tree.root.node_id,
                status=INCORRECT,
                generation_mode="initial",
                source_sha256=str(i),
            )
            node.correctness_passed_cases = passed
            node.correctness_total_cases = 20
            nodes.append(node)
        self.assertIsNone(controller._exploit_reservation(1))
        self.assertIs(controller._exploit_reservation(2), nodes[-1])
        restored = node_from_dict(node_to_dict(nodes[-1]))
        self.assertEqual(restored.correctness_passed_cases, 10)
        legacy = dict(node_to_dict(nodes[-1]), plan_execution={"status": "omitted"})
        self.assertEqual(node_from_dict(legacy).correctness_passed_cases, 10)
        controller.tree.add_node(
            parent_id=controller.tree.root.node_id,
            status=SUCCESS,
            generation_mode="initial",
            source_sha256="ok",
            speedup=1,
        )
        self.assertIsNone(
            controller._exploit_reservation(2)
        )  # Correct incumbent uses the separately configured success reservation.


class SmokeMCPIntegrationTests(unittest.TestCase):
    def test_real_stdio_service_and_background_worker_deliver_verdict(self):
        """Use a fake launcher, exercising real catalog/snapshot/MCP/worker plumbing without a device."""
        from tests.support.cannbench_adapter import make_locked_catalog, make_profile
        from cannbench_adapter.catalog import CannBenchCatalog
        from cannbench_adapter.packaging import validate_source

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root, count=1)
            catalog = CannBenchCatalog(lock, expected_count=1)
            task = catalog.get("Op00")
            workspace = root / "workspace"
            submission = workspace / "submission"
            for relative, content in {
                "build.sh": "#!/bin/bash\n",
                "setup.py": "# fixture",
                "cann_bench/__init__.py": "def op_00(x, axis=0): return x\n",
                "csrc/ops/op_00/CMakeLists.txt": "# fixture",
                "csrc/ops/op_00/op_kernel/kernel.cpp": "// fixture",
                "csrc/ops/op_00/op_plugin/plugin.cpp": "// fixture",
            }.items():
                p = submission / relative
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content)
            self.assertTrue(validate_source(submission, task)["valid"])
            profile = make_profile(root, root, 1)
            config = {
                "hardware": profile.hardware,
                "repository": str(root),
                "state_root": str(root / "state"),
                "scaffold": profile.scaffold,
                "packaging": {"max_zip_bytes": profile.max_zip_bytes},
                "benchmark": {
                    k: getattr(profile, k)
                    for k in (
                        "slug",
                        "version",
                        "expected_operators",
                        "expected_cases",
                        "release_api",
                        "reference_url",
                    )
                },
                "runtime": {"docker_image": "fixture"},
            }
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            # The normal bash launcher contract invokes this fixture; nothing imports torch or runs kernels.
            launcher = root / "launcher.sh"
            launcher.write_text("""#!/bin/bash
python3 - "$@" <<'INNER'
import json, pathlib, sys, time
args=sys.argv[1:]; time.sleep(.2)
mounts=[args[i+1] for i,a in enumerate(args) if a=='--mount']
sub=next(pathlib.Path(m.split(':')[0]) for m in mounts if ':/submission:rw' in m)
rep=next(pathlib.Path(m.split(':')[0]) for m in mounts if ':/reports:rw' in m)
req=json.loads((sub/'.smoke-request.json').read_text())
case=req['case_ids'][0]
report={'result_stage':'correctness','operators':[{'operator':'Op00','cases':[{'case_id':case,'status':'failed','failure_type':'precision_mismatch','accuracy':{'error_msg':'index_gather: 3 mismatches','output_results':[{'name':'values','mismatch_count':2,'total_count':8,'max_diff':1.9995,'max_abs_diff':0}]}}]}]}
(rep/'cann_correctness.json').write_text(json.dumps(report))
(rep/'progress.json').write_text(json.dumps({'phase':'complete','completed_case_ids':req['case_ids']}))
INNER
""")
            launcher.chmod(0o755)
            import hashlib

            atomic_write_json(
                root / "registry.json",
                {
                    "scope": "current_run_only",
                    "run_id": "integration",
                    "source_root": str(root / "sources"),
                    "trial_root": str(root / "trials"),
                    "live_session_id": "integration",
                    "objects": {
                        "session:integration": {
                            "archive_sha256": None,
                            "result": {"cases": []},
                            "session_ids": ["integration"],
                            "trials": [],
                            "agent_claim": "",
                        }
                    },
                },
            )
            registry_sha = hashlib.sha256(
                (root / "registry.json").read_bytes()
            ).hexdigest()
            environment = {
                k: v for k, v in os.environ.items() if not k.startswith("ASCEND_EXP_")
            }
            environment["ASCEND_EXP_EVAL_LAUNCHER"] = str(launcher)
            environment["ASCEND_EXP_COMPILE_LAUNCHER"] = str(launcher)
            command = [
                sys.executable,
                "tool_services/cannbench_feedback.py",
                "--mcp",
                "--workspace",
                str(workspace),
                "--operator",
                "Op00",
                "--profile",
                str(config_path),
                "--config",
                str(config_path),
                "--lock",
                str(lock),
                "--reports-dir",
                str(root / "reports"),
                "--command-timeout",
                "30",
                "--registry",
                str(root / "registry.json"),
                "--registry-sha256",
                registry_sha,
                "--trial-root",
                str(root / "trials"),
                "--session-id",
                "integration",
            ]
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=environment,
            )
            try:

                reply_buffer = b""

                def send(payload):
                    process.stdin.write(json.dumps(payload) + "\n")
                    process.stdin.flush()

                def receive():
                    nonlocal reply_buffer
                    deadline = time.monotonic() + 45
                    while b"\n" not in reply_buffer:
                        ready, _, _ = select.select([process.stdout], [], [], max(0, deadline-time.monotonic()))
                        self.assertTrue(ready, "MCP reply timed out")
                        data = os.read(process.stdout.fileno(), 65536)
                        self.assertTrue(data, "MCP closed without a reply")
                        reply_buffer += data
                    line, reply_buffer = reply_buffer.split(b"\n", 1)
                    reply = json.loads(line)
                    self.assertNotIn("error", reply)
                    return reply["id"], json.loads(reply["result"]["content"][0]["text"])

                def call(name, arguments):
                    send({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                          "params": {"name": name, "arguments": arguments}})
                    return receive()[1]

                started = time.monotonic()
                final = call("smoke_evaluate", {"case_ids": [1]})
                self.assertLess(time.monotonic() - started, 10)
                self.assertEqual(final["status"], "failed")
                self.assertTrue(final["source_matches_current"])
                self.assertEqual(final["case_ids"], [1])
                self.assertIn("max_diff=1.9995", final["feedback"])
                self.assertIn("index_gather: 3 mismatches", final["feedback"])
                tid = final["trial_id"]
                self.assertEqual(
                    len(list((root / "trials/integration").glob("*.json"))), 1
                )
                queried = call(
                    "read_node_result",
                    {"node_id": "session:integration", "include_trials": True},
                )
                self.assertEqual(queried["records"][0]["value"]["trial_id"], tid)
                listing = call("read_node_source", {"node_id": "trial:" + tid})
                self.assertIn("csrc/ops/op_00/op_kernel/kernel.cpp", listing["files"])
                cached = call("smoke_evaluate", {"case_ids": [1]})
                cached = call(
                    "smoke_result", {"job_id": cached["job_id"], "wait_seconds": 30}
                )
                self.assertTrue(cached["cached"])
                self.assertEqual(cached["trial_id"], tid)
                self.assertEqual(
                    len(list((root / "trials/integration").glob("*.json"))), 1
                )
                # Exercise cancellation through the real MCP process while a
                # fake (CPU-only) launcher is running. The service must survive.
                kernel = submission / "csrc/ops/op_00/op_kernel/kernel.cpp"
                kernel.write_text(kernel.read_text() + "\n// new source for cancellation\n")
                marker = root / 'cancel-launch-started'
                normal_launcher = launcher.read_text()
                launcher.write_text(normal_launcher.replace(
                    'args=sys.argv[1:]; time.sleep(.2)',
                    f'args=sys.argv[1:]; pathlib.Path({str(marker)!r}).write_text("ready"); time.sleep(30)'))
                active = call('smoke_evaluate', {'case_ids': [1], 'wait_seconds': 0})
                self.assertEqual(active['detail_level'], 'compact')
                self.assertNotIn('service_pid', active)
                self.assertNotIn('result_path', active)
                self.assertNotIn('environment', active.get('runtime', {}))
                deadline = time.monotonic() + 8
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(.05)
                self.assertTrue(marker.exists(), 'fake smoke launcher did not start')
                # A finite wait returns the same running job, without restarting
                # its deadline or launching a duplicate worker.
                finite = call('smoke_result', {'job_id': active['job_id'], 'wait_seconds': 1})
                self.assertTrue(finite['wait_expired'])
                self.assertEqual(finite['job_id'], active['job_id'])
                self.assertEqual(call('smoke_evaluate', {'case_ids': [1], 'wait_seconds': 0})['job_id'], active['job_id'])
                # Queue cancellation while a default terminal wait is blocked.
                send({'jsonrpc': '2.0', 'id': 99, 'method': 'tools/call',
                      'params': {'name': 'smoke_result', 'arguments': {'job_id': active['job_id']}}})
                send({'jsonrpc': '2.0', 'id': 100, 'method': 'tools/call',
                      'params': {'name': 'cancel_smoke', 'arguments': {'job_id': active['job_id']}}})
                self.assertEqual(receive()[0], 99)
                cancellation_id, cancelled = receive()
                self.assertEqual(cancellation_id, 100)
                self.assertEqual(cancelled['status'], 'cancelled')
                self.assertTrue(cancelled['cleanup_complete'])
                self.assertEqual(cancelled['detail_level'], 'compact')
                self.assertNotIn('service_pid', cancelled)
                self.assertNotIn('result_path', cancelled)
                self.assertNotIn('outputs', json.dumps(cancelled.get('cases', [])))
                if cancelled.get('cases'):
                    self.assertTrue(Path(cancelled['details_ref']).is_file())
                self.assertEqual(call('smoke_result', {'job_id': active['job_id']})['status'], 'cancelled')
                # Query-only tool still works: cancellation did not kill MCP.
                self.assertIn('files', call('read_node_source', {'node_id': 'trial:' + tid}))
                self.assertTrue(list((root / 'reports/feedback-delivery' / workspace.name).glob('*.json')))

                # The configured whole-job budget includes preparation. A
                # blocking call returns budget evidence rather than a candidate
                # failure, and a later status query retains the same identity.
                kernel.write_text(kernel.read_text() + '\n// whole-budget fixture\n')
                exhausted = call('smoke_evaluate', {'case_ids': [1]})
                self.assertEqual(exhausted['status'], 'budget_exhausted')
                self.assertEqual(exhausted['not_run_case_ids'], [1])
                resumed = call('smoke_result', {'job_id': exhausted['job_id']})
                self.assertEqual(resumed['status'], 'budget_exhausted')
                self.assertEqual(resumed['source_sha256'], exhausted['source_sha256'])

                # Standard MCP cancellation and service EOF also interrupt a
                # blocked call, clean its worker, and retain queryable evidence.
                for request_id, close_input in ((101, False), (102, True)):
                    marker.unlink()
                    kernel.write_text(kernel.read_text() + f'\n// request {request_id}\n')
                    send({'jsonrpc': '2.0', 'id': request_id, 'method': 'tools/call',
                          'params': {'name': 'smoke_evaluate', 'arguments': {'case_ids': [1]}}})
                    deadline = time.monotonic() + 8
                    while not marker.exists() and time.monotonic() < deadline:
                        time.sleep(.05)
                    self.assertTrue(marker.exists())
                    requests = list(workspace.glob('.smoke_jobs/*/request.json'))
                    newest = max(requests, key=lambda p: p.stat().st_mtime_ns)
                    job_id = json.loads(newest.read_text())['job_id']
                    if close_input:
                        process.stdin.close()
                    else:
                        send({'jsonrpc': '2.0', 'method': 'notifications/cancelled',
                              'params': {'requestId': 'unrelated-request'}})
                        time.sleep(.1)
                        self.assertEqual(json.loads((newest.parent / 'result.json').read_text())['status'], 'running')
                        send({'jsonrpc': '2.0', 'method': 'notifications/cancelled',
                              'params': {'requestId': request_id}})
                    self.assertEqual(receive()[0], request_id)
                    if close_input:
                        process.wait(timeout=15)
                        persisted = json.loads((newest.parent / 'result.json').read_text())
                        self.assertEqual(persisted['status'], 'cancelled')
                        self.assertTrue(persisted['cleanup_complete'])
                    else:
                        self.assertEqual(call('smoke_result', {'job_id': job_id})['status'], 'cancelled')
                # Restart the actual service and query retained evidence. This
                # must not create a fresh job or reset a previous job's budget.
                previous = process
                error = previous.stderr.read()
                previous.stdout.close()
                previous.stderr.close()
                self.assertEqual(previous.returncode, 0, error)
                request_count = len(list(workspace.glob('.smoke_jobs/*/request.json')))
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=subprocess.PIPE, text=True, env=environment)
                reply_buffer = b''
                restored = call('smoke_result', {'job_id': exhausted['job_id']})
                self.assertEqual(restored['status'], 'budget_exhausted')
                self.assertEqual(restored['source_sha256'], exhausted['source_sha256'])
                self.assertFalse(restored['source_matches_current'])
                self.assertEqual(len(list(workspace.glob('.smoke_jobs/*/request.json'))), request_count)
            finally:
                if not process.stdin.closed:
                    process.stdin.close()
                process.wait(timeout=15)
                error = process.stderr.read()
                process.stdout.close()
                process.stderr.close()
                self.assertEqual(process.returncode, 0, error)


class ComparisonWiringTests(unittest.TestCase):
    def test_failed_candidates_compare_correctness_even_with_missing_performance(self):
        from control_plane.context.workspace import pack_submission_tree
        from control_plane.services.evaluation import EvaluationService

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "submission").mkdir()
            (root / "submission/kernel.cpp").write_text("// fixture")
            a = root / "parent.json"
            a.write_text(json.dumps(report(["failed", "success"])))
            b = root / "child.json"
            b.write_text(json.dumps(report(["success", "failed"])))
            evaluator = EvaluationService(
                "Op", None, None, 0, root / "evaluations"
            )
            evaluator.raw_results["parent"] = {
                "reports": {
                    "correctness": str(a),
                    "performance": str(root / "missing-parent.json"),
                }
            }
            official = {
                "status": "evaluated",
                "compile_success": True,
                "correctness_passed": False,
                "reports": {
                    "correctness": str(b),
                    "performance": str(root / "missing-child.json"),
                },
            }
            submission = SimpleNamespace(
                source_sha256="a" * 64,
                source=pack_submission_tree(root),
                parent_source_sha256="parent",
            )
            with patch(
                "control_plane.services.evaluation.evaluate_submission_staged",
                return_value=official,
            ):
                verdict = evaluator.evaluate(submission)
            self.assertEqual(verdict.status, INCORRECT)
            value = evaluator.raw_results["a" * 64]
            comparison = json.loads(Path(value["parent_comparison"]).read_text())
            self.assertEqual(comparison["parent_report"], str(a))
            self.assertEqual(comparison["fixed_cases"], [1])
            self.assertEqual(comparison["regressed_cases"], [2])
            self.assertIn("fixed=[1]; regressed=[2]", verdict.message)
            self.assertIn("parent_comparison_error", value)

    @unittest.skipIf(os.name == "nt", "POSIX signal cancellation")
    def test_cancellation_kills_launcher_descendants(self):
        import signal
        from cannbench_adapter.bounded_process import run_bounded

        class Cancelled(Exception):
            pass

        def cancel(*args):
            raise Cancelled()

        previous = signal.signal(signal.SIGALRM, cancel)
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.2)
            with self.assertRaises(Cancelled):
                run_bounded(
                    [
                        sys.executable,
                        "-c",
                        'import subprocess,sys,time;subprocess.Popen([sys.executable,"-c","import time;time.sleep(30)"]);time.sleep(30)',
                    ],
                    cwd=Path.cwd(),
                    env=os.environ,
                    timeout=20,
                )
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
