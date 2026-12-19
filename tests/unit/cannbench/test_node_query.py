"""Current-run query security, complete pagination and actual isolated MCP transport."""

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

from cannbench_adapter.fsutil import atomic_write_json
from cannbench_adapter.node_query import NodeQuery, formal_result, thin_node
from cannbench_adapter.source_archive import pack_source
from cannbench_adapter.trials import TrialRecorder, recover_annotations, session_record
from substrate.isolation import broker, wrap_command
from control_plane.persistence.artifacts import ContentAddressedStore

ROOT = Path(__file__).resolve().parents[3]


def registry_fixture(root):
    source = root / "submission"
    source.mkdir()
    (source / "kernel.cpp").write_text("\n".join(f"line {i}" for i in range(401)))
    (source / "setup.py").write_text("# complete source")
    (source / "build").mkdir()
    (source / "build" / "x.o").write_bytes(b"not source")
    (source / "cann_bench.egg-info").mkdir()
    (source / "cann_bench.egg-info/PKG-INFO").write_text("not source")
    sources = ContentAddressedStore(root / "sources")
    digest = sources.put(pack_source(source))
    trials = TrialRecorder(root / "trials", "candidate-0001")
    tid = trials.begin(source, "compile_check", {}, {"fixture": True})
    result = trials.finish(
        {
            "status": "compile_error",
            "error": "real diagnostic retained",
            "diagnostic_tail": "wrapper noise\nerror: unsupported half scalar conversion\n"
            + "wrapper noise\n" * 2000,
        }
    )
    trial = json.loads((root / "trials" / "candidate-0001" / f"{tid}.json").read_text())
    cases = [{"case_id": i, "status": "failed", "passed": False} for i in range(1, 12)]
    path = root / "registry.json"
    atomic_write_json(
        path,
        {
            "scope": "current_run_only",
            "run_id": "run",
            "source_root": str(sources.root),
            "objects": {
                "n1": {
                    "archive_sha256": digest,
                    "result": {"cases": cases, "status": "INCORRECT"},
                    "agent_claim": "not a causal fact",
                    "session_ids": ["candidate-0001"],
                    "trials": [trial],
                }
            },
        },
    )
    return path, hashlib.sha256(path.read_bytes()).hexdigest(), result


class NodeQueryTests(unittest.TestCase):
    def test_compact_omits_inventory_without_altering_verdicts_or_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            path, _, _ = registry_fixture(Path(temp))
            data = json.loads(path.read_text())
            result = data["objects"]["n1"]["result"]
            result.update(
                compile_success=False,
                performance_completed=False,
                coverage={"total_cases": 11, "passed_cases": 0},
                runtime={
                    "device": 0,
                    "host_mode": False,
                    "fingerprint": "runtime-id",
                    "environment": {"LD_LIBRARY_PATH": "x" * 40000},
                    "files": {"sdk": "x" * 40000},
                },
            )
            result["cases"][0].update(
                elapsed_us=0,
                error="accuracy error " + "x" * 20000,
                outputs=[
                    {
                        "name": "indices",
                        "checks": {
                            "elementwise": {"status": "skipped"},
                            "range": {"status": "failed"},
                        },
                    }
                ],
            )
            atomic_write_json(path, data)
            query = NodeQuery(path, hashlib.sha256(path.read_bytes()).hexdigest())
            short = query.read_node_result("n1", detail="compact")
            full = query.read_node_result("n1", detail="full")
            self.assertLess(len(json.dumps(short)), 6000)
            self.assertEqual(short["case_summary"], full["case_summary"])
            self.assertEqual(short["formal"]["coverage"], full["formal"]["coverage"])
            self.assertFalse(short["formal"]["compile_success"])
            self.assertFalse(short["formal"]["performance_completed"])
            self.assertEqual(
                short["formal"]["runtime"],
                {"device": 0, "host_mode": False, "fingerprint": "runtime-id"},
            )
            self.assertEqual(
                full["formal"]["runtime"]["environment"]["LD_LIBRARY_PATH"], "x" * 40000
            )
            self.assertEqual(short["records"][0]["value"]["elapsed_us"], 0)
            self.assertEqual(
                short["records"][0]["value"]["outputs"]["indices"]["elementwise"],
                "skipped",
            )
            self.assertEqual(
                short["records"][0]["value"]["outputs"]["indices"]["range"], "failed"
            )
            self.assertEqual(len(full["records"][0]["value"]["error"]), 20015)

    def test_pages_all_cases_and_negative_trial_without_reaccounting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, identity, trial = registry_fixture(root)
            query = NodeQuery(path, identity)
            rows, cursor = [], None
            while True:
                page = query.read_node_result("n1", include_trials=True, cursor=cursor)
                rows += page["records"]
                cursor = page["next_cursor"]
                if not cursor:
                    break
            self.assertEqual(len([r for r in rows if r["kind"] == "formal_case"]), 11)
            self.assertEqual(
                rows[-1]["value"]["result"]["error"], "real diagnostic retained"
            )
            self.assertEqual(rows[-1]["value"]["trial_id"], trial["trial_id"])
            self.assertIn(
                "unsupported half", rows[-1]["value"]["result"]["diagnostic_tail"]
            )
            compact, cursor = [], None
            while True:
                page = query.read_node_result(
                    "n1", include_trials=True, cursor=cursor, detail="compact"
                )
                compact += page["records"]
                cursor = page["next_cursor"]
                if not cursor:
                    break
            self.assertEqual(
                compact[-1]["value"]["result"]["diagnostic_excerpt"],
                "error: unsupported half scalar conversion",
            )
            self.assertLess(len(json.dumps(compact[-1])), len(json.dumps(rows[-1])))
            self.assertEqual(len(list((root / "trials").glob("*/*.json"))), 1)
            files = query.read_node_source("n1")["files"]
            self.assertEqual(files, ["kernel.cpp", "setup.py"])
            first = query.read_node_source("n1", "kernel.cpp")
            second = query.read_node_source(
                "n1", "kernel.cpp", start_line=first["next_start_line"]
            )
            last = query.read_node_source(
                "n1", "kernel.cpp", start_line=second["next_start_line"]
            )
            self.assertEqual(len(first["lines"] + second["lines"] + last["lines"]), 401)
            self.assertFalse(last["has_more"])
            for arguments in (
                {"node_id": "old-run:n1"},
                {"node_id": "n1", "path": "../secret"},
                {"node_id": "n1", "path": "build/x.o"},
            ):
                with self.assertRaises(ValueError):
                    query.read_node_source(**arguments)
            path.write_text("{}")
            with self.assertRaises(ValueError):
                NodeQuery(path, identity)

    def test_orphan_recovery_retains_partial_identity_without_new_trial(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, identity, _ = registry_fixture(root)
            workspace = root / "workspaces" / "candidate-0002"
            (workspace / "submission").mkdir(parents=True)
            (workspace / "submission" / "kernel.cpp").write_text("interrupted source")
            atomic_write_json(
                root / "sessions" / "candidate-0002.json",
                {
                    "session_id": "candidate-0002",
                    "workspace": str(workspace),
                    "status": "running",
                    "parent_node_id": "n1",
                    "owner": {"pid": 1, "host": "fixture"},
                },
            )
            recorder = TrialRecorder(root / "trials", "candidate-0002")
            tid = recorder.begin(
                workspace / "submission", "smoke_evaluate", {"case_ids": [1, 2]}, {}
            )
            recorder.observe(
                {
                    "status": "running",
                    "cases": [{"case_id": 1, "passed": False}],
                    "completed_case_ids": [1],
                }
            )
            original = recorder.current["archive_sha256"]
            with patch(
                "cannbench_adapter.trials.owner_alive",
                return_value=False,
            ):
                recover_annotations(root)
                recover_annotations(root)
            record = json.loads(
                (root / "trials" / "candidate-0002" / f"{tid}.json").read_text()
            )
            self.assertEqual(record["status"], "interrupted")
            self.assertEqual(record["result"]["completed_case_ids"], [1])
            self.assertEqual(record["archive_sha256"], original)
            self.assertEqual(
                len(list((root / "trials" / "candidate-0002").glob("*.json"))), 1
            )
            session = session_record(workspace, root / "sources")
            self.assertEqual(session["archive_sha256"], original)
            self.assertEqual(session["status"], "interrupted")

    def test_rejects_archive_symlink_and_partial_native_speedup(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, identity, _ = registry_fixture(root)
            value = json.loads(path.read_text())
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w") as tar:
                member = tarfile.TarInfo("kernel.cpp")
                member.type = tarfile.SYMTYPE
                member.linkname = "/etc/passwd"
                tar.addfile(member)
            digest = ContentAddressedStore(root / "sources").put(buffer.getvalue())
            value["objects"]["n1"]["archive_sha256"] = digest
            atomic_write_json(path, value)
            query = NodeQuery(path, hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertRaises(ValueError):
                query.read_node_source("n1")
            result = formal_result(
                {
                    "correctness_evidence": {
                        "total_cases": 2,
                        "cases": [{"case_id": 1, "status": "success", "passed": True}],
                    },
                    "performance_completed": True,
                },
                "INCORRECT",
            )
            self.assertIsNone(
                thin_node(
                    {
                        "node_id": "n1",
                        "parent_id": "root",
                        "status": "INCORRECT",
                        "source_sha256": digest,
                        "speedup": 1.8,
                    },
                    result,
                )["speedup"]
            )

    @unittest.skipUnless(
        sys.platform == "linux", "actual Landlock boundary requires Linux"
    )
    def test_actual_feedback_mcp_through_isolated_broker_can_read_sibling(self):
        from tests.support.cannbench_adapter import make_locked_catalog, make_profile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, identity, _ = registry_fixture(root)
            lock, _ = make_locked_catalog(root / "catalog", count=1)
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
            atomic_write_json(config_path, config)
            workspace = root / "current"
            (workspace / "submission").mkdir(parents=True)
            (workspace / "task").mkdir()
            private = root / "private"
            (private / "tmp").mkdir(parents=True)
            # Keep the device-busy path occupied; reads must still succeed.
            directory = workspace / ".smoke_jobs" / ("a" * 32)
            atomic_write_json(directory / "request.json", {"job_id": "a" * 32})
            atomic_write_json(
                directory / "result.json", {"status": "running", "job_id": "a" * 32}
            )
            atomic_write_json(directory / "owner.json", {"pid": os.getpid()})
            mcp = root / "mcp.json"
            atomic_write_json(
                mcp,
                {
                    "mcpServers": {
                        "feedback": {
                            "command": sys.executable,
                            "args": [
                                str(ROOT / "tool_services/cannbench_feedback.py"),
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
                                "--registry",
                                str(path),
                                "--registry-sha256",
                                identity,
                            ],
                        }
                    }
                },
            )
            with broker(mcp, private) as rewritten:
                spec = json.loads(rewritten.read_text())["mcpServers"]["feedback"]
                code = f"""import json,subprocess,pathlib
try:pathlib.Path({str(root / "sources")!r}).iterdir().__next__()
except PermissionError:pass
else:raise AssertionError('direct sibling source access leaked')
p=subprocess.Popen({[spec["command"], *spec["args"]]!r},stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
def call(name,args):
 p.stdin.write(json.dumps({{'jsonrpc':'2.0','id':1,'method':'tools/call','params':{{'name':name,'arguments':args}}}})+'\\n');p.stdin.flush()
 reply=json.loads(p.stdout.readline())['result'];return reply,json.loads(reply['content'][0]['text'])
_,listing=call('read_node_source',{{'node_id':'n1'}});assert listing['files']==['kernel.cpp','setup.py']
_,source=call('read_node_source',{{'node_id':'n1','path':'kernel.cpp','start_line':201}});assert len(source['lines'])==200
rows=[];cursor=None
while True:
 args={{'node_id':'n1','include_trials':True}}
 if cursor:args['cursor']=cursor
 _,page=call('read_node_result',args);rows+=page['records'];cursor=page['next_cursor']
 if not cursor:break
assert len(rows)==12 and rows[-1]['value']['result']['error']=='real diagnostic retained'
reply,_=call('read_node_source',{{'node_id':'old-run:n1'}});assert reply['isError']
p.stdin.close();assert p.wait(timeout=10)==0
print('real feedback MCP + busy reads + isolated sibling query passed')
"""
                policy = {
                    "experiment": {
                        "isolated": True,
                        "isolation_launcher": str(ROOT / "scripts/isolated_agent.py"),
                    }
                }
                command, env = wrap_command(
                    policy, workspace, private, [sys.executable, "-c", code], os.environ
                )
                result = subprocess.run(
                    command,
                    cwd=workspace,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("isolated sibling query passed", result.stdout)
