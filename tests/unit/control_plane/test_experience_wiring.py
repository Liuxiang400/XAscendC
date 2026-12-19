"""Production role wiring for active shared-experience retrieval, without an LLM."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from control_plane import assembly
from control_plane.configuration import ResolvedConfig, load_config
from control_plane.contracts.candidate import CandidateRequest
from control_plane.contracts.planning import PlanningRequest, fallback_initial_plans
from substrate.base import InvocationResult
from substrate.codex import _codex_command, _prepare_codex_home
from substrate.runner import SessionRunner
from control_plane.memory.skillbook import ExperiencePublisher, SkillbookConfig
from control_plane.tools.mcp import (
    EXPERIENCE_MCP_TOOL,
    EXPERIENCE_MCP_TOOLS,
    EXPERIENCE_SOURCE_MCP_TOOL,
)


ROOT = Path(__file__).resolve().parents[3]


class ExperienceRoleWiringTests(unittest.TestCase):
    def test_assembly_merges_programmer_mcp_and_planner_receives_active_recall(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = load_config(ROOT / 'control_plane/config/experiment.json.example')
            config['controller'] = {'kind': 'mcts'}
            config['conditions']['full'].update(auto_profile=False, track_performance=False)
            config['agent']['codex_home'] = str(root / 'empty-home')
            memory_root = root / 'shared-memory'
            memory_root.mkdir()
            settings = SkillbookConfig.parse({
                'memory_root': str(memory_root), 'recall_max_chars': 4321})
            config['memory'] = {'backend': 'skillbook', 'skillbook': settings.to_dict()}
            config_path = root / 'config.json'
            config_path.write_text(json.dumps(config))
            task = SimpleNamespace(name='Matmul', slug='matmul', level='L1', function_name='matmul')
            catalog = SimpleNamespace(get=lambda _: task, lock_path=root / 'lock.json')
            profile = SimpleNamespace(hardware='910b2', docker_image='fixture',
                                      lock_path=catalog.lock_path, expected_operators=1)
            run = root / 'run'

            def prepare(_profile, _catalog, _name, workspace, **_kwargs):
                (workspace / 'task').mkdir(parents=True, exist_ok=True)
                (workspace / 'task/cases.yaml').write_text('cases: [{case_id: 1}]\n')

            captured = []

            class Backend:
                def invoke(self, request):
                    captured.append(request)
                    return InvocationResult('completed', 'fixture', 0, False,
                        final_message=json.dumps({'families': [fallback_initial_plans(1)[0].to_dict()]}))

            with patch.object(assembly, 'prepare_task_workspace', side_effect=prepare), \
                 patch.object(ExperiencePublisher, 'recall_payload') as automatic_recall:
                services = assembly.assemble_services(
                    resolved_config=ResolvedConfig.resolve(config, 'full', 0), run_dir=run,
                    operator=task.name, catalog=catalog, profile=profile, task=task,
                    config_path=config_path, profile_path=config_path, skillbook=settings)
                planner = services.planning_service
                planner.runner = SessionRunner(Backend())
                planner.plan(PlanningRequest(phase='initial', task_name=task.name,
                    max_families=1, available_plans=1, task_material_dir=services.task_material_dir))
                automatic_recall.assert_not_called()

            self.assertEqual(planner.llm_calls, 1)
            self.assertEqual(captured[0].role, 'planner')
            self.assertEqual(captured[0].tool_policy, ['Read', 'Glob', 'Grep', *EXPERIENCE_MCP_TOOLS])
            planner_mcp = json.loads(captured[0].mcp_servers.read_text())
            self.assertEqual(set(planner_mcp['mcpServers']), {'experience'})
            self.assertEqual(planner_mcp['mcpServers']['experience']['enabled_tools'], ['recall_experience', 'read_experience_source'])
            self.assertIn('your own capability query', captured[0].prompt)

            workspace = run / 'workspaces/candidate-0001'
            (workspace / 'task').mkdir(parents=True)
            (workspace / 'task/cases.yaml').write_text('cases: [{case_id: 1}]\n')
            registry = run / 'query_registries' / f'{workspace.name}.json'
            registry.parent.mkdir()
            registry.write_text('{}')
            request = CandidateRequest('initial', 'node-000000', '')
            programmer = services.candidate_service
            candidate_mcp = programmer.mcp_config_factory(workspace, request)
            payload = json.loads(candidate_mcp.read_text())
            self.assertEqual(set(payload['mcpServers']), {'experience', 'cannbench_feedback'})
            self.assertIn(EXPERIENCE_MCP_TOOL, programmer.tool_policy_factory(request))
            self.assertIn('compile_check', payload['mcpServers']['cannbench_feedback']['enabled_tools'])
            # Separate role/workspace journals prevent one role from resetting
            # or consuming another role's two-call allowance.
            args = payload['mcpServers']['experience']['args']
            trusted = json.loads(Path(args[args.index('--settings') + 1]).read_text())
            self.assertEqual(trusted['role'], 'programmer')
            self.assertEqual(trusted['budget_chars'], 4321)
            self.assertEqual(trusted['max_recall_calls'], 4)
            self.assertEqual(trusted['max_source_calls'], 4)
            self.assertEqual(trusted['state_path'], str((run / 'recall_sessions/programmer__candidate-0001.json').resolve()))

            # Real Codex configuration generation includes only the scoped
            # server for planner. Without the external isolation launcher,
            # the CLI itself retains the read-only role policy.
            (root / 'empty-home').mkdir()
            home = _prepare_codex_home(config, captured[0].mcp_servers)
            import tomllib
            native = tomllib.loads((home / 'config.toml').read_text())
            self.assertEqual(set(native['mcp_servers']), {'experience'})
            self.assertEqual(native['mcp_servers']['experience']['enabled_tools'], ['recall_experience', 'read_experience_source'])
            config['experiment'].pop('isolation_launcher', None)
            command = _codex_command(config, '/bin/codex', captured[0].workspace / 'submission', role='planner')
            self.assertEqual(command[command.index('--sandbox') + 1], 'read-only')

    def test_zero_source_calls_disables_read_experience_source_tool(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = load_config(ROOT / 'control_plane/config/experiment.json.example')
            config['controller'] = {'kind': 'mcts'}
            config['conditions']['full'].update(auto_profile=False, track_performance=False)
            config['agent']['codex_home'] = str(root / 'empty-home')
            memory_root = root / 'shared-memory'
            memory_root.mkdir()
            settings = SkillbookConfig.parse({
                'memory_root': str(memory_root),
                'max_source_calls': 0,
            })
            config['memory'] = {'backend': 'skillbook', 'skillbook': settings.to_dict()}
            config_path = root / 'config.json'
            config_path.write_text(json.dumps(config))
            task = SimpleNamespace(name='Matmul', slug='matmul', level='L1', function_name='matmul')
            catalog = SimpleNamespace(get=lambda _: task, lock_path=root / 'lock.json')
            profile = SimpleNamespace(hardware='910b2', docker_image='fixture',
                                      lock_path=catalog.lock_path, expected_operators=1)
            run = root / 'run'

            def prepare(_profile, _catalog, _name, workspace, **_kwargs):
                (workspace / 'task').mkdir(parents=True, exist_ok=True)
                (workspace / 'task/cases.yaml').write_text('cases: [{case_id: 1}]\n')

            captured = []

            class Backend:
                def invoke(self, request):
                    captured.append(request)
                    return InvocationResult('completed', 'fixture', 0, False,
                        final_message=json.dumps({'families': [fallback_initial_plans(1)[0].to_dict()]}))

            with patch.object(assembly, 'prepare_task_workspace', side_effect=prepare):
                services = assembly.assemble_services(
                    resolved_config=ResolvedConfig.resolve(config, 'full', 0), run_dir=run,
                    operator=task.name, catalog=catalog, profile=profile, task=task,
                    config_path=config_path, profile_path=config_path, skillbook=settings)
                planner = services.planning_service
                planner.runner = SessionRunner(Backend())
                planner.plan(PlanningRequest(phase='initial', task_name=task.name,
                    max_families=1, available_plans=1, task_material_dir=services.task_material_dir))

            self.assertNotIn(EXPERIENCE_SOURCE_MCP_TOOL, captured[0].tool_policy)
            self.assertIn(EXPERIENCE_MCP_TOOL, captured[0].tool_policy)
            planner_mcp = json.loads(captured[0].mcp_servers.read_text())
            self.assertEqual(planner_mcp['mcpServers']['experience']['enabled_tools'], ['recall_experience'])

            workspace = run / 'workspaces/candidate-0001'
            (workspace / 'task').mkdir(parents=True)
            (workspace / 'task/cases.yaml').write_text('cases: [{case_id: 1}]\n')
            registry = run / 'query_registries' / f'{workspace.name}.json'
            registry.parent.mkdir()
            registry.write_text('{}')
            request = CandidateRequest('initial', 'node-000000', '')
            programmer = services.candidate_service
            self.assertNotIn(EXPERIENCE_SOURCE_MCP_TOOL, programmer.tool_policy_factory(request))
            cand_mcp = json.loads(programmer.mcp_config_factory(workspace, request).read_text())
            self.assertEqual(cand_mcp['mcpServers']['experience']['enabled_tools'], ['recall_experience'])


if __name__ == '__main__':
    unittest.main()
