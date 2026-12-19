# Artifacts and exit codes

```text
artifacts/configs/                                     machine-specific run configs (kept out of git)
artifacts/cannbench/batch_logs/, traces/, workspaces/ historical linear batch/session
                                                       state; no longer produced
artifacts/mcts/<condition>/<slug>/<run_id>/           MCTS provenance:
  controller.log, run.json, events.jsonl, result.json,
  task_workspace/                 task material and restored final submission
  packages/<slug>.zip             packaged operator
  interactive_profiles/           controller-collected profile reports and cache
  initial_plans.json,             initial architecture plans (source=planner|fallback)
  planning/<parent_node_id>.json  optimization planning batch: plans, parent source hash,
                                  profile status/path, planner error/fallback flag
  planning_workspaces/<phase>-<nnnn>/  planner call workspaces:
                                  task/, submission/, reports/formal_result.json,
                                  profile.json, history.json, planning_request.json,
                                  settings.json, mcp.json (empty), traces/
  profile_budget.json,            persisted run-level profile collection budget
  profile_planning_budgets/<node>.json  persisted per-planning collection budgets
  diagnostics/<source-prefix>/    staged parent source snapshot for one collection
  memory_identity.json           persistent identity for memory/source provenance
  probe_budget.json, mechanism_protocol.json
  mechanism_ledger.json           (when mechanism_ledger_enabled)
  checkpoints/, evaluations/, sources/, query_registries/, sessions/, trials/,
  mcp_configs/,
  workspaces/candidate-*/  (submission + backend traces),
  workspaces/codex_home/   (per-session CODEX_HOME, MCP state, rollouts),
  performance_history/     (when track_performance is on)
```

MCTS paths above are relative to `--run-dir` when supplied. MCTS no longer
writes condition/operator-wide result or package aliases; concurrent runs
of the same operator need distinct run directories. MCTS is the only active
CannBench controller.
Profiler output paths do not determine device-lock paths. Automatic profiles,
formal evaluation, smoke and probes share the checkout's per-device lock under
`artifacts/cannbench/locks/`, even when run outputs live outside the checkout.

The run-level result JSON additionally records the unified-planner budget/state
keys: `planner_calls`, `profile_collections`, `initial_plans`,
`planning_batches` (per parent: assigned `plan_id`s, fallback flag, planner
error and profile status/path), `planner_backend` and
`optimization_workflow: "unified_planner_with_controller_profile_collection"`.
`mcts_report.llm_sessions_used` includes planner calls.

Session exit codes: 0 pass, 2 fail, 75 infrastructure failure.
