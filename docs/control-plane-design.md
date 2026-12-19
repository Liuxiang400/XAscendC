# Control plane 设计

本文描述当前实现的分层、职责与依赖方向。运行流程见
[architecture.md](architecture.md)，规划细节见 [planning.md](planning.md)。

## 1. 分层

```
cli.py / application.py
        │
        └── controllers/run_mcts_session.py          (MCTS only)
                     │
                     ▼
                assembly.py ──► MctsController
                     │
                     ▼
        services/ planning / candidate / evaluation /
                  diagnostics / memory
                     │
        ┌────────────┼─────────────┐
        ▼            ▼             ▼
    context/      substrate/    adapters/
 builder,     SessionRunner,  CannBench profile /
 workspace,   backends        workspace / evidence
 prompts
        │
        ▼
  persistence/ + memory/
```

依赖方向只向下：controller 不直接创建 backend、evaluator 或候选工作区；
service 不回调 controller；adapter 不拥有搜索状态。

## 2. 入口与装配

| 模块 | 职责 |
|---|---|
| `cli.py` | 参数解析、`check-config`、统一入口 |
| `application.py` | run identity、选择 controller、写 run 摘要；run lifecycle lease 由 controller 持有 |
| `assembly.py` | MCTS 唯一生产装配点：backend、role、service、workspace、memory、profile collector、evaluator；返回 `RunServices` |
| `controllers/run_mcts_session.py` | MCTS 会话外壳：配置加载、机制协议校验、调用 assembly、运行 controller、恢复最佳候选、打包与结果 JSON |
| `controllers/run_cannbench_session.py` | 批量脚本使用的单会话 CLI 入口，进入唯一的 CannBench MCTS 控制流程 |

`RunServices` 只保存一次运行真正被消费的对象。controller 直接消费
`planning_service`、`candidate_service`、`evaluation_service`、
`diagnostic_service`、`memory_service`，不保存重复别名。

## 3. 控制流程

- **MCTS**：`controllers/mcts/controller.py` 是搜索状态的唯一所有者
  （树、游标、reward、预算、best、终止）。选择/扩展/回传/裁剪规则分别在
  `selection.py`、`widening.py`、`reward.py`、`pruning.py`、`termination.py`；
  计划管理、候选反馈/记忆、报告映射分别在 `planning.py`、`feedback.py`、
  `report.py`。checkpoint 与事件重放由 `persistence/controller_resume.py` 负责。
Linear controller 已删除；MCTS 是 CannBench 唯一控制器。预算、阶段与正式
评测事务由 `control_plane/run_budget.py` 统一持有。

## 4. 公共服务

| service | 拥有的副作用 | 不负责 |
|---|---|---|
| `PlanningService` | planner workspace 材料、prompt、`SessionRunner` 调用、plan 解析、调用计数 | fallback 决策、plan ID、controller 预算 |
| `CandidateService` | 候选 workspace、prompt、单轮 backend 会话、超时抢救、源码 CAS、交付元数据 | 正式评测、reward、节点创建 |
| `EvaluationService` | 解包不可变提交、正式 evaluator、raw verdict、parent comparison、history、compile excerpt | 判定搜索下一步 |
| `DiagnosticService` | profile 采集、缓存状态、run/planning 预算路径 | 修改候选或奖励 |
| `MemoryService` | in-run Search Memory、跨运行 recall、memory agent、经验发布 | 决定搜索分支 |

正式评测是唯一正确性/性能权威；agent 自述、smoke、probe、profile 都不能
替代它。

## 5. Context、harness 与 adapter

- `context/builder.py`：把 prompt、workspace、工具、环境、trace 路径组装成
  `AgentSessionContext`。
- `context/workspace.py`：通用 workspace 布局、planner 材料、submission
  tar 打包/解包、只读证据说明（evidence contract）复制与哈希。
- `context/candidate_prompts.py`、`context/planner_prompts.py`：按角色渲染 prompt 与 feedback。
- `substrate/runner.py`：`SessionRunner` 执行一次 `AgentSessionRequest`；
  `substrate/registry.py` 按角色解析 backend。
- `substrate/agent.py`：一次性的 CLI 会话适配器（版本检查、settings/hooks、
  聚合 metrics）；CannBench MCTS 使用 `SessionRunner`。
- `substrate/` 是顶层执行底座，不导入 `control_plane`、`cannbench_adapter`
  或 `kernelbench_eval`。
- `adapters/cannbench_workspace.py`：CannBench 候选材料与查询/反馈工件。
- `adapters/cannbench_profile.py`：CannBench profile 采集实现。
- `adapters/cannbench_evidence.py`：raw evaluator verdict → 共享证据契约。

## 6. 状态与持久化

| 状态 | 所有者 |
|---|---|
| 搜索树、游标、plan 分配、reward、终止 | `MctsController` |
| 正式评测证据、parent comparison、history | `EvaluationService` 写入 run 目录；controller 只消费结果 |
| profile 预算与缓存 | `DiagnosticService` / CannBench collector |
| plan 注册与分配 | `MctsController`；`PlanningService` 不分配 plan ID |
| 源码归档 | `RunStore.sources`（同时也是 `CandidateService.source_store`） |
| 事件、checkpoint、run meta | `persistence/` |
| 跨运行经验 | `memory/skillbook.py`、Skillbook publisher 与授权源码读取 |

checkpoint 只保存搜索恢复所需状态；事件追加与原子 checkpoint 的顺序由
`MctsController._emit` 保证。

## 7. 已知限制

- Linux/NPU/真实 LLM/Skillbook 的端到端行为需要在目标环境验证；本地测试只证明
  Python 层契约与 device-free 流程。
- Kernel-bench 保留独立 controller/evaluator；共享执行底座和预算语义不代表
  两个评测栈可以互换，也不代表所有运行环境组合均已验证。
- agent 隔离、网络边界和模型行为不由 control plane 的单元测试证明。
