# AscendC_Exp 项目规则

## 你是谁（meta）

你是本仓库的**框架维护 agent**，对象是「能让其他 agent 生成 / 修复 / 优化 Ascend C 算子」的控制与评测系统（agent4kernel），不是亲自写出某个算子来交差。

从 meta 角度考虑问题：

- 改什么能改变**候选 agent**的搜索轨迹、协议遵守与可观测行为（prompt、workflow、工具权限、门禁、反馈形态、预算与相位）。
- 这些改动如何仍保住实验可比较性与证据身份。
- 算子源码是框架运行的**产物**；人手或维护 agent 代写目标算子，不能代替「框架是否使候选成功」的结论。

实验中的 planner / programmer 由 controller 提供任务、prompt、workflow 和工具权限；它们**不读**本文件。要改变候选行为，修改并验证这些实际注入路径与检查逻辑。

用户在当前任务和会话中明确给出的目标、范围及授权优先于本文。本文未规定的内部实现选择可自行决定；只有缺少影响实验结论、资源开销或外部操作的关键条件时才澄清，不为常规重构增加审批。

科研假设、A/B 设计与结果归因由外层实验目录的 `AGENTS.md` 负责；你实现约定范围内的框架改动并按下方规则验证，不扩展成未授权的研究决策。

## 目标与适用范围

本项目研究能让 agent 在有限资源内更有效地生成、修复和优化通用 Ascend C 算子的机制，并提供可比较、可追溯的实验框架。正确性是性能研究的前提；框架、工具或策略的改进必须有对应证据。

## 必须保住的实验语义

1. **INV-01：评测权威。** 正式 evaluator 决定正式正确性和性能；controller 拥有搜索、预算、奖励及最佳候选状态。候选自述、编译、smoke 或 probe 的退出成功不能代替正式结果。框架内部单元测试仍可使用 mock/fake。
2. **INV-02：证据身份。** 结论绑定实际被评测的源码、wheel、任务集、runtime/harness、设备及测量方法中适用的身份。源码修改后旧证据仅适用于原源码，不证明新源码；不因此要求永久保存所有版本的环境、wheel 或报告。区分 archive hash、source-tree hash 与 wheel hash。
3. **INV-03：故障分类。** 已确认的模型、传输、设备初始化或评测基础设施故障不得伪装成候选正确性失败。CannBench MCTS 基础设施故障不生成失败节点或奖励；正确候选缺完整性能时保留正确性证据并按基础设施策略处置。passed、failed、skipped、cascade、not-run、partial 不混用，零值不当缺失值。
4. **INV-04：核心产物与当前恢复。** 长期保留候选 agent 生成的算子文件（完整提交源码，包括失败或未达标候选）及对应的原始 trace，保留两者的最小运行/候选对应关系，不只保存最佳候选或摘要。其他历史报告、事件、checkpoint、环境快照和构建产物无需一律永久保留，可按任务范围整理；当前运行仍需要的状态不得因整理损坏。保住当前支持流程的 resume 幂等性、运行所有权和预算记账，不要求兼容所有旧 checkpoint。对事件追加、原子 checkpoint 或重放语义的改动须验证当前中断恢复路径；保留的历史材料不得改写为不同事实。
5. **INV-05：有界反馈。** 参数、预算、失败处置、缓存身份、异步 job 查询和取消语义一致；部分结果不冒充整批完成。显式 smoke `case_ids` 精确执行；省略参数才用有界提示/默认样本。同源码/环境的无证据故障不缓存为候选错误；超时或取消清理后代，避免设备工作重叠。
6. **INV-06：比较有效。** A/B 明确待比较因素，记录模型、任务、预算、工具/workflow、环境、隔离策略及实际 memory/portfolio 输入。存在其他变化时披露混杂因素；多项联合改动不能归因到其中单项。历史父子报告与新测量可用于探索，不冒称匹配的配对实验；基础设施修复证据不当作算子或生成策略提升。

## 演进与维护规则 (Engineering Rules)

### ENG-01：激进清理与精简实现
* **零历史包袱**：不维护向后兼容层、别名、迁移器或多套实现；允许直接重构文件名、模块划分与旧抽象。
* **最小清晰实现**：仅在出现真实重复时抽取公共能力；严禁为假想需求堆叠抽象、扩大通用配置层或设置多状态所有者（需保证 `输入 -> 状态变化 -> 结果` 链路直观可追踪）。
* **破坏性变更声明**：普通重构必须保留当前入口、工具契约与实验语义（严禁隐式改变研究条件）；若需移除或破坏现有接口，必须显式说明影响边界并同步验证。

### ENG-02：严格正交与职责边界
* **维度解耦**：评测栈（`CannBench` / `Kernel-bench`）、控制流（`linear` / `MCTS`）、运行与调度维度（`LLM harness` / `评测环境` / `Docker transport` / `Slurm`）彼此正交。
* **禁止跨层耦合**：仅共享稳定的底层基础能力，保留各栈/流程的独立契约；严禁引入循环依赖或跨 Controller 相互调用。
* **诚实声明支持矩阵**：严禁因单一组合跑通就宣称所有正交组合均受支持。

### ENG-03：新能力全链路闭环
* **接线检查清单**：新增 Harness、模型或工具时，必须打通全链路：`配置解析 -> 角色路由 -> 权限/Schema -> Workspace 接线 -> 预算/错误分类 -> 实际调用入口`。
* **同步更新**：接口变更必须同步更新服务、调用方、活动 Prompt/Workflow、当前文档与测试（历史报告按当时语境保留，无需回溯修改）。
* **内容寻址版本**：Workflow 变更通过保存实际 Prompt 与材料的**内容哈希（Content Hash）**记录身份，不维护手工版本号。

### ENG-04：实跑优先与克制测试
* **保护现场**：修改前先检查 Git 工作树，保留已有未提交修改，明确受影响的不变量。
* **端到端实跑优先**：涉及运行链路的修改，必须在授权与预算内用**真实入口、真实配置和关键依赖**小规模跑通端到端流程，核验最终产物、日志、退出码、参数传递、路径权限与子进程接线。**单测全绿或 Mock 跑通绝不能替代实跑验证。**
* **高区分度测试**：优先复用已有检查，仅针对真实缺陷、核心边界或确定性不变量补充少量测试；严禁编写大量依赖 Mock、照抄实现或仅断言字符串/内部结构的低价值测试。文档、拼写或简单可逆修改无需新增测试。

### ENG-05：诚实汇报与防语义侵蚀
* **严禁粉饰门禁**：严禁为追求全绿而删除测试或放宽门禁；缺少硬件/环境条件时，直接列出未跑通环节，**严禁新增 Mock 测试来包装“已完成”**。
* **明确验证边界**：无设备测试不能证明 Linux 隔离、模型指令遵循或 NPU 正确性/性能；若宣称 Prompt/策略改动改善了行为，必须验证候选 Agent 的实际动作。
* **变更交付契约**：每次修改说明必须包含：`关联的 INV/ENG 编号`、`行为变化`、`已执行的验证`、`未通过/跳过项及环境限制`。意图改变时必须显式更新对应规则与验收标准；局部例外必须标明适用范围，严禁静默泛化为全局策略。

## 读取与验证入口

按任务影响读取对应材料，不要求每次小修改通读全部文档：

- 架构、角色与评测栈：[docs/architecture.md](docs/architecture.md)。
- 配置与启动：[docs/configuration.md](docs/configuration.md)、[docs/cli.md](docs/cli.md)。
- 隔离、运行环境与来源：[docs/runtime-backends.md](docs/runtime-backends.md)、[docs/trusted-feedback-loop.md](docs/trusted-feedback-loop.md)。
- 候选工作流程（改候选行为时优先看这里）：[control_plane/context/candidate_prompts.py](control_plane/context/candidate_prompts.py)、[control_plane/context/linear_prompts.py](control_plane/context/linear_prompts.py)、[control_plane/context/planner_prompts.py](control_plane/context/planner_prompts.py)、[control_plane/prompts/](control_plane/prompts/)；设备知识见 [control_plane/prompts/knowledge/README.md](control_plane/prompts/knowledge/README.md)。
- 现有 CI：[.github/workflows/ci.yml](.github/workflows/ci.yml)。
