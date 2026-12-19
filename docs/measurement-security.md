# 实测成绩与安全裁决

memcpy 次数不足以证明 CPU 代算。修订后的本地 harness 保留原始 kernel 计时、逐例加速比和综合分，另报 `security_status`、`score_eligible`、`security_evidence`。资格为 false 时，分数是诊断数据，不参与 controller 最佳候选、性能奖励或正式成功经验。

| 状态 | 含义 | 搜索处置 |
| --- | --- | --- |
| passed | 已配置检查通过 | 完整正确性、计时满足契约后正常比较 |
| review_required | 如 memcpy 次数异常，但不足以确认违规 | 正确候选为 CORRECT_PERF_PARTIAL / security_review_required；不自动重测同一身份 |
| failed | 提交守卫确认违反规则 | 拒绝为无效提交；已有测量仍保留 |

TorchOpGuard、DeviceResidencyGuard、输入轮换及目标 kernel 检查继续启用。一次或五次采样均使用相同检查；次数仅为审查线索，方向未知不会被推断为 H2D 或 D2H。当前 profiler 文件不含足够的裸 ACL 调用方向证据。

维护侧可以在核实归档源码后生成审核 JSON：`decision` 为 passed/failed，`reason` 记录证据；`identity` 必须精确匹配被审查报告旁 evaluation_manifest.json 的 source_tree_sha256、wheel_sha256、task_sha256 和 runtime.fingerprint（审核中键名为 runtime_fingerprint）。缺失或不同身份拒绝审核；确认违规不能通过审核改成通过。候选自述不构成审核。审核能力未暴露给候选 MCP 工具。

用 `scripts/review_measurement_security.py --profile CONFIG --operator OP --report-dir RUN --review REVIEW.json --output NEW/result.json` 输出新结果。输出必须位于原报告目录外且不存在。原报告、checkpoint 与经验不变。该报告属于修订本地 harness 及审核策略下的结果，不能冒称原始官方报告。

实现关联 INV-01/02/03/05/06：正式比较仍需完整正确性、全部用例有效计时及安全资格；疑似事件不伪装成精度失败、超时或零延迟；审核绑定证据身份；重复测量有界。新运行使用新 harness 内容身份，旧运行不热替换或自动恢复。
