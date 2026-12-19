# Experience 源码与知识交付

当前契约：先检索有界摘要，再按需读取源码。历史 `source_excerpt` 字段保留，但实际源码读取只使用可信 CAS 归档，不回退到笔记中的代码。

## 检索与知识

候选摘要保留同 compute pattern、同硬件限制；一般知识与 source-bound capability 线索可跨 pattern，仍要求同硬件。知识卡必须在 frontmatter 给出 `hardware` 和 1–4 条 `source_records`，指向 `digest/procedure/experiences/<operator>/<run>/node-*.md`。读取时复核整篇知识卡及每条来源的硬件、run/operator/candidate 身份。无硬件或来源不完整的旧笔记不会被默认为当前硬件。

ReMe 的相关性排序优先，实际 shape/dtype/attrs 匹配用于同相关性时的次级比较；历史父子奖励和 effect 标签不再参与召回排序。保留父子链、正式结果和历史改善比作为证据；不再生成独立 KOPE 图、传播递归奖励或为此重写祖先笔记，旧图原样保留。指定记录 ID 可直接检索；同一 run/task/hardware/source 的 partial 与 posthoc 关联去重，默认显示完整测量，保留预算外标记；明确指定旧记录时返回原记录。

知识通道独立执行并保留字符和时间预算；候选为空或查询失败不阻断知识检索。知识既包括正向经验也包括失败边界；候选 capability 仅为未验证的机制线索，不能冒充经过整理和验证的一般规律。

## 源码身份与完整性

`read_experience_source(record_id, paths?)` 仅接受本会话已召回且完整解析的来源。授权记录和调用计数保存在 workspace 外的 controller journal；模型不能指定任意 run 路径或归档摘要。reader 根据 run_id/source_ref 在当前 run 或显式授权的 donor runs 中定位唯一归档，并拒绝路径逃逸、符号链接、身份冲突和哈希错误。

省略 `paths` 返回归档全部文件；`paths=[]` 仅返回验证后的文件清单，计入一次调用；非空 `paths` 只接受精确成员路径，不接受路径片段或任意文件系统路径。两种方式均验证完整归档 SHA256，返回完整文件 manifest、每文件字节数和 SHA256。部分选择记录 `selected_paths`，明确 `complete=false`，需继续检查 host/kernel/launch/build 依赖。完整性仅覆盖归档成员，不包括外部 SDK/runtime。

归档必须为 controller plain tar，最大 4 MiB，成员为合法 UTF-8 文本。每次返回源码正文最多 128,000 字符。缺档、哈希不符、非法成员或超限均显式失败；不会把残缺代码、旧笔记片段当完整源码。

## 预算与追溯

每个角色会话最多两次摘要召回，共享 `recall_max_chars` 硬字符预算。候选数量受 `recall_top_k` 限制；知识使用 `curated_top_k` 与 `curated_max_chars` 的独立预留份额。首个结果不再强制携带全文越过预算。

每个会话另外最多两次源码调用；失败或中断也计数。已交付过的文件选择返回首次结果引用，不重放正文；部分读取后仍可请求完整归档。源码调用不占知识摘要预算，但其调用次数、正文长度和完整性均单独记录。

摘要投影为 `task/reme_recall_calls/<index>.json` 及最新 `task/reme_recall.json`；源码投影为 `task/reme_source_calls/<index>.json`。可信 session journal 保存请求、来源身份、结果、文本哈希和预算使用量。源码授权的原始记录不直接暴露给模型。部署后新实验需记录实际策略/工具内容身份；不改写旧 prompt、trace、checkpoint 或正式结果。

## 验证范围

回归检查包括同硬件门禁、知识独立可达、来源错配拒绝、奖励扰动不改变相关性排序、同源码测量去重、摘要预算、归档哈希、按文件/完整读取、重复读取及重启后计数。真实 stdio MCP 入口检查角色权限、结果投影和实际工具返回；Linux 同一用例覆盖隔离 broker 路径。原生 ReMe 实跑另验证服务搜索和 load，而不是只使用 HTTP fixture。

以上对应 INV-01/02/04/05/06 与 ENG-04/09。检索行为通过不代表模型采用经验，也不代表算子性能改善；后者需要独立、冻结条件的新实验。
