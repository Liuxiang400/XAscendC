# 修正参考实现后的合并 baseline

此目录随仓库提供，用于查看本机参考计时和逐例覆盖。使用入口、读取示例及重新采集步骤见
[本机参考 baseline 使用文档](../docs/local-baseline-collection.md#use-the-published-local-reference-snapshot)。

1060 例：取得有效计时 1047，仍失败/不可测 13。

本次重测 60 例，其中通过参考检查并取得计时 50 例。

GRU 已修正权重、层数、布局、偏置和初始状态；QuantMatmul 修正可选参数及 scale 打包；golden 按参数名绑定。
重测例在计时前使用 CannBench relative_error 默认阈值、CPU FP64 golden 和同精度 CPU 参考做检查；这不是候选完整正式评测。
重测失败也替换旧记录，避免保留原来配置错误但计时成功的数据。未重测的其余算子沿用原版本证据。

所有来源、版本在 provenance.json / 原始 manifest.json；逐例前后状态、来源和检查标记在 cases.csv。

## 剩余不完整算子

| 算子 | 成功/应测 | 失败 |
|---|---:|---:|
| level3/strided_slice | 17/20 | 3 |
| level4/gru | 14/20 | 6 |
| level4/lstm | 16/20 | 4 |

所有失败均未用零值或发布 baseline 填充。StridedSlice 的原三例没有取得设备 kernel 时间，仍保留为不可用测量。

## 本地数据入口

- `baseline.local.json`：ascend-910b2-host 上实测的参考耗时（微秒），仅包含成功计时；本目录不自动改变正式 evaluator 的基线配置。
- `cases.csv` / `progress.json`：完整 1060 例的成功、失败及覆盖情况。
- `operators.csv` / `operators.json`：53 个算子的汇总；`measured_over_published` 为实测耗时除以官方预存耗时，大于 1 表示实测更慢。
- `reference-checks.json`：本次 60 例补测的参考正确性检查记录；其他用例沿用原始测量。
- `provenance.json`：三批远端测量的目录与 manifest 哈希；对应清单已复制到 `manifests/<sha256>.json`。原始 profile 和逐例日志仍在清单列出的参考机目录。

环境：ascend-910b2-host / Ascend 910B2，CANN 8.3.RC2，torch / torch_npu 2.10.0；各批次精确源码、任务和环境身份以 manifest 为准。

剩余失败：StridedSlice 14、18、19；GRU 1、3、4、9、13、17；LSTM 8、13、19、20。GRU 遇到当前运行库的数据类型支持限制；LSTM 8、13 精度检查未通过，19、20 投影配置报 shape/tiling 错误。
