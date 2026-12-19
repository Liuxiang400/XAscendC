# 本机参考实现 baseline 采集

`collect_cannbench_baselines.py` 对锁定的 53 个官方算子、1060 个用例重新计时，输出未封顶的本机参考时间；不改官方 metadata、controller 奖励或停止条件。结果只适用于 manifest 记录的设备环境、源码和任务身份（INV-02、INV-06）。

## Use the published local reference snapshot

仓库中的 [`cannbench_local_ref/`](../cannbench_local_ref/README.md) 是 ascend-910b2-host / Ascend 910B2
上的合并参考数据，CANN 8.3.RC2、torch/torch_npu 2.10.0；精确身份及混合版本以
`provenance.json` 和 `manifests/<sha256>.json` 为准。它覆盖 53 个算子、1060 例：
1047 例有效计时，13 例失败或不可测，`attempted_all=true`、`all_measured=false`。

| 文件 | 用法 |
| --- | --- |
| `baseline.local.json` | `level/op/case_id/baseline_perf_us`，单位微秒，只含有效计时；顶层 `_metadata` 记录采集环境 |
| `cases.csv` | 全部用例的状态、实测值、官方预存值、比值、输入、错误和逐例来源 |
| `operators.csv` / `operators.json` | 算子覆盖率和有效例 `measured_over_published` 的几何平均 |
| `progress.json` | 应测、已尝试、成功、失败、未运行数量；不得把失败当零耗时 |
| `reference-checks.json` | 仅 60 例修复补测的额外参考检查；其余记录未因此获得正确性证明 |
| `provenance.json` / `manifests/` | 三批采集的来源、manifest 哈希和精确版本；完整 profile/日志仍在源机器目录 |

从项目根目录读取一例（仅需 Python 标准库）：

```sh
python3 - <<'PY'
import json
from pathlib import Path

data = json.loads(Path("cannbench_local_ref/baseline.local.json").read_text())
case = data.get("level2", {}).get("cummin", {}).get("1")
print(case["baseline_perf_us"] if case else "missing measurement")
PY
```

`measured_over_published = 本机参考耗时 / 官方预存参考耗时`，大于 1 表示本次参考更慢；
它不是候选加速比。分析候选时，如另算 `本机参考耗时 / 候选耗时`，必须另行命名并核对
设备、用例、精度和采样方法，不能写成官方 speedup，也不能用另一台机器的数值声称配对比较。
当前 evaluator 没有自动载入这个目录的入口；不要通过改写官方 metadata 接入它。

GRU 6 例、LSTM 4 例和 StridedSlice 3 例仍无有效计时，具体 case ID 及原因见数据目录
README。新机器需用下面的采集流程生成独立输出目录；仓库快照不代表新环境已经验证。

## Collect a fresh reference

先确认目标卡空闲，在评测 Python/CANN 环境中执行：

```sh
export ASCEND_RT_VISIBLE_DEVICES=1  # 本次参考机上映射物理 NPU 7；其他环境需重新核对
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/collect_cannbench_baselines.py \
  --repo /absolute/path/to/cann-bench \
  --tasks-root /absolute/path/to/locked/tasks \
  --output /absolute/path/to/new-run --warmup 5 --repeat 20 --timeout 300
```

父进程只预加载 torch，不初始化 NPU；每次尝试 fork 独立进程，单卡串行，以避免 profiler session 相互污染。只支持 Linux。每个子进程建立自己的进程组，超时或 Python 中断时清理其后代（INV-05）。单次尝试超时上限默认 300 秒，最多尝试 native 和 golden 两种参考。

优先使用 cann-bench/scripts/baseline/refs 注册的性能参考。没有注册、返回 None、设备执行失败或计时无法核验时，在另一个干净进程内尝试该任务 golden.py 的 NPU 执行。golden 和性能 refs 的算法、精度路径可能不同，逐例保留 reference_kind、源码哈希及每次尝试；输出没有 NPU tensor 的实现不会接纳。

复用原 BaselineCollector 和性能统计方法，要求 kernel_details.csv 有指定数量的非空测量 step、无空字节，且原解析函数重算值与采集结果一致。失败和超时单独保存，不填零、不套用代理或官方发布 baseline（INV-03）。此流程仅做参考计时，不证明参考输出符合正式正确性要求。

同参数、同环境和源码身份下，使用相同命令及输出目录继续：已写回 case.json 的用例不重跑，未完成用例继续；身份变化会拒绝复用目录。每例原始 profile 写入该次尝试自己的目录，避免覆盖历史证据。`--op level1/gelu --cases 1,2` 可做真实小规模试跑；也可用 `--selection` 指定 JSON 格式的 `{op_path, case_id}` 列表。汇总的 expected 是本次选择的例数，manifest 同时记录完整目录为 53 算子、1060 例，不能把试跑当全量完成。

golden 调用按照 proto.inputs 名称绑定张量、再绑定属性，支持 GRU/LSTM 参数交错和重复 None 的可选张量；冲突值明确报错。golden 使用原始 dtype 输入，不接收原生 API 专用的 packed scale。`--verify-reference` 在计时外复用 CannBench 的 relative_error checker、默认阈值、CPU FP64 golden 和同精度 CPU 参考；记录逐输出精度指标。它不能代替完整正式 evaluator 的门禁；比对失败的尝试不发布性能数据。

产物：

- baseline.local.json：成功的本机未封顶实测数据，保留 level/op/case 层级；不自动接入 evaluator。
- cases.csv：全部 1060 例的状态、实测/发布值、比值、输入和错误。
- operators.csv / operators.json：53 个算子的覆盖、失败、待运行及有效例比值几何平均。
- progress.json：attempted_all 与 all_measured 分开，失败不会冒充全部实测成功。
- manifest.json / inventory.json / published.json：运行身份、完整用例清单、原始发布数据。
- cases/level*/op/case/{native,golden}/：独立日志、结果及完整 profile/trace。

随时生成可读报告：

```sh
python scripts/report_cannbench_baselines.py /absolute/path/to/run
```

相关检查：

```sh
python -m unittest tests.unit.cannbench.test_local_baseline_collection -v
ruff check --select F821 scripts/collect_cannbench_baselines.py scripts/report_cannbench_baselines.py tests/unit/cannbench/test_local_baseline_collection.py
```

单元检查只验证缺失状态、不封顶和超时清理。NPU 实跑以每次 run 的原始 CSV 和结果为依据（ENG-09），不能由这些单元检查替代。
