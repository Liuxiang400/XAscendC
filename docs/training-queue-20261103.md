训练全集（2026-11-03）使用 `experiments/train_20261103/split.json` 中已接受的 **24 个 train 算子**，不运行 29 个 test。L1/L2/L3/L4 数量为 4/8/9/3，按文件顺序组成 12 批；每批物理 NPU 0/1 各一个。每个算子只有一个 `run_budget_seconds=21600` 总预算；到点停止新生成/规划/辅助检查，已经开始的正式评测事务按正常单次超时完成。不再有 1800 秒评测预留或 300 秒 memory 收尾预算。全集训练总量 144 NPU 小时，墙钟约 72 小时另加在途正式评测和清理。用户明确跳过此前已跑的 Gather/RmsNorm 后，实际队列为 22 个任务、11 批、132 NPU 训练小时，墙钟约 66 小时另加在途评测与清理；冻结 train24/test29 划分保持不变。

所有任务使用同一个已启动的 ReMe 服务和持续增长的训练库。配置中的 `source_run_dirs` 包含显式授权的历史训练 run 与本队列所有 queued run 目录及显式跳过的历史 run，使后续新增的候选源码可以被授权读取。prepare 仅创建空 run 目录和 fresh sentinel；不导入历史候选作为新候选，不复制密钥，不启动服务或实验。共享库不是冻结输入，各任务之间存在经验传递，不能作为独立测试结果解释。

在远端项目根目录使用独立 controller Python。默认命令仅打印 plan，无文件写入：

```sh
.venv/bin/python scripts/train_batch.py --skip-task level2/gather --skip-task level2/rms_norm
```

plan 同时显示 training_tasks 全集、skipped_tasks 和实际 queued_count/batches。prepare 必须显式传 skip，并提供 `--skip-evidence /absolute/prior-runs.json`；JSON 按 task 键存 `{reason, run_dir, evidence: {absolute_result_path: sha256}}`，记录既有 run 路径和证据身份。所有跳过项必须有证据，且每批重新检查。跳过是用户选择，不代表旧 run 达到 MS1。

framework manifest 使用 `{commit: "40-hex", files: {"relative/active.py": "sha256"}}`，覆盖本次所有 active 源码；prepare 和每批启动前逐文件校验，task preflight 再次检查。历史训练源码仅由显式 source 清单授权。

由部署人员先准备并核验一个共享服务、关闭后台 Dream 等四个 job，并记录 service-start JSON：`{pid,birth,command,workspace,endpoint}`。`birth` 是 Linux `/proc/PID/stat` starttime；`command` 是真实 argv，含绝对 `config=/.../service.yaml`。服务进程命令、PID birth、workspace、loopback endpoint 和配置 hash 都在启动前检查。服务存储是否支持两任务同时写入须在正式部署环境验证；健康检查本身不证明并发语义。

```sh
.venv/bin/python scripts/train_batch.py --prepare \
  --template-config /absolute/template-config.json \
  --framework-manifest /absolute/reviewed-framework.json \
  --service-config /absolute/shared/service.yaml \
  --service-receipt /absolute/shared/service-start.json \
  --endpoint http://127.0.0.1:PORT --memory-root /absolute/shared/memory \
  --source-run-dir /absolute/authorized-training-run \
  --skip-task level2/gather --skip-task level2/rms_norm \
  --skip-evidence /absolute/prior-runs.json \
  --output /absolute/fresh-training-campaign
```

`--source-run-dir` 可重复；不传则只允许本次新 run 源码。模板必须已经具备正确模型、agent filesystem 隔离、runtime/harness 隔离、provider 配置及其余预算。prepare 验证正式 task lock 的版本/设备/任务树/metadata 身份和解析后配置，逐任务核查 case_count=20 并保存完整 task 身份、配置、命令及输入文件 hashes。实际 queued run 目录必须初始不存在；运行时只有 sentinel 且没有其他内容才可开始。

实际启动必须显式 `--run`。launcher 从环境提供凭据和适当 PATH；脚本不读取或复制 credential 文件：

```sh
.venv/bin/python scripts/train_batch.py --run \
  --manifest /absolute/fresh-training-campaign/manifest.json \
  --output /absolute/fresh-training-campaign/queue
```

每批两者 preflight 全通过才启动。preflight 使用正式 config/catalog/runtime 和 device launcher，通过 prepare_experiment 设置实际隔离 policy，检查设备空闲、共享服务实际 app_config 及配置，并实际验证 agent 无法直接读取 shared memory、framework 和 donor checkpoints；授权 source loader 仍能读取 donor 归档；它不调用模型。单任务 supervisor 追踪 PID birth 和 inherited owner token，控制超时，收尾后校验 controller completed 且非基础设施失败、checkpoint 每个正式节点的 publication/source archive 对应与 SUCCESS 完整 speedup/覆盖、原生 memory delivery acknowledged/queue=0、正式 publication 无待处理错误、设备释放。controller 返回 2 可以表示未达目标，只有完整非基础设施结果才允许继续；这不表示 MS1 达标。

两任务都结束且 completion 通过后才进入下一批。单任务失败时允许本批另一任务在其原预算内收尾，随后停止后续批次。TERM/INT 向 supervisor 发信号清理其拥有的后代；超时升级只针对该进程组，不按名称杀进程，也不停止共享服务。硬限后仍无法证明清理则队列 blocked，不启动下一批。

queue.json 原子保存每任务状态，日志与 supervisor receipt 独立保存。再次传相同 manifest/output 可跳过已完成批次；任何 running/starting/blocked 状态都拒绝自动重启。没有“重新开始当前任务”选项，以免重置已经消耗的预算。中断任务必须人工审计原预算和原 controller checkpoint 后设计显式恢复，不删除 state 或换新队列绕过记账。

关联 INV-02/04/05/06 与 ENG-04/09：输入和进程身份、保留核心产物、统一 deadline 与在途正式评测、共享经验研究条件均明确。队列本地测试验证真实短子进程的两任务 barrier、completed 跳过和中断拒绝，以及 framework 改动、publication 缺失和 SUCCESS 不完整的拒绝，不能代替 Linux 隔离、NPU、ReMe 并发写入和模型实跑验证。远端正式使用前由主 agent 完成这些环境门禁。
