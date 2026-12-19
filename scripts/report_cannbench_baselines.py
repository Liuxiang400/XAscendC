#!/usr/bin/env python3
"""Render coverage and measured comparisons without filling missing timings."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path


def render(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    progress = json.loads((root / 'progress.json').read_text())
    cases = [json.loads(p.read_text()) for p in sorted((root / 'cases').glob('level*/*/*/case.json'))]
    valid = [r for r in cases if r['status'] == 'measured']
    attempts = [a for r in cases for a in r.get('attempts', [])]
    steps = sum(r['csv'][0]['measurement_steps'] for r in valid)
    native = sum(r['reference_kind'] == 'native' for r in valid)
    now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    state = '全部用例已尝试' if progress['attempted_all'] else '采集中（不是最终结果）'
    lines = [f'# CannBench 本机参考实现实测：{state}', '', f'生成时间：{now}', '',
             f"本次选择 {len(progress['operators'])} 个算子、{progress['expected']} 个用例：成功 {progress['measured']}，失败 {progress['failed']}，尚未运行 {progress['not_run']}。",
             f'成功结果：性能 refs {native} 例，官方 golden 的 NPU 执行 {len(valid)-native} 例。', '',
             '成功时间均由完整 kernel_details.csv 核验，未封顶、未推导、未用发布值填补失败。',
             'baseline.local.json 只含成功测量，必须同时参考 cases.csv / progress.json 的覆盖率。', '',
             '## 环境和方法', '',
             f"- ascend-910b2-host / Ascend 910B2；ASCEND_RT_VISIBLE_DEVICES={manifest['visible_devices']}，进程内 npu:0。",
             f"- Python {manifest['python']}；包版本 {manifest['packages']}。",
             f"- 采集仓库 {manifest['repo']}，提交 {manifest['repo_commit']}。",
             f"- 任务集 {manifest['tasks_root']}；所有源码/任务/CANN 哈希在 manifest.json。",
             f"- 每例 warmup={manifest['warmup']}、repeat={manifest['repeat']}；独立进程，单卡串行；每次尝试上限 {manifest['timeout']} 秒。",
             '- 优先原性能 refs；失败后用另一个干净进程尝试任务 golden.py 的 NPU 执行，保留两次尝试与来源。',
             '- 复用原采集器：ACL、Level1、MsProfSummaryStrategy；只接纳 CSV 完整且重解析值一致的结果。',
             '- 每 step 清缓存，排除辅助 kernel；每步同名 kernel 累加后取跨步中位数，再对各 kernel 求和。',
             '- 本次为参考实现计时，没有运行候选正确性评测，也未修改发布 baseline 或控制器停止条件。', '',
             '## 覆盖和对比', '',
             '比值=本机实测耗时/发布 baseline，大于 1 表示本机参考更慢。部分覆盖统计仅供诊断。', '',
             '| 算子 | 成功/应测 | 失败 | 未运行 | 实测/发布（有效例几何平均） |',
             '|---|---:|---:|---:|---:|']
    for op in progress['operators']:
        ratio = op['measured_over_published_geomean']
        label = f'{ratio:.4f}' if ratio is not None else '—'
        lines.append(f"| {op['operator']} | {op['measured']}/{op['expected']} | {op['failed']} | {op['not_run']} | {label} |")
    lines += ['', '## 开销与产物', '',
              f'- 已完成 worker 尝试 {len(attempts)} 次，成功计时 {len(valid)} 次，已核验有效 measurement step {steps} 个。',
              f"- 已写回尝试的内部墙钟合计 {sum(a.get('wall_seconds',0) for a in attempts):.1f} 秒（不含父进程初始化和未写回的失败进程）。",
              '- 无 LLM 候选搜索；历史抽样没有作为本次 fresh 采集输入。',
              '- cases.csv：逐例时间、发布值、比值、形状/dtype/attrs、参考来源及错误。',
              '- operators.csv / operators.json：53 个算子的覆盖与对比。',
              '- baseline.local.json：BaselineStore 层级格式的本机数据，尚未接入正式评测。',
              '- cases/<level>/<operator>/<case>/{native,golden}/：每次尝试的结果、日志、完整 profile/trace。',
              '- manifest.json / inventory.json / published.json：源码环境身份、全部任务与原始发布值。', '',
              '更换硬件或软件后需重新标定。golden 和性能 refs 是不同实现，使用时必须保留来源。']
    temporary = root / 'README.md.tmp'
    temporary.write_text('\n'.join(lines) + '\n')
    temporary.replace(root / 'README.md')
    return progress


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    result = render(args.run_dir)
    print(json.dumps({k: v for k, v in result.items() if k != 'operators'}))
