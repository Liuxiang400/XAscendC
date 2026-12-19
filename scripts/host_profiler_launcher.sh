#!/usr/bin/env bash
# Host runtime for the pinned non-scoring CannBench diagnostic profiler.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CANN_BENCH_REPO="${ASCEND_EXP_CANN_BENCH_REPO:-$(dirname "${PROJECT_ROOT}")/cann-bench}"
PROFILER_PYTHON="${ASCEND_EXP_PROFILER_PYTHON:-${ASCEND_EXP_EVAL_PYTHON:-python3}}"
if [[ "${ASCEND_EXP_ISOLATED_RUNTIME:-0}" == "1" ]]; then
    PROFILER_PYTHON="${ASCEND_EXP_EVAL_PYTHON:?isolated profiler requires its private Python layer}"
fi

if [[ "${PROFILER_PYTHON}" == */* ]]; then
    PYTHON_BIN="${PROFILER_PYTHON}"
else
    PYTHON_BIN="$(command -v "${PROFILER_PYTHON}" || true)"
fi
if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
    echo "[host-profiler] profiler python not found: ${PROFILER_PYTHON}" >&2
    exit 127
fi
if [[ ! -d "${CANN_BENCH_REPO}/src/kernel_eval" ]]; then
    echo "[host-profiler] cann-bench checkout not found: ${CANN_BENCH_REPO}" >&2
    exit 127
fi

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    set +u
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    set -u
fi
export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64:${LD_LIBRARY_PATH:-}"
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
if [[ "${ASCEND_EXP_ISOLATED_RUNTIME:-0}" == "1" ]]; then
    export PYTHONPATH="${CANN_BENCH_REPO}/src"
else
    export PYTHONPATH="${CANN_BENCH_REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"
fi

if [[ "${1:-}" == "--probe" ]]; then
    command -v msprof >/dev/null
    "${PYTHON_BIN}" -c 'import torch, torch_npu; assert torch.npu.is_available()'
    exec "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/host_profiler_entry.py" --help
fi

exec "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/host_profiler_entry.py" "$@"
