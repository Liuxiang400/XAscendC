#!/usr/bin/env bash
# Shared host environment for official eval, smoke and performance probes.
# Source this file; platform setup belongs here, not in generated kernels.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CANN_BENCH_REPO="${ASCEND_EXP_CANN_BENCH_REPO:-$(dirname "${PROJECT_ROOT}")/cann-bench}"
EVAL_PYTHON="${ASCEND_EXP_EVAL_PYTHON:-python3}"
EVAL_PYTHON_BIN="$(command -v "${EVAL_PYTHON}" || true)"
if [[ -z "${EVAL_PYTHON_BIN}" || ! -x "${EVAL_PYTHON_BIN}" ]]; then
    echo "[host-runtime] evaluation Python unavailable: ${EVAL_PYTHON}" >&2
    return 127
fi
if [[ ! -d "${CANN_BENCH_REPO}/src/kernel_eval" ]]; then
    echo "[host-runtime] cann-bench unavailable: ${CANN_BENCH_REPO}" >&2
    return 127
fi
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    set +u
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    set -u
fi
export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64"
export PATH="$(dirname "${EVAL_PYTHON_BIN}"):${PATH}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
if [[ "${ASCEND_EXP_ISOLATED_RUNTIME:-0}" == "1" ]]; then
    export PYTHONPATH="${CANN_BENCH_REPO}/src"
else
    export PYTHONPATH="${CANN_BENCH_REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"
fi
PYTHON_BIN="${EVAL_PYTHON_BIN}"
