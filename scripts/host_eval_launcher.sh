#!/usr/bin/env bash
# Host-direct launcher for the cann-bench staged evaluation (no container runtime).
#
# Selected by `cannbench.runtime.backend = "host_staged_eval"`; the adapter
# invokes it through ASCEND_EXP_EVAL_LAUNCHER and expects the same artifacts a
# container launcher would leave behind: staged report JSONs under $REPORTS and
# the built submission wheel under $REPORTS/build/dist.
#
#   host_eval_launcher.sh <submission_dir> --staged --operator X --profiler-level Level2 [...]
#   host_eval_launcher.sh --compile <submission_dir>
#
# Environment:
#   ASCEND_EXP_EVAL_PYTHON       interpreter with torch>=2.3 + torch_npu (default: python3)
#   ASCEND_EXP_CANN_BENCH_REPO   cann-bench checkout (default: <project>/../cann-bench)
#   REPORTS                      report output directory (evaluation mode)
#   ASCEND_RT_VISIBLE_DEVICES    device index passed to the harness (default: 0)
set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/host_runtime_env.sh" || exit $?

if [[ "${1:-}" == "--check-imports" ]]; then
    exec timeout 120 "${EVAL_PYTHON_BIN}" -u -c 'print("[preflight] importing dependencies", flush=True); import kernel_eval, kernel_eval.staged_eval, pip, torch, torch_npu; print("[preflight] imports ready", flush=True)'
fi

# A known allocation/synchronization checks the runtime without executing a candidate.
if [[ "${1:-}" == "--preflight" ]]; then
    exec timeout 150 "${EVAL_PYTHON_BIN}" -u -c 'import json, signal; print("[preflight] importing dependencies", flush=True); import kernel_eval, kernel_eval.staged_eval, pip, torch, torch_npu; print("[preflight] initializing NPU (30s limit)", flush=True); signal.alarm(30); torch.npu.set_device(0); x=torch.empty(1, device="npu"); torch.npu.synchronize(); print(json.dumps({"status":"ready","torch":torch.__version__,"torch_npu":torch_npu.__version__}))'
fi

if [[ "${1:-}" == "--compile" || "${1:-}" == "--smoke" ]]; then
    SNAPSHOT="${2:?usage: host_eval_launcher.sh --compile <submission_dir>}"
    cd "${SNAPSHOT}"
    CHECK_SCRIPT="$3"
    OPERATOR="$4"
    exec "$EVAL_PYTHON_BIN" -u "$CHECK_SCRIPT" \
        --submission "$SNAPSHOT" --operator "$OPERATOR"
fi

# Check device initialization once before the harness can retry per case.
bash "${BASH_SOURCE[0]}" --preflight || exit 125

SUBMISSION="${1:?usage: host_eval_launcher.sh <submission_dir> [run_evaluation.sh args...]}"
SUBMISSION="$(cd "${SUBMISSION}" && pwd)" || exit 125
shift
REPORTS="${REPORTS:-${PWD}/reports}"
mkdir -p "${REPORTS}/build/dist"
REPORTS="$(cd "${REPORTS}" && pwd)" || exit 125
# Framework/parser relative paths must resolve inside this evaluation's reports.
cd "${REPORTS}" || exit 125

bash "${CANN_BENCH_REPO}/scripts/run_evaluation.sh" "${SUBMISSION}" \
    --reports-dir "${REPORTS}" \
    --device-id "${ASCEND_RT_VISIBLE_DEVICES}" \
    "$@"
rc=$?

# The native build drops the wheel next to the submission; the adapter reads it
# back from build/dist, which is where the container launcher staged it.
shopt -s nullglob
for whl in "${SUBMISSION}"/dist/*.whl; do
    cp -f "${whl}" "${REPORTS}/build/dist/"
done
exit "${rc}"
