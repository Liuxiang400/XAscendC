#!/usr/bin/env bash
# Run a bounded custom-op probe in the same host CANN/PyTorch environment as
# host_eval_launcher.sh. Also accepts the Docker-shaped argv built by the
# current probe adapter so existing candidate run_probe.sh files keep working.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/host_runtime_env.sh" || exit $?

bash "$(dirname "${BASH_SOURCE[0]}")/host_eval_launcher.sh" --preflight || exit 125

run_workspace_probe() {
    local workspace="$1"
    local timeout_seconds="$2"

    if [[ ! -f "${workspace}/submission/build.sh" || ! -f "${workspace}/probe.py" ]]; then
        echo "[host-probe] expected submission/build.sh and probe.py under ${workspace}" >&2
        exit 2
    fi

    if ! (cd "${workspace}/submission" && bash build.sh --install) >"${workspace}/probe_build.log" 2>&1; then
        echo "[host-probe] candidate build failed:"
        tail -n 40 "${workspace}/probe_build.log"
        exit 1
    fi
    export PYTHONPATH="${workspace}/submission:${workspace}:${PYTHONPATH}"
    cd "${workspace}"
    exec timeout "${timeout_seconds}" "${PYTHON_BIN}" "${workspace}/probe.py"
}

if [[ "${1:-}" == "--workspace" ]]; then
    workspace="${2:?usage: host_probe_launcher.sh --workspace PATH --timeout SECONDS}"
    shift 2
    [[ "${1:-}" == "--timeout" ]] || { echo "[host-probe] --timeout is required" >&2; exit 2; }
    timeout_seconds="${2:?usage: host_probe_launcher.sh --workspace PATH --timeout SECONDS}"
    run_workspace_probe "${workspace}" "${timeout_seconds}"
fi

# probe.py's container transport contract. Translate its mount point to the
# real candidate directory, then run the same build/probe shell body on host.
mount_spec=""
while (($#)); do
    case "$1" in
        --pull|--shm-size)
            (($# >= 2)) || { echo "[host-probe] missing value for $1" >&2; exit 2; }
            shift 2
            ;;
        --mount)
            (($# >= 2)) || { echo "[host-probe] missing value for --mount" >&2; exit 2; }
            mount_spec="$2"
            shift 2
            ;;
        *)
            break
            ;;
    esac
done

image="${1:-}"
shift || true
[[ -n "${image}" ]] || { echo "[host-probe] missing image argument" >&2; exit 2; }
[[ "${1:-}" == "bash" && "${2:-}" == "-c" && -n "${3:-}" ]] || {
    echo "[host-probe] expected image bash -c COMMAND" >&2
    exit 2
}
command_body="$3"
case "${mount_spec}" in
    *:/probe_ws:rw) workspace="${mount_spec%:/probe_ws:rw}" ;;
    *) echo "[host-probe] expected --mount PATH:/probe_ws:rw" >&2; exit 2 ;;
esac
[[ -d "${workspace}" ]] || { echo "[host-probe] workspace does not exist: ${workspace}" >&2; exit 2; }

export PYTHONPATH="${workspace}/submission:${workspace}:${PYTHONPATH}"
command_body="${command_body//\/probe_ws/${workspace}}"
exec bash -c "${command_body}"
