#!/usr/bin/env bash
set -euo pipefail

USE_GPU="false"
passthrough=()

# currently, CPU by default - need flag for GPU. We can swap this later if necessary

while [[ $# -gt 0 ]]; do
    case "$1" in
        -gpu|--gpu)
            if command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi > /dev/null 2>&1; then
                USE_GPU="true"
            else
                echo "CUDA IS NOT VISIBLE. DOUBLE CHECK IT IS AVAILABLE FOR YOUR DEVICE" >&2
                exit 1
            fi
            ;;
        -cpu|--cpu)
            USE_GPU="false"
            ;;
        -h|--help)
            cat <<'HELP'
Usage: tools/start_cluster_1w.sh [--cpu|--gpu] [vllm serve options]

Starts a worker, waits for /health, then starts the leader with --workers.
Extra options and MODEL are passed to both serve_cpu.sh/serve_gpu.sh processes.
Use --model MODEL_ID (or MODEL=MODEL_ID) to select the same model on both GPUs.
PORT sets the leader port (default: 8000).
WORKER_PORT sets the worker port (default: 8001).
GPU mode: LEADER_GPU defaults to 0, WORKER_GPU defaults to 1.
These are CUDA device IDs (or UUIDs); each server sees only its assigned GPU.
Set both to the same ID explicitly for a shared-GPU experiment, reducing memory.
STARTUP_TIMEOUT sets each server's readiness limit in seconds (default: 1200).
The cluster controls --host, --port, --workers, and --tensor-parallel-size.
Press Ctrl+C to stop both processes.
HELP
            exit 0
            ;;
        *)
            passthrough+=("$@")
            break
            ;;
    esac
    shift
done
set -- ${passthrough[@]+"${passthrough[@]}"}


leader_port="${PORT:-8000}"
worker_port="${WORKER_PORT:-8001}"
startup_timeout="${STARTUP_TIMEOUT:-1200}"
if [[ ! "$startup_timeout" =~ ^[1-9][0-9]{0,5}$ ]]; then
    echo "STARTUP_TIMEOUT must be a positive number of seconds (at most 6 digits)" >&2
    exit 1
fi
for port in "$leader_port" "$worker_port"; do
    if [[ ! "$port" =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
        echo "PORT and WORKER_PORT must be between 1 and 65535" >&2
        exit 1
    fi
done
if (( 10#$leader_port == 10#$worker_port )); then
    echo "PORT and WORKER_PORT must be different" >&2
    exit 1
fi
for arg in "$@"; do
    case "$arg" in
        --host|--host=*|--port|--port=*|--workers|--workers=*|--tensor-parallel-size|--tensor-parallel-size=*)
            echo "Use PORT and WORKER_PORT; cluster routing is automatic" >&2
            exit 1
            ;;
    esac
done

serve_script=""
if [ "$USE_GPU" = "true" ]; then
    serve_script="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/serve_gpu.sh"
else
    serve_script="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/serve_cpu.sh"
fi
worker_pid=""
leader_pid=""
cyan=""
magenta=""
reset=""
if [[ -t 1 && -z "${NO_COLOR+x}" ]]; then
    cyan=$'\033[36m'
    magenta=$'\033[35m'
    reset=$'\033[0m'
fi

prefix_logs() {
    local name="$1" color="$2" line
    while IFS= read -r line || [[ -n "$line" ]]; do
        printf '%s[%s]%s %s\n' "$color" "$name" "$reset" "$line"
    done
}

cleanup() {
    trap '' INT TERM
    echo "[cluster] Stopping worker and leader"
    local pid running deadline=$((SECONDS + 10))
    for pid in "$worker_pid" "$leader_pid"; do
        [[ -z "$pid" ]] || kill -TERM -- "-$pid" 2>/dev/null || true
    done
    while (( SECONDS < deadline )); do
        running=false
        for pid in "$worker_pid" "$leader_pid"; do
            if [[ -n "$pid" ]] && kill -0 -- "-$pid" 2>/dev/null; then
                running=true
            fi
        done
        "$running" || break
        sleep 0.2
    done
    for pid in "$worker_pid" "$leader_pid"; do
        if [[ -n "$pid" ]]; then
            kill -KILL -- "-$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Job control gives each server its own process group for cleanup.
set -m
export PYTHONUNBUFFERED=1
leader_env=()
worker_env=()
if [ "$USE_GPU" = "true" ]; then
    leader_env=("CUDA_VISIBLE_DEVICES=${LEADER_GPU:-0}")
    worker_env=("CUDA_VISIBLE_DEVICES=${WORKER_GPU:-1}")
    passthrough+=(--tensor-parallel-size 1)
    set -- "${passthrough[@]}"
    echo "[cluster] Leader GPU=${LEADER_GPU:-0}; worker GPU=${WORKER_GPU:-1}"
fi

wait_for_health() {
    local name="$1" port="$2" pid="$3" deadline=$((SECONDS + 10#$startup_timeout))
    until curl --noproxy '*' --fail --silent --max-time 1 \
        "http://127.0.0.1:$port/health" >/dev/null; do
        if (( SECONDS >= deadline )); then
            echo "[cluster] $name readiness timed out after $startup_timeout seconds" >&2
            return 1
        fi
        if ! kill -0 "$pid" 2>/dev/null || ! kill -0 "$worker_pid" 2>/dev/null; then
            echo "[cluster] A server exited before $name became ready" >&2
            return 1
        fi
        sleep 0.2
    done
}

echo "[cluster] Starting worker on http://127.0.0.1:$worker_port"
env ${worker_env[@]+"${worker_env[@]}"} PORT="$worker_port" bash "$serve_script" "$@" \
    > >(prefix_logs worker "$cyan") 2>&1 &
worker_pid=$!
wait_for_health worker "$worker_port" "$worker_pid"

echo "[cluster] Worker ready; starting leader on http://127.0.0.1:$leader_port"
env ${leader_env[@]+"${leader_env[@]}"} PORT="$leader_port" bash "$serve_script" "$@" --workers "127.0.0.1:$worker_port" \
    > >(prefix_logs leader "$magenta") 2>&1 &
leader_pid=$!
wait_for_health leader "$leader_port" "$leader_pid"
echo "[cluster] Worker and leader ready"

while kill -0 "$worker_pid" 2>/dev/null && kill -0 "$leader_pid" 2>/dev/null; do
    sleep 0.2
done
echo "[cluster] A server exited; stopping the cluster" >&2
exit 1
