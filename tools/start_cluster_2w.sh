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
Usage: tools/start_cluster.sh [--cpu|--gpu] [vllm serve options]

Starts a worker, waits for /health, then starts the leader with --workers.
Extra options and MODEL are passed to both serve_cpu.sh/serve_gpu.sh processes.
PORT sets the leader port (default: 8000).
WORKER_PORT sets the worker port (default: 8001).
The cluster controls --host, --port, and --workers.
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
read -r -a worker_ports <<< "${WORKER_PORTS:-${WORKER_PORT:-8001 8002}}"
if [[ -n "$(printf '%s\n' "$leader_port" "${worker_ports[@]}" | sort | uniq -d)" ]]; then
    echo "PORT and WORKER_PORTS must all be different" >&2
    exit 1
fi

for port in "$leader_port" "${worker_ports[@]}"; do
    if [[ ! "$port" =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
        echo "PORT and WORKER_PORTS must be between 1 and 65535" >&2
        exit 1
    fi
done
seen=""
for port in "$leader_port" "${worker_ports[@]}"; do
    port=$((10#$port))
    if [[ "$seen" == *" $port "* ]]; then
        echo "PORT and WORKER_PORTS must all be different (duplicate: $port)" >&2
        exit 1
    fi
    seen+="$port "
done
for arg in "$@"; do
    case "$arg" in
        --host|--host=*|--port|--port=*|--workers|--workers=*)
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
worker_pids=()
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
    for pid in ${worker_pids[@]+"${worker_pids[@]}"} "$leader_pid"; do
        [[ -z "$pid" ]] || kill -TERM -- "-$pid" 2>/dev/null || true
    done
    while (( SECONDS < deadline )); do
        running=false
        for pid in ${worker_pids[@]+"${worker_pids[@]}"} "$leader_pid"; do
            if [[ -n "$pid" ]] && kill -0 -- "-$pid" 2>/dev/null; then
                running=true
            fi
        done
        "$running" || break
        sleep 0.2
    done
    for pid in ${worker_pids[@]+"${worker_pids[@]}"} "$leader_pid"; do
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
# Leader and each worker load a full engine on the same GPU; split memory.
if [ "$USE_GPU" = "true" ]; then
    export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.25}"
fi

worker_addrs=()
for wp in "${worker_ports[@]}"; do
    echo "[cluster] Starting worker on http://127.0.0.1:$wp"
    PORT="$wp" bash "$serve_script" "$@" \
        > >(prefix_logs "worker:$wp" "$cyan") 2>&1 &
    pid=$!
    worker_pids+=("$pid")
    worker_addrs+=("127.0.0.1:$wp")
    # Wait before starting the next one: vLLM sizes the KV cache by profiling
    # GPU memory, and a neighbour loading at the same time is counted against it.
    until curl --noproxy '*' --fail --silent --max-time 1 \
        "http://127.0.0.1:$wp/health" >/dev/null; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "[cluster] Worker $wp exited before becoming ready" >&2
            exit 1
        fi
        sleep 0.2
    done
done

echo "[cluster] Worker ready; starting leader on http://127.0.0.1:$leader_port"
PORT="$leader_port" bash "$serve_script" "$@" --workers "${worker_addrs[@]}" \
    > >(prefix_logs leader "$magenta") 2>&1 &
leader_pid=$!

all_alive() {
    local pid
    for pid in "${worker_pids[@]}" "$leader_pid"; do
        kill -0 "$pid" 2>/dev/null || return 1
    done
}
while all_alive; do sleep 0.2; done

echo "[cluster] A server exited; stopping the cluster" >&2
exit 1
