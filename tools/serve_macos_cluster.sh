#!/usr/bin/env bash
# Start two independent CPU vLLM instances; Ctrl-C stops both.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

leader_port="${LEADER_PORT:-8000}"
worker_port="${WORKER_PORT:-8001}"
startup_timeout="${STARTUP_TIMEOUT:-300}"
log_dir="${LOG_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/kalypso-cluster.XXXXXX")}"
mkdir -p "$log_dir"
leader_url="http://127.0.0.1:$leader_port"
worker_url="http://127.0.0.1:$worker_port"
leader_pid=""
worker_pid=""
tail_pid=""

cleanup() {
    trap - EXIT INT TERM
    for pid in "$tail_pid" "$worker_pid" "$leader_pid"; do
        if [[ -n "$pid" ]]; then
            kill "$pid" 2>/dev/null || true
        fi
    done
    for pid in "$tail_pid" "$worker_pid" "$leader_pid"; do
        if [[ -n "$pid" ]]; then
            wait "$pid" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Fail before loading either model if a requested port is invalid or occupied.
.venv/bin/python - "$leader_port" "$worker_port" <<'PY'
import socket
import sys

sockets = []
try:
    for port in sys.argv[1:]:
        sock = socket.socket()
        sockets.append(sock)
        if not 1 <= int(port) <= 65535:
            raise ValueError(f"Invalid port: {port}")
        sock.bind(("127.0.0.1", int(port)))
except (OSError, ValueError) as exc:
    sys.exit(f"Cannot start Kalypso cluster: {exc}")
finally:
    for sock in sockets:
        sock.close()
PY

wait_ready() {
    local role="$1" url="$2" pid="$3"
    local deadline=$((SECONDS + startup_timeout))
    until curl --silent --fail --max-time 2 "$url/health" >/dev/null; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "$role exited during startup; see $log_dir/$role.log" >&2
            return 1
        fi
        if [[ "$role" == worker ]] && ! kill -0 "$leader_pid" 2>/dev/null; then
            echo "Leader exited while worker was starting." >&2
            return 1
        fi
        if (( SECONDS >= deadline )); then
            echo "$role startup timed out; see $log_dir/$role.log" >&2
            return 1
        fi
        sleep 1
    done
    echo "$role is ready at $url"
}

# Smaller defaults keep two model copies practical on a development Mac.
export VLLM_CPU_KVCACHE_SPACE="${VLLM_CPU_KVCACHE_SPACE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTHONUNBUFFERED=1
touch "$log_dir/leader.log" "$log_dir/worker.log"
echo "Logs: $log_dir"
tail -n +1 -F "$log_dir/leader.log" "$log_dir/worker.log" &
tail_pid=$!

echo "Starting leader at $leader_url"
PORT="$leader_port" bash tools/serve_macos.sh "$@" >"$log_dir/leader.log" 2>&1 &
leader_pid=$!
wait_ready leader "$leader_url" "$leader_pid"

echo "Starting worker at $worker_url; registering with $leader_url"
PORT="$worker_port" bash tools/serve_macos.sh "$@" \
    --leader-url "$leader_url" --worker-url "$worker_url" \
    >"$log_dir/worker.log" 2>&1 &
worker_pid=$!
wait_ready worker "$worker_url" "$worker_pid"

echo "Both servers are ready. Health checks run every 5s. Ctrl-C stops both."
while kill -0 "$leader_pid" 2>/dev/null && kill -0 "$worker_pid" 2>/dev/null; do
    sleep 1
done
echo "A server exited; stopping the cluster. Logs: $log_dir" >&2
exit 1
