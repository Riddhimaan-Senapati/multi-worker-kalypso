#!/usr/bin/env bash
# Leader entrypoint for the compose cluster. Waits until WORKER_COUNT
# worker replicas resolve on the compose network, then starts the leader
# with the round-robin --workers flag.
set -euo pipefail

worker_count="${WORKER_COUNT:-1}"
prefix="${COMPOSE_WORKER_PREFIX:-kalypso-bench-worker}"
deadline=$((SECONDS + 180))

workers=()
hosts=()
while [ "${#workers[@]}" -lt "$worker_count" ]; do
    if [ "$SECONDS" -ge "$deadline" ]; then
        echo "[leader-start] Found only ${#workers[@]} of $worker_count workers after 180s" >&2
        exit 1
    fi
    workers=()
    hosts=()
    i=1
    while [ "$i" -le "$worker_count" ]; do
        host="${prefix}-${i}"
        if getent hosts "$host" >/dev/null 2>&1; then
            workers+=("${host}:8000")
            hosts+=("$host")
        fi
        i=$((i + 1))
    done
    [ "${#workers[@]}" -ge "$worker_count" ] || sleep 2
done

# Leader-to-worker HTTP must not meet a proxy. Compose service names are
# not loopback, so list every worker host explicitly.
no_proxy="localhost,127.0.0.1"
for host in "${hosts[@]}"; do
    no_proxy="${no_proxy},${host}"
done
export NO_PROXY="$no_proxy"
export no_proxy="$no_proxy"

echo "[leader-start] Workers: ${workers[*]}"
exec tools/serve_cpu.sh --workers "${workers[@]}" "$@"
