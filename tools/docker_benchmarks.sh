#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

IMAGE="kalypso-bench:latest"
BASE_IMAGE="kalypso-bench:base"
CONTAINER="kalypso-bench-server"
PORT="${PORT:-8000}"

usage() {
    cat <<'EOF'
Build Kalypso CPU or CUDA images and run local CPU benchmarks in Docker.

Usage:
  tools/docker_benchmarks.sh build [cpu|cpu_arm|cpu_all|cuda]
  tools/docker_benchmarks.sh serve [--cluster [N]]
  tools/docker_benchmarks.sh bench <dataset> [--full]
  tools/docker_benchmarks.sh stop

CPU build targets:
  cpu      Linux AMD64 image: kalypso-bench:cpu (default)
  cpu_arm  Linux ARM64 image: kalypso-bench:cpu_arm
  cpu_all  Build both CPU images sequentially

Datasets: medec, contract-nli, biodex, fever
--full runs the whole vendored dataset instead of the 10-record sample.

serve without --cluster starts one container. serve --cluster starts a
leader plus N workers through Docker Compose; N defaults to 1. Each
engine needs about 2.5 GB of Docker VM memory, so leader plus two
workers does not fit the default VM of an 8 GB host.

Environment:
  PORT      Host port mapped to the server (default 8000)
  MODEL     Model name passed to the benchmark clients
            (default Qwen/Qwen2.5-0.5B-Instruct)
  MAX_JOBS  Parallel compile jobs for the base build. Defaults to one
            job per 2 GiB of Docker VM memory, clamped to 1-8.
EOF
}

default_jobs() {
    # Docker Desktop gives the VM about half the host RAM. A single cc1plus
    # compiling oneDNN peaks near 1 GiB, so budget 2 GiB of VM per job.
    local mem
    mem=$(docker info --format '{{.MemTotal}}' 2>/dev/null) || mem=0
    [ "${mem:-0}" -ge 1073741824 ] 2>/dev/null || { echo 2; return; }
    local jobs=$(( mem / 1073741824 / 2 ))
    [ "$jobs" -lt 1 ] && jobs=1
    [ "$jobs" -gt 8 ] && jobs=8
    echo "$jobs"
}

build() {
    case "${1:-cpu}" in
        cpu_all)
            build cpu
            build cpu_arm
            return
            ;;
        cpu|cpu_arm)
            local jobs="${MAX_JOBS:-$(default_jobs)}"
            local platform="linux/amd64"
            if [ "${1:-cpu}" = cpu_arm ]; then platform="linux/arm64"; fi
            BASE_IMAGE="kalypso-bench:base-${1:-cpu}"
            IMAGE="kalypso-bench:${1:-cpu}"
            echo "Building the CPU base for ${platform} with max_jobs=${jobs}."
            docker build --platform "${platform}" -f docker/Dockerfile.cpu --target vllm-openai \
                --build-arg max_jobs="${jobs}" -t "${BASE_IMAGE}" .
            ;;
        cuda)
            echo "Building the CUDA benchmark image from the precompiled vLLM wheel."
            docker build --platform linux/amd64 -f docker/Dockerfile.kalypso-bench_gpu \
                -t viniciuscsreis/kalypso-bench:cuda .
            echo "Built viniciuscsreis/kalypso-bench:cuda."
            return
            ;;
        *)
            echo "Usage: $0 build [cpu|cpu_arm|cpu_all|cuda]" >&2
            exit 2
            ;;
    esac
    echo "Building the benchmark image ${IMAGE} on top of ${BASE_IMAGE}."
    docker build --platform "${platform}" -f docker/Dockerfile.kalypso_bench_cpu \
        --build-arg BASE_IMAGE="${BASE_IMAGE}" -t "${IMAGE}" .
    # Keep the legacy serve/bench commands pointed at the last CPU build.
    docker tag "${IMAGE}" kalypso-bench:latest
    echo "Built ${IMAGE}."
}

wait_for_health() {
    echo "Waiting for http://localhost:${PORT}/health, up to 10 minutes."
    local waited=0
    while [ "${waited}" -lt 600 ]; do
        if curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
            echo
            echo "Server is ready at http://localhost:${PORT}"
            return 0
        fi
        printf '.'
        sleep 5
        waited=$((waited + 5))
    done
    echo
    echo "Timed out waiting for the server. Inspect its output with docker logs ${CONTAINER}." >&2
    return 1
}

serve() {
    if [ "${1:-}" = "--cluster" ]; then
        shift
        local cluster_workers="${1:-1}"
        case "$cluster_workers" in
            ''|*[!0-9]*)
                echo "--cluster takes a numeric worker count" >&2
                exit 2
                ;;
        esac
        [ "$cluster_workers" -ge 1 ] || { echo "worker count must be at least 1" >&2; exit 2; }
        shift || true
        echo "Starting the compose cluster: 1 leader, ${cluster_workers} workers."
        WORKER_COUNT="$cluster_workers" docker compose -f docker/compose.yaml \
            up -d --scale worker="$cluster_workers"
        wait_for_health
        return 0
    fi
    docker rm -f "${CONTAINER}" 2>/dev/null || true
    echo "Starting ${CONTAINER}, mapping host port ${PORT} to container port 8000."
    docker run -d --name "${CONTAINER}" \
        -p "${PORT}:8000" \
        -e SERVER_HOST=0.0.0.0 \
        "${IMAGE}" tools/serve_cpu.sh --max-model-len 8192
    wait_for_health
}

bench() {
    local dataset="${1:-}"
    if [ -z "${dataset}" ]; then
        usage
        exit 2
    fi
    shift || true
    local full=0
    if [ "$#" -gt 0 ]; then
        case "$1" in
            --full) full=1 ;;
            *) usage; exit 2 ;;
        esac
        shift || true
    fi
    if [ "$#" -gt 0 ]; then
        usage
        exit 2
    fi

    local target
    if docker ps --format '{{.Names}}' | grep -qx 'kalypso-bench-leader-1'; then
        target='kalypso-bench-leader-1'
    elif docker ps --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
        target="${CONTAINER}"
    else
        echo "No server container is running. Start one with tools/docker_benchmarks.sh serve." >&2
        exit 1
    fi

    # Plain case table, not an associative array, so the script also runs
    # under macOS bash 3.2.
    local client
    case "${dataset}" in
        medec)        client="client_medec_filter_map_map" ;;
        contract-nli) client="client_contract_nli_filter_join_map" ;;
        biodex)       client="client_biodex_map_icp" ;;
        fever)        client="client_fever_factool_map_search_filter_op" ;;
        *)
            echo "Unknown dataset '${dataset}'. Expected medec, contract-nli, biodex, or fever." >&2
            exit 2
            ;;
    esac

    # The runner env contract maps --full to FINAL_BENCHMARK=1 inside the
    # container. cli_utils.py switches dataset roots on that variable.
    local fb="${full}"

    # Run inside the server container. It already holds the model in RAM,
    # and the client reaches the endpoint on localhost within that same
    # container, so no port mapping is involved.
    echo "Running ${client}.py with FINAL_BENCHMARK=${fb}."
    docker exec -e FINAL_BENCHMARK="${fb}" "${target}" bash -c \
        "cd /workspace/vllm/vllm/kalypso/benchmark && python ${client}.py --model-name \"${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}\" --port 8000"
}

stop() {
    docker compose -f docker/compose.yaml down 2>/dev/null || true
    docker rm -f "${CONTAINER}" 2>/dev/null || true
}

case "${1:-}" in
    build) shift; build "$@" ;;
    serve) shift || true; serve "$@" ;;
    bench) shift || true; bench "$@" ;;
    stop)  stop ;;
    *) usage; exit 2 ;;
esac
