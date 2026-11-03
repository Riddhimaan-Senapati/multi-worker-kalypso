#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

# Explicit CLI arguments override these defaults. Leave the batch-token limit
# to vLLM unless the caller supplies MAX_NUM_BATCHED_TOKENS or its CLI flag.
options=(
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.3}"
    --dtype "${DTYPE:-float16}"
    --max-model-len "${MAX_MODEL_LEN:-2048}"
    --max-num-seqs "${MAX_NUM_SEQS:-2}"
    --enable-prefix-caching
    --host "${SERVER_HOST:-127.0.0.1}"
    --port "${PORT:-8000}"
)
if [[ -n "${MAX_NUM_BATCHED_TOKENS:-}" ]]; then
    options+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
fi

# Use the caller's Python environment; do not activate a repository-local venv.
exec "${VLLM_PYTHON:-python3}" -m vllm.entrypoints.cli.main serve \
    "${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" "${options[@]}" "$@"
