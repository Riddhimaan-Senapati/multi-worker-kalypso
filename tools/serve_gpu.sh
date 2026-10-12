#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
source "${KALYPSO_VENV:-$repo_root/.venv}/bin/activate"


# 2048 keeps memory low on 8 GiB machines. The benchmark clients send
# longer documents; contract-nli tokenizes to 2743, so pass
# --max-model-len 8192 to run them. Passthrough flags override this one
# because argparse keeps the last value of a repeated flag.

exec vllm serve "${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.3}" \
    --enable-prefix-caching \
    --max-num-batched-tokens 512 \
    --max-model-len 2048 \
    --max-num-seqs 2 \
    --dtype float16 \
    --host "${HOST:-127.0.0.1}" \
    --port "${PORT:-8000}" \
    "$@"
