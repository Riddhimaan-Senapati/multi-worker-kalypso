#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
# Container images install vLLM system-wide, so the venv is optional.
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
serve_args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "--model requires a model ID or path" >&2; exit 2; }
            export MODEL="$2"; shift 2 ;;
        --model=*)
            export MODEL="${1#--model=}"
            [[ -n "$MODEL" ]] || { echo "--model requires a model ID or path" >&2; exit 2; }
            shift ;;
        *) serve_args+=("$1"); shift ;;
    esac
done
set -- ${serve_args[@]+"${serve_args[@]}"}
source .venv/bin/activate

export VLLM_TARGET_DEVICE=cpu
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_CPU_KVCACHE_SPACE="${VLLM_CPU_KVCACHE_SPACE:-1}"
export VLLM_CPU_OMP_THREADS_BIND=nobind
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# 2048 keeps memory low on 8 GiB machines. The benchmark clients send
# longer documents; contract-nli tokenizes to 2743, so pass
# --max-model-len 8192 to run them. Passthrough flags override this one
# because argparse keeps the last value of a repeated flag.
exec vllm serve "${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" \
    --dtype float16 \
    --max-model-len 2048 \
    --max-num-seqs 2 \
    --max-num-batched-tokens 512 \
    --swap-space 0 \
    --enforce-eager \
    --enable-prefix-caching \
    --host "${SERVER_HOST:-127.0.0.1}" \
    --port "${PORT:-8000}" \
    "$@"
