#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

# Accept the same --model flag as the pod and Modal harnesses; vLLM itself
# takes the model as a positional argument.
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

export CUDA_VISIBLE_DEVICES=""
export VLLM_TARGET_DEVICE=cpu
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-0}"
export VLLM_CPU_KVCACHE_SPACE="${VLLM_CPU_KVCACHE_SPACE:-0.25}"
export VLLM_CPU_OMP_THREADS_BIND="${VLLM_CPU_OMP_THREADS_BIND:-nobind}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# Prefer an explicit interpreter, then the CPU image env and local venv.
if [[ -z "${VLLM_PYTHON:-}" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
        VLLM_PYTHON="$VIRTUAL_ENV/bin/python"
    elif [[ -n "${KALYPSO_VENV:-}" && -x "$KALYPSO_VENV/bin/python" ]]; then
        VLLM_PYTHON="$KALYPSO_VENV/bin/python"
    elif [[ -x /opt/venv-cpu/bin/python ]]; then
        VLLM_PYTHON=/opt/venv-cpu/bin/python
    elif [[ -x "$repo_root/.venv/bin/python" ]]; then
        VLLM_PYTHON="$repo_root/.venv/bin/python"
    else
        VLLM_PYTHON=python3
    fi
fi

# Explicit CLI arguments override these defaults. Leave the batch-token limit
# to vLLM unless the caller supplies MAX_NUM_BATCHED_TOKENS or its CLI flag.
options=(
    --dtype "${DTYPE:-float16}"
    --max-model-len "${MAX_MODEL_LEN:-2048}"
    --max-num-seqs "${MAX_NUM_SEQS:-2}"
    --swap-space "${SWAP_SPACE:-0}"
    --enforce-eager
    --enable-prefix-caching
    --host "${SERVER_HOST:-${HOST:-127.0.0.1}}"
    --port "${PORT:-8000}"
)
if [[ -n "${MAX_NUM_BATCHED_TOKENS:-}" ]]; then
    options+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
fi

exec "$VLLM_PYTHON" -m vllm.entrypoints.cli.main serve \
    "${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" "${options[@]}" "$@"
