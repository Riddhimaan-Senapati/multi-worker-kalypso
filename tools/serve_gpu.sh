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

# Prefer an explicit interpreter, then the pod and upload venvs, then PATH.
if [[ -z "${VLLM_PYTHON:-}" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
        VLLM_PYTHON="$VIRTUAL_ENV/bin/python"
    elif [[ -n "${KALYPSO_VENV:-}" && -x "$KALYPSO_VENV/bin/python" ]]; then
        VLLM_PYTHON="$KALYPSO_VENV/bin/python"
    elif [[ -x /opt/venv/bin/python ]]; then
        VLLM_PYTHON=/opt/venv/bin/python
    elif [[ -x "$repo_root/.venv/bin/python" ]]; then
        VLLM_PYTHON="$repo_root/.venv/bin/python"
    else
        VLLM_PYTHON=python3
    fi
fi

# Explicit CLI arguments override these defaults. Leave the batch-token limit
# to vLLM unless the caller supplies MAX_NUM_BATCHED_TOKENS or its CLI flag.
options=(
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.3}"
    --dtype "${DTYPE:-float16}"
    --max-model-len "${MAX_MODEL_LEN:-2048}"
    --max-num-seqs "${MAX_NUM_SEQS:-2}"
    --enable-prefix-caching
    --host "${SERVER_HOST:-${HOST:-127.0.0.1}}"
    --port "${PORT:-8000}"
)
if [[ -n "${MAX_NUM_BATCHED_TOKENS:-}" ]]; then
    options+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
fi

exec "$VLLM_PYTHON" -m vllm.entrypoints.cli.main serve \
    "${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" "${options[@]}" "$@"
