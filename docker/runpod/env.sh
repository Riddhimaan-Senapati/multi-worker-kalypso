# SSH login shells do not automatically inherit Docker ENV settings.
export KALYPSO_VENV="${KALYPSO_VENV:-/opt/venv}"
export PATH="$KALYPSO_VENV/bin:$PATH"
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/workspace/.cache/vllm}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/workspace/.cache}"
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-0}"
export HOST="${HOST:-0.0.0.0}"
