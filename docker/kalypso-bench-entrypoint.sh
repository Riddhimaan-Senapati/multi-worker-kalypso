#!/bin/sh
set -eu

# Override with VLLM_TARGET_DEVICE=cpu or cuda. Otherwise use a visible GPU.
device="${VLLM_TARGET_DEVICE:-}"
if [ -z "$device" ]; then
    device=$(/opt/venv/bin/python -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')
fi

case "$device" in
    cpu) VIRTUAL_ENV=/opt/venv-cpu ;;
    cuda) VIRTUAL_ENV=/opt/venv ;;
    *) echo "VLLM_TARGET_DEVICE must be cpu or cuda" >&2; exit 1 ;;
esac
export VIRTUAL_ENV
export VLLM_TARGET_DEVICE="$device"
export PATH="$VIRTUAL_ENV/bin:$PATH"
exec "$@"
