#!/usr/bin/env bash
set -euo pipefail

# Image builds install/validate the fork without requiring a visible GPU.
check_gpu=1
if [[ "${1:-}" == --skip-gpu-check ]]; then
    check_gpu=0
    shift
fi
if (( $# )); then
    echo "Usage: $0 [--skip-gpu-check]" >&2
    exit 2
fi

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

venv="${KALYPSO_VENV:-/opt/venv}"
wheel=/opt/vllm-wheel/vllm-0.13.0rc4-cp38-abi3-manylinux_2_31_x86_64.whl
if [[ ! -x "$venv/bin/python" || ! -f "$wheel" ]]; then
    echo 'Use the image built with docker/Dockerfile.runpod.' >&2
    exit 1
fi

source "$venv/bin/activate"
python - <<'PY'
import platform
import sys
import torch

assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
assert sys.version_info[:2] == (3, 12), sys.version
assert torch.__version__ == '2.9.0+cu129', torch.__version__
assert torch.version.cuda == '12.9', torch.version.cuda
PY

# Force a local wheel: setup.py must never select a floating nightly or
# compile kernels. Dependencies were installed and checked in the image.
VLLM_TARGET_DEVICE=cuda \
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_LOCATION="$wheel" \
python -m pip install -e . --no-build-isolation --no-deps

python -m pip check
KALYPSO_CHECK_GPU="$check_gpu" python - <<'PY'
import os
from pathlib import Path
import torch
import vllm

assert Path(vllm.__file__).resolve().parent == Path.cwd() / 'vllm'
print('Torch:', torch.__version__, '| CUDA:', torch.version.cuda)
print('Kalypso:', vllm.__file__)
# Importing CUDA extensions can require the host NVIDIA driver (libcuda),
# which is only mounted when the container runs with GPUs.
assert list((Path.cwd() / 'vllm').glob('_C*.so')), 'Missing CUDA extension'
if os.environ["KALYPSO_CHECK_GPU"] == "1":
    import vllm._C
    import vllm.entrypoints.openai.api_server

    print('CUDA extensions and API server imports: OK')
    if not torch.cuda.is_available():
        raise SystemExit('No visible GPU. Check the Pod GPU allocation.')
    print('GPU:', torch.cuda.get_device_name(0))
else:
    print('Local fork and CUDA extension files: OK (GPU imports deferred)')
PY

echo 'Ready: bash tools/serve_gpu.sh --gpu-memory-utilization 0.7'
