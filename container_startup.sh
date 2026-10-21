#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export VLLM_VERSION_OVERRIDE=0.13.0rc4

# Install the uploaded fork against the precompiled wheel in the base image.
venv="${KALYPSO_VENV:-/opt/venv}"
wheel=/opt/vllm-wheel/vllm-0.13.0rc4-cp38-abi3-manylinux_2_31_x86_64.whl
if [[ ! -x "$venv/bin/python" || ! -f "$wheel" ]]; then
    echo 'Use the image built with docker/Dockerfile.waiting_http_server.' >&2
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
python - <<'PY'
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
import vllm._C
import vllm.entrypoints.openai.api_server

print('CUDA extensions and API server imports: OK')
if not torch.cuda.is_available():
    raise SystemExit('No visible GPU. Check the container GPU allocation.')
print('GPU:', torch.cuda.get_device_name(0))
if os.environ.get('KALYPSO_SMOKE_TEST') == '1':
    import vllm.v1.worker.gpu_worker
    from vllm.vllm_flash_attn import flash_attn_varlen_func, get_scheduler_metadata
    import faiss
    from matplotlib.figure import Figure

    for index in range(torch.cuda.device_count()):
        with torch.cuda.device(index):
            value = torch.ones(2, 2, device='cuda')
            assert (value @ value).sum().item() == 8
    print('GPU/import smoke test: OK')
PY

if [[ "${KALYPSO_SMOKE_TEST:-0}" == 1 ]]; then
    exit 0
fi
mkdir -p results
exec python tools/run_and_report_benchmarks.py "$@"
