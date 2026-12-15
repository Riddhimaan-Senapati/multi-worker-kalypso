#!/usr/bin/env bash
# Provision the Kalypso fork on Unity from the precompiled vLLM wheel.
# The repo source is the engine; the wheel supplies vllm._C and the CUDA deps.
# Do not run docker/kalypso/prepare.py here: it targets the newer vLLM layout
# and fails on v1/core/sched/scheduler.py against the 0.13.0rc4 wheel.
set -euo pipefail

root=/project/pi_dagarwal_umass_edu/project_4/kalypso
src="$root/src"
venv="$root/venv"
wheel_dir="$root/wheels"
wheel="$wheel_dir/vllm-0.13.0rc4-cp38-abi3-manylinux_2_31_x86_64.whl"
wheel_url="https://wheels.vllm.ai/55f1fc1b1b4044e5b5055c968cf6d956a865476f/vllm-0.13.0rc4-cp38-abi3-manylinux_2_31_x86_64.whl"

export VLLM_VERSION_OVERRIDE=0.13.0rc4
export PIP_DISABLE_PIP_VERSION_CHECK=1

mkdir -p "$wheel_dir" "$root/logs"

if [[ ! -x "$venv/bin/python" ]]; then
    python3 -m venv "$venv"
fi
source "$venv/bin/activate"
python -m pip install --quiet --upgrade pip setuptools wheel setuptools-scm

if [[ ! -f "$wheel" ]]; then
    curl --fail --location --retry 5 -o "$wheel" "$wheel_url"
fi

python -m pip install --quiet \
    torch==2.9.0+cu129 torchvision==0.24.0+cu129 torchaudio==2.9.0+cu129 \
    --index-url https://download.pytorch.org/whl/cu129

# Keep the CUDA variant and vLLM version the precompiled wheel needs.
constraints="$(mktemp)"
trap 'rm -f "$constraints"' EXIT
printf '%s\n' torch==2.9.0+cu129 torchvision==0.24.0+cu129 \
    torchaudio==2.9.0+cu129 vllm==0.13.0rc4 > "$constraints"

python -m pip install --quiet -c "$constraints" \
    -r "$src/requirements/build.txt" \
    -r "$src/requirements/cuda.txt" \
    -r "$src/requirements/kalypso-icp.txt" \
    "$wheel" datasets

cd "$src"
VLLM_TARGET_DEVICE=cuda \
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_LOCATION="$wheel" \
python -m pip install --quiet -e . --no-build-isolation --no-deps

python -m pip install --quiet -r "$src/requirements/kalypso-fever.txt"
bash "$root/install_cli.sh"
bash "$root/fetch_model.sh"

echo "setup complete; run verify_setup.sh"
