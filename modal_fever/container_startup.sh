#!/usr/bin/env bash
# Runs inside the Modal container after the project archive is extracted.
# The image ships /opt/venv and the precompiled vLLM wheel; the pod's own
# setup check remains the single definition of a ready checkout.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

# The upload has no .git, so setuptools-scm cannot derive a version.
export VLLM_VERSION_OVERRIDE=0.13.0rc4

bash tools/setup_runpod.sh
venv="${KALYPSO_VENV:-/opt/venv}"
exec "$venv/bin/python" modal_fever/run_action.py "$@"
