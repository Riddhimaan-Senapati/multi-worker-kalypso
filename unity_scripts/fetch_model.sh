#!/usr/bin/env bash
# Prefetch the ColBERT checkpoint into the shared offline HF cache.
set -euo pipefail

root=/project/pi_dagarwal_umass_edu/project_4/kalypso
cache=/work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/hf_cache

HF_HOME="$cache" HF_HUB_CACHE="$cache" HF_HUB_OFFLINE=0 \
"$root/venv/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("colbert-ir/colbertv2.0"))
PY
