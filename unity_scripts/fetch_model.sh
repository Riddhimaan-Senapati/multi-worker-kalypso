#!/usr/bin/env bash
# Prefetch the ColBERT checkpoint, and MODEL if given, into the shared offline
# HF cache. Batch jobs run offline, so fetch a new model here first:
#   MODEL=Qwen/Qwen2.5-14B-Instruct bash fetch_model.sh
set -euo pipefail

root=/project/pi_dagarwal_umass_edu/project_4/kalypso
cache=/work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/hf_cache

HF_HOME="$cache" HF_HUB_CACHE="$cache" HF_HUB_OFFLINE=0 \
"$root/venv/bin/python" - "${MODEL:-}" <<'PY'
import sys
from huggingface_hub import snapshot_download
for repo in ["colbert-ir/colbertv2.0", *filter(None, sys.argv[1:])]:
    print(snapshot_download(repo))
PY
