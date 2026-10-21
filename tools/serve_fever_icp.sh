#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Serve the FEVER ColBERT ICP service from the artifacts created by
# tools/build_fever_icp.sh. Keeps port 8081 by default so it never
# collides with the BioDEX FAISS service the runner starts on 8080.
set -euo pipefail

fever_root="${FEVER_ROOT:-/workspace/fever_icp}"
venv="${FEVER_VENV:-$fever_root/venv}"
port="${FEVER_ICP_PORT:-8081}"
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -d "$venv" ] || [ ! -d "$fever_root/indexes/wikipedia/indexes/fever_factool_wikipedia_colbert" ]; then
    echo 'Run build_fever_icp.sh first.' >&2
    exit 1
fi

echo "runpod.py env:"
echo "  export FEVER_ICP_ADDRESS=127.0.0.1 FEVER_ICP_PORT=$port"
echo "  export FEVER_CASCADE_API_BASE=http://127.0.0.1:8004/v1 FEVER_CASCADE_MODEL=meta-llama/Llama-3.1-8B-Instruct"
# ColBERT compiles a C++ extension on first import and looks for `ninja` on
# PATH, so the venv's bin directory has to come first.
export PATH="$venv/bin:$PATH"
exec "$venv/bin/python" "$repo_root/vllm/kalypso/icp/vector_service.py" \
    --backend colbert \
    --host 127.0.0.1 \
    --port "$port" \
    --colbert-wiki-path "$repo_root/vllm/kalypso/icp/colbert_wiki" \
    --colbert-index-name fever_factool_wikipedia_colbert \
    --colbert-experiment-root "$fever_root/indexes" \
    --colbert-experiment wikipedia \
    --colbert-collection "$fever_root/collections/wikipedia.tsv" \
    --colbert-root "$fever_root"
