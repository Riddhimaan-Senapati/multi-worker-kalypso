#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Provision the FEVER ColBERT ICP service on the pod: a dedicated venv
# (ColBERT pins differ from Kalypso's), the FEVER wiki-pages corpus, and
# the prebuilt ColBERT index. Index construction uses the pod's GPU and
# runs once; reruns resume the data download, keep the built index, and
# only repeat pip resolves (all guarded).
set -euo pipefail

fever_root="${FEVER_ROOT:-/workspace/fever_icp}"
venv="${FEVER_VENV:-$fever_root/venv}"
index_root="$fever_root/indexes"
collection="$fever_root/collections/wikipedia.tsv"
wiki_zip="$fever_root/wiki-pages.zip"
wiki_url="${FEVER_WIKI_URL:-https://fever.ai/download/fever/wiki-pages.zip}"
torch_platform="${FEVER_TORCH_PLATFORM:-cu129}"
colbert_commit=cc4f3dc91c0b45d2d08c251d9d95178285c65f1c   # proven import and searcher API shapes
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

mkdir -p "$fever_root/collections"

if [ ! -x "$venv/bin/python" ]; then
    echo "== creating venv at $venv"
    python3 -m venv "$venv"
fi
PIP="$venv/bin/pip"
# ColBERT compiles a C++ extension on first import and looks for `ninja` on
# PATH, so the venv's bin directory has to come first.
export PATH="$venv/bin:$PATH"
echo "== installing torch ($torch_platform)"
"$PIP" install --quiet "torch==2.9.0" \
    --extra-index-url "https://download.pytorch.org/whl/$torch_platform"
echo "== installing ColBERT $colbert_commit and runtime deps"
# The explicit set is what `import colbert` and vector_service.py need
# locally; installed from the git tree without its frozen cosmetic pins.
# transformers is pinned: 5.x renames the tied-weights API and ColBERT
# 0.2.22 fails to load its checkpoint against it. faiss-gpu is required for
# indexing: ColBERT's kmeans falls back to CPU with faiss-cpu and then takes
# hours instead of minutes.
"$PIP" install --quiet tqdm ujson datasets "transformers==4.46.3" numpy \
    faiss-gpu-cu12 GitPython sentencepiece scipy fastapi uvicorn pydantic \
    requests ninja python-dotenv bitarray flask
"$PIP" install --quiet --no-deps \
    "git+https://github.com/stanford-futuredata/ColBERT.git@$colbert_commit"
"$venv/bin/python" -c "import colbert, faiss; print('ColBERT import OK')"

# ColBERT compiles decompress_residuals.cu during training. Runtime CUDA
# images ship the libraries without nvcc, which fails only after the kmeans
# finishes, so install the compiler here and prove it works before the build.
if ! command -v nvcc >/dev/null 2>&1 && [ ! -x /usr/local/cuda/bin/nvcc ]; then
    echo "== installing nvcc for ColBERT's CUDA extension"
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends \
        cuda-nvcc-12-9 cuda-cudart-dev-12-9
fi
"$venv/bin/python" - <<'PY'
from colbert.indexing.codecs.residual import ResidualCodec
ResidualCodec.try_load_torch_extensions(True)
print('ColBERT CUDA extension OK')
PY

if [ ! -f "$collection" ]; then
    if [ ! -f "$wiki_zip" ]; then
        echo "== downloading FEVER wiki-pages (~1.7 GB)"
        curl --fail --continue-at - --output "$wiki_zip" "$wiki_url"
    fi
    echo "== selecting abstracts into $collection"
    "$venv/bin/python" "$repo_root/tools/prepare_fever_data.py" \
        --wiki-pages "$wiki_zip" --out "$collection"
fi

if [ ! -d "$index_root/wikipedia/indexes/fever_factool_wikipedia_colbert" ]; then
    echo "== building the ColBERT index on the GPU (expect hours on a single A40)"
    CUDA_VISIBLE_DEVICES="${FEVER_ICP_GPU:-0}" "$venv/bin/python" "$repo_root/tools/build_colbert_index.py" \
        --collection "$collection" --index-name fever_factool_wikipedia_colbert \
        --experiment wikipedia --root "$index_root" --checkpoint colbert-ir/colbertv2.0
fi

echo "Ready: bash tools/serve_fever_icp.sh"
