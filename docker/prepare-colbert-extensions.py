"""Compile ColBERT search extensions while building the dependency image."""

import sys

from colbert.indexing.codecs.residual import ResidualCodec
from colbert.modeling.colbert import ColBERT
from colbert.search.index_storage import IndexScorer
from colbert.search.strided_tensor import StridedTensor

if sys.argv[1] == "cuda":
    ResidualCodec.try_load_torch_extensions(use_gpu=True)
else:
    StridedTensor.try_load_torch_extensions(use_gpu=False)
    IndexScorer.try_load_torch_extensions(use_gpu=False)
    ColBERT.try_load_torch_extensions(use_gpu=False)
