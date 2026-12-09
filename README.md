# Multi-worker Kalypso

Private repository for the CS 692S group project on extending Kalypso with multi-worker support.

## Project documents

| Document | Date |
| --- | --- |
| [Project proposal](./CS%20692S%20Project%20proposal.pdf) | 2026-09-26 |
| [Graded milestone](./CS%20692S%20November%204%20grade%20milestone.pdf) | 2026-11-04 |
| [Final report](./final_report/Multi-Worker%20Kalypso.pdf) | 2026-12-01 |
| [Final presentation slides](./final_report/slides/slides.pdf) | 2026-12-08 |

## Project team

| Name | Email | Group | Project |
| --- | --- | --- | --- |
| Vinicius Clemente de Sousa Reis | vclementedes@umass.edu | 1 | Multi-worker |
| Skye Iley | siley@umass.edu | 1 | Multi-worker |
| Diego Chiang | yuchungchian@umass.edu | 1 | Multi-worker |
| Riddhimaan Senapati | rsenapati@umass.edu | 1 | Multi-worker |

# Upstream Kalypso README

<p align="center">
  <img src="icon.png" alt="Kalypso logo" width="300">
</p>
<h1>Kalypso: Relational LLM Serving</h1>



This repository is built on top of vLLM `v0.13.0rc4` with an added semantic
query processor under [`vllm/kalypso`](./vllm/kalypso).

[Kalypso](https://en.wikipedia.org/wiki/Calypso_(mythology)) is a relational LLM serving system that executes semantic query plans
as memory-aware pipelines, reusing KV-cache state across operators to reduce
recomputation and improve query completion time.

## Installation

Clone the repository and install vLLM from source, Kalypso is built on top of vLLM as a Semantic Query Processing component:

```bash

pip install -U pip setuptools wheel ninja cmake packaging
pip install -r requirements/build.txt
pip install -r requirements/common.txt

pip install -e . --no-build-isolation
```

## Run vLLM

Start the vLLM OpenAI-compatible API server with Llama 3.3 70B:
```bash

VLLM_ENABLE_V1_MULTIPROCESSING=0 vllm serve \
  --model meta-llama/Llama-3.3-70B-Instruct \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --max-model-len 32768 \
  --port 8003
```


## Deploy ICP and Cascade Service

Some benchmark pipelines use ICP/indexed retrieval. Start the ICP service before
running those clients.

#### ICP Service

For BioDEX, use the default FAISS backend:

```bash

python vllm/kalypso/icp/vector_service.py
```

For FEVER, use the ColBERT backend. Before starting the service, build a
ColBERT index over the Wikipedia data. Then start the ICP service with the
ColBERT backend:

```bash

python vllm/kalypso/icp/vector_service.py --backend colbert
```

The ColBERT service wrapper is included in
`vllm/kalypso/icp/colbert_wiki.py`. A ColBERT installation, prebuilt index,
and matching TSV collection are still required. For paths other than the
development defaults, pass `--colbert-root`, `--colbert-experiment-root`,
`--colbert-experiment`, `--colbert-index-name`, and `--colbert-collection`.

#### Cascade Model

Cascade/proxy filtering should use a separate vLLM proxy service. 
For example, run a Llama 8B server and configure benchmark clients with a separate `cascade_api_base` and `cascade_model` explicitly if you use cascade operators.

```bash

VLLM_ENABLE_V1_MULTIPROCESSING=0 vllm serve \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --max-model-len 32768 \
  --port 8004
```

## Benchmark

The example clients live in the benchmark directory[`vllm/kalypso/benchmark`](./vllm/kalypso/benchmark).

For detailed information on the experiment setup, please refer to the paper.

The bundled `sample_data/` files contain sample records. The full
datasets are vendored as zips in [`data/full`](./data/full) and are also
available on
[Google Drive](https://drive.google.com/drive/u/0/folders/1N2UvdBGyHPgq5FjdA_FDtCegItCdC8pd).

To run against the full data, set `FINAL_BENCHMARK=1`. The needed archive is
extracted into `data/full/` on first use. Extracted files stay untracked;
only the zips are committed.

```bash
FINAL_BENCHMARK=1 python client_medec_filter_map_map.py \
    --model-name Qwen/Qwen2.5-0.5B-Instruct --port 8000
```

Each dataset's path can still be overridden directly with `MEDEC_CSV`,
`CONTRACT_NLI_CONTRACT_DIR`, `CONTRACT_NLI_HYPOTHESIS_DIR`,
`BIODEX_ARTICLE_DIR`, `BIODEX_REACTION_DIR`, and `FEVER_CLAIMS_CSV`.
The full datasets are sized for GPU servers; on a CPU-only machine expect
minutes per 10 records (see `docs/getting_started/kalypso_cpu.md`).

## Citation

If you use Kalypso, please cite our [paper](https://arxiv.org/abs/2607.23815):

```bibtex
@misc{son2026kalypsorelationalllmserving,
      title={Kalypso: Relational LLM Serving}, 
      author={Hojae Son and Md Ashraful Islam and Huy Gia Cao and Hui Guan and Marco Serafini},
      year={2026},
      eprint={2607.23815},
      archivePrefix={arXiv},
      primaryClass={cs.DB},
      url={https://arxiv.org/abs/2607.23815}, 
}
```


## Contact Us

- Hojae Son <hojaeson@umass.edu>
- Md Ashraful Islam <mdashrafulis@umass.edu>
- Huy Gia Cao <hcao@umass.edu>
- Hui Guan <huiguan@cs.umass.edu>
- Marco Serafini <marco@cs.umass.edu>

## Kalypso benchmark CLI

Run Compose-based benchmark scenarios using the standalone `vllm_bench` package.
See [the integration guide](.vllm_bench/README.md) and
[base.yaml](.vllm_bench/configs/base.yaml) for setup, scripts, model settings, and scenarios.

For upstream history and update instructions, see [Updating from upstream Kalypso](docs/getting_started/upstream_sync.md).
