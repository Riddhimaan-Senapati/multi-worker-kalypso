# Multi-worker Kalypso

Private repository for the CS 692S group project on extending Kalypso with multi-worker support.

Read the [project proposal](./CS%20692S%20Project%20proposal.pdf).

## Project team

| Name | Email | Group | Project |
| --- | --- | --- | --- |
| Vinicius Clemente de Sousa Reis | vclementedes@umass.edu | 1 | Multi-worker |
| Skye Iley | siley@umass.edu | 1 | Multi-worker |
| Diego Chiang | yuchungchian@umass.edu | 1 | Multi-worker |
| Riddhimaan Senapati | rsenapati@umass.edu | 1 | Multi-worker |

# old Kalypso README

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

For RunPod with precompiled CUDA kernels (no local vLLM CUDA build), see
[the RunPod image instructions](docker/runpod/README.md). The image provides
Python 3.12, PyTorch 2.9.0 + CUDA 12.9 and the vLLM v0.13.0rc4 wheel; clone this
repository inside the Pod and install it with `bash tools/setup_runpod.sh`.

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

The bundled `sample_data/` files hold 10 records per dataset. The full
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
minutes per 10 records (see `docs/getting_started/kalypso_macos.md`).

### Compare coordinators on GPUs or CPU

Run the Python script in the repository environment:

```bash
.venv/bin/python tools/run_and_report_benchmarks.py
.venv/bin/python tools/run_and_report_benchmarks.py --model-fast
.venv/bin/python tools/run_and_report_benchmarks.py --cpu
```

Edit the constants at the top of the script to change `COORDINATORS`, `RUNS`,
`FULL_DATASET`, `OUTPUT_ROOT`, ports, GPUs, or model settings. `--model-fast`
selects `Qwen/Qwen2.5-0.5B-Instruct` instead of the default
`Qwen/Qwen2.5-7B-Instruct`. `--cpu` uses `serve_cpu.sh` for both servers and
always selects the 0.5B model, with `CPU_MODEL` settings: 2 sequences, 512 batched
tokens, and an 8192-token context. `FULL_DATASET = False` uses the 10-record
sample; set it to `True` for the full BioDEX dataset.

GPU mode assumes two CUDA GPUs; CPU mode uses the local CPU installation.
Both modes assume installed dependencies, including
`faiss-cpu`, `sentence-transformers`, and `matplotlib`. The ports are 8000 for
ICP, 8001 for the worker, and 8002 for the leader. GPU mode places the worker on
GPU 1 and the leader on GPU 0; CPU mode runs both on the CPU. ICP starts once.
Both vLLM servers restart between coordinators and stay running for all five
repeats. `single_worker` uses only the leader's engine; the other server is idle.

All subprocess logs stream to the terminal with source labels: cyan for ICP,
yellow for the worker, magenta for the leader, and green for benchmark runs.
The same logs are saved to files without the runner's color codes.

Each `result-YYYY_MM_DD_HH_MM_SS/` directory contains `icp.log`, `summary.json`,
and median/average charts (`runtime_comparison.png` and `.svg`). Each coordinator
subdirectory contains separate `worker.log` and `leader.log` files, client logs
and complete responses (`run_N.log` and `run_N.json`), and `result.json`:

```json
[
  {"run_id": 1, "runtime_sec": 12.34, "similar_to": [1, 4]},
  {"run_id": 2, "runtime_sec": 13.45, "similar_to": [2]},
  {"run_id": 3, "runtime_sec": 11.23, "similar_to": [3, 5]},
  {"run_id": 4, "runtime_sec": 12.12, "similar_to": [1, 4]},
  {"run_id": 5, "runtime_sec": 11.98, "similar_to": [3, 5]}
]
```

After each run, `result.json` is rewritten with updated matching-run lists.
Comparisons use returned row contents, ignoring row order and response metadata
such as IDs and timing; duplicate rows still count. Runtime measures the client
process, excluding server startup. There is no extra warmup or cache reset, and
the first run is included in the statistics. Servers stop on completion, failure,
or Ctrl+C.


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
[base.yaml](.vllm_bench/configs/base.yaml) and [medec.yaml](.vllm_bench/configs/medec.yaml) for setup, scripts, model settings, and scenarios.
