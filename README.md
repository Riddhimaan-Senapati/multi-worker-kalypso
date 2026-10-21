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

### HTTP upload benchmark image

Build the dependency image without copying the project source:

```bash
docker build --platform linux/amd64 \
  -f docker/Dockerfile.waiting_http_server -t kalypso-upload:cu129 .
```

The container listens on HTTP port 8080. Send the current project with
`python3 tools/upload_project.py URL`. The server extracts the uploaded
`.tar.gz`, executes `container_startup.sh`, and streams the logs back to the
client. The startup script installs the uploaded fork using the image's
precompiled vLLM wheel, validates GPU access, and starts the benchmarks.

See [HTTP upload instructions](docker/upload/README.md) for container startup,
authentication, RunPod configuration, and persistent results.

### Run the HTTP upload image on Modal

Build the reusable dependency image, run the printed push command, then submit the current
project through the HTTP upload flow:

```bash
python -m pip install modal
modal setup
./build_modal_docker.sh
docker push viniciuscsreis/kalypso-runpod:modal-base
./run_modal.sh --sample --model-fast --runs 1
```

The build script uses `docker/Dockerfile.waiting_http_server` and saves the
image tag in `.cache/modal/image-ref.txt`. It only builds locally and prints
the push command; publish the image manually before starting a Modal run. Each run creates a
`project.tar.gz` snapshot using `tools/upload_project.py`. Modal mounts that
snapshot and the Python upload client at container startup, starts the image's
HTTP server on port 8080, and calls the client against `http://127.0.0.1:8080`.
The server executes the uploaded `container_startup.sh`, including local fork
installation from the saved wheel. No public HTTP endpoint is required.

Benchmark options such as `--benchmark medec`, `--model-fast`, `--sample`,
`--runs 1`, `--coordinators single_worker`, and `--gpu H100:2` are preserved.
Use `./run_modal.sh --smoke-test` to validate GPU access and imports without
running benchmarks. The default allocation is two L40S GPUs, 8 CPU cores,
32 GiB RAM, and a 24-hour timeout. GPU runs use your Modal account's credits.

The launcher keeps the remote execution detached and syncs results every five
minutes into `results/modal/<run-id>/`. Results and model caches use separate
persistent Modal Volumes. To resume downloads after closing the terminal:

```bash
./run_modal.sh --watch RUN_ID
./run_modal.sh --download-only RUN_ID
```

Direct `modal run tools/run_modal_benchmarks.py ...` uses the same HTTP upload
path. Set `KALYPSO_MODAL_IMAGE` to override the saved image reference.
Source changes require a new upload; dependency changes require rebuilding
and publishing the dependency image. See the
[launcher instructions](tools/kalypso_bench/README.md#detached-runs-with-periodic-downloads)
for download recovery and completion behavior.

### Compare coordinators on GPUs or CPU

Run the Python script in the repository environment:

```bash
.venv/bin/python tools/run_and_report_benchmarks.py
.venv/bin/python tools/run_and_report_benchmarks.py --model-fast
```

Edit the constants at the top of the script to change `COORDINATORS`, `RUNS`,
`FULL_DATASET`, `OUTPUT_ROOT`, ports, or model settings. `--model-fast`
selects `Qwen/Qwen2.5-0.5B-Instruct` instead of the default
`Qwen/Qwen2.5-7B-Instruct`. When no CUDA GPUs are available, the script uses
`serve_cpu.sh` for both servers and
always selects the 0.5B model, with `CPU_MODEL` settings: 2 sequences, 512 batched
tokens, and an 8192-token context. `FULL_DATASET = False` uses the 10-record
sample; set it to `True` for the full BioDEX dataset.

GPU selection respects `CUDA_VISIBLE_DEVICES`; CPU mode uses the local CPU installation.
Both modes assume installed dependencies, including
`faiss-cpu`, `sentence-transformers`, and `matplotlib`. The ports are 8000 for
ICP, 8001 for the worker, and 8002 for the leader. With two or more visible GPUs,
the leader uses the first and the worker uses the second. With one visible GPU,
both share it with 0.5 GPU memory utilization each. CPU mode runs both on the CPU. ICP starts once.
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

 modal run tools/run_modal_benchmarks.py --smoke-test