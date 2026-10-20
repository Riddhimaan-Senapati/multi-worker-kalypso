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

### RunPod benchmark image

Build the combined CUDA, SSH, and benchmark image from the repository root:

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.runpod -t kalypso-runpod:cu129 .
```

`Dockerfile.runpod` starts from
`viniciuscsreis/kalypso-runpod:cu129-with-ssh-v2`, reusing its CUDA, Torch,
virtual environment, and pinned vLLM wheel. The missing ICP and matplotlib
dependencies are installed in a separate cached layer before `COPY . .`.
Rebuild with the same command after editing code: only the source copy and
offline editable installation rerun. Keep the builder's cache between builds.
To use another compatible base, pass `--build-arg BASE_IMAGE=your-image:tag`.

The original build from NVIDIA CUDA is preserved as
`docker/Dockerfile.runpod-base`. Use it when rebuilding the dependency
environment itself, then pass that image as `BASE_IMAGE` for subsequent updates.
The RunPod-specific `.dockerignore` excludes host virtual environments, Git
metadata, caches, secrets in `.env` files, and previous results from the context.
Dataset archives and sample data are included.

`setup_runpod.sh --skip-gpu-check` runs during the build to install the local
fork. No setup command is needed on startup. The entrypoint starts SSH and
executes `python tools/run_and_report_benchmarks.py` by default:

```bash
mkdir -p results
docker run --rm --gpus all --ipc=host \
  -p 2222:22 -e PUBLIC_KEY="$(cat ~/.ssh/id_ed25519.pub)" \
  -v "$PWD/results:/workspace/multi-worker-kalypso/results" \
  -v kalypso-cache:/workspace/.cache \
  kalypso-runpod:cu129
```

The benchmark automatically uses up to two visible CUDA GPUs, shares a single
GPU between both servers, or uses the CPU if no CUDA GPUs are available. Arguments such as
`--model-fast` can be appended after the image name. On RunPod, use this image
with GPUs as needed, expose SSH port 22 over TCP, set `PUBLIC_KEY` to your SSH public
key, and leave the start command empty to use the benchmark default. Mount a
persistent volume for results and model caches as needed. SSH accepts public
keys only. The container exits when the benchmark finishes; append
`sleep infinity` to keep it running for interactive work, or `bash` for a shell
with `docker run -it`. Inside a running GPU container,
`bash tools/setup_runpod.sh` also performs the full GPU/import validation.

### Smaller RunPod image

`docker/Dockerfile.runpod-slim` copies `/opt/venv` from the existing `v4`
image into a clean CUDA **base** image. It uses PyTorch's pip-installed NVIDIA
libraries instead of carrying the full system CUDA runtime as well. The saved
vLLM wheel is mounted only during installation and is absent from the final
image, along with the dependency image's old source tree and layer history.
GCC and Python headers remain available for Triton's runtime driver adapter.

The local validation build reported **6.39 GB CONTENT SIZE**, compared with
**12.5 GB** for `v4` (about 49% smaller). Docker's DISK USAGE can be higher
after layers are unpacked; compare CONTENT SIZE between the two images.

```bash
docker buildx build --platform linux/amd64 \
  -f docker/Dockerfile.runpod-slim \
  -t viniciuscsreis/kalypso-runpod:v5-slim --load .
```

Use the same command after source edits. Dependencies remain cached; only the
source copy and offline editable install rerun. The first build copies the
large Python environment once. Keep the dependency tag stable, and publish
new application tags instead of overwriting `v4`.

Validate this variant on a GPU before replacing the current image:

```bash
docker run --rm --gpus all \
  viniciuscsreis/kalypso-runpod:v5-slim \
  python -c "import torch, vllm._C; import vllm.entrypoints.openai.api_server; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

Also run the benchmark on the intended GPU, since kernel loading happens at
runtime. To retain the full system CUDA libraries for comparison, add
`--build-arg RUNTIME_IMAGE=nvidia/cuda:12.9.1-runtime-ubuntu24.04` when building.
To publish, replace `--load` with `--push`. Exact size depends on compression
and the packages in the dependency image; no fixed size reduction is promised.
The slim image does not retain `/opt/vllm-wheel`, so `setup_runpod.sh` is a
build-time step for this variant. Source updates should use another image build.

### Run the published image on Modal

The launcher uses Modal's [registry image support](https://modal.com/docs/guide/existing-images),
[GPU allocation](https://modal.com/docs/guide/gpu), and
[persistent Volumes](https://modal.com/docs/guide/volumes).
Publish `viniciuscsreis/kalypso-runpod:v5-slim` to Docker Hub first; Modal pulls
from the registry, not from your local Docker image store.

```bash
python -m pip install modal
modal setup

# Check GPU visibility, CUDA imports, and a small GPU operation first.
modal run tools/run_modal_benchmarks.py --smoke-test

# Run all coordinator benchmarks with two L40S GPUs.
modal run tools/run_modal_benchmarks.py

# Optional: smaller model, another GPU allocation, and a shorter timeout.
modal run tools/run_modal_benchmarks.py --model-fast --gpu A100-80GB:2 --timeout-hours 6
```

The default allocation is `L40S:2`, 8 CPU cores, 32 GiB RAM, and a 24-hour
execution timeout. `--gpu L40S` requests a single GPU, which the benchmark
shares between leader and worker. To keep running after closing the terminal,
use `modal run --detach tools/run_modal_benchmarks.py`.
GPU execution uses your Modal account's credits/billing.

The image's SSH entrypoint is cleared for Modal. The launcher runs the benchmark
using `/opt/venv/bin/python` and the code already included in the image, with
live console output. It does not run `setup_runpod.sh` or reinstall dependencies.
Each invocation has a unique directory in the `kalypso-benchmark-results`
Volume, including `console.log`, run metadata, per-service logs, and reports.
The separate `kalypso-model-cache` Volume persists Hugging Face and vLLM caches.
Logs are explicitly committed on success and ordinary subprocess failures.

The launcher prints the exact download command for each run, for example:

```bash
modal volume ls kalypso-benchmark-results
modal volume get kalypso-benchmark-results RUN_ID ./results/modal/RUN_ID
```

To use another published tag (including `v4`), set it locally before running:

```bash
KALYPSO_MODAL_IMAGE=viniciuscsreis/kalypso-runpod:v4 \
  modal run tools/run_modal_benchmarks.py
```

For source changes, rebuild/push a new image tag and select it with
`KALYPSO_MODAL_IMAGE`; this launcher does not upload your local project tree.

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