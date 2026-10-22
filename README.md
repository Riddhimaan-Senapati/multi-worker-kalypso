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

### Run benchmarks on Modal

Build and publish the reusable image, then submit the current project:

The Modal CLI asks questions by default. Flags prefill answers. For automation,
add `--non-interactive` and optionally `--config path/to/run.yaml` (or inline YAML/JSON).
Each execution saves its resolved settings, including interactive answers, to
`tools/bench_v2/cli/run_cli_last_run.yaml`. The YAML comments list coordinator names, GPU IDs, and option meanings. Repeat
them without questions:

```bash
python tools/bench_v2/cli/run_cli.py --rerun
```

Set `dataset_percentage` to any fraction greater than 0 and at most 1:
`0.1` uses 10%, `0.2` uses 20%, and `1` uses all input records. The CLI prepares
that subset before uploading to Modal. Record counts round up, and selection
uses the first records in dataset order so all coordinators/repeats receive the
same inputs. BioDEX scales articles while retaining the complete reaction
reference table; MedEC scales CSV rows. Original dataset ZIPs are unchanged.

Additional CLI flags override saved settings, for example
`--rerun --dataset-percentage 0.2`.
Downloads and remote worker execution do not overwrite the last-run settings.
Each result also saves the executed configuration, including CLI overrides, as
`data/run.yaml`. Modal keeps this snapshot on the results volume for recovery.
Reproduce a specific saved run with:

```bash
python tools/bench_v2/cli/run_cli.py --non-interactive --config results/modal/v2/r001_biodex/data/run.yaml
```

```bash
python -m pip install modal
modal setup
./tools/modal/docker/build_modal_docker.sh
python tools/bench_v2/cli/run_cli.py --dataset-percentage 0.1 --model Qwen/Qwen2.5-0.5B-Instruct --runs 1
```

The build script uses `tools/modal/docker/Dockerfile.modal` and builds
and pushes `viniciuscsreis/kalypso-runpod:latest` for `linux/amd64`.
Each run creates a reproducible `project.tar.gz` snapshot
using `tools/modal/project_archive.py`. Modal mounts this file in every GPU container
with `Image.add_local_file(..., copy=False)`, so source changes do not rebuild the
image. The fork is installed against the precompiled vLLM wheel during image
build. Each GPU function overlays the current source at the stable
`/opt/kalypso-project` path and runs `tools/modal/docker/container_startup.sh` without reinstalling.
Rebuild and publish after changing dependencies, packaging, or native code;
ordinary Python source edits still use the mounted archive.

Compilation caches persist across trials with identical source archives and GPU/
PyTorch/CUDA stacks. Leader and worker use separate cache directories. These
compiler artifacts do not preserve request prefix caches: servers still restart
for every trial.

All benchmark runs always use `--enforce-eager`, skipping compilation and CUDA
graph capture for faster startup. No extra flag is needed; the positive
`--enforce-eager` flag remains accepted by `run_cli.py` for compatibility.
Eager mode can reduce inference throughput. Run configurations record
`enforce_eager: true` and an empty CUDA graph capture-size list.

Benchmark options such as `--benchmark medec`, `--model Qwen/Qwen2.5-0.5B-Instruct`, `--dataset-percentage 0.1`,
`--runs 1`, `--coordinators single_worker`, and `--gpu H100:2` are preserved.
Trials default to two L40S GPUs, except `single_worker`,
which automatically requests one GPU of the same type. Each trial has 8 CPU cores,
32 GiB RAM, and a 24-hour timeout. GPU runs use your Modal account's credits.

Modal automatically submits one independent GPU job per coordinator and repeat.
No parallelism flag is needed: `python tools/bench_v2/cli/run_cli.py --runs 3` submits 15 trials
(all five configurations), while
`python tools/bench_v2/cli/run_cli.py --runs 1 --coordinators round_robin,affinity_hash` submits two.
The default `--runs 5` submits 25 trials. Actual overlap depends on account GPU
limits and capacity. Each job keeps its benchmark client, leader, worker, and
BioDEX ICP on localhost; `single_worker` omits the worker and MedEC omits ICP.
Required services start concurrently, and the benchmark waits for all of them
to become healthy. Every trial uses a fresh container and fresh prefix caches.
No Docker rebuild is needed for this change.

The laptop submits and polls GPU jobs directly; there is no remote CPU function.
Each GPU container owns its full benchmark lifecycle through the mounted
`tools/modal/docker/container_startup.sh` and Python runner. After saving results and stopping its
services, the function returns and Modal releases its single-use container.
New runs are saved in `results/modal/v2/r001_biodex`, `r002_medec`, and so on.
The counter is one greater than the highest existing run number across benchmarks,
with at least three digits for sorting. The folder includes the benchmark name.
Remote volume paths use unique timestamp/random IDs, so deleting a local folder
cannot collide with an older remote run. `data/.local-run.json` stores the mapping;
numbered names still work with `--download-only`.

```text
results/modal/v2/r001_biodex/
├── images/
│   ├── final_report/   # Latency, cache hits, engine load, throughput, task totals
│   └── by_time/        # Task queues, token progression/rates, GPU usage
└── data/               # Config, JSON/CSV/JSONL, logs, source archive, raw trials
```

GPU trials save measurements only. Once the app stops, the laptop downloads the
trial data and generates one combined set of PNG charts. SVG and `summary.md`
files are not generated, and there is no duplicate `result-parallel` tree.
`data/trials/<coordinator>/run_<repeat>/` retains the measurements needed to
regenerate the report. Partial runs use the same layout.

Keep the laptop awake and connected. Ctrl+C cancels unfinished jobs, allows
up to 45 seconds for cleanup and result commits, force-stops any stragglers,
confirms that the run's app is stopped, and then downloads saved partial files.
Repeated Ctrl+C does not interrupt this cleanup. Results and model caches stay
in persistent Modal Volumes. To retry a download later:

```bash
python tools/bench_v2/cli/run_cli.py --non-interactive --download-only v2/r001_biodex
```

Direct `modal run tools/modal/run_modal_benchmarks.py ...` uses the same mounted archive
and `viniciuscsreis/kalypso-runpod:latest` image.
Source changes require a new upload; dependency changes require rebuilding
and publishing the dependency image. See the
[launcher instructions](tools/kalypso_bench/README.md#parallel-runs-with-periodic-downloads)
for download recovery and completion behavior.

### Compare coordinators on GPUs or CPU

Set the model ID and vLLM options directly in `run_cli_last_run.yaml`:

```yaml
model: Qwen/Qwen2.5-7B-Instruct-AWQ
model_args:
  max_model_len: 8192
  max_num_seqs: 128
  max_num_batched_tokens: 8192
  gpu_memory_utilization: 0.95
  dtype: float16
  quantization: awq
  attention_backend: TRITON_ATTN
```

`max_model_len` includes input and output tokens. `max_num_seqs` controls concurrent
sequences, and `max_num_batched_tokens` controls the scheduler token budget.
Set `quantization: null` for unquantized models and `attention_backend: null`
for automatic backend selection. The model and settings are passed to every
Modal trial and saved in its metadata. Eager mode remains enabled.

Repeat the saved configuration with `python tools/bench_v2/cli/run_cli.py --rerun`.
The CLI also accepts `--model MODEL_ID` and a YAML/JSON `--model-args` mapping.
For example, `--rerun --model-args '{max_model_len: 4096}'` changes the context
length while keeping the other saved model settings.

For CPU runs, choose `--provider local` and explicitly configure a suitable
model and limits, such as the 0.5B model with `max_num_seqs: 2`,
`max_num_batched_tokens: 512`, and `max_model_len: 8192`.

GPU selection respects `CUDA_VISIBLE_DEVICES`; CPU mode uses the local CPU installation.
Both modes assume installed dependencies, including
`faiss-cpu`, `sentence-transformers`, and `matplotlib`. The ports are 8000 for
ICP, 8001 for the worker, and 8002 for the leader. With two or more visible GPUs,
the leader uses the first and the worker uses the second. With one visible GPU,
both share it with GPU memory utilization capped at 0.5 per engine. CPU mode runs both on the CPU.
ICP starts only for BioDEX and restarts with each trial. MedEC automatically
skips ICP, with no extra flag. Startup logs list the services actually launched.
Both vLLM servers restart before every repeat, so each run starts with an empty
prefix cache. Model loading and server startup happen before query timing begins.
`single_worker` starts only the leader's engine.

All subprocess logs stream to the terminal with source labels: cyan for ICP,
yellow for the worker, magenta for the leader, and green for benchmark runs.
The same logs are saved to files without the runner's color codes.

Each `result-YYYY_MM_DD_HH_MM_SS/` directory contains `summary.json`,
and median/average charts (`images/final_report/runtime_comparison.png`). Each coordinator
subdirectory contains server and monitoring logs in `run_N_servers/`
(`worker.log`, `leader.log`, `workers.log`, and `icp.log` when required), client logs and complete responses
(`run_N.log` and `run_N.json`), and `result.json`:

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