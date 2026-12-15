# Kalypso benchmark integration

The CLI is external. These configs need `vllm-benchmark` v0.1.4 or later (the
published 0.1.1 rejects `volumes`):

```bash
git clone https://github.com/viniciusCSreis/vllm_benchmark
cd vllm_benchmark && git checkout v0.1.4
python -m pip install '.[modal]'
```

## Config files

The configs live in `.vllm_bench/configs/`: `base.yaml`, three reduced-corpus
environments, and the twelve full-FEVER files below.

| File | Purpose |
| --- | --- |
| `configs/base.yaml` | Shared services, engine options, benchmark scripts, and shared scenario definitions |
| `configs/local_arm.yaml` | Local ARM64 image and Qwen 0.5B model |
| `configs/modal_0_5b.yaml` | Modal resources and Qwen 0.5B model |
| `configs/modal_7b.yaml` | Modal resources and Qwen 7B model |

Environment configs merge over `base.yaml`. Use `--config local_arm` on Apple
Silicon or `--config modal_0_5b` / `--config modal_7b` for Modal.
`base.yaml` holds shared definitions and is not a runnable environment by itself.
Change `global_args.model` in an environment file to select another model.
Benchmark selection does not require another config file.

### Full FEVER corpus

Six configs cover the layout-by-GPU matrix on the full 5.4M-document index in
the `kalypso-fever` volume, mounted at `/fever`. Each extends
`modal_full_fever.yaml`, directly or through another cell, and overrides only
the GPU, app name, ColBERT device and memory share.

| Layout | A100-40GB | L40S |
| --- | --- | --- |
| 1 GPU, leader and ColBERT share GPU 0 | `modal_full_fever_single_a100` | `modal_full_fever_single` |
| 2 GPU, leader on GPU 1, ColBERT on GPU 0 | `modal_full_fever_baseline` | `modal_full_fever_baseline_l40s` |
| 3 GPU, worker GPU 0, ColBERT GPU 1, leader GPU 2 | `modal_full_fever` | `modal_full_fever_l40s` |

All run 1,000 claims with Qwen2.5-7B, no cascade, 8192 context, 8 sequences and
1024 batched tokens. `gpu_memory_utilization` is 0.9 with a dedicated GPU and
0.5 when the leader shares one with ColBERT. Only the 3-GPU cells can run a
worker.

Tensor-parallel cells put each engine on two L40S GPUs. vllm_bench pins every
engine to one GPU, so `start_engine.py` reads `gpu_devices` from a service's
`service_args`: one `CUDA_VISIBLE_DEVICES` value per replica, such as
`["0,1", "2,3"]`, or single GPUs, such as `[0, 0, 3]`, to place replicas
yourself. An engine on several GPUs runs with that many as
`tensor_parallel_size`. Setting `tensor_parallel_size` above 1 without
`gpu_devices` is an error.

| Layout | 7B | 14B |
| --- | --- | --- |
| L40S:5, worker GPUs 0-1, ColBERT 2, leader 3-4 | `modal_full_fever_tp2_l40s` | `modal_full_fever_14b_tp2_l40s` |
| L40S:3 baseline, ColBERT 0, leader 1-2 | `modal_full_fever_tp2_baseline_l40s` | `modal_full_fever_14b_tp2_baseline_l40s` |

The 7B TP=2 cells measure tensor parallelism itself, and the 14B cells then
change only the model. Compare them with `modal_full_fever_l40s` and
`modal_full_fever_baseline_l40s` rerun on the same code, not with the paper
rows: `main` dropped the 0.5 admission headroom (`0789acfc9`), so current code
admits twice the KV budget the published runs did, and this branch sums each
worker's reported budget instead of assuming every worker matches the leader. L40S has no NVLink, so TP traffic
crosses PCIe. All engines in a Modal sandbox start at once, so engines that
share a GPU should set `kv_cache_memory_bytes` rather than rely on
`gpu_memory_utilization` profiling.

Each engine writes `layout.json` beside its `startup.json` (in
`data/<benchmark>/<scenario>/run_<n>/services/<engine>/`) with the GPUs, TP size
and memory share it really ran with; `startup.json` shows vllm_bench's own
single-GPU pin, which `gpu_devices` overrides.

To draw the two-page report figures for a cell, pass its run directory and its
baseline's (separate configs, so separate runs):

```bash
python unity_scripts/fever_figures.py --runs   results/modal-full_fever_tp2_l40s/run001   results/modal-full_fever_tp2_baseline_l40s/run001
```

Output goes to the first run's `paper_figures/`. The page flags trials that ran
on mixed card sizes (the 40 vs 80 GiB A100 problem), stacks all workers, and
marks the `kalypso_*` panels "not recorded", since those metrics are gone.

`modal_full_fever_smoke` is 20 claims on one A100-40GB, about $0.05:

```bash
vllm_bench run_scenarios --config modal_full_fever_smoke \
  --benchmark fever_no_cascade_model --scenario baseline
vllm_bench run_scenarios --config modal_full_fever_l40s \
  --benchmark fever_no_cascade_model \
  --scenario baseline round_robin affinity_hash cost_aware lmetric
```

`modal_full_fever_tp2_smoke` is 20 claims on the 14B TP=2 L40S:5 layout, about
$2. Run it once before the TP cells: one coordinator scenario covers
`gpu_devices`, TP=2 startup and the leader's worker-budget fetch, and it leaves
the 14B weights in the model-cache volume so the full cells do not download
them inside the 1800 s startup timeout:

```bash
vllm_bench run_scenarios --config modal_full_fever_tp2_smoke \
  --benchmark fever_no_cascade_model --scenario round_robin
```

A TP cell runs only the coordinator scenarios; its baseline config runs
`baseline` alone, so the baseline does not pay for idle worker GPUs.

The index is already in the volume. To rebuild it, run
`FEVER_ROOT=/fever/fever_icp bash tools/build_fever_icp.sh` on a GPU machine
with the volume mounted. Results land under `results/modal-<name>/runNNN/`.

### Workers on other GPU types

A Modal container has one GPU type, and vllm_bench starts a whole trial in one
sandbox, so its engines all share one type. `tools/modal_mixed_gpu.py` wraps
the CLI (same commands and flags) and moves each replica of a service whose
`service_args.modal_gpu` names a GPU into a sandbox of its own. That is one
string for every replica, or a list with one entry per replica, where `null`
keeps a replica in the main sandbox. `modal_cpu` and `modal_memory` (MiB, default 4 and
32768) size it. It gets the project snapshot and the model cache, not the
config's extra volumes. The leader stays in the main sandbox on `modal.gpu`
and reaches the worker at the satellite's Modal tunnel, an HTTPS URL through
Modal's edge rather than localhost; the client health-checks and scrapes
it there too. `start_engine.py` refuses a `modal_gpu` replica that plain
vllm_bench started beside the leader. Each engine's `layout.json` records
the GPU model and memory it got, and `.provider/sandboxes.json` in each trial
maps services to sandboxes, GPUs and URLs.

| Config | Leader | Worker | Purpose |
| --- | --- | --- | --- |
| `modal_mixed_l40s_a100` | L40S | A100-40GB, own sandbox | Mixed cell |
| `modal_mixed_a100_l40s` | A100-40GB | L40S, own sandbox | Mixed cell reversed |
| `modal_mixed_l40s_l40s` | L40S | L40S, own sandbox | Tunnel control |
| `modal_mixed_l40s_local` | L40S | L40S, same sandbox | In-sandbox control |

All four use fp16 Qwen2.5-7B, three repeats and the same dataset percentages
(MedEC 1, BioDEX 0.5, Contract-NLI 0.25; starting points, not tuned). The
`baseline` scenario starts only the leader. The two controls separate the
tunnel's cost from the GPU mix. Launch from WSL, Linux or macOS: on Windows
vllm_bench's benchmark client sends servers dataset paths with backslashes,
so the wrapper refuses `up`, `run_scenarios` and `run_only` there. Always stop
through the wrapper; plain `vllm_bench down` does not know the satellites,
which then run until `modal.timeout`.

```bash
# WSL; the venv has vllm-benchmark[modal] 0.1.4
export MODAL_CONFIG_PATH=/mnt/c/Users/<you>/.modal.toml
~/venvs/vllm-bench/bin/python tools/modal_mixed_gpu.py run_scenarios \
  --config modal_mixed_l40s_a100 --benchmark medec \
  --scenario baseline round_robin affinity_hash cost_aware lmetric
```

## Build images

The shared CPU/CUDA image is built with
`docker/Dockerfile.kalypso-bench_fast`. It installs separate CPU and CUDA vLLM
wheels, BioDEX's FAISS service dependencies, and FEVER's ColBERT dependencies
from `requirements/kalypso-fever.txt`. ColBERT search extensions are compiled
for CPU and CUDA during the image build; startup does not install packages.
The image includes the CUDA compiler needed for these extensions. The T4
benchmark configs explicitly select `TRITON_ATTN` for the engine.

Build and publish the same Dockerfile once per architecture:

```bash
docker buildx build --platform linux/amd64 \
  -f docker/Dockerfile.kalypso-bench_fast \
  -t viniciuscsreis/kalypso-bench:amd64 --push .

docker buildx build --platform linux/arm64 \
  -f docker/Dockerfile.kalypso-bench_fast \
  -t viniciuscsreis/kalypso-bench:arm --push .
```

For reproducible runs, pin `base_image` to the published image digest. Modal
caches registry images; changing a mutable tag may not refresh a cached layer.
`configs/base.yaml` pins the current published AMD64 image. After publishing a
new image, update that digest to select it; creating a fresh Modal app does not
clear the registry image cache.

Modal mounts its model-cache volume at `/mnt/vllm-bench-cache` and overrides
`HF_HOME`, `VLLM_CACHE_ROOT`, and `XDG_CACHE_HOME` to use it. This mount path is
separate from caches baked into the Docker image. The GPU Dockerfile explicitly
sets `PIP_CACHE_DIR` so package downloads use the BuildKit pip cache mount.

`run_session` looks up the deployed app by name and creates it if missing, so a
run survives a dropped client connection and a stopped app self-heals on the next
lookup. The CLI collects service logs and stops its sandboxes when the run
completes or is interrupted.

ICP dependencies are in `requirements/kalypso-icp.txt` for BioDEX's FAISS
service and HTTP clients, and `requirements/kalypso-fever.txt` for ColBERT and
the optional FEVER cascade.
All services use the selected environment's image. ICP has no separate image;
its embeddings run on CPU by default. In `modal_0_5b.yaml`, BioDEX sets
`overwrite_global_args: {gpu_memory_utilization: 0.8, icl_gpu: true}` to reserve
room for CUDA embeddings alongside the leader. FAISS search stays on CPU.
`start_icp.py` records the embedding device in `startup.json`; `icl_gpu` is an
ICP setting. The engine startup script explicitly selects its supported vLLM
arguments from the resolved service settings.
Both engine and ICP `startup.json` files include the environment passed to their
launch command, with common credential variables redacted. Engine shell launchers
may apply additional defaults after this snapshot is saved.
FEVER's ColBERT backend uses the bundled `data/full/fever_with_indexes.zip`.
Startup extracts its retrieval assets and supplies the `FEVER_COLBERT_*` paths
automatically. See [the FEVER notes](../data/fever_readme.md) for provenance,
configuration, and the reduced-corpus benchmark limitations.

## Select benchmarks and scenarios

Both `up` and `run_scenarios` require benchmark and scenario selectors. Singular/plural
flags are aliases; each accepts names or `'*'` alone. Quote wildcards so the
shell does not expand them into filenames.

```bash
# Every MedEC scenario on Apple Silicon:
vllm_bench run_scenarios --config local_arm --benchmark medec --scenarios '*'
# Baseline across every benchmark:
vllm_bench run_scenarios --config local_arm --benchmark '*' --scenario baseline
# Every benchmark/scenario on Modal:
vllm_bench run_scenarios --config modal_7b --benchmarks '*' --scenarios '*'
# A subset:
vllm_bench run_scenarios --config modal_7b --benchmark medec contract_nli --scenario round_robin cost_aware
# Start one scenario and stream logs:
vllm_bench up --config local_arm --benchmark medec --scenario baseline
vllm_bench down
```

A named scenario must exist in every selected benchmark or the entire command
fails before changing infrastructure. A wildcard selects each benchmark's own
scenarios. `up` must resolve to one benchmark/scenario pair; use `up -d` to leave
it running in the background. `down` uses saved state and needs no selectors.
The benchmark is spelled `medec`; the baseline scenario is named `baseline`.

The benchmarks are `medec`, `biodex`, `contract_nli`,
`fever_with_cascade_model`, and `fever_no_cascade_model`. All reference the shared
`baseline`, `round_robin`, `affinity_hash`, `cost_aware`, and `lmetric` scenarios
by name.
Scenarios define the coordinator and engine services: leader for baseline,
leader plus worker otherwise. Benchmark `services` add dependencies to each
scenario: BioDEX adds `icp`, both FEVER benchmarks add `fever_icp`, and
`fever_with_cascade_model` also adds `cascade`. Overlapping service names start
only once. Worker replicas come from `base.yaml`.

### FEVER retrieval and cascade

Both FEVER benchmarks sample claims from `data/full/fever.zip` using
`script_args.dataset_percentage`. The cascade variant starts a separate model
server with `start_engine.py`, using `services.cascade.service_args` to override global engine options.
The cascade model is explicitly `Qwen/Qwen2.5-0.5B-Instruct`, with
`max_num_seqs: 1`; other services continue to inherit global settings.
The adapter passes the helper model and internal service URL into the query;
its reachability check uses the client-facing URL. The no-cascade variant starts
no helper and uses ordinary semantic filtering. Both save `response.json`.

Cascade filtering also requires `litellm`, included in `requirements/kalypso-fever.txt`;
rebuild images that predate this dependency.

`start_icp.py` selects FAISS for `icp` and ColBERT for `fever_icp`.
FEVER automatically extracts the minimal archive into writable temporary
storage before loading its index. It sets the collection, wrapper, index root,
index name, experiment, and root environment values and records them in
`startup.json`. You can supply custom `FEVER_COLBERT_*` values through service
`environment`; provide all four path variables to use external assets without
unpacking the bundled archive.

Both ICP backends default to CPU and `/opt/venv-cpu`. Set `icl_gpu: true` in
service arguments (or benchmark global overrides) to select `/opt/venv` and CUDA.
The shared image supplies both runtimes and precompiled ColBERT extensions.
Rebuild and publish the image before using the new FEVER startup.

```bash
vllm_bench run_scenarios --config local_arm \
  --benchmarks fever_with_cascade_model fever_no_cascade_model \
  --scenarios baseline round_robin affinity_hash cost_aware lmetric
```

Each selected benchmark/scenario/repeat gets fresh services. Results stay under
`results/<provider>-compare_coordinators/runNNN/`, including the resolved config,
project snapshot, selected trial manifest, per-service output, and reports:

```bash
vllm_bench report results/local-compare_coordinators/run001
```

`report` uses saved files and needs no selectors or environment config.
Use `--current-dir /path/to/multi-worker-kalypso` to run commands from elsewhere.

## Run one benchmark against existing services

`run_only` runs one benchmark/scenario once, regardless of configured `runs`.
It leaves external services and any environment started with `up` running.
Repeat `--service-url NAME=URL` using service names from `base.yaml`:

```bash
vllm_bench run_only --config local_cpu \
  --benchmark fever_with_cascade_model --scenario baseline \
  --service-url leader=https://leader.example.com:8000 \
  --service-url cascade=https://cascade.example.com:8000 \
  --service-url fever_icp=https://retrieval.example.com:8080 \
  --dataset-path /data/fever/fever_claims_sample_1000_data.csv
```

`fever_no_cascade_model` needs only leader and fever_icp for baseline. Other
scenarios also require worker. Use the same URLs only when both the client and
Kalypso servers can reach them. ICP queries preserve HTTP(S) schemes, ports, and
URL prefixes; deploy the updated Kalypso code for this full-URL support.
Scenario selection records the configured coordinator; configure that coordinator
on the existing leader yourself. Model names in `global_args` and `service_args`
must match those served remotely.

For `--dataset-path`, MedEC and FEVER expect the full CSV filename. BioDEX expects
a directory containing `articles_500` and `reactions`; Contract-NLI expects a
directory containing `contracts` and `hypotheses`. These paths belong to the
servers: the adapter does not sample, upload, or inspect them locally. Without
this option, adapters still prepare sampled local inputs; external services must
share those local paths. Service URLs alone do not transfer datasets.

You can run `up -d`, then copy its printed `run_only` command. For local Docker
services with a mounted project, the command includes
`--service-project-dir /workspace/project`. This maps sampled inputs under the
host project's `results/` directory into the same project mount inside containers.
For other existing services, supply `--dataset-path` or a shared project mapping
that matches their filesystem. `run_scenarios` manages fresh services
for each trial using the shared startup/readiness and shutdown routines and the
same single-trial executor. It replaces the previous `run` command.

External results are saved under `results/external-compare_coordinators/runNNN/`,
including benchmark logs, responses, metrics, and reports. No image or startup
script is required for external-only configs; no server logs or GPU samples are
collected from external services.

## Startup and scripts

The providers supply the CLI wrapper: Compose mounts it read-only, and Modal
copies it into the image. Images need no CLI installation or custom entrypoint.
Startup runs your configured script, samples GPU usage, and handles shutdown.
No packages are installed when services start.

Keep `skip_volume_mount` false. Compose mounts the project; Modal uploads a
snapshot. Engine startup overlays current fork Python sources on the image's
matching installed wheel, excluding host binaries. Missing wheel-provided Python
files (including FlashAttention wrappers) and native libraries are linked into
the overlay; files supplied by the fork take precedence. The separate
`docker/Dockerfile.kalypso` targets vLLM 0.29.0 and is not a matching native base
for this historical fork's full source overlay.

`start_engine.py` starts the leader, workers, and cascade model using the resolved
service arguments and Kalypso worker routing. Since providers replace the image
entrypoint, the script selects `/opt/venv` when a GPU is available or
`/opt/venv-cpu` otherwise, and restarts itself with that environment's Python
before preparing the engine. Images without that environment keep the caller's
Python. It delegates source overlays, GPU
selection and validation, argument formatting, and startup metadata to
`bench_util.start_engine()`, which invokes `tools/serve_cpu.sh` or `tools/serve_gpu.sh`.
Both launchers use the caller's Python environment without activating `.venv`;
benchmark startup supplies its own Python executable to preserve the image
runtime. It checks CUDA availability and vLLM's selected platform before loading
a model when a GPU is allocated. CPU startup defaults to 256 MiB of KV cache per
engine (`VLLM_CPU_KVCACHE_SPACE=0.25`). Override it through service `environment`
settings when more cache is needed. Docker Desktop on macOS does not expose
NVIDIA GPUs. The local CPU configs explicitly select `bfloat16` to preserve their
previous CPU dtype while allowing per-service overrides.

The shared `benchmark.py` adapter selects the client using
`enviroment.benchmark`, prepares selected datasets in the trial directory,
and saves the complete response. Scripts read typed trial fields and `Service`
attributes from `enviroment`; runtime operations remain in `bench_util`.
The adapter declares dataset record paths and client input variables; `bench_util.prepare_dataset()` handles CSV and file sampling. `bench_util`
translates dataset paths and service addresses into the correct provider paths.
The vendored dataset archives are unchanged. Runtime state is in
`.vllm_bench/state.json`; use `down` to stop an active environment.

The shell launchers accept arbitrary vLLM flags after their default options, so
explicit CLI flags override defaults. Common defaults can also be set through
`MODEL`, `DTYPE`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `SERVER_HOST`, and `PORT`.
CPU startup additionally accepts `SWAP_SPACE`; GPU startup accepts
`GPU_MEMORY_UTILIZATION`. `MAX_NUM_BATCHED_TOKENS` is optional: if neither it nor
`--max-num-batched-tokens` is supplied, vLLM chooses its default. Benchmark YAML
`global_args` and per-service `service_args` are forwarded as CLI flags, including
the currently configured 512 batch-token limit.

```bash
MAX_MODEL_LEN=8192 MAX_NUM_BATCHED_TOKENS=256 tools/serve_cpu.sh --max-num-seqs 1
tools/serve_gpu.sh --max-num-batched-tokens 1024 --gpu-memory-utilization 0.45
```
