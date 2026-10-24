# Kalypso benchmark integration

The standalone CLI lives in `../vllm_benchmark`. Install it locally while the
package is unpublished:

```bash
python -m pip install -r requirements/kalypso-benchmark-cli.txt
```

## Config files

The project uses exactly four config files:

| File | Purpose |
| --- | --- |
| `configs/base.yaml` | Shared services, engine options, benchmark scripts, and shared scenario definitions |
| `configs/local_cpu.yaml` | Local AMD64 CPU image and Qwen 0.5B model |
| `configs/local_cpu_arm.yaml` | Local ARM64 CPU image and Qwen 0.5B model |
| `configs/modal.yaml` | Modal resources, CUDA image, and Qwen 0.5B model |

Environment configs merge over `base.yaml`. The default is `local_cpu`; use
`--config local_cpu_arm` on Apple Silicon or `--config modal` for Modal.
`base.yaml` holds shared definitions and is not a runnable environment by itself.
Change `global_args.model` in an environment file to select another model.
Benchmark selection does not require another config file.

## Build images

```bash
# Both CPU architectures (built sequentially):
MAX_JOBS=2 tools/docker_benchmarks.sh build cpu_all
# AMD64 CPU only:
MAX_JOBS=2 tools/docker_benchmarks.sh build cpu
# ARM64 CPU (Apple Silicon):
MAX_JOBS=2 tools/docker_benchmarks.sh build cpu_arm
# CUDA for Modal:
tools/docker_benchmarks.sh build cuda
```

CPU builds compile this fork through `docker/Dockerfile.cpu`, then add project
assets and dependencies through `docker/Dockerfile.kalypso_bench_cpu`. They produce
`kalypso-bench:cpu` and `kalypso-bench:cpu_arm`. `MAX_JOBS` limits compilation
parallelism. The last CPU build is also tagged `kalypso-bench:latest` for the
legacy `serve`/`bench` commands.

The GPU build uses `docker/Dockerfile.kalypso-bench_gpu` directly. It installs
CUDA PyTorch and the precompiled vLLM wheel for revision
`55f1fc1b1b4044e5b5055c968cf6d956a865476f`, without compiling vLLM.
It produces `viniciuscsreis/kalypso-bench:cuda` for Linux AMD64. `MAX_JOBS` does
not affect this build. The image has CUDA runtime libraries, without `nvcc`.
`modal.yaml` explicitly selects `attention_backend: TRITON_ATTN` for the T4:
FlashAttention 2 does not support this GPU, and automatic selection would use
FlashInfer, which may compile kernels through `nvcc` during warmup. Triton uses
its own compiler toolchain. All coordinator scenarios use this same backend.

Publish the image before running Modal:

```bash
docker push viniciuscsreis/kalypso-bench:cuda
```

For reproducible runs, replace `base_image` in `modal.yaml` with the pushed
`viniciuscsreis/kalypso-bench@sha256:...` digest. Modal caches registry images;
changing a mutable tag does not guarantee a new image will be pulled.

Modal mounts its model-cache volume at `/mnt/vllm-bench-cache` and overrides
`HF_HOME`, `VLLM_CACHE_ROOT`, and `XDG_CACHE_HOME` to use it. This mount path is
separate from caches baked into the Docker image. The GPU Dockerfile explicitly
sets `PIP_CACHE_DIR` so package downloads use the BuildKit pip cache mount.

Project dependencies are in `requirements/kalypso-bench.txt`, including
`requirements/kalypso-icp.txt` for BioDEX's FAISS service and HTTP clients.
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
FEVER's ColBERT retrieval backend requires a separate setup and Wikipedia index;
the vendored FEVER archive contains claims only.

## Select benchmarks and scenarios

Both `up` and `run_scenarios` require benchmark and scenario selectors. Singular/plural
flags are aliases; each accepts names or `'*'` alone. Quote wildcards so the
shell does not expand them into filenames.

```bash
# Every MedEC scenario on Apple Silicon:
vllm_bench run_scenarios --config local_cpu_arm --benchmark medec --scenarios '*'
# Baseline across every benchmark:
vllm_bench run_scenarios --config local_cpu_arm --benchmark '*' --scenario baseline
# Every benchmark/scenario on Modal:
vllm_bench run_scenarios --config modal --benchmarks '*' --scenarios '*'
# A subset:
vllm_bench run_scenarios --config modal --benchmark medec contract_nli --scenario round_robin cost_aware
# Start one scenario and stream logs:
vllm_bench up --config local_cpu_arm --benchmark medec --scenario baseline
vllm_bench down
```

A named scenario must exist in every selected benchmark or the entire command
fails before changing infrastructure. A wildcard selects each benchmark's own
scenarios. `up` must resolve to one benchmark/scenario pair; use `up -d` to leave
it running in the background. `down` uses saved state and needs no selectors.
The benchmark is spelled `medec`; the baseline scenario is named `baseline`.

The benchmarks are `medec`, `biodex`, `contract_nli`,
`fever_with_cascade_model`, and `fever_no_cascade_model`. All reference the shared
`baseline`, `round_robin`, `affinity_hash`, and `cost_aware` scenarios by name.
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

Cascade filtering also requires `litellm`, included in `requirements/kalypso-bench.txt`;
rebuild images that predate this dependency.

`start_icp.py` selects FAISS for `icp` and ColBERT for `fever_icp`. Provide the following
service environment values in an environment config, using paths that exist
inside the container or Modal snapshot:

```yaml
services:
  fever_icp:
    environment:
      FEVER_COLBERT_WIKI_PATH: /workspace/vllm/path/to/lotus
      FEVER_COLBERT_EXPERIMENT_ROOT: /workspace/vllm/path/to/colbert_indexes
      FEVER_COLBERT_COLLECTION: /workspace/vllm/path/to/wikipedia.tsv
      FEVER_COLBERT_ROOT: /workspace/vllm/path/to/ColBERT
      FEVER_COLBERT_INDEX_NAME: fever_factool_wikipedia_colbert
      FEVER_COLBERT_EXPERIMENT: wikipedia
```

The wiki path must supply `ColbertWiki.py`; install its ColBERT dependencies in
the service image and supply the matching prepared Wikipedia index and collection.
The startup script reports missing paths explicitly. The claims archive alone
is insufficient to run retrieval, and the BioDEX FAISS service does not load a
Wikipedia index.

```bash
vllm_bench run_scenarios --config local_cpu_arm \
  --benchmarks fever_with_cascade_model fever_no_cascade_model \
  --scenarios baseline round_robin affinity_hash cost_aware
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
