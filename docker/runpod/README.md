# Kalypso development image for RunPod

This image provides Python 3.12 on Ubuntu 24.04, PyTorch `2.9.0+cu129`,
torchvision `0.24.0+cu129`, torchaudio `2.9.0+cu129`, and the precompiled
vLLM `0.13.0rc4` wheel from commit
`55f1fc1b1b4044e5b5055c968cf6d956a865476f`. It targets **linux/amd64**
NVIDIA Pods such as the A40 used in the previous deployment.

The image installs the repository's build/common/CUDA requirements, including
Numba, Ray and FlashInfer, plus `datasets` and `bc` for the structured output
benchmark. Torch's CUDA variant is constrained during dependency resolution.
Hugging Face's optional `hf_transfer` downloader is disabled.

The repository and model weights are downloaded after the Pod starts. The
wheel is retained in `/opt/vllm-wheel`, so installing a cloned checkout copies
compiled extensions locally instead of building CUDA kernels. Python changes
remain editable. Changes to CUDA/C++ kernels require a matching native build.
This environment is for the historical v0.13 fork, independently of the
v0.29 port in `docker/Dockerfile.kalypso`.

## Build and publish

From the repository root, substitute your Docker Hub namespace:

```bash
docker buildx build --platform linux/amd64 \
  -f docker/Dockerfile.runpod \
  -t YOUR_DOCKERHUB_USER/kalypso-runpod:cu129 --load .

docker login
docker push YOUR_DOCKERHUB_USER/kalypso-runpod:cu129
```

On an Apple Silicon Mac, `--platform linux/amd64` is required. Building on
a native x86 Linux host avoids emulation overhead. No GPU is required for
the image build. The initial build still downloads several GB of CUDA,
Torch and vLLM packages; subsequent builds reuse Docker layers. No vLLM
CUDA compilation occurs. The exact resolved Python packages are saved at
`/opt/kalypso/image-packages.txt`; pins cover the core compatibility stack,
not every transitive dependency across future rebuilds.

## RunPod template

For SSH over TCP, use the thin upgrade below as the template image.

Create a **Pod template** with:

| Setting | Value |
| --- | --- |
| Container image | `YOUR_DOCKERHUB_USER/kalypso-runpod:cu129-with-ssh-v2` |
| Docker/start command | Leave empty to use the image's default |
| Exposed TCP ports | `22` |
| Exposed HTTP ports | `8000` |
| Volume mount path | `/workspace` |
| Container disk | Start with 40 GB for the image and packages |
| Volume disk | Start with 30 GB for checkout, small models and results; enlarge for larger models |
| Environment | `PUBLIC_KEY`: your SSH public key if not populated by RunPod |

Use a GPU host whose NVIDIA driver supports CUDA 12.9. The image cannot
upgrade the host driver. Leave sufficient shared memory available for vLLM;
for a local Docker run the example below sets `--shm-size=8g`.

The startup script always starts key-only SSH on `0.0.0.0:22` and
keeps the container alive with `sleep infinity`. It accepts `PUBLIC_KEY`
or the per-Pod override `SSH_PUBLIC_KEY`, and preserves existing entries
in `/root/.ssh/authorized_keys`. Without an authorized key the daemon still
listens, but login is unavailable until a key is supplied. Server host keys
are generated at runtime. Logs are at `/var/log/sshd.log`.
This is an interactive
development image; it does not start a model automatically. It does not
include Jupyter. Use the SSH command shown by RunPod after deployment.
If the registry is private, configure its credentials in RunPod.

## Upgrade the existing image with SSH (no dependency rebuild)

The `docker/Dockerfile.runpod-ssh` image extends `kalypso-runpod:cu129`.
It copies the startup script and SSH configuration, removes baked server
host keys, and installs `python3.12-dev` for Triton runtime compilation.
OpenSSH is already installed in the base. It performs no pip installs and
no CUDA or Torch rebuilds. The build compiles a tiny C syntax check including
`Python.h` to verify the headers are available.

```bash
docker buildx build --platform linux/amd64 \
  -f docker/Dockerfile.runpod-ssh \
  -t viniciuscsreis/kalypso-runpod:cu129-with-ssh-v2 --load .
docker push viniciuscsreis/kalypso-runpod:cu129-with-ssh-v2
```

If the base is only available from your registry, pass
`--build-arg BASE_IMAGE=viniciuscsreis/kalypso-runpod:cu129`.
Use the new tag in the RunPod template; leave the start command empty so
the image's entrypoint starts SSH. Expose **22 as TCP**, and select a Pod
supporting a **public IP** (enable public IP when choosing Community Cloud).
Register your public key in RunPod Credentials and check that `PUBLIC_KEY`
is set, or explicitly set `SSH_PUBLIC_KEY` to the contents of a `.pub` file.
`EXPOSE 22` in a Dockerfile alone does not configure RunPod's port mapping.

The [official SSH guide](https://docs.runpod.io/pods/configuration/use-ssh)
requires an SSH daemon, a public IP and TCP port 22. In **Connect → SSH over
exposed TCP**, copy the public IP and mapped external port; that external
port is generally different from 22.

To reuse a local GitHub SSH key through agent forwarding, run locally:

```bash
# Use the key registered with GitHub; ensure an ssh-agent is running.
ssh-add ~/.ssh/id_ed25519
ssh -A -i ~/.ssh/id_ed25519 -p EXTERNAL_PORT root@POD_PUBLIC_IP
```

Then inside that SSH session:

```bash
ssh-add -l
cd /workspace
git clone git@github.com:Riddhimaan-Senapati/multi-worker-kalypso.git
cd multi-worker-kalypso
bash tools/setup_runpod.sh
bash tools/serve_gpu.sh --gpu-memory-utilization 0.7
```

The outer SSH login uses the key authorized in RunPod; the agent must also
contain a key authorized with GitHub. These may be different keys. Use the
Git SSH URL shown above: an HTTPS clone does not use the forwarded SSH agent.
No private key needs to be copied into the Pod. Forward the agent only to
Pods you trust, since processes in that Pod can use it during the session.

If SSH over TCP does not appear, first check the Pod's public IP and `22/tcp`
mapping. From the web terminal, `pgrep -a sshd` and
`cat /var/log/sshd.log` show whether the daemon started. After changing the
template image, deploy a Pod using the new tag; existing Pods do not
automatically switch to it.

SSH upgrade validation passed locally: real TCP key authentication,
forwarded-agent authentication through a nested SSH connection, login after
container restart without duplicate authorized keys, `SSH_PUBLIC_KEY`
override, and an SSH banner with no injected key while password login stays
disabled. Image inspection confirmed that every original CUDA/Torch/vLLM
layer is reused unchanged. Temporary test containers, keys and agent were
removed after verification. The new tag is built locally; publish it with
the `docker push` command above before selecting it in RunPod.

References: [RunPod custom templates](https://docs.runpod.io/pods/templates/create-custom-template),
[vLLM precompiled installation](https://docs.vllm.ai/en/v0.14.0/getting_started/installation/gpu/),
and [NVIDIA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

## Inside the Pod

Clone this repository (authenticate interactively for the private repo):

```bash
cd /workspace
git clone https://github.com/Riddhimaan-Senapati/multi-worker-kalypso.git
cd multi-worker-kalypso
bash tools/setup_runpod.sh

bash tools/serve_gpu.sh --gpu-memory-utilization 0.7
```

The setup script installs into `/opt/venv` using `--no-deps` and
`--no-build-isolation`, then checks dependencies, the source checkout,
CUDA extensions, API imports and GPU visibility. All dependencies are
already in the image. The existing lazy imports in `vllm_executor.py`
address the previous circular import; no manual patch is needed.
Install once after cloning, and rerun setup when switching checkouts.
Only one checkout is installed in the shared environment at a time.
If dependency requirements change, rebuild the image.

Run `setup_runpod.sh` before the first launch of each cloned checkout, even
though the image already has upstream vLLM installed. Otherwise the `vllm`
console script can load the image's package while model-inspection subprocesses
load the uninstalled checkout from the working directory. Errors mentioning
`/opt/venv/.../site-packages/vllm` alongside your checkout and missing
`vllm._C` or `vllm._version` indicate this mixed installation. Rerun setup;
it reuses the local precompiled wheel and requires no image rebuild.
`setup_runpod.sh` checks for the installed editable checkout. `serve_gpu.sh`
then runs vLLM with the caller's interpreter.

`serve_gpu.sh` uses `VLLM_PYTHON`, then the active `VIRTUAL_ENV`, then
`KALYPSO_VENV`, `/opt/venv`, or the checkout's `.venv`. The image and SSH
login profile set `HOST=0.0.0.0` so RunPod's HTTP proxy can reach port 8000.
The default model is `Qwen/Qwen2.5-0.5B-Instruct`. Override the model with
`MODEL` and pass vLLM flags through the script:

```bash
MODEL=Qwen/Qwen2.5-0.5B-Instruct bash tools/serve_gpu.sh \
  --gpu-memory-utilization 0.7 --max-model-len 8192
```

The script keeps the conservative `--max-num-seqs 2` default. Batch tokens
follow vLLM unless `MAX_NUM_BATCHED_TOKENS` or the matching CLI flag is set;
tune these explicitly for throughput experiments. Add `--enforce-eager` when debugging, but it disables CUDA
graphs and changes the performance being measured.

Model and compilation caches live in `/workspace/.cache`, persisting with
the workspace volume. For gated models, supply `HF_TOKEN` at runtime in
the shell that launches vLLM. Do not put credentials into the Dockerfile.

In a second terminal:

```bash
cd /workspace/multi-worker-kalypso
source /opt/venv/bin/activate
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"Say hello."}],"max_tokens":32}'

bash benchmarks/run_structured_output_benchmark.sh \
  --model Qwen/Qwen2.5-0.5B-Instruct --total-seconds 5 --max-new-tokens 64
```

After the smoke test, use `--total-seconds 90 --max-new-tokens 300` for
six QPS levels with about nine minutes of scheduled arrivals, plus request
drain time. JSON results are written under
`benchmarks/structured_output_benchmark_results/`.

## Local GPU smoke test

On a Linux x86 NVIDIA Docker host:

```bash
docker run --rm -it --gpus all --shm-size=8g -p 8000:8000 \
  -v "$PWD:/workspace/multi-worker-kalypso" \
  YOUR_DOCKERHUB_USER/kalypso-runpod:cu129 bash
# Inside the container:
cd /workspace/multi-worker-kalypso
bash tools/setup_runpod.sh
bash tools/serve_gpu.sh --gpu-memory-utilization 0.7
```

GPU inference must be verified on the target Pod. A successful Docker build
only validates package installation and the pinned Torch/CUDA versions.

Validation performed: the `linux/amd64` image was built locally on Apple
Silicon as `kalypso-runpod:cu129`; dependency checks and the build's
Python/Torch/CUDA/vLLM assertions passed. Dockerfile checks, shell syntax,
and the serving script's environment/argument handling passed. An additional
local container startup/CLI check was stopped while Docker Desktop was still
preparing the container, so runtime startup and GPU inference remain unverified.


## Missing Python.h at startup

If Triton reports `fatal error: Python.h: No such file or directory`, install
the Python 3.12 development headers in the existing Pod:

```bash
apt-get update
apt-get install -y --no-install-recommends python3.12-dev
cd /root/multi-worker-kalypso  # Or your checkout under /workspace.
GPU_MEMORY_UTILIZATION=0.7 bash tools/serve_gpu.sh
```

The `cu129-with-ssh-v2` image includes these headers. Precompiled vLLM CUDA
extensions still use small Triton C/Python adapters compiled at runtime;
installing the headers supports that step without rebuilding vLLM.
Using `GPU_MEMORY_UTILIZATION=0.7` sets the script's default directly and
avoids the duplicate-argument warning from passing the same flag twice.

The v2 image build and the GCC check including `Python.h` passed locally.
Layer inspection confirmed that all layers from the previous SSH image
were reused. GPU startup after this header fix must be verified on the Pod.

## Automated Kalypso benchmarks on A40 GPUs

The runner now defaults to **Qwen/Qwen2.5-7B-Instruct** with the `a40-7b`
profile. Both server scripts accept `--model MODEL_ID` or `MODEL=MODEL_ID`;
`runpod.py --model` overrides `MODEL` and the profile. The cluster forwards the
same model to both engines. Standalone CPU/GPU serving retains its small-model
fallback; select the model and memory settings explicitly for manual 7B serving.

After `bash tools/setup_runpod.sh`, use the installed Python environment:

```bash
source /opt/venv/bin/activate
bash tools/benchmark_a40_7b.sh --estimate
bash tools/benchmark_a40_7b.sh \
  --ssh-host POD_PUBLIC_IP --ssh-port EXTERNAL_SSH_PORT
```

This runs full MEDEC three times on a single GPU, then three times on leader +
worker. Its **30-minute global budget** and **15-minute per-request limit** are
spending limits, not predicted completion times. With only one A40 available:

```bash
bash tools/benchmark_a40_7b.sh --scenarios single_gpu
```

To select a different model or run larger workloads:

```bash
bash tools/benchmark_a40_7b.sh --model Qwen/Qwen2.5-14B-Instruct --estimate
bash tools/benchmark_a40_7b.sh --suite large --repeats 1 --total-timeout 7200
# The general runner accepts the same model and tuning options:
python runpod.py --model Qwen/Qwen2.5-7B-Instruct --suite short --total-timeout 1800
```

### A40 7B throughput starting profile

| Setting | `a40-7b` default | Purpose |
| --- | --- | --- |
| GPU memory utilization | **0.95** | Reserve most VRAM for weights, execution and KV cache |
| Maximum sequences | **128** | Allow batching while bounding concurrent sequences |
| Batched tokens | **16384** | Larger prefill batches for throughput |
| Context length | **32768** | Accommodate full Contract-NLI documents |
| Precision | **FP16, unquantized** | Keep one precision across both scenarios |
| Tensor parallel size | **1 per engine** | One complete model per A40 |
| Prefix caching / chunked prefill | **Enabled** | Reuse prefixes and split long prefills into batches |
| BioDEX embeddings | **CPU** | Keep GPU VRAM available for the main 7B model |

These are **unmeasured starting settings**, not a proven optimum on this fork.
Increasing batches can reduce performance or cause memory pressure. The remaining
5% (roughly 2.4 GB on a nominal 48 GB card) gives headroom for allocations outside
vLLM. Setting 1.0 is not a useful throughput target: memory reservation and GPU
compute utilization are different metrics. Keep GPUs dedicated to these engines;
co-located retrieval/cascade models need a smaller memory fraction or separate GPUs.
FP16 weights alone are approximately 15 GB; the rest includes execution and KV cache.

Every setting can be overridden, for example:

```bash
bash tools/benchmark_a40_7b.sh --max-num-seqs 256 --max-num-batched-tokens 16384
bash tools/benchmark_a40_7b.sh --gpu-memory-utilization 0.9 --max-num-batched-tokens 8192
```

The choices follow the [vLLM optimization guidance](https://docs.vllm.ai/en/v0.14.0/configuration/optimization/)
and the [Qwen 7B model card](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct).
CUDA graphs remain enabled; no CPU offloading or weight quantization is added.

### Measure batch sizes on your A40

The calibration script tests `(sequences, batched tokens)` of **64/8192**,
**128/16384**, and **256/16384**, sequentially on one GPU. Each trial gets a fresh
engine. It uses full MEDEC by default and three requests per trial:

```bash
python tools/tune_a40_7b.py --estimate
python tools/tune_a40_7b.py --gpu 0 --budget 1800
# Longer documents may favor different batches; calibrate the target workload:
python tools/tune_a40_7b.py --benchmark contract-nli \
  --budget 7200 --trial-timeout 1800 --repeats 2
```

`--budget` is shared across trials, including startups; cleanup/report writing
may extend it. The script writes `results/tune-a40-TIMESTAMP/tuning.json` and all
original runner reports. It reports first-request latency separately and ranks
**cached-repeat median latency** only among completed configurations with matching
output-count vectors. Different counts are excluded from the reference comparison.
Equal counts do not establish equal accuracy or equivalent work. No candidate is
selected without at least two comparable completed trials. Validate the chosen
configuration on the target benchmark and on the two-engine cluster before calling
it optimal. Ctrl+C stops the active runner, which saves partial results.

### Estimates after changing models

`--estimate` is offline and does not start servers or probe GPUs. **No completed
7B run exists in the current logs, so its latency and full-suite ETA are unknown.**
Do not scale the old times by parameter count: filtering changes downstream work,
and GPU batching/cache behavior changes with model size. The old 20–50-minute
projection and 60–120-minute pilot allowance do not predict the 7B runtime.
The 30/120-minute limits in the commands above are explicit experiment budgets.

The [calibration file](../../tools/runpod_estimates.json) keeps the historical
0.5B observations and marks the 7B profile uncalibrated. Numeric request estimates
are suppressed when model, batches, memory fraction, context or dataset size differ.
To inspect the historical profile explicitly:

```bash
python runpod.py --profile a40-0.5b --suite all --estimate
```

Other GPU IDs/UUIDs can be selected with `--gpus LEADER WORKER`. The default cluster
uses GPU 0 for the leader and GPU 1 for its worker; the leader also performs inference.
`--scenarios single_gpu` only requires the leader GPU to exist.

### Historical 0.5B runtime estimates from the October 12 experiment

These historical numbers apply only to `a40-0.5b`, not the new default 7B.
Times below exclude server startup and refer to one full-data request. Both
scenarios are run sequentially; do **not** assume the cluster halves the time.

| Benchmark | Single A40 | Leader + worker | Evidence |
| --- | --- | --- | --- |
| MEDEC, 1000 records | **13.732 s measured** | **16.194 s measured** | Completed with 13 and 14 output rows, respectively |
| Contract-NLI, 607 contracts × 17 hypotheses | **6–15 min provisional** | **8–25 min provisional** | Both attempts exceeded their 150 s client-process cap; extrapolated, low confidence |
| BioDEX, 500 articles / 11,271 reaction labels | **Unknown** | **Unknown** | CPU index build was interrupted; no completed GPU-embedding comparison |
| FEVER, 1000 claims | **Unknown / prerequisites missing** | **Unknown / prerequisites missing** | No completed run; requires ColBERT Wikipedia index and cascade model services |

With model weights already downloaded, allow **30–60 seconds per engine startup**.
There are three engine startups in the normal comparison: one single engine,
then the cluster's worker and leader. This gives approximately **2–4 minutes for
MEDEC alone**, including startup, or a provisional **20–50 minutes for MEDEC plus
Contract-NLI**. Restarts after failures add more startup time. Initial downloads,
cache compilation, retrieval setup and repeated measurements are additional.

The Contract-NLI ranges are an extrapolation, not completed measurements. At
cancellation, the last scheduler snapshots showed these queue counts:

| Scenario | Stage 1 waiting / running | Stage 2 waiting / running |
| --- | --- | --- |
| Single GPU | 239 / 2 | 2327 / 458 |
| Cluster | 329 / 73 | 57 / 989 |

An illustrative model assumes every finished contract creates 17 join tasks
and that all joined rows have equal cost. It gives about 3437 completed join
tasks for single GPU and 2439 for the cluster out of a potential 10,319, implying
about 7.5 and 10.6 minutes at a constant rate. The documented ranges are wider
because filtering, retries, output length and changing stage budgets violate
those assumptions. Queue counts are not exact completion counters.

**A reliable ETA for all four benchmarks is not available from these logs.**
For another calibration campaign of the three locally runnable benchmarks,
reserve a **60–120 minute budget**, rather than treating that allowance as a
predicted finish time. FEVER must be timed after its external services are ready;
Wikipedia index construction is outside the estimate. Three repetitions roughly
multiply the request portion by three, but cache reuse can make repeats faster.

### Suites and cost limits

- `--suite short` (default): MEDEC.
- `--suite large`: MEDEC, Contract-NLI, BioDEX.
- `--suite all`: all four clients, including FEVER.
- `--benchmarks ...` overrides the suite selection.

To plan and run the larger workloads with a 120-minute work budget (not an ETA):

```bash
python runpod.py --suite large --estimate --total-timeout 7200
python runpod.py --suite large --total-timeout 7200 \
  --timeout medec=900 --timeout contract-nli=3600 --timeout biodex=3600 \
  --ssh-host POD_PUBLIC_IP --ssh-port EXTERNAL_SSH_PORT
```

For all four, after configuring FEVER's services:

```bash
python runpod.py --suite all --estimate --total-timeout 7200
python runpod.py --suite all --total-timeout 7200 \
  --timeout contract-nli=1800 --timeout biodex=1800 --timeout fever=1800
```

Per-benchmark defaults are 900 seconds for MEDEC and 3600 seconds for the other
clients. `--benchmark-timeout SECONDS` changes all limits; repeated
`--timeout NAME=SECONDS` options take precedence. The global `--total-timeout`
includes model/service startup, indexing and clients. It stops new work and
interrupts the active client when expired. Checks occur during startup and
client polling; a network health check can delay detection by up to three
seconds. Cleanup and report/archive writing follow the work budget; allow about
40 additional seconds for forced process cleanup. A budget may expire before
the entire suite completes, which is reported explicitly.

After a client failure or timeout, the runner stops its engines and starts fresh
ones for the next benchmark. This prevents outstanding requests contaminating
the next measurement while still attempting the rest of the suite. Use
`--fail-fast` to block remaining tests in that scenario instead. Startup failures
block the rest of that scenario. Missing retrieval prerequisites are reported
as blocked without loading engines solely for that benchmark. Existing services
are never terminated.

Exit codes: 0 when every selected test succeeded; 1 for failures, request timeouts
or blocked tests; 124 when the global budget expires; 130 for interruption.
Ctrl+C/SIGTERM preserve partial reports and stop owned processes. The runner stops
model/service processes; **it does not stop the RunPod or its billing**.

### Reports and reproducibility

Every invocation creates a unique `results/runpod-TIMESTAMP/` directory and a
`.tar.gz` beside it. It includes per-scenario and combined Markdown/JSON reports,
`comparison.md`, `estimate.json`, commands' configuration and Git state,
server/client logs, complete request payloads and responses, input/output counts,
service startup durations, elapsed client time and configured limits.
`gpu.csv` samples GPU utilization and memory every two seconds; HTTP metadata
contains UTC timestamps to separate requests from startup samples. Engine
restarts have distinct logs such as `leader-restart-2.log`.

Prefix caching remains enabled. No warmup query is sent; `--repeats 3` can reuse
cache, so compare first requests and repeats separately. Dataset overrides are
cleared to ensure both scenarios select the same vendored full/sample tree.
Response counts can differ, and equal counts alone do not establish equal work.
The clients measure execution time, not accuracy against a ground-truth answer.

The final message prints an `scp` command for the archive. Supply RunPod's public
SSH IP and **external mapped SSH port**, not the container's port 22. Without
those options the command contains placeholders. The public mapping cannot be
reliably inferred from `SSH_CONNECTION` inside the container.

### Retrieval prerequisites

MEDEC and Contract-NLI only require the main engines. For BioDEX, the runner
starts a FAISS ICP service on port 8080 if none is present. Install its dependencies
in the active venv, preserving the image's Torch constraints:

```bash
python -m pip install -c /opt/kalypso/constraints.txt faiss-cpu sentence-transformers
python -m pip check
```

The `a40-7b` profile defaults to `--icp-gpu cpu`. The historical `a40-0.5b`
profile uses `--icp-gpu auto`, placing embeddings on the leader GPU. Explicit
`--icp-gpu auto` or a GPU ID/UUID enables GPU embeddings; lower the vLLM memory
fraction when sharing a GPU, and validate memory use before running the suite.
The service is started before fresh engine profiling when required, so memory
used by the embedding model is visible during profiling. With the tested 0.5B
model and utilization 0.7, an A40 leaves approximately 13 GiB outside vLLM;
larger models and batches require their own memory validation. GPU embeddings
have not yet completed a full BioDEX comparison in the recorded experiment.

`--icp-http-timeout 600` is the default inside the runner. It sets
`KALYPSO_ICP_HTTP_TIMEOUT` for the indexed join/search calls, avoiding the old
60-second HTTP cutoff during a large CPU index build. Standalone Kalypso calls
retain their original 60-second default. The benchmark and global limits still
apply. Use `BIODEX_ICP_ADDRESS` and `BIODEX_ICP_PORT` for an existing FAISS service.

FEVER needs a separate **ColBERT Wikipedia index/service** and **cascade model**.
The original ColBERT wrapper/index are not bundled. The runner preserves the
original pipeline and reports missing services as blocked. For example:

```bash
export FEVER_ICP_ADDRESS=YOUR_COLBERT_HOST
export FEVER_ICP_PORT=8081
export FEVER_CASCADE_API_BASE=http://YOUR_CASCADE_HOST:8004/v1
export FEVER_CASCADE_MODEL=meta-llama/Llama-3.1-8B-Instruct
python runpod.py --suite all --total-timeout 7200
```

Keep ColBERT on a separate port from BioDEX's FAISS service. External cascade and
retrieval compute are outside the two tested engines and their budget estimates.

The same FEVER pipeline also runs on Modal, in one container with three GPUs
and a persistent volume. That harness is additive and leaves this pod path
unchanged; see [modal_fever/README.md](../../modal_fever/README.md).

#### Provisioning the ColBERT service on the pod

`tools/build_fever_icp.sh` installs everything FEVER retrieval needs into its
own venv at `$FEVER_ROOT/venv` (default `/workspace/fever_icp`). ColBERT's
pinned dependencies differ from Kalypso's, so the service does not run in
`/opt/venv`. The script downloads the 1.7 GB wiki-pages corpus, keeps article
abstracts as `collections/wikipedia.tsv` through `tools/prepare_fever_data.py`,
and builds a binarized ColBERT index with `torch==2.9.0+cu129` matching the
pod's CUDA. It is re-runnable: the download resumes and an existing index is
kept. Index construction runs on the GPU and takes hours on a single A40; it
happens once and is outside the benchmark budget.

```bash
bash tools/build_fever_icp.sh
```

In a second terminal, serve the retrieval side and copy the two exports it
prints; `runpod.py` health-checks that address and port before every FEVER
repeat and reports FEVER rows as blocked while the service is missing.

```bash
bash tools/serve_fever_icp.sh   # port 8081 by default, see FEVER_ICP_PORT
```

The cascade model is a normal vLLM process on the pod. Llama 3.1 is gated, so
pass `HF_TOKEN` in that shell (`tools/serve_gpu.sh` accepts `--model`).

```bash
CUDA_VISIBLE_DEVICES=1 PORT=8004 GPU_MEMORY_UTILIZATION=0.28 \
  HF_TOKEN=... bash tools/serve_gpu.sh --model meta-llama/Llama-3.1-8B-Instruct
```

Memory: the `a40-7b` profile reserves 0.95 of each A40 for its engine, which
leaves nothing for the cascade process. Run FEVER scenarios at that memory
level only with a third GPU for the cascade, or lower
`--gpu-memory-utilization` for a FEVER comparison so the cascade fits beside
the engine on the same card.


### Manual two-GPU cluster

```bash
LEADER_GPU=0 WORKER_GPU=1 GPU_MEMORY_UTILIZATION=0.95 \
MAX_NUM_SEQS=128 MAX_NUM_BATCHED_TOKENS=16384 MAX_MODEL_LEN=32768 \
STARTUP_TIMEOUT=1200 bash tools/start_cluster_1w.sh --gpu \
  --model Qwen/Qwen2.5-7B-Instruct --enable-chunked-prefill
```

Each process sees only its assigned GPU. `STARTUP_TIMEOUT` bounds readiness
checks. `serve_gpu.sh` selects `KALYPSO_VENV`, then an active `VIRTUAL_ENV`, then
`/opt/venv` if present, otherwise the checkout's `.venv`. The shell script retains
small-GPU batch defaults unless overridden through the variables above or CLI flags.

### Historical 0.5B parameter measurements

| Sequences / batched tokens per GPU | First MEDEC request (s) | Repeat with cache available (s) |
| --- | --- | --- |
| 2 / 512 (previous single-GPU run) | 21.554 | Not measured |
| 32 / 4096 | 14.400 | 6.865 |
| 128 / 8192 | 13.711 | 6.553 |

These individual measurements motivated the A40 runner defaults. They are not
proof of a universal optimum for other models or workloads.
