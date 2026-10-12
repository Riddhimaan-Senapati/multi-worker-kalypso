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
`serve_gpu.sh` now checks for the installed editable checkout before launch.

`serve_gpu.sh` selects `/opt/venv` through `KALYPSO_VENV`. The image and SSH
login profile set `HOST=0.0.0.0` so RunPod's HTTP proxy can reach port 8000.
The default model is `Qwen/Qwen2.5-0.5B-Instruct`. Override the model with
`MODEL` and pass vLLM flags through the script:

```bash
MODEL=Qwen/Qwen2.5-0.5B-Instruct bash tools/serve_gpu.sh \
  --gpu-memory-utilization 0.7 --max-model-len 8192
```

The script retains conservative local defaults (`--max-num-seqs 2`,
`--max-num-batched-tokens 512`); tune these explicitly for throughput
experiments. Add `--enforce-eager` when debugging, but it disables CUDA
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

## Automated Kalypso comparison on two GPUs

After `bash tools/setup_runpod.sh`, stop any manually started servers on ports
8000 and 8001. From the checkout, use the installed environment:

```bash
source /opt/venv/bin/activate
python runpod.py --ssh-host POD_PUBLIC_IP --ssh-port EXTERNAL_SSH_PORT
```

The script first runs the Kalypso clients on GPU 0 alone, stops that engine,
then starts a leader on GPU 0 and one remote worker on GPU 1 and repeats the
same clients. The leader also performs inference. Each engine uses tensor
parallel size 1, memory utilization 0.7, and context length 8192. Other serving
settings come from `tools/serve_gpu.sh`. GPU IDs are zero-based; select other
IDs or GPU UUIDs with `--gpus LEADER WORKER`.

Defaults: full datasets, all four clients (MEDEC, Contract-NLI, BioDEX, FEVER),
one repetition, 20-minute startup timeout, 2-hour timeout per benchmark.
For a quick check:

```bash
python runpod.py --sample --benchmarks medec contract-nli
```

Use `--repeats 3` for repeated measurements. Prefix caching remains enabled,
so later repetitions may benefit from cache reuse. No warmup query is sent.
The script records both server request time and client HTTP time; these exclude
server startup and are not accuracy scores. Dataset path overrides are cleared
so both scenarios use the chosen vendored full/sample data.

Every invocation creates a unique `results/runpod-TIMESTAMP/` directory with
`single_gpu/report.md`, `cluster_1w/report.md`, JSON reports, `comparison.md`,
server/client logs, request payloads, full responses, and input/output counts.
A `.tar.gz` archive is created beside it. Failures and missing dependencies are
reported explicitly; the exit code is nonzero if any benchmark did not succeed.
After a client failure, remaining tests in that scenario are blocked and the
servers are stopped to avoid measuring against outstanding work. Ctrl+C and
SIGTERM stop owned processes and preserve partial reports. Existing services
are never terminated. The final message prints an `scp` command to run locally;
provide RunPod's **external mapped SSH port**, not the container's port 22.
Without SSH options, it prints placeholders because the public mapping cannot
be inferred reliably from inside the Pod.

### Retrieval and cascade prerequisites

MEDEC and Contract-NLI only require the main engines. BioDEX uses a FAISS ICP
service, started automatically on CPU on port 8080 when no service is present.
Its dependencies are not in the base RunPod image. Install them into the active
venv using the image's constraints to preserve its Torch stack:

```bash
python -m pip install -c /opt/kalypso/constraints.txt faiss-cpu sentence-transformers
python -m pip check
```

The embedding model is downloaded on first startup. To use an existing service,
set `BIODEX_ICP_ADDRESS` and `BIODEX_ICP_PORT`; it must report backend `faiss`.
The service is restarted for the next scenario when managed by the runner.

FEVER additionally needs an existing **ColBERT Wikipedia index/service** and a
cascade model service. The repository's ColBERT wrapper and prebuilt index are
not bundled (the vector-service CLI defaults refer to the original author's
machine). The runner preserves the original FEVER pipeline and reports it as
blocked unless these services are reachable. It does not substitute a different
retrieval backend or share the tested engines with cascade inference. Configure
existing services before launching the suite, for example:

```bash
export FEVER_ICP_ADDRESS=YOUR_COLBERT_HOST
export FEVER_ICP_PORT=8081
export FEVER_CASCADE_API_BASE=http://YOUR_CASCADE_HOST:8004/v1
export FEVER_CASCADE_MODEL=meta-llama/Llama-3.1-8B-Instruct
python runpod.py --ssh-host POD_PUBLIC_IP --ssh-port EXTERNAL_SSH_PORT
```

Use port 8081 for ColBERT to keep it separate from BioDEX's FAISS service.
The cascade/retrieval services need their own compute capacity; the two tested
GPUs are already allocated at 70% each during the cluster phase.

For a manual two-GPU cluster, the shell launcher now assigns devices separately:

```bash
LEADER_GPU=0 WORKER_GPU=1 GPU_MEMORY_UTILIZATION=0.7 \
  bash tools/start_cluster_1w.sh --gpu --max-model-len 8192
```
