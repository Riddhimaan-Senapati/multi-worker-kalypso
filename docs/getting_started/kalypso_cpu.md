# Run Kalypso locally on CPU

This checkout can run Qwen/Qwen2.5-0.5B-Instruct on a CPU, including
Kalypso semantic queries. Tested on macOS 26.5.1 with 8 GiB RAM and on
Windows WSL2 with Ubuntu 24.04, 10 GiB RAM, and gcc 13.3. Both use Python
3.12. This is a local development configuration; it does not reproduce
NVIDIA GPU performance or exercise CUDA kernels.

## One-time setup

### macOS

The commands below need `python3.12` on PATH. To install it with
[uv](https://docs.astral.sh/uv/), run `uv python install 3.12`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/cpu-build.txt -r requirements/cpu.txt \
    'torchvision==0.24.1' 'torchaudio==2.9.1'
VLLM_TARGET_DEVICE=cpu MAX_JOBS=2 python -m pip install -e . --no-build-isolation
python -m pip check
```

Keep the virtualenv activated for the build. `setup.py` invokes
`cmake`, which pip installs into `.venv/bin`.

Use `cpu-build.txt`, which matches the CPU runtime's PyTorch 2.9.1 requirement.
PyTorch and other dependencies use native Mac wheels. The small vLLM CPU
extension still needs compilation; the successful build on this machine took
about a minute. Linux CUDA wheels and this repository's NVIDIA container cannot
provide native Mac extensions. Keep pip's download cache enabled for reinstalls.

### Windows WSL2

Use an Ubuntu 24.04 WSL2 distro, and keep the checkout on the WSL filesystem
(for example `~/multi-worker-kalypso`), not under `/mnt/c`. The virtualenv and
the compiled extension then live on the Linux filesystem.

The build needs gcc or g++, and `csrc/cpu/utils.cpp` includes `numa.h`.
The `venv` module also needs the `python3.12-venv` package. Install the
packages, then set up the virtualenv:

```bash
sudo apt install -y build-essential python3.12-venv libnuma-dev
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements/cpu-build.txt -r requirements/cpu.txt \
    'torchvision==0.24.1+cpu' 'torchaudio==2.9.1+cpu'
VLLM_TARGET_DEVICE=cpu MAX_JOBS=4 python -m pip install -e . --no-build-isolation
python -m pip check
```

Linux wheels carry a `+cpu` suffix, so pip needs the PyTorch CPU index and the
matching `+cpu` pins for torchvision and torchaudio. `build-essential` provides
gcc; `cmake` and `ninja` come from `requirements/cpu-build.txt`.

Start the server from an attached WSL session. A server that you start with
`nohup` dies when the last console detaches, because WSL restarts the VM.

The checkout fixes two C++ chained comparisons that Apple Clang rejects; gcc
accepts either form. The circular import fix between the API server and
Kalypso's executor is required on every platform. Without it, the server exits
during startup.

## Start and develop

To customize the port or model:

```bash
PORT=8000 bash tools/serve_cpu.sh
# Other models are not covered by the validation below:
MODEL=Qwen/Qwen3-0.6B bash tools/serve_cpu.sh
```

## Smoke checks

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/semantic/healthz
curl --fail http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"What is 2 + 2? Answer with only the number."}],"max_tokens":16,"temperature":0}'
curl --fail http://127.0.0.1:8000/v1/semantic/query \
    -H 'Content-Type: application/json' \
    -d '{"records":["Alice lives in Paris.","Bob lives in London."],"ops":[{"op":"sem_map","args":{"prompt":"Extract the city name. Return only the city name."}}]}'
curl --fail http://127.0.0.1:8000/v1/semantic/pinned
curl --fail-with-body http://127.0.0.1:8000/v1/semantic/query \
    -H 'Content-Type: application/json' \
    -d '{
      "records": [
        "Alice lives in Paris.",
        "I enjoy listening to music.",
        "Bob is visiting London.",
        "The battery needs charging."
      ],
      "ops": [
        {
          "op": "sem_filter",
          "args": {
            "prompt": "The person lives in or is visiting a named city.",
            "max_tokens": 8
          }
        },
        {
          "op": "sem_map",
          "args": {
            "prompt": "Extract the city name from the message. Return only the city name."
          }
        }
      ]
    }'
```

## Run benchmarks in Docker

You need Docker Desktop on a macOS arm64 laptop, or on Windows amd64
through WSL2. No GPU or CUDA is needed.

### Build

```bash
tools/docker_benchmarks.sh build
```

The first build compiles the CPU wheel and downloads the model weights.
The Qwen/Qwen2.5-0.5B-Instruct weights are baked into the image at about
1 GB, so benchmark runs need no network access.

Compile memory is the resource that runs out. Docker Desktop gives its
virtual machine about half of the host's RAM, and each parallel compile
job peaks near 1 GiB. The runner sizes parallelism from that budget.

| Host RAM | Docker VM (default) | Build jobs |
|---|---|---|
| 8 GB | ~4 GB | 2 |
| 16 GB | ~8 GB | 4 |
| 32 GB | ~16 GB | 8 (capped) |

This is where it is needed. On 8 GB machines, such as an 8 GB MacBook
with the default 50% allocation, more than 2 jobs exhaust the VM and the
compilers are killed mid build. Later builds reuse Docker layer and
compiler caches, so they are much faster. If a build still dies with
"cannot allocate memory" or "Killed signal terminated program
cc1plus", lower `MAX_JOBS` further, or raise the Docker Desktop memory
limit under Settings > Resources.

### Serve

```bash
tools/docker_benchmarks.sh serve
```

This starts a detached container, waits for `/health` to answer, and maps
host port 8000 to the container. Set `PORT` to use another host port.

### Cluster

```bash
tools/docker_benchmarks.sh serve --cluster
tools/docker_benchmarks.sh serve --cluster 2
```

`--cluster` starts one leader container plus N worker containers through
Docker Compose. The leader receives requests on host port 8000 and routes
them round-robin to the workers. `bench` and `stop` work the same as with
the single container.

Each engine needs about 2.5 GB of Docker VM memory. Leader plus one
worker fits the default VM of a 16 GB host. Leader plus two workers needs
about 7.5 GB, so raise the Docker Desktop memory limit first on smaller
machines. Two cluster limitations to know. Avoid `--served-model-name` in
cluster mode; the leader's local worker rejects the alias. And prefix
cache reuse across operators is not yet worker-aware, so the cluster is
functionally correct but does not yet deliver the KV-reuse speedup.

### Bench

```bash
tools/docker_benchmarks.sh bench medec
tools/docker_benchmarks.sh bench medec --full
tools/docker_benchmarks.sh bench contract-nli --full
tools/docker_benchmarks.sh bench biodex --full
tools/docker_benchmarks.sh bench fever --full
```

A bench command without `--full` runs the 10-record sample for one of the
four datasets, medec, contract-nli, biodex, or fever. With `--full` it
runs the whole vendored dataset. Full sizes differ per dataset. The medec
and fever datasets hold 1000 rows each, contract-nli holds 607 contracts,
and biodex holds 11,271 reactions.

CPU runtimes for full datasets land in the tens of minutes to hours. For
reference, the medec sample took about 25 seconds and the contract-nli
sample about 10 minutes on an M5 laptop at 8192 context.

### Stop

```bash
tools/docker_benchmarks.sh stop
```

Two limitations apply. First, biodex full runs and every fever run
additionally need the ICP vector service, which the Docker path here does
not start. Its entry point is `../../vllm/kalypso/icp/vector_service.py`.
Second, the first `--full` run extracts each dataset zip under `data/full`.
Extracted files are git-ignored; only the zips are committed.
