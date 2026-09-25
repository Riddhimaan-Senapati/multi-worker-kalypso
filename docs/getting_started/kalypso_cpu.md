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
