# Kalypso development on Apple Silicon

This checkout can run Qwen/Qwen2.5-0.5B-Instruct on the Mac CPU, including
Kalypso semantic queries. Tested with macOS 26.5.1, 8 GiB RAM, Python 3.12,
and the Xcode Command Line Tools. This is a local development configuration;
it does not reproduce NVIDIA GPU performance or exercise CUDA kernels.

## One-time setup

One tim setup:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/cpu-build.txt -r requirements/cpu.txt \
    'torchvision==0.24.1' 'torchaudio==2.9.1'
VLLM_TARGET_DEVICE=cpu MAX_JOBS=2 python -m pip install -e . --no-build-isolation
python -m pip check
```

Use `cpu-build.txt`, which matches the CPU runtime's PyTorch 2.9.1 requirement.
PyTorch and other dependencies use native Mac wheels. The small vLLM CPU
extension still needs compilation; the successful build on this machine took
about a minute. Linux CUDA wheels and this repository's NVIDIA container cannot
provide native Mac extensions. Keep pip's download cache enabled for reinstalls.

This checkout includes fixes for two C++ chained comparisons rejected by Apple
Clang and a circular import between the API server and Kalypso's executor.

## Start and develop

```bash
./tools/run_macos.sh
```

The server listens on `http://127.0.0.1:8000`. Stop it with Ctrl-C.
The launcher uses FP16, a 2048-token context, two concurrent sequences, four CPU
threads, prefix caching, and a 1 GiB KV cache. GPU memory utilization is replaced
by the CPU-specific `VLLM_CPU_KVCACHE_SPACE` setting (integer GiB).
Model weights download on first use and are cached under the usual Hugging Face
cache directory. The Qwen2.5-0.5B weights have already been downloaded locally.

The install is editable: after Python changes, restart the server without
reinstalling. Only rebuild after changing the C++ extension or its build inputs.
Activate the environment for other commands with `source .venv/bin/activate`.

To customize the port or model:

```bash
PORT=8000 bash tools/serve_macos.sh
# Other models are not covered by the validation below:
MODEL=Qwen/Qwen3-0.6B bash tools/serve_macos.sh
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

Validation in this checkout used `PORT=8001 ./tools/run_macos.sh` to create a new
environment, build the CPU extension, and start the server. `pip check` passed,
both health endpoints returned HTTP 200, chat returned `4`, and the semantic map
returned `Paris` and `London`, with an empty pin registry afterward.
The installed package versions are recorded locally in `.venv/installed-macos.txt`.

ICP retrieval and cascade filtering require separate services and were not part
of this setup. The optional FAISS service additionally needs `faiss-cpu` and
`sentence-transformers`; ColBERT needs its external code and prepared index.
