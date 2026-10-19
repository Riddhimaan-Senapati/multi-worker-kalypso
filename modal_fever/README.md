# FEVER benchmark on Modal

The same FEVER benchmark as the RunPod pod path, run in one Modal
container. `runpod.py` and `docker/runpod/` are unchanged, and `tools/`
gains only an opt-in flag in `setup_runpod.sh`; this is an alternative way
to get the same three services onto three GPUs.

Use it when a suitable pod cannot be placed, or when you want per-second
billing and a volume that outlives the machine.

## How it maps onto the pod layout

`runpod.py` starts its vLLM engines as subprocesses and talks to them over
`127.0.0.1`, so all three services have to share one machine. A Modal
container can hold several GPUs of one type, so the pod's layout carries
over directly:

| GPU | Process | Device selection |
| --- | --- | --- |
| 0 | leader vLLM engine | `runpod.py` sets `CUDA_VISIBLE_DEVICES=0` |
| 1 | worker vLLM engine (`cluster_1w` only) | `runpod.py` sets `CUDA_VISIBLE_DEVICES=1` |
| 2 | cascade model and the ColBERT service | both started with `CUDA_VISIBLE_DEVICES=2` |

The cascade and ColBERT share GPU 2. On a 48 GB card the cascade at
`GPU_MEMORY_UTILIZATION=0.28` takes about 13.4 GB, which leaves room for
the ColBERT searcher.

## Prerequisites

- The `modal` CLI, authenticated (`modal profile current`).
- No local GPU. Everything runs remotely.
- `HF_TOKEN` in the shell only if you want the gated Llama cascade.

## Quick start

From the repository root:

```bash
modal run modal_fever/fever_benchmark.py --action probe
modal run --detach modal_fever/fever_benchmark.py --action build
modal run --detach modal_fever/fever_benchmark.py --action sample
modal run --detach modal_fever/fever_benchmark.py --action full
```

`--detach` keeps the run alive if the local client disconnects. Follow the
logs with `modal app logs kalypso-fever`.

## Actions

| Action | What it does | Rough cost |
| --- | --- | --- |
| `probe` | One GPU for minutes. Runs `tools/setup_runpod.sh`: platform and Python checks, torch/CUDA, the editable install, `pip check`, the vLLM import, and a visible-GPU assertion. | cents |
| `build` | Downloads wiki-pages, converts the corpus, builds the ColBERT index on one GPU. Idempotent, so a rerun resumes the download and keeps the index. | hours on one GPU |
| `sample` | Starts ColBERT and the cascade, then runs the 10-claim sample through `runpod.py`. | minutes |
| `full` | Same as `sample` with the vendored 1000-claim set. | varies; uncalibrated |

Run `probe` first. It is the cheapest way to find out that the image,
CUDA, or the FEVER interpreter is wrong before paying for an index build.

Options for `sample` and `full`:

```bash
modal run --detach modal_fever/fever_benchmark.py --action sample \
  --scenarios single_gpu \
  --repeats 1 \
  --cascade-model Qwen/Qwen2.5-7B-Instruct \
  --total-timeout 3600
```

`--scenarios` takes a comma-separated list here; the entrypoint converts it
to the space-separated form `runpod.py` requires. Other flags:
`--cascade-memory`, `--engine-memory`, `--startup-timeout`.

## What persists

The `kalypso-fever` volume is mounted at `/workspace`:

```
/workspace/
  fever_icp/
    wiki-pages.zip
    collections/wikipedia.tsv
    indexes/wikipedia/indexes/fever_factool_wikipedia_colbert/
    venv/                     # ColBERT's own interpreter and packages
  .cache/huggingface/         # model and ColBERT checkpoint cache
  .cache/vllm/
  results/                    # runpod-<stamp>/ output, same shape as the pod
```

The volume is created on first use. `build` and `benchmark` commit it in a
`finally` block, so a clean failure still keeps the venv and the download.
A first index build that fails deletes its half-built index before the
commit, because `tools/build_fever_icp.sh` treats any index directory as
complete. A run killed by Modal's hard timeout can lose its last writes.
Volume storage bills at $0.09/GiB/month, so around $9/month for 100 GiB
while it exists, whether or not a container runs.

## Choosing a GPU

`KALYPSO_MODAL_GPU` sets the type for every action; the benchmark function
derives its three-GPU request from it:

```bash
KALYPSO_MODAL_GPU=A100-80GB modal run --detach modal_fever/fever_benchmark.py --action build
```

**Modal has no A40.** The closest match is `L40S` (48 GB, Ada generation),
which is the default. `A100-80GB` is the roomiest option if you want more
headroom for the cascade on one card. The three-service split needs about
48 GB per card, so the smaller Modal types (`T4`, `L4`, `A10`) are not
usable without restructuring; the rest are `L40S`, `A100-40GB`,
`A100-80GB`, `RTX-PRO-6000`, `H100`, `H200`, `B200`, `B300`.

Per-GPU list prices, from Modal's pricing page (per second, times 3600):

| GPU | $/hour per GPU | Three GPUs |
| --- | --- | --- |
| L40S | $1.95 | $5.85 |
| A100 40 GB | $2.10 | $6.30 |
| A100 80 GB | $2.50 | $7.50 |

CPU and memory bill separately and are small beside those numbers. A run
bills only while its container is up.

The paper's numbers are A40 numbers. An L40S run measures different
hardware, so treat its timings as their own baseline rather than as a
restatement of the A40 results.

## Cascade model

Default: `Qwen/Qwen2.5-7B-Instruct`, public, no token.

The paper's cascade is `meta-llama/Llama-3.1-8B-Instruct`, which is gated:

```bash
export HF_TOKEN=hf_...
modal run --detach modal_fever/fever_benchmark.py --action sample \
  --cascade-model meta-llama/Llama-3.1-8B-Instruct
```

The entrypoint attaches `HF_TOKEN` as a Modal secret when it is set, so
the token is never written into the script or the logs.

## Notes and gotchas

- **Three GPUs are requested for both scenarios.** The function is declared
  with three GPUs, so `--scenarios single_gpu` still asks for all three. A
  one-GPU variant would need the engine's `--engine-memory` lowered so the
  cascade fits beside it, and the cascade and ColBERT moved to GPU 0; this
  script does not do that yet.
- **The image is built once per change.** It derives from
  `viniciuscsreis/kalypso-runpod:cu129-with-ssh-v2` (9 GB) and runs
  `tools/setup_runpod.sh` against this checkout, so the install and its
  checks have one definition. Change `vllm/` and the next run rebuilds that
  layer.
- **`KALYPSO_ALLOW_CPU_ONLY=1` skips only the GPU assertion** in
  `tools/setup_runpod.sh`, which an image build cannot satisfy. The pod
  default is unchanged, and `probe` runs the same script on a real GPU.
- **FEVER ICP stays on 8081.** The cascade stays on 8004. Both match the
  pod conventions, and `runpod.py` health-checks both before every repeat.
- **Results land on the volume**, at `/workspace/results/runpod-<stamp>/`,
  so a detached run can be inspected after it exits:
  `modal volume ls kalypso-fever results`.

## Status

The harness itself has not completed an end-to-end run on Modal yet. The
image build, the ColBERT index build on a Modal GPU, and a full sample run
are all unverified. Run `probe` first, then `build`, then `sample`, and
treat anything after that as new ground.
