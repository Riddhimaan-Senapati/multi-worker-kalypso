# FEVER benchmark on Modal

The same FEVER benchmark as the RunPod pod path, run in one Modal
container. `runpod.py` and `tools/` are unchanged, and the pod remains the
reference implementation. This harness only changes how the code gets onto
the machine.

It follows the upload convention from PR #25. One dependency image holds the
CUDA and vLLM stack. Every run uploads the working tree, including
uncommitted edits, to that image and executes it there. A source edit costs
an upload, not a 9 GB image rebuild.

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

The cascade and ColBERT share GPU 2. The default
`GPU_MEMORY_UTILIZATION=0.45` reserves 21.6 GB of a 48 GB card for
Qwen2.5-7B in float16, whose weights alone are about 15.2 GB, and leaves the
rest for the ColBERT searcher.

## Prerequisites

- The `modal` CLI, authenticated (`modal profile current`).
- No local GPU and no local Docker. Everything runs remotely.
- The dependency image `viniciuscsreis/kalypso-runpod:modal-base` must be
  published. It is built from `docker/Dockerfile.waiting_http_server`, which
  also bakes the upload server at `/opt/kalypso/upload_server.py`. Editing
  `docker/upload/server.py` therefore needs a new image, not just a new
  upload.
- The launcher adds a cached layer that installs `cuda-nvcc-12-9` and
  `cuda-cudart-dev-12-9`. The base image is a CUDA runtime image, which has
  the libraries but no compiler, and ColBERT compiles
  `decompress_residuals.cu` during index training.
- `HF_TOKEN` in the shell only if you want the gated Llama cascade.

## Quick start

From the repository root:

```bash
modal run modal_fever/fever_benchmark.py --action probe
modal run --detach modal_fever/fever_benchmark.py --action build
modal run --detach modal_fever/fever_benchmark.py --action sample
modal run --detach modal_fever/fever_benchmark.py --action full
```

`build`, `sample`, and `full` submit the function and return immediately;
`--detach` keeps it running after the local client exits. Follow the logs with
`modal app list` to find the app ID, then `modal app logs <app-id>`.

## How a run reaches the container

1. The local entrypoint packs the working tree into `project.tar.gz`. The
   packer uses `git ls-files`, so ignored files stay out and uncommitted
   edits stay in.
2. `modal_fever/fever_benchmark.py` mounts that archive and
   `tools/upload_project.py` into the container.
3. The container starts the image's HTTP server on port 8080, then the
   uploader POSTs the archive to it.
4. The server extracts the project under `/tmp/kalypso-projects/` and runs
   `container_startup.sh`, which installs the checkout with
   `tools/setup_runpod.sh` and then calls `modal_fever/run_action.py` with
   the action as argv.
5. The uploader streams the log back; the owner function writes
   `console.log`, `run.json`, and, after a volume commit,
   `completion.json`.

No source is baked into the image. Only a dependency change, such as a new
package in `requirements/`, needs a new image.

## Actions

| Action | What it does | Rough cost |
| --- | --- | --- |
| `probe` | One GPU for minutes. Checks nvcc, CUDA, the visible device count, the FEVER runtime imports, and whether the index is present. It also compiles ColBERT's CUDA extension, so a missing toolchain fails here instead of after k-means. The startup script also runs `tools/setup_runpod.sh`. | cents |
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
`--cascade-memory`, `--engine-memory`, `--startup-timeout`, `--run-id`.

## What persists

The `kalypso-fever` volume is mounted at `/fever`:

```
/fever/
  fever_icp/
    wiki-pages.zip
    collections/wikipedia.tsv
    indexes/wikipedia/indexes/fever_factool_wikipedia_colbert/
    venv/                     # ColBERT's own interpreter and packages
  .cache/huggingface/         # model and ColBERT checkpoint cache
  .cache/vllm/
  results/
    modal/<run-id>/
      console.log
      server.log
      run.json
      completion.json
      runpod-<stamp>/         # runpod.py output, same shape as the pod
```

The volume is created on first use. Every action commits it in a `finally`,
so a clean failure still keeps the venv, the download, and the log. A build
that raises deletes a first half-built index before the commit. A SIGTERM
from a disconnected client, or a Modal hard timeout, can leave one behind;
remove the index directory before rerunning, because
`tools/build_fever_icp.sh` treats any index directory as complete. A run
killed by Modal's hard timeout can also lose its last writes.

The volume is mounted at `/fever`, not `/workspace`, because the dependency
image already has files under `/workspace` and Modal requires an empty
mount point.

Storage bills at $0.09/GiB/month, so around $9/month for 100 GiB while it
exists, whether or not a container runs. Delete it with
`modal volume rm kalypso-fever`.

## Pipeline metrics

Every engine exposes Prometheus metrics on `/metrics`. The leader adds the
Kalypso scheduler series registered by `vllm/kalypso/metrics.py`:

| Metric | Meaning |
| --- | --- |
| `kalypso:tasks_started_total` | Task attempts admitted, including forced admissions |
| `kalypso:tasks_completed_total` | Attempts that finished without a retry |
| `kalypso:task_retries_total` | Attempts requeued after `RetryTaskResult` |
| `kalypso:tasks_failed_total` | Attempts that raised |
| `kalypso:tasks_cancelled_total` | Started attempts abandoned at pipeline exit |
| `kalypso:forced_admissions_total` | Attempts admitted beyond the stage budget |
| `kalypso:tasks_queued`, `tasks_running` | Live queue and running gauges |
| `kalypso:task_queue_wait_seconds` | Queue wait histogram per attempt |
| `kalypso:task_execution_seconds` | Attempt duration histogram |
| `kalypso:remote_transport_retries_total` | Additional remote attempts after transport errors |
| `kalypso:remote_transport_failures_total` | Remote calls that failed after the retry policy |

`runpod.py` snapshots `/metrics` before and after every repeat, writes
`metrics_before.json` and `metrics_after.json` into the repeat directory, and
adds per-engine counter deltas to `report.md` and `report.json`. The worker
engine is plain vLLM, so `kalypso:*` series appear on the leader only.
`vllm:*` series appear on both engines.

Gauges are point-in-time values, so a delta is not meaningful. Read them from
the after snapshot. A repeat whose engine restarted records an error for that
port instead of a delta.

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
usable without restructuring.

Per-GPU list prices, from Modal's pricing page (per second, times 3600):

| GPU | $/hour per GPU | Three GPUs |
| --- | --- | --- |
| L40S | $1.95 | $5.85 |
| A100 40 GB | $2.10 | $6.30 |
| A100 80 GB | $2.50 | $7.50 |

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
the token is never written into the script or the logs. The container
startup script runs on the upload server, which receives the secret through
the environment.

## Notes and gotchas

- **Three GPUs are requested for both scenarios.** The function is declared
  with three GPUs, so `--scenarios single_gpu` still asks for all three. A
  one-GPU variant would need the engine's `--engine-memory` lowered so the
  cascade fits beside it, and the cascade and ColBERT moved to GPU 0; this
  script does not do that yet.
- **The root `container_startup.sh` is the FEVER entry point here.** The
  upload server always starts that filename, so the root file forwards to
  `modal_fever/container_startup.sh`. PR #25's BioDEX path adds its own root
  `container_startup.sh`, so the two branches collide on this file and need
  one dispatcher when they merge. This branch does not ship that dispatcher.
- **`tools/setup_runpod.sh` runs on every action.** It installs the
  uploaded checkout editable against the image's precompiled wheel and runs
  its checks. `KALYPSO_ALLOW_CPU_ONLY=1` is not needed here because the
  container has a GPU.
- **FEVER ICP stays on 8081.** The cascade stays on 8004. Both match the
  pod conventions, and `runpod.py` health-checks both before every repeat.
- **Uploads come from the working tree.** Uncommitted edits and untracked
  files are included; `.git`, `.venv`, `results`, and model caches are not.
  Set `KALYPSO_PROJECT_ARCHIVE` to a saved tarball to reuse it; the launcher
  creates it only when the file is missing.
- **Results land on the volume**, under
  `/fever/results/modal/<run-id>/runpod-<stamp>/`, so a detached run can be
  inspected or downloaded as one directory:
  `modal volume get kalypso-fever results/modal/<run-id> ./results/modal`.

## Status

The upload path has not completed an end-to-end FEVER run on Modal yet. The
dependency image is published, and PR #25's BioDEX path uses the same image
and upload server. Run `probe` first, then `build`, then `sample`, and treat
anything after that as new ground.
