# Local benchmark CLI

Edit `tools/bench_v2/config.yaml`, activate the installed vLLM environment, and run
from the repository root:

```bash
python tools/bench_v2/run_cli.py
```

The command always reads that YAML file and accepts no arguments.
`provider: local` selects the local execution provider; `provider: modal`
selects Modal when configured. It supports
BioDEX and MedEC, the existing coordinators, and a `single_worker` baseline.
Install `PyYAML`, `requests`, `prometheus-client`, and `matplotlib` in the same
Python environment as vLLM. BioDEX also needs the existing ICP dependencies
(`faiss-cpu` and `sentence-transformers`). No Modal account or Docker is needed.

## Inputs and source snapshot

`dataset_percentage` is a fraction of the **full** vendored dataset: `0.1` selects
10%, and `1.0` selects everything. Counts round up. MedEC uses the first CSV
records, preserving its header. BioDEX uses the first articles in numeric order
and retains every reaction reference. The original files in `data/full` remain
unchanged.

Before starting services, the CLI creates a folder such as
`results/local/run001-medec/` or `results/local/run001-biodex/`.

Modal runs use `results/modal/run001-medec/` (or the chosen benchmark).
Run IDs increase across benchmarks within each provider: `run001-medec`,
`run002-biodex`, `run003-medec`. The next ID is the highest existing run
folder number plus one, padded to at least three digits. Other directories
and files are ignored; numbering starts at `001` for an empty provider folder.

- `config.yaml`: the requested settings plus total and selected input counts.
- `project.zip`: current project sources, including uncommitted and nonignored
  untracked files, the same YAML, and the selected dataset ZIP.
- `project.sha256`: the archive's SHA256.
- `project/`: the extracted source snapshot that actually runs the benchmark.

The snapshot excludes results, Git metadata, virtual environments, caches,
`.env` files, and native libraries. Repository ignore rules apply to sources;
the selected dataset is included explicitly. Native extensions already built
under the local `vllm` tree are linked into the extracted project as installed
dependencies; the ZIP is a source/data snapshot, not a Python environment.

## Execution

Each coordinator/repeat starts fresh services, launching the leader, worker,
and optional ICP before waiting for `/health`. Ports are 8002 for the leader,
8001 for the worker, and 8000 for ICP. BioDEX starts ICP; MedEC skips it.
`single_worker` starts the leader without a worker. Startup has one deadline,
and a service exiting ends the trial. Occupied ports are rejected.

CUDA is detected automatically from the active environment, respecting
`CUDA_VISIBLE_DEVICES`. Two visible GPUs put the leader on the first and worker
on the second; with one GPU both share it, with each engine capped at 45% memory.
Otherwise the local provider uses CPU. Local execution needs no GPU allocation
setting; its devices come from the active environment.
The actual server options are recorded in each trial's `result.json`.

After every required service is healthy, the runner captures metrics and starts
the benchmark. It stops its processes on success, failure, timeout, or Ctrl+C.
A failed trial is recorded and the next trial runs; Ctrl+C stops the matrix and
saves partial results. Service and client output go directly to their log files.
Fresh services keep caches empty at the start of every repeat. Timing includes
client process startup, excludes service startup and metric collection, and
includes the first inference without an extra warmup.

## Results

Each `<coordinator>/run_<repeat>/` contains service logs, `benchmark.log`, the full
`response.json`, `result.json`, and `samples.jsonl`. One sampler records existing
vLLM `/metrics` before, during, and after the benchmark. The existing
`tools/kalypso_bench/watch_workers.sh` remains available for manual viewing;
the runner does not launch a second watcher or parse its rounded terminal table.

The result root contains:

- `summary.json`, `runs.csv`: trial status, runtime, response latency, output rows,
  and errors, including failed trials.
- `engines.csv`: per-engine request/token totals, throughput, cache hits,
  preemptions, and mean request latency, queue time, and time to first token.
- `comparison.png`: runtime, requests/s, prompt/generated tokens/s, cache hit
  rate, and preemptions, averaged over successful repeats with sample standard
  deviation. Throughput uses counter deltas divided by client runtime.
- `activity.png`: sampled running/waiting inference requests and KV-cache usage
  for individual engines and repeats, including partial trials.

Plots are generated when at least one trial succeeds. Failed scrapes and
unavailable metrics remain missing rather than becoming zero. Histogram means
use differences of sum/count; prefix-cache hit rate uses cache counter
differences. Requests represent internal inference calls, not semantic queries;
engine queue measurements describe vLLM queues, not Kalypso stage queues.
No new server metrics or routing behavior are introduced.

## Provider interface

`providers.Provider.run(config, root)` is the execution interface. The CLI
loads YAML and selects a provider; `providers/local.py` owns local process
execution. `prepare_run` reserves the provider's next result folder and creates
the common YAML/dataset/project snapshot. A new provider can reuse that
preparation and implement its own execution without changing the entry point.

## Modal execution

Build/publish the [dependency image](../modal/docker/README.md), install `modal`
in the local Python environment, and authenticate with `python -m modal setup`.
Set `provider: modal` in the same `config.yaml`; configure the `modal` mapping
for image, GPU allocation, result/model-cache Volume names, and trial timeout.
Run the same command, without flags:

```bash
python tools/bench_v2/run_cli.py
```

`tools/modal/provider.py` implements the same provider interface. The entry
point stays unchanged when Modal is added. Both providers share run numbering
and create the same selected dataset, YAML, and project ZIP.
It mounts that ZIP into one single-use GPU container per coordinator/repeat,
submits all trials before waiting, and downloads results after the attached app
finishes. Each container runs the existing local startup/health/benchmark logic.
There is no second implementation of the benchmark runner and no dataset
resampling on the remote side. `single_worker` requests one GPU; other trials
use the configured allocation. The required Volumes are created automatically.
GPU availability and account limits determine actual concurrency.

Results and the ZIP/YAML persist in the results Volume. Model/cache slots are
separate per coordinator/repeat so parallel trials do not share writable cache
files. `modal_run.json` records run/app/call IDs, allocations, status, and errors.
Combined reports are generated on the laptop from downloaded per-trial files.
Failure of one trial does not cancel its peers. Ctrl+C cancels unfinished calls,
allows up to 45 seconds for service cleanup and result commits, then downloads
whatever was saved. Account or hard container failures may prevent final commits.

For download recovery, set `provider: modal` and `modal.download_run` to the run
ID shown in `modal_run.json`, then run the same command. This only downloads
committed files and regenerates reports; it does not package or launch a run.
A recovered download gets the next local Modal run number, using the benchmark
from the saved remote YAML. Its manifest retains the original remote run ID.
Set it back to `null` before starting another benchmark.

References: [Modal Functions](https://modal.com/docs/guide/functions),
[Volumes](https://modal.com/docs/guide/volumes), and
[FunctionCall cancellation](https://modal.com/docs/reference/modal.FunctionCall).

## Anti-affinity coordinator

The final stack layer adds `anti_affinity` to the YAML coordinator list. Its
first submission for an affinity key uses hash placement; later submissions
for that key rotate across workers. Retries and concurrent child submissions
advance the rotation even if an earlier call fails. Keyless requests use round
robin. State is scoped to a semantic query and released on success, failure,
or cancellation. Prefix caching remains enabled.

The local runner and Modal matrix use the same YAML list, so selecting the
coordinator needs no provider-specific change. No new server metrics are added.
