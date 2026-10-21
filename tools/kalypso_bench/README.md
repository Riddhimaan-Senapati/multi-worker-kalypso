# kalypso_bench

Tools for benchmarking Kalypso coordinators on the Contract-NLI workload.

| File | Purpose |
|---|---|
| `run_matrix.py` | Runs the benchmark under each coordinator config (C0–C6) and records `/metrics` before and after every run. |
| `summarize.py` | Turns a `run_matrix.py` results folder into `summary.md`, CSVs and charts. |
| `watch_workers.sh` | Live per-engine view of vLLM metrics while a cluster is running. Monitoring only. |

## watch_workers.sh

`watch_workers.sh` polls each engine's Prometheus endpoint
(`http://127.0.0.1:<port>/metrics`) and redraws a table every second. It only
reads metrics. It does not touch the engines, and the benchmark results are the
same whether it runs or not. Use it to see how a coordinator spreads load across
the leader and workers as the load happens.

### Running it

Start a cluster (with `run_matrix.py`, `tools/start_cluster_1w.sh` or
`tools/start_cluster_2w.sh`), then in a second terminal at the repo root:

```bash
bash tools/kalypso_bench/watch_workers.sh 8000 8001 8002
```

Arguments are the ports to watch. The first port is labelled `leader` and the
rest `worker`. With no arguments the script watches `8000 8001`, which covers a
one-worker cluster only. A two-worker cluster (C4–C6, `start_cluster_2w.sh`)
uses `8000 8001 8002`, so pass all three. Press Ctrl+C to quit.

| Environment variable | Effect |
|---|---|
| `INTERVAL=N` | Refresh every N seconds (default `1`). |
| `ONCE=1` | Print one snapshot without clearing the screen, then exit. |

```bash
INTERVAL=5 bash tools/kalypso_bench/watch_workers.sh 8000 8001 8002
ONCE=1 bash tools/kalypso_bench/watch_workers.sh 8000 8001 8002 > snapshot.txt
```

### Output

Example (the numbers are only illustrative):

```
14:02:31  (Ctrl+C to quit)
PORT   ROLE    RUNNING WAITING     DONE PROMPT_TOK   GEN_TOK CACHE_HIT  PREEMPT
8000   leader        2       0       41      98213      6120       37%        0
8001   worker        3       0       38      90455      5874       41%        0
8002   worker     DOWN
```

| Column | Source metric | Meaning |
|---|---|---|
| RUNNING | `vllm:num_requests_running` | Requests in the running batch now. |
| WAITING | `vllm:num_requests_waiting` | Requests queued now. |
| DONE | `vllm:request_success_total` | Requests finished since engine start. |
| PROMPT_TOK | `vllm:prompt_tokens_total` | Prompt tokens processed since engine start. |
| GEN_TOK | `vllm:generation_tokens_total` | Tokens generated since engine start. |
| CACHE_HIT | `vllm:prefix_cache_hits_total / vllm:prefix_cache_queries_total` | Prefix-cache hit rate since engine start (`-` before any queries). |
| PREEMPT | `vllm:num_preemptions_total` | Requests preempted since engine start. |

When a metric has several label sets (per model, per finish reason), the
script adds them into one number. `DOWN` means the port returned nothing within
1 second: the engine isn't running yet, has stopped, or is on a different port.

### Reading it

- RUNNING and WAITING show the load at this moment. With balanced routing the
  engines have similar RUNNING counts and WAITING stays near 0. If one engine's
  WAITING keeps growing while another sits idle, the load is uneven.
- PREEMPT going up means that engine is short on KV-cache memory.
- CACHE_HIT shows whether requests that share a prefix end up on the same engine.
  Affinity routing should give a higher hit rate than round robin.
- Every column except RUNNING and WAITING counts from when the engine started.
  `run_matrix.py` starts fresh engines for every run, so during a matrix run
  these totals belong to the current run, and between runs every port shows
  `DOWN`. On a cluster you started by hand, the counters keep growing across
  runs. Take a `ONCE=1` snapshot before and after a run and subtract to get the
  numbers for that run.
- For numbers you report, use the summary from `summarize.py`, which comes from
  the `/metrics` snapshots `run_matrix.py` saves. `watch_workers.sh` is for
  watching a run as it happens.

## Kalypso pipeline task metrics

The API server now exposes these Prometheus metrics at `/metrics`, labelled by
`stage`. They describe the leader's semantic pipeline scheduler. Remote engines
that only serve `/v1/chat/completions` do not execute these pipeline stages.

| Metric | Meaning |
| --- | --- |
| `kalypso:tasks_queued` | Tasks waiting for stage admission. |
| `kalypso:tasks_running` | Admitted attempts not yet processed as finished by the scheduler. |
| `kalypso:tasks_started_total` | All admitted attempts, including retries. |
| `kalypso:tasks_completed_total` | Completed stage tasks, including filtered-out tasks; excludes retries and failures. |
| `kalypso:task_retries_total` | Attempts requeued after `RetryTaskResult`; distinct from engine preemptions. |
| `kalypso:tasks_failed_total` | Attempts whose stage execution raised an exception. |
| `kalypso:tasks_cancelled_total` | Admitted attempts abandoned when the pipeline exits. |
| `kalypso:forced_admissions_total` | Attempts admitted despite the stage memory budget. |
| `kalypso:deferred_parents` | Completed parents retaining budget until children finish. |
| `kalypso:deferred_budget_bytes` | Bytes retained by deferred parents. |
| `kalypso:task_queue_wait_seconds` | Histogram of queue wait for each admitted attempt. |
| `kalypso:task_execution_seconds` | Histogram of admitted attempt duration, including retries and failures. |

Counters accumulate since server startup. Live gauges sum overlapping pipelines
and clear each pipeline's contribution on success, failure, or cancellation.
No request IDs or task IDs are used as metric labels. `watch_workers.sh` adds
`K_QUEUE`, `K_RUN`, `K_DONE`, `K_RETRY`, and `K_FAIL` columns. `K_DONE` counts stage
tasks, whereas the original `DONE` column counts vLLM requests.

The BioDEX runner captures before/after counter deltas and polls the leader every
250 ms for queue history. For a small run including automatic Modal download:

```bash
modal run tools/run_modal_benchmarks.py --sample --model-fast --runs 1
```

Locally:

```bash
python tools/run_and_report_benchmarks.py --sample --model-fast --runs 1
```

In addition to the existing reports, this produces `scheduler.csv`,
`run_N_scheduler.jsonl` per coordinator, `task_counts.png`, `queue_peak.png`,
`task_wait_time.png`, and `task_queue_timeline.png`. Count and wait-time charts
show means and sample standard deviations over successful repeats; timelines
show all recorded repeats, including partial failures. Queue peaks are sampled
and can miss short spikes. Wait-time means use exact histogram sum/count deltas,
not polling. Retries may legitimately be zero on a small workload.

The project tar.gz uploaded by `run_modal.sh` includes the current scheduler
instrumentation and runner. Existing result folders cannot supply queue histories that were never
recorded. The separate ContractNLI `run_matrix.py`/`summarize.py` workflow retains
its existing reports; these new task charts are generated by the BioDEX runner.

## Selecting the benchmark

`--benchmark biodex` (default) runs the BioDEX map/ICP join workload.
`--benchmark medec` runs MedEC's error filter and two correction maps, without
starting an ICP service. Both collect the same worker/scheduler metrics and
generate summaries, latency/cache/load charts and queue/retry charts.
The benchmark name is saved in configuration, per-query records and Modal
run metadata, and appears in report headings. `--sample` selects the bundled
10-record sample for the chosen benchmark; otherwise the full dataset is used.

```bash
python tools/run_and_report_benchmarks.py --benchmark medec --sample --model-fast --runs 1
./run_modal.sh --benchmark medec --sample --model-fast --runs 1 --gpu H100:2
```

Omit `--sample` for the full MedEC dataset. The Modal project tar.gz already includes
its input archive; no dependency image rebuild is needed for this source update.

## Detached runs with periodic downloads

From the repository root, the executable `run_modal.sh` starts the benchmark
with `--detach`, syncs changed files every 300 seconds, and does one final sync
when the run ends. All files stay under `results/modal/<run-id>/`:

```bash
./run_modal.sh --sample --model-fast --runs 1
```

Build the reusable dependency image once (and again after changing dependencies),
then run the printed push command:

```bash
./build_modal_docker.sh
docker push viniciuscsreis/kalypso-runpod:modal-base
```

This builds `docker/Dockerfile.waiting_http_server` for `linux/amd64` and
loads `viniciuscsreis/kalypso-runpod:modal-base` into local Docker. The script
prints the push command and does not publish automatically. It starts from
`nvidia/cuda:12.9.1-runtime-ubuntu24.04` and installs Python 3.12, Torch cu129,
the precompiled vLLM wheel, ICP requirements, and plotting dependencies.
The image contains dependency manifests and the HTTP server; project sources
are uploaded separately. The image tag is saved in
`.cache/modal/image-ref.txt` for use after the manual push. Build metadata stays in
`.cache/modal/image-build.json`.

`run_modal.sh` does not run Docker. Each new run packages the current project
using `tools/upload_project.py`, including uncommitted/untracked edits and
benchmark input ZIPs/sample data, into
`results/modal/<run-id>/project.tar.gz`. Host environments, native binaries,
results, Git metadata, caches, and `.env` files are excluded. Repository ignore
rules apply, with benchmark input archives and sample data explicitly included.
The archive is reproducible, and its SHA256 and image reference are recorded in
`.local-run.json`.

Modal mounts the snapshot and `upload_project.py` at container startup without
adding them to the dependency image. The remote function starts the image's
HTTP server, waits for `/health`, and runs the Python upload client against
`http://127.0.0.1:8080` with `--archive`. The client sends `POST /run` and
streams logs. The server extracts a fresh project and executes its
`container_startup.sh`. This installs the local fork against the saved wheel
without compiling CUDA kernels, validates GPU access, and runs benchmarks.
No public Modal endpoint is needed. Benchmark output goes directly to the
persistent results Volume through `KALYPSO_RESULTS_DIR`.

Other benchmark flags are forwarded to `tools/run_modal_benchmarks.py`.
`--watch` and `--download-only` neither package nor upload the project.
Direct `modal run tools/run_modal_benchmarks.py ...` uses the same HTTP upload
path. Override the dependency image with `KALYPSO_MODAL_IMAGE=...` (tag or digest).
Image builds belong to `build_modal_docker.sh`.

Source edits require another upload. Changing dependencies requires rebuilding
the image; native kernel changes require a compatible precompiled wheel.
Each submitted run retains its own image and source snapshot.

`./run_modal.sh --smoke-test` checks the installed uploaded checkout on GPUs,
including GPU worker and FlashAttention imports, without running benchmarks.

Use `--interval 60` to download every minute. The script retries failed downloads
without starting another remote job. Downloads replace each local file only
after its transfer finishes, and unchanged files are skipped.

If the terminal closes or your laptop sleeps, the submitted remote function
continues running. Restart only the local downloads with the printed run ID:

```bash
./run_modal.sh --watch 20261020T165149Z-4a04f752
```

Download a stopped or failed run once, using its run ID, app ID or dashboard URL:

```bash
./run_modal.sh --download-only ap-MiN6QSzYXj4ou4r1pehOZf
```

If a hard cancellation skipped report generation, the recovery command generates
a local partial summary from saved per-query records. Its footer explicitly
excludes interrupted queries without final records. This recovers results;
it does not resume benchmark computation. A run's `launcher.log` and
`.local-run.json` retain its launch output and app ID for reconnection.

After a run finishes, `run_modal.sh` downloads its final results, explicitly
stops that run's Modal app and confirms `stopped` before exiting. It checks for
completion every five seconds while folder downloads retain their configured
interval (five minutes by default). The remote completion marker is published
only after result/cache commits; it prevents stopping an active benchmark just
because a status file was written. Closing the terminal or pressing Ctrl+C still
leaves unfinished remote work running. `--download-only` never stops an app.

## Remote inference transport retries

`RemoteExecutor` retries `ConnectError`, `ConnectTimeout`, `ReadError`,
`WriteError`, and `RemoteProtocolError` up to twice (three attempts total).
Backoff starts at 0.5 seconds, doubles, and includes 20% jitter. Every attempt
uses the same worker, payload, authorization, priority, and inference settings.
Constructor arguments `max_retries=0` and `retry_backoff=...` can override this
policy. Cancellation interrupts backoff immediately. HTTP error responses,
read/pool timeouts, malformed responses and client protocol errors propagate
without retry. Persistent transport errors still fail the query.

These inference POSTs use virtual pinning. A lost response can mean the worker
already performed the generation, so retrying may duplicate GPU work. There is
no server-side deduplication or exactly-once guarantee. This is reflected in
request/token statistics and elapsed time, and should be considered when
comparing benchmark performance.

`kalypso:remote_transport_retries_total` counts additional attempts actually
started; `kalypso:remote_transport_failures_total` counts calls that terminate
with a transport error after the retry policy. Labels are the bounded endpoint
name (`completions` or `chat/completions`) and exception type, without task IDs,
prompts, credentials or worker URLs. These counters are separate from
`kalypso:task_retries_total`, which counts scheduler/generation retries.

The runner saves transport counters in `scheduler.csv`, JSON measurements,
and a separate `http_retries.png` chart. This chart includes partial failed
queries; the other aggregate task charts retain successful-repeat statistics.
The Markdown summary's HTTP-retry column averages successful repeats. Old
per-query records without these counters report them as unavailable. Modal
uses the current executor source from the project tar.gz uploaded by `run_modal.sh`.
