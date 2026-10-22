# Runner result format, version 1

A complete CLI run is stored in `results/{provider}/runNNN-{benchmark}/`:

```text
config.yaml                # Effective config and total/selected input counts
project.zip                # Source snapshot and selected dataset
project.sha256
run.json                   # schema_version, provider, benchmark, expected trials
<coordinator>/run_<repeat>/
  config.yaml
  result.json
  response.json
  runner.log
  leader.log
  worker.log               # Absent for single_worker
  icp.log                  # Present only when requested
  benchmark.log
  metrics_before.json
  metrics_after.json
  metrics_samples.jsonl
  gpu_samples.jsonl
reports/                   # Regenerable output; never consumed by the runner
```

## Trial result

`result.json` follows `contracts.TrialResult`:

- `schema_version`: currently `1`.
- `benchmark`, `coordinator`, `repeat`: trial identity.
- `status`: `ok`, `failed`, or `cancelled`; `error` explains failures.
- `runtime_sec`: client process duration, excluding service startup and metric
  collection. Includes client startup and first inference; there is no warmup.
- `latency_sec`: semantic request latency returned in the response, when present.
- `output_rows`: number of entries in the response's `results` list.
- `model_args`, `devices`: actual leader options and visible CUDA device IDs;
  an empty device list means CPU.
- `engines`: one row per engine with counter differences, derived rates, mean
  request/queue/first-token latency in seconds, and scrape errors.

Engine counters are `requests`, `prompt_tokens`, `generation_tokens`,
`cache_queries`, `cache_hits`, and `preemptions`. Rates use the suffix `_per_sec`
for requests and token counts. `cache_hit_rate` is a fraction. Histogram means
use `_sum`/`_count` differences. Counters are differences between the initial and
final query snapshots. A counter reset, missing metric, or failed endpoint
scrape produces `null`, not zero. Counters with labels first created during the
query may start at zero when the initial endpoint scrape succeeded.

Requests are internal inference calls, not semantic queries. Cache queries/hits
measure the existing vLLM prefix-cache counters. Queue metrics describe vLLM
engine queues, not Kalypso stage queues. No server metrics are added.

## Raw measurements

`response.json` contains the unmodified benchmark HTTP response.

`metrics_before.json` and `metrics_after.json` map engine roles (`leader`,
`worker`) to `{values: {metric_name: number}, error?: string}`. Samples with the
same metric name are summed across labels using the Prometheus parser.

Each `metrics_samples.jsonl` line contains:

```json
{"elapsed_sec": 0.0, "engines": {"leader": {"values": {"vllm:num_requests_running": 0}}}}
```

Time starts at the initial query snapshot. The runner captures initial/final
samples and polls at `sample_interval`. Scrapes add overhead, so sampling is
not an exact clock. Engine activity graphs use `vllm:num_requests_running`,
`vllm:num_requests_waiting`, and `vllm:kv_cache_usage_perc` (a fraction).

Each `gpu_samples.jsonl` line contains `elapsed_sec` and `devices`. Time starts
before service startup. A device has `gpu_index`, `gpu_uuid`,
`gpu_utilization_pct`, `memory_utilization_pct`, `memory_used_mib`,
`memory_total_mib`, `temperature_c`, and `power_w`. Unsupported readings are
`null`. Sampling uses `nvidia-smi` and describes physical GPU activity, not
process-exclusive usage. On CPU/unavailable systems, one sample records an
`error` with an empty device list.

Failures preserve available logs, responses, and measurements. Startup failures
may have no engine snapshots. An abrupt kill can prevent `result.json` from
being saved; the report generator uses `run.json` to show that trial as failed.
It ignores incomplete JSONL lines while retaining complete samples.

## Generated reports

`summary.json`, `runs.csv`, and `engines.csv` retain successful and failed trials.
Comparison charts use successful repeats only, with means and sample standard
deviations. Runtime, aggregate throughput, weighted cache hit rate, and
preemptions use recorded duration and engine counter differences. Per-engine
work shows mean prompt tokens. Activity and GPU timelines include partial runs.
Graphs without available measurements are omitted. Reporting reads files only
and does not start processes, contact engines, or select datasets.
