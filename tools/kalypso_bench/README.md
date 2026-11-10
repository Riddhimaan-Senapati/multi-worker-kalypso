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
