# Full-FEVER figures: per GPU variant

- Dataset: FEVER, 1,000 claims per run, full 5.4M-document ColBERT index
- Model: Qwen2.5-7B-Instruct, float16, `max_model_len: 8192`, `max_num_seqs: 8`
- Repeats: three per scenario. Each repeat is a fresh Modal sandbox on
  freshly allocated GPUs, so the charts include hardware variation
- No cascade
- Leader reserve is `gpu_memory_utilization` times the card, 0.9 on its own
  GPU and 0.5 when it shares one with ColBERT

Each run has 13 charts; the L40S 3-GPU cell has five runs. The sections below
embed them. The charts show the individual successful trials. The tables below
summarize the batch; the full summary, including work per engine, is in
`../../results-riddhimaan/modal-paper-summary/summary.md`.

The PNGs are ignored in git. This file is the index and the folder layout is
kept with `.gitkeep` files. The 130 source charts are in the local
`results-riddhimaan/<run>/reports/`; copy them into the variant folders, or
regenerate them with `vllm_bench report` as described at the end.

## Layout and GPU class

| Cell | Latency (s) | Rows | Cache hit | Leader reserve | Peak used | Peak KV | n |
|---|---|---|---|---|---|---|---|
| 1 GPU shared, A100-40GB | 162.1 ± 2.0 | 51 | 6.0 % ± 0.1 % | 20 GiB | 22.1 ± 0.5 GiB | 5.4 % ± 0.8 % | 3/3 |
| 1 GPU shared, L40S | 198.5 ± 2.6 | 50 ± 1 | 8.2 % ± 1.3 % | 22 GiB | 24.8 ± 0.4 GiB | 3.5 % ± 0.9 % | 3/3 |
| 2 GPU, A100-40GB | 156.0 ± 3.9 | 51 | 10.8 % ± 1.4 % | 36–72 GiB | 48.1 ± 20.6 GiB | 1.3 % ± 0.8 % | 3/3 |
| 2 GPU, L40S | 195.4 ± 4.3 | 51 | 11.5 % | 40 GiB | 40.6 ± 0.0 GiB | 1.2 % ± 0.5 % | 3/3 |
| 3 GPU, A100-40GB | 160.7 ± 10.9 | 51 | 10.8 % ± 1.4 % | 36–72 GiB | 48.1 ± 20.6 GiB | 0.9 % ± 0.5 % | 3/3 |
| 3 GPU, L40S | 194.6 ± 1.4 | 51 | 11.5 % | 40 GiB | 40.6 ± 0.0 GiB | 0.9 % ± 0.2 % | 3/3 |

Note: 4 A100 trials reported an 80 GiB card while the rest reported 40 GiB, so
Modal did not always allocate the requested size. Those repeats are 2 GPU
baseline repeat 2, 3 GPU baseline repeat 3, 3 GPU cost_aware repeat 3, and 3 GPU
round_robin repeat 3. Latency does not track the larger card.

## Coordinators on three GPUs

A cluster scenario admits against twice the KV budget of the baseline, because
the API server multiplies the per-GPU budget by the worker count, so part of each
speedup is extra admitted concurrency rather than only the second GPU.

| Scenario | A100-40GB (s) | Speedup | L40S (s) | Speedup | n A / L |
|---|---|---|---|---|---|
| baseline | 160.7 ± 10.9 | 1.00× | 194.6 ± 1.4 | 1.00× | 3 / 3 |
| round_robin | 79.9 ± 4.3 | 2.01× | 101.4 ± 0.9 | 1.92× | 3 / 3 |
| affinity_hash | 80.3 ± 0.9 | 2.00× | 99.2 ± 1.3 | 1.96× | 3 / 3 |
| cost_aware | 85.4 ± 4.4 | 1.88× | 100.4 ± 2.3 | 1.94× | 3 / 3 |

## Failed trials

- modal_full_fever_l40s run004 round_robin repeat 1: Insufficient capacity to
  create sandbox.
- modal_full_fever_l40s run004 round_robin repeat 2: An unexpected error
  occurred, please contact support@modal.com; Cleanup failed: An unexpected
  error occurred, please contact support@modal.com

## Chart files

| File | What it shows |
| --- | --- |
| `latency.png` | Benchmark latency, one bar per successful trial. |
| `runtime.png` | Client runtime, excluding service startup. |
| `cache_hit_rate.png` | Prefix-cache hit rate per trial. |
| `queue_peak.png` | Peak sampled waiting requests, summed across engines. |
| `request_latency.png` | Mean request latency per sample interval. |
| `queue_wait.png` | Mean inference queue wait per sample interval. |
| `time_to_first_token.png` | Mean time to first token per sample interval. |
| `throughput.png` | Requests per second, prompt tokens per second, and generated tokens per second. |
| `cache_hits.png` | Prefix-cache hits per second and the hit rate per interval. |
| `tokens_timeline.png` | Cumulative prompt and generated tokens per engine. |
| `engine_activity.png` | Running requests, waiting requests, and KV-cache usage. |
| `engine_work.png` | Requests, prompt tokens, and generated tokens per trial and engine. |
| `gpu_usage.png` | GPU utilization and framebuffer memory over service startup. |

## A100-40GB, 1 GPU shared

Run: `results-riddhimaan/modal-full_fever_single_a100/run002`. Baseline, three repeats.

![latency.png](a100-40gb-1gpu/latency.png)

![runtime.png](a100-40gb-1gpu/runtime.png)

![cache_hit_rate.png](a100-40gb-1gpu/cache_hit_rate.png)

![queue_peak.png](a100-40gb-1gpu/queue_peak.png)

![request_latency.png](a100-40gb-1gpu/request_latency.png)

![queue_wait.png](a100-40gb-1gpu/queue_wait.png)

![time_to_first_token.png](a100-40gb-1gpu/time_to_first_token.png)

![throughput.png](a100-40gb-1gpu/throughput.png)

![cache_hits.png](a100-40gb-1gpu/cache_hits.png)

![tokens_timeline.png](a100-40gb-1gpu/tokens_timeline.png)

![engine_activity.png](a100-40gb-1gpu/engine_activity.png)

![engine_work.png](a100-40gb-1gpu/engine_work.png)

![gpu_usage.png](a100-40gb-1gpu/gpu_usage.png)

## L40S, 1 GPU shared

Run: `results-riddhimaan/modal-full_fever_single/run004`. Baseline, three repeats.

![latency.png](l40s-1gpu/latency.png)

![runtime.png](l40s-1gpu/runtime.png)

![cache_hit_rate.png](l40s-1gpu/cache_hit_rate.png)

![queue_peak.png](l40s-1gpu/queue_peak.png)

![request_latency.png](l40s-1gpu/request_latency.png)

![queue_wait.png](l40s-1gpu/queue_wait.png)

![time_to_first_token.png](l40s-1gpu/time_to_first_token.png)

![throughput.png](l40s-1gpu/throughput.png)

![cache_hits.png](l40s-1gpu/cache_hits.png)

![tokens_timeline.png](l40s-1gpu/tokens_timeline.png)

![engine_activity.png](l40s-1gpu/engine_activity.png)

![engine_work.png](l40s-1gpu/engine_work.png)

![gpu_usage.png](l40s-1gpu/gpu_usage.png)

## A100-40GB, 2 GPUs

Run: `results-riddhimaan/modal-full_fever_baseline/run002`. Baseline, three repeats.

![latency.png](a100-40gb-2gpu/latency.png)

![runtime.png](a100-40gb-2gpu/runtime.png)

![cache_hit_rate.png](a100-40gb-2gpu/cache_hit_rate.png)

![queue_peak.png](a100-40gb-2gpu/queue_peak.png)

![request_latency.png](a100-40gb-2gpu/request_latency.png)

![queue_wait.png](a100-40gb-2gpu/queue_wait.png)

![time_to_first_token.png](a100-40gb-2gpu/time_to_first_token.png)

![throughput.png](a100-40gb-2gpu/throughput.png)

![cache_hits.png](a100-40gb-2gpu/cache_hits.png)

![tokens_timeline.png](a100-40gb-2gpu/tokens_timeline.png)

![engine_activity.png](a100-40gb-2gpu/engine_activity.png)

![engine_work.png](a100-40gb-2gpu/engine_work.png)

![gpu_usage.png](a100-40gb-2gpu/gpu_usage.png)

## L40S, 2 GPUs

Run: `results-riddhimaan/modal-full_fever_baseline_l40s/run002`. Baseline, three repeats.

![latency.png](l40s-2gpu/latency.png)

![runtime.png](l40s-2gpu/runtime.png)

![cache_hit_rate.png](l40s-2gpu/cache_hit_rate.png)

![queue_peak.png](l40s-2gpu/queue_peak.png)

![request_latency.png](l40s-2gpu/request_latency.png)

![queue_wait.png](l40s-2gpu/queue_wait.png)

![time_to_first_token.png](l40s-2gpu/time_to_first_token.png)

![throughput.png](l40s-2gpu/throughput.png)

![cache_hits.png](l40s-2gpu/cache_hits.png)

![tokens_timeline.png](l40s-2gpu/tokens_timeline.png)

![engine_activity.png](l40s-2gpu/engine_activity.png)

![engine_work.png](l40s-2gpu/engine_work.png)

![gpu_usage.png](l40s-2gpu/gpu_usage.png)

## A100-40GB, 3 GPUs

Run: `results-riddhimaan/modal-full_fever/run003`. Baseline, round_robin, affinity_hash, and cost_aware, three repeats each.

![latency.png](a100-40gb-3gpu/latency.png)

![runtime.png](a100-40gb-3gpu/runtime.png)

![cache_hit_rate.png](a100-40gb-3gpu/cache_hit_rate.png)

![queue_peak.png](a100-40gb-3gpu/queue_peak.png)

![request_latency.png](a100-40gb-3gpu/request_latency.png)

![queue_wait.png](a100-40gb-3gpu/queue_wait.png)

![time_to_first_token.png](a100-40gb-3gpu/time_to_first_token.png)

![throughput.png](a100-40gb-3gpu/throughput.png)

![cache_hits.png](a100-40gb-3gpu/cache_hits.png)

![tokens_timeline.png](a100-40gb-3gpu/tokens_timeline.png)

![engine_activity.png](a100-40gb-3gpu/engine_activity.png)

![engine_work.png](a100-40gb-3gpu/engine_work.png)

![gpu_usage.png](a100-40gb-3gpu/gpu_usage.png)

## L40S, 3 GPUs

The cell is split across five runs. Capacity came and went, and the
round_robin scenario needed a retry. Each run has its own chart set.

### run003, baseline

Run: `results-riddhimaan/modal-full_fever_l40s/run003`. Baseline, three repeats.

![latency.png](l40s-3gpu/run003-baseline/latency.png)

![runtime.png](l40s-3gpu/run003-baseline/runtime.png)

![cache_hit_rate.png](l40s-3gpu/run003-baseline/cache_hit_rate.png)

![queue_peak.png](l40s-3gpu/run003-baseline/queue_peak.png)

![request_latency.png](l40s-3gpu/run003-baseline/request_latency.png)

![queue_wait.png](l40s-3gpu/run003-baseline/queue_wait.png)

![time_to_first_token.png](l40s-3gpu/run003-baseline/time_to_first_token.png)

![throughput.png](l40s-3gpu/run003-baseline/throughput.png)

![cache_hits.png](l40s-3gpu/run003-baseline/cache_hits.png)

![tokens_timeline.png](l40s-3gpu/run003-baseline/tokens_timeline.png)

![engine_activity.png](l40s-3gpu/run003-baseline/engine_activity.png)

![engine_work.png](l40s-3gpu/run003-baseline/engine_work.png)

![gpu_usage.png](l40s-3gpu/run003-baseline/gpu_usage.png)

### run004, round_robin

Run: `results-riddhimaan/modal-full_fever_l40s/run004`. round_robin, three repeats. Two repeats failed, one on capacity and one on a Modal error; both are in the summary.

![latency.png](l40s-3gpu/run004-round-robin/latency.png)

![runtime.png](l40s-3gpu/run004-round-robin/runtime.png)

![cache_hit_rate.png](l40s-3gpu/run004-round-robin/cache_hit_rate.png)

![queue_peak.png](l40s-3gpu/run004-round-robin/queue_peak.png)

![request_latency.png](l40s-3gpu/run004-round-robin/request_latency.png)

![queue_wait.png](l40s-3gpu/run004-round-robin/queue_wait.png)

![time_to_first_token.png](l40s-3gpu/run004-round-robin/time_to_first_token.png)

![throughput.png](l40s-3gpu/run004-round-robin/throughput.png)

![cache_hits.png](l40s-3gpu/run004-round-robin/cache_hits.png)

![tokens_timeline.png](l40s-3gpu/run004-round-robin/tokens_timeline.png)

![engine_activity.png](l40s-3gpu/run004-round-robin/engine_activity.png)

![engine_work.png](l40s-3gpu/run004-round-robin/engine_work.png)

![gpu_usage.png](l40s-3gpu/run004-round-robin/gpu_usage.png)

### run005, affinity_hash

Run: `results-riddhimaan/modal-full_fever_l40s/run005`. affinity_hash, three repeats.

![latency.png](l40s-3gpu/run005-affinity-hash/latency.png)

![runtime.png](l40s-3gpu/run005-affinity-hash/runtime.png)

![cache_hit_rate.png](l40s-3gpu/run005-affinity-hash/cache_hit_rate.png)

![queue_peak.png](l40s-3gpu/run005-affinity-hash/queue_peak.png)

![request_latency.png](l40s-3gpu/run005-affinity-hash/request_latency.png)

![queue_wait.png](l40s-3gpu/run005-affinity-hash/queue_wait.png)

![time_to_first_token.png](l40s-3gpu/run005-affinity-hash/time_to_first_token.png)

![throughput.png](l40s-3gpu/run005-affinity-hash/throughput.png)

![cache_hits.png](l40s-3gpu/run005-affinity-hash/cache_hits.png)

![tokens_timeline.png](l40s-3gpu/run005-affinity-hash/tokens_timeline.png)

![engine_activity.png](l40s-3gpu/run005-affinity-hash/engine_activity.png)

![engine_work.png](l40s-3gpu/run005-affinity-hash/engine_work.png)

![gpu_usage.png](l40s-3gpu/run005-affinity-hash/gpu_usage.png)

### run006, cost_aware

Run: `results-riddhimaan/modal-full_fever_l40s/run006`. cost_aware, three repeats.

![latency.png](l40s-3gpu/run006-cost-aware/latency.png)

![runtime.png](l40s-3gpu/run006-cost-aware/runtime.png)

![cache_hit_rate.png](l40s-3gpu/run006-cost-aware/cache_hit_rate.png)

![queue_peak.png](l40s-3gpu/run006-cost-aware/queue_peak.png)

![request_latency.png](l40s-3gpu/run006-cost-aware/request_latency.png)

![queue_wait.png](l40s-3gpu/run006-cost-aware/queue_wait.png)

![time_to_first_token.png](l40s-3gpu/run006-cost-aware/time_to_first_token.png)

![throughput.png](l40s-3gpu/run006-cost-aware/throughput.png)

![cache_hits.png](l40s-3gpu/run006-cost-aware/cache_hits.png)

![tokens_timeline.png](l40s-3gpu/run006-cost-aware/tokens_timeline.png)

![engine_activity.png](l40s-3gpu/run006-cost-aware/engine_activity.png)

![engine_work.png](l40s-3gpu/run006-cost-aware/engine_work.png)

![gpu_usage.png](l40s-3gpu/run006-cost-aware/gpu_usage.png)

### run008, round_robin retry

Run: `results-riddhimaan/modal-full_fever_l40s/run008`. round_robin retry, two repeats.

![latency.png](l40s-3gpu/run008-round-robin-retry/latency.png)

![runtime.png](l40s-3gpu/run008-round-robin-retry/runtime.png)

![cache_hit_rate.png](l40s-3gpu/run008-round-robin-retry/cache_hit_rate.png)

![queue_peak.png](l40s-3gpu/run008-round-robin-retry/queue_peak.png)

![request_latency.png](l40s-3gpu/run008-round-robin-retry/request_latency.png)

![queue_wait.png](l40s-3gpu/run008-round-robin-retry/queue_wait.png)

![time_to_first_token.png](l40s-3gpu/run008-round-robin-retry/time_to_first_token.png)

![throughput.png](l40s-3gpu/run008-round-robin-retry/throughput.png)

![cache_hits.png](l40s-3gpu/run008-round-robin-retry/cache_hits.png)

![tokens_timeline.png](l40s-3gpu/run008-round-robin-retry/tokens_timeline.png)

![engine_activity.png](l40s-3gpu/run008-round-robin-retry/engine_activity.png)

![engine_work.png](l40s-3gpu/run008-round-robin-retry/engine_work.png)

![gpu_usage.png](l40s-3gpu/run008-round-robin-retry/gpu_usage.png)

## Regenerating the charts

The PNGs are ignored in git. From the repo root, run the report on each run and
copy its 13 charts into the matching folder.

| Run | Folder |
| --- | --- |
| `modal-full_fever_single_a100/run002` | `a100-40gb-1gpu` |
| `modal-full_fever_single/run004` | `l40s-1gpu` |
| `modal-full_fever_baseline/run002` | `a100-40gb-2gpu` |
| `modal-full_fever_baseline_l40s/run002` | `l40s-2gpu` |
| `modal-full_fever/run003` | `a100-40gb-3gpu` |
| `modal-full_fever_l40s/run003` | `l40s-3gpu/run003-baseline` |
| `modal-full_fever_l40s/run004` | `l40s-3gpu/run004-round-robin` |
| `modal-full_fever_l40s/run005` | `l40s-3gpu/run005-affinity-hash` |
| `modal-full_fever_l40s/run006` | `l40s-3gpu/run006-cost-aware` |
| `modal-full_fever_l40s/run008` | `l40s-3gpu/run008-round-robin-retry` |

```bash
vllm_bench report results-riddhimaan/<run>
cp results-riddhimaan/<run>/reports/*.png figures/fever/<folder>/
```

## Where the figures and results live

- Figure index: `figures/fever/summary.md`
- Generated PNGs: `figures/fever/<variant>/`, ignored in git
- Local working copy: `results-riddhimaan/modal-<config>/runNNN/`, ignored by
  git, with `config.yaml`, `run.json`, the per-trial `data/`, and the service
  logs
- Durable copy: the `kalypso-fever` volume under `results/modal/<run-id>/`
- LaunchAgent logs and launch scripts: `results-riddhimaan/*.out`,
  `results-riddhimaan/*.err`, and `results-riddhimaan/run_*.sh`, local
- Tables: `figures/fever/summary.md` (tracked) and
  `results-riddhimaan/PAPER_TABLES.md` (local)
- Combined summary: `results-riddhimaan/modal-paper-summary/summary.md`, local
- The results PR #55 is closed; the figure index rides with the code PR; the
  runs stay local and on the volume
