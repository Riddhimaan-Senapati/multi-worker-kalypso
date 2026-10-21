# BioDEX run summary

See config.json for dataset, model, repeats and cache policy.

| Coordinator | Successful runs | Query latency (s) | Cache hit (%) |
| --- | ---: | ---: | ---: |
| affinity_hash | 3 | 358.597 | 94.20 |
| round_robin | 3 | 361.035 | 92.11 |
| cost_aware | 3 | 432.361 | 92.71 |
| single_worker | 3 | 479.397 | 94.26 |

Failed queries: 0. Completed queries: 12.
Query latency is the server response latency; runtime_comparison includes client startup.
Charts show means with sample standard deviations across successful repeats.
Engine load ranks prompt-token deltas within each query, then averages each rank.
Missing metrics are shown as n/a and omitted from charts.
Logs: icp.log, coordinator/{leader,worker,workers,run_N}.log.

## Kalypso pipeline scheduler

| Coordinator | Completed tasks | Retries | Failed attempts | Peak queued (sampled) | HTTP retries |
| --- | ---: | ---: | ---: | ---: | ---: |
| affinity_hash | 20565.7 | 61.0 | 0.0 | 3656.3 | 0.0 |
| round_robin | 20609.3 | 68.3 | 0.0 | 3518.3 | 0.0 |
| cost_aware | 20555.3 | 59.7 | 0.0 | 3714.7 | 1.0 |
| single_worker | 20585.3 | 46.7 | 0.0 | 2085.7 | 0.0 |

Counts are per stage task, summed across stages on the leader. Filtered tasks count as completed; retry attempts do not. These differ from vLLM request counts and preemptions.
Queue peaks come from 250 ms polling and can miss brief spikes. Wait/execution means come from exact scheduler histogram deltas. Servers retain caches between repeats.
HTTP retries are additional inference attempts on the same worker, separate from scheduler/generation retries. A lost response may cause duplicate GPU work; successful-run latency includes retries.
