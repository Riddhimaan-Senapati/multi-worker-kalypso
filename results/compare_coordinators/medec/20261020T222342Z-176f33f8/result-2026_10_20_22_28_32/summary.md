# MedEC run summary

See config.json for dataset, model, repeats and cache policy.

| Coordinator | Successful runs | Query latency (s) | Cache hit (%) |
| --- | ---: | ---: | ---: |
| affinity_hash | 3 | 37.879 | 62.16 |
| round_robin | 3 | 35.097 | 68.49 |
| cost_aware | 3 | 36.463 | 68.41 |
| single_worker | 3 | 63.201 | 49.93 |

Failed queries: 0. Completed queries: 12.
Query latency is the server response latency; runtime_comparison includes client startup.
Charts show means with sample standard deviations across successful repeats.
Engine load ranks prompt-token deltas within each query, then averages each rank.
Missing metrics are shown as n/a and omitted from charts.
Logs: icp.log, coordinator/{leader,worker,workers,run_N}.log.

## Kalypso pipeline scheduler

| Coordinator | Completed tasks | Retries | Failed attempts | Peak queued (sampled) | HTTP retries |
| --- | ---: | ---: | ---: | ---: | ---: |
| affinity_hash | 1000.0 | 43.3 | 0.0 | 546.0 | 0.0 |
| round_robin | 1000.0 | 47.7 | 0.0 | 546.0 | 0.0 |
| cost_aware | 1000.0 | 54.0 | 0.0 | 546.0 | 0.0 |
| single_worker | 1000.0 | 50.3 | 0.0 | 769.0 | 0.0 |

Counts are per stage task, summed across stages on the leader. Filtered tasks count as completed; retry attempts do not. These differ from vLLM request counts and preemptions.
Queue peaks come from 250 ms polling and can miss brief spikes. Wait/execution means come from exact scheduler histogram deltas. Servers retain caches between repeats.
HTTP retries are additional inference attempts on the same worker, separate from scheduler/generation retries. A lost response may cause duplicate GPU work; successful-run latency includes retries.
