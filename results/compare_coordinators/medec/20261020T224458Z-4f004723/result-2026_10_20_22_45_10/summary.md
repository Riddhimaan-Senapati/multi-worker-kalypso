# MedEC run summary

See config.json for dataset, model, repeats and cache policy.

| Coordinator | Successful runs | Query latency (s) | Cache hit (%) |
| --- | ---: | ---: | ---: |
| round_robin | 3 | 39.968 | 61.38 |
| affinity_hash | 3 | 37.979 | 67.08 |
| cost_aware | 3 | 41.840 | 64.52 |
| single_worker | 3 | 72.180 | 47.83 |

Failed queries: 0. Completed queries: 12.
Query latency is the server response latency; runtime_comparison includes client startup.
Charts show means with sample standard deviations across successful repeats.
Engine load ranks prompt-token deltas within each query, then averages each rank.
Missing metrics are shown as n/a and omitted from charts.
Logs: icp.log, coordinator/{leader,worker,workers,run_N}.log.

## Kalypso pipeline scheduler

| Coordinator | Completed tasks | Retries | Failed attempts | Peak queued (sampled) | HTTP retries |
| --- | ---: | ---: | ---: | ---: | ---: |
| round_robin | 1000.0 | 66.0 | 0.0 | 590.0 | 0.0 |
| affinity_hash | 1000.0 | 50.0 | 0.0 | 590.0 | 0.0 |
| cost_aware | 1000.0 | 51.3 | 0.0 | 590.0 | 0.0 |
| single_worker | 1000.0 | 60.3 | 0.0 | 790.0 | 0.0 |

Counts are per stage task, summed across stages on the leader. Filtered tasks count as completed; retry attempts do not. These differ from vLLM request counts and preemptions.
Queue peaks come from 250 ms polling and can miss brief spikes. Wait/execution means come from exact scheduler histogram deltas. Servers retain caches between repeats.
HTTP retries are additional inference attempts on the same worker, separate from scheduler/generation retries. A lost response may cause duplicate GPU work; successful-run latency includes retries.
