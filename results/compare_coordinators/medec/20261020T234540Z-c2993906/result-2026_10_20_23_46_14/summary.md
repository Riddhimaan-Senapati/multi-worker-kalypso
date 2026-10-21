# MedEC run summary

See config.json for dataset, model, repeats and cache policy.

| Coordinator | Successful runs | Query latency (s) | Cache hit (%) |
| --- | ---: | ---: | ---: |
| affinity_hash | 3 | 32.076 | 80.56 |
| anti_affinity | 3 | 36.399 | 74.13 |

Failed queries: 0. Completed queries: 6.
Query latency is the server response latency; runtime_comparison includes client startup.
Charts show means with sample standard deviations across successful repeats.
Engine load ranks prompt-token deltas within each query, then averages each rank.
Missing metrics are shown as n/a and omitted from charts.
Logs: icp.log, coordinator/{leader,worker,workers,run_N}.log.

## Kalypso pipeline scheduler

| Coordinator | Completed tasks | Retries | Failed attempts | Peak queued (sampled) | HTTP retries |
| --- | ---: | ---: | ---: | ---: | ---: |
| affinity_hash | 1000.0 | 48.7 | 0.0 | 590.0 | 0.0 |
| anti_affinity | 1000.0 | 55.0 | 0.0 | 590.0 | 0.0 |

Counts are per stage task, summed across stages on the leader. Filtered tasks count as completed; retry attempts do not. These differ from vLLM request counts and preemptions.
Queue peaks come from 250 ms polling and can miss brief spikes. Wait/execution means come from exact scheduler histogram deltas. Servers retain caches between repeats.
HTTP retries are additional inference attempts on the same worker, separate from scheduler/generation retries. A lost response may cause duplicate GPU work; successful-run latency includes retries.
