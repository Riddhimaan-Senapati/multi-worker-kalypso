# Kalypso: single_gpu

Times measure the semantic query request, excluding server startup.
No accuracy scoring. Prefix caching is enabled; repetitions may reuse KV cache.
Cluster includes leader inference plus one remote worker (two engines).

| Scenario | Benchmark | Repeat | Status | Inputs | Outputs | Server seconds | Client seconds | Elapsed seconds | Limit seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_gpu | medec | 1 | ok | 1000 | 395 | 123.44 | 123.51785879209638 | 124.086 | 900.0 |
| single_gpu | medec | 2 | ok | 1000 | 397 | 116.768 | 116.83196594193578 | 117.55 | 900.0 |
| single_gpu | medec | 3 | ok | 1000 | 395 | 124.961 | 125.04922450333834 | 125.58 | 900.0 |
