# Kalypso: runpod-20261012T045909.095057Z

Times measure the semantic query request, excluding server startup.
No accuracy scoring. Prefix caching is enabled; repetitions may reuse KV cache.
Cluster includes leader inference plus one remote worker (two engines).

| Scenario | Benchmark | Repeat | Status | Inputs | Outputs | Server seconds | Client seconds | Elapsed seconds | Limit seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_gpu | medec | 1 | ok | 1000 | 398 | 124.1 | 124.19406424090266 | 124.604 | 900.0 |
| single_gpu | medec | 2 | ok | 1000 | 398 | 115.849 | 115.94423144683242 | 116.571 | 900.0 |
| single_gpu | medec | 3 | ok | 1000 | 398 | 116.129 | 116.22856990620494 | 116.585 | 900.0 |
