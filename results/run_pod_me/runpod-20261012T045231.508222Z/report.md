# Kalypso: runpod-20261012T045231.508222Z

Times measure the semantic query request, excluding server startup.
No accuracy scoring. Prefix caching is enabled; repetitions may reuse KV cache.
Cluster includes leader inference plus one remote worker (two engines).

| Scenario | Benchmark | Repeat | Status | Inputs | Outputs | Server seconds | Client seconds | Elapsed seconds | Limit seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_gpu | medec | 1 | ok | 1000 | 393 | 115.792 | 115.88058607280254 | 116.609 | 900.0 |
| single_gpu | medec | 2 | ok | 1000 | 395 | 110.048 | 110.14050439372659 | 110.575 | 900.0 |
| single_gpu | medec | 3 | ok | 1000 | 395 | 116.963 | 117.05789959430695 | 117.569 | 900.0 |
