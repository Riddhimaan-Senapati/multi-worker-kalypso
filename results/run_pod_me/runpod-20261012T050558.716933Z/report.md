# Kalypso: runpod-20261012T050558.716933Z

Times measure the semantic query request, excluding server startup.
No accuracy scoring. Prefix caching is enabled; repetitions may reuse KV cache.
Cluster includes leader inference plus one remote worker (two engines).

| Scenario | Benchmark | Repeat | Status | Inputs | Outputs | Server seconds | Client seconds | Elapsed seconds | Limit seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_gpu | medec | 1 | ok | 1000 | 400 | 116.251 | 116.34083535522223 | 117.096 | 900.0 |
| single_gpu | medec | 2 | ok | 1000 | 399 | 104.2 | 104.2889417372644 | 104.565 | 900.0 |
| single_gpu | medec | 3 | ok | 1000 | 399 | 111.736 | 111.82831433787942 | 112.071 | 900.0 |
