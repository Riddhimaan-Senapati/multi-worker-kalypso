# Kalypso: runpod-20261012T033850.023020Z

Times measure the semantic query request, excluding server startup.
No accuracy scoring. Prefix caching is enabled; repetitions may reuse KV cache.
Cluster includes leader inference plus one remote worker (two engines).

| Benchmark | Repeat | Status | Inputs | Outputs | Server seconds | Client seconds |
| --- | --- | --- | --- | --- | --- | --- |
| medec | 1 | ok | 1000 | 13 | 13.711 | 13.727789301017765 |
| medec | 2 | ok | 1000 | 13 | 6.553 | 6.564511484990362 |
