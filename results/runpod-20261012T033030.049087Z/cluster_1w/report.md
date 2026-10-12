# Kalypso: cluster_1w

Times measure the semantic query request, excluding server startup.
No accuracy scoring. Prefix caching is enabled; repetitions may reuse KV cache.
Cluster includes leader inference plus one remote worker (two engines).

| Benchmark | Repeat | Status | Inputs | Outputs | Server seconds | Client seconds |
| --- | --- | --- | --- | --- | --- | --- |
| medec | 1 | ok | 1000 | 16 | 19.339 | 19.35168759402586 |
