# Kalypso: cluster_1w

Times measure the semantic query request, excluding server startup.
No accuracy scoring. Prefix caching is enabled; repetitions may reuse KV cache.
Cluster includes leader inference plus one remote worker (two engines).

| Scenario | Benchmark | Repeat | Status | Inputs | Outputs | Server seconds | Client seconds | Elapsed seconds | Limit seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cluster_1w | medec | 1 | ok | 1000 | 397 | 89.169 | 89.22615487873554 | 89.57 | 900.0 |
| cluster_1w | medec | 2 | ok | 1000 | 397 | 53.972 | 54.05734422430396 | 54.56 | 900.0 |
| cluster_1w | medec | 3 | ok | 1000 | 398 | 61.704 | 61.79413251578808 | 62.061 | 900.0 |
