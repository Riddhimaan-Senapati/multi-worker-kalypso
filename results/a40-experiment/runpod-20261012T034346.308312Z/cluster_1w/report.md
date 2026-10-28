# Kalypso: cluster_1w

Times measure the semantic query request, excluding server startup.
No accuracy scoring. Prefix caching is enabled; repetitions may reuse KV cache.
Cluster includes leader inference plus one remote worker (two engines).

| Benchmark | Repeat | Status | Inputs | Outputs | Server seconds | Client seconds |
| --- | --- | --- | --- | --- | --- | --- |
| medec | 1 | ok | 1000 | 14 | 16.194 | 16.207285944954492 |
| contract-nli | 1 | failed | — | — | — | — |
| biodex | 1 | blocked | — | — | — | — |

- contract-nli (1): Benchmark timeout; servers will be stopped

- biodex (1): Scenario stopped after a failed benchmark to avoid outstanding requests
