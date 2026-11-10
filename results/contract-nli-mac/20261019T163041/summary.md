# Contract-NLI coordinator comparison

- Machine: Apple M4, 10 cores, 24 GiB; 3 threads per engine
- Model: Qwen/Qwen2.5-0.5B-Instruct, max model length 8192
- Data: sample, 10 contracts × 10 hypotheses
- Commit: 8c2fa2b (diego/contract-nli-bench)

Values are mean ± standard deviation over successful repeats. Latency is client-side for the whole query. Imbalance is max ÷ mean prompt tokens across engines (1.00 = even). Agreement is against the first C0 run.

| Config | Runs ok | Latency (s) | Speedup vs C0 | Cache hit rate | Imbalance | Preemptions | Output rows | Pair agreement | Text agreement |
|---|---|---|---|---|---|---|---|---|---|
| C0_single | 3/3 | 672.6 ± 23.8 | 1.00× | 89.1% | n/a | 0 | 69.0 | 100.0% | 100.0% |
| C1_round_robin_1w | 3/3 | 572.3 ± 21.2 | 1.18× | 83.9% ± 0.0% | 1.01 ± 0.00 | 0 | 69.0 | 100.0% | 100.0% |
| C2_affinity_hash_1w | 3/3 | 466.9 ± 22.2 | 1.44× | 89.3% ± 0.2% | 1.09 ± 0.05 | 0 | 69.0 | 100.0% | 99.5% ± 0.8% |
| C3_cost_aware_1w | 3/3 | 575.6 ± 23.4 | 1.17× | 83.8% ± 0.0% | 1.07 ± 0.01 | 0 | 69.0 | 100.0% | 100.0% |
| C4_round_robin_2w | 3/3 | 543.6 ± 53.8 | 1.24× | 78.4% ± 0.1% | 1.05 ± 0.03 | 0 | 69.0 | 100.0% | 98.6% |
| C5_affinity_hash_2w | 3/3 | 495.3 ± 31.3 | 1.36× | 89.0% ± 0.1% | 2.04 ± 0.31 | 0 | 69.0 | 100.0% | 98.6% |
| C6_cost_aware_2w | 3/3 | 572.3 ± 41.5 | 1.18× | 78.7% ± 0.2% | 1.10 ± 0.01 | 0 | 69.0 | 100.0% | 100.0% |

## Work per engine (mean over successful repeats)

Averaged by engine name. When the busiest engine changes between repeats (affinity_hash), this hides per-run skew; use the Imbalance column or the ranked engine-load chart for balance.

| Config | Engine | Requests | Prompt tokens | Cached tokens | Generated tokens | Preemptions |
|---|---|---|---|---|---|---|
| C0_single | leader | 185 | 492204 | 438528 | 12892 | 0 |
| C1_round_robin_1w | leader | 93 | 248064 | 208043 | 6714 | 0 |
| C1_round_robin_1w | worker:8001 | 93 | 246827 | 207147 | 6529 | 0 |
| C2_affinity_hash_1w | leader | 100 | 251732 | 224000 | 7130 | 0 |
| C2_affinity_hash_1w | worker:8001 | 91 | 251621 | 225280 | 6424 | 0 |
| C3_cost_aware_1w | leader | 81 | 228852 | 190720 | 6992 | 0 |
| C3_cost_aware_1w | worker:8001 | 105 | 265540 | 223445 | 6208 | 0 |
| C4_round_robin_2w | leader | 60 | 156370 | 121515 | 4201 | 0 |
| C4_round_robin_2w | worker:8001 | 60 | 161796 | 126891 | 4154 | 0 |
| C4_round_robin_2w | worker:8002 | 60 | 166832 | 131925 | 3810 | 0 |
| C5_affinity_hash_2w | leader | 71 | 194608 | 173141 | 4596 | 0 |
| C5_affinity_hash_2w | worker:8001 | 55 | 145396 | 129451 | 3747 | 0 |
| C5_affinity_hash_2w | worker:8002 | 56 | 147966 | 131755 | 4052 | 0 |
| C6_cost_aware_2w | leader | 66 | 180782 | 145109 | 4054 | 0 |
| C6_cost_aware_2w | worker:8001 | 56 | 156185 | 122027 | 4746 | 0 |
| C6_cost_aware_2w | worker:8002 | 63 | 156867 | 121728 | 4298 | 0 |

## Charts

![latency.png](latency.png)
![cache_hit_rate.png](cache_hit_rate.png)
![engine_load.png](engine_load.png)
