# Full-FEVER results: layout, GPU class and coordinator

- Model: Qwen2.5-7B-Instruct, float16, `max_model_len: 8192`, `max_num_seqs: 8`
- Data: 1,000 FEVER claims, full 5.4M-document ColBERT index, no cascade
- Repeats: three per scenario. Each repeat is a fresh Modal sandbox on
  freshly allocated GPUs, so the spreads include hardware variation
- Leader reserve is `gpu_memory_utilization` times the card, 0.9 on its own
  GPU and 0.5 when it shares one with ColBERT

Values are mean ± sample deviation over successful repeats.

## Layout and GPU class

| Cell | Latency (s) | Rows | Cache hit | Leader reserve | Peak used | Peak KV | n |
|---|---|---|---|---|---|---|---|
| 1 GPU shared, A100-40GB | 162.1 ± 2.0 | 51 | 6.0 % ± 0.1 % | 20 GiB | 22.1 ± 0.5 GiB | 5.4 % ± 0.8 % | 3/3 |
| 1 GPU shared, L40S | 198.5 ± 2.6 | 50 ± 1 | 8.2 % ± 1.3 % | 22 GiB | 24.8 ± 0.4 GiB | 3.5 % ± 0.9 % | 3/3 |
| 2 GPU, A100-40GB | 156.0 ± 3.9 | 51 | 10.8 % ± 1.4 % | 36–72 GiB | 48.1 ± 20.6 GiB | 1.3 % ± 0.8 % | 3/3 |
| 2 GPU, L40S | 195.4 ± 4.3 | 51 | 11.5 % | 40 GiB | 40.6 ± 0.0 GiB | 1.2 % ± 0.5 % | 3/3 |
| 3 GPU, A100-40GB | 160.7 ± 10.9 | 51 | 10.8 % ± 1.4 % | 36–72 GiB | 48.1 ± 20.6 GiB | 0.9 % ± 0.5 % | 3/3 |
| 3 GPU, L40S | 194.6 ± 1.4 | 51 | 11.5 % | 40 GiB | 40.6 ± 0.0 GiB | 0.9 % ± 0.2 % | 3/3 |

Note: 4 A100 trials reported an 80 GiB card while the rest reported 40 GiB, so Modal did not always allocate the requested size. Those repeats are baseline baseline rep 2, fever baseline rep 3, fever cost_aware rep 3, fever round_robin rep 3. Latency does not track the larger card.

## Coordinators on three GPUs

A cluster scenario admits against twice the KV budget of the baseline, because
the API server multiplies the per-GPU budget by the worker count, so part of each
speedup is extra admitted concurrency rather than only the second GPU.

| Scenario | A100-40GB (s) | Speedup | L40S (s) | Speedup | n A / L |
|---|---|---|---|---|---|
| baseline | 160.7 ± 10.9 | 1.00× | 194.6 ± 1.4 | 1.00× | 3 / 3 |
| round_robin | 79.9 ± 4.3 | 2.01× | 101.4 ± 0.9 | 1.92× | 3 / 3 |
| affinity_hash | 80.3 ± 0.9 | 2.00× | 99.2 ± 1.3 | 1.96× | 3 / 3 |
| cost_aware | 85.4 ± 4.4 | 1.88× | 100.4 ± 2.3 | 1.94× | 3 / 3 |

## Work per engine

Mean over successful repeats, by engine name. On the 3-GPU cells the leader
takes the last card and the worker the first.

| Cell | Scenario | Engine | Requests | Prompt tokens | Cached | Generated | Kalypso tasks |
|---|---|---|---|---|---|---|---|
| 3 GPU, A100-40GB | round_robin | leader-1 | 1002 | 948522 | 91701 | 11892 | 1000 |
| 3 GPU, A100-40GB | round_robin | worker-1 | 1001 | 940979 | 90544 | 11654 | n/a |
| 3 GPU, A100-40GB | affinity_hash | leader-1 | 996 | 933528 | 121659 | 11618 | 1000 |
| 3 GPU, A100-40GB | affinity_hash | worker-1 | 1009 | 955071 | 120816 | 11972 | n/a |
| 3 GPU, A100-40GB | cost_aware | leader-1 | 998 | 974334 | 93013 | 11378 | 1000 |
| 3 GPU, A100-40GB | cost_aware | worker-1 | 1005 | 913304 | 101691 | 12155 | n/a |
| 3 GPU, L40S | round_robin | leader-1 | 1000 | 944033 | 81605 | 11845 | 1000 |
| 3 GPU, L40S | round_robin | worker-1 | 1000 | 940780 | 81995 | 11548 | n/a |
| 3 GPU, L40S | affinity_hash | leader-1 | 1005 | 944057 | 114133 | 11762 | 1000 |
| 3 GPU, L40S | affinity_hash | worker-1 | 995 | 942986 | 111664 | 11648 | n/a |
| 3 GPU, L40S | cost_aware | leader-1 | 994 | 943052 | 88677 | 11768 | 1000 |
| 3 GPU, L40S | cost_aware | worker-1 | 1006 | 942930 | 95131 | 11621 | n/a |

## Failed trials

- modal_full_fever_l40s run004 round_robin repeat 1: Insufficient capacity to create sandbox.
- modal_full_fever_l40s run004 round_robin repeat 2: An unexpected error occurred, please contact support@modal.com; Cleanup failed: An unexpected error occurred, please contact support@modal.com

## Charts

![latency_by_cell.png](latency_by_cell.png)
![coordinators_by_gpu.png](coordinators_by_gpu.png)
![memory_constraint.png](memory_constraint.png)
