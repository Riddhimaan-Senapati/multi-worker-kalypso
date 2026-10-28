# A40 parameter experiment — 2026-10-12

Testing stopped before the requested 15-minute budget expired. Both engines were
stopped and both A40 GPUs reported 0 MiB allocated afterward. The RunPod itself
remains running; stopping the model processes does not stop Pod billing.

## Configuration selected from the tested candidates

- Model: Qwen/Qwen2.5-0.5B-Instruct, float16.
- Per engine: max_num_seqs=128, max_num_batched_tokens=8192.
- GPU memory utilization=0.7; context length=32768; tensor parallel size=1.
- Single: GPU 0. Cluster: leader GPU 0, remote worker GPU 1.

| MEDEC configuration | First request (s) | Cached repeat (s) | Output rows, first / repeat |
| --- | --- | --- | --- |
| Previous: 2 sequences, 512 tokens, one GPU | 21.554 | — | 14 / — |
| 32 sequences, 4096 tokens, one GPU | 14.400 | 6.865 | 14 / 13 |
| 128 sequences, 8192 tokens, one GPU, tuning run | 13.711 | 6.553 | 13 / 13 |
| Previous cluster: 2 sequences, 512 tokens per engine | 19.339 | — | 16 / — |
| Final: 128 sequences, 8192 tokens, one GPU | 13.732 | — | 13 / — |
| Final cluster: 128 sequences, 8192 tokens per engine | 16.194 | — | 14 / — |

The final single-GPU request was 36.3% faster than its previous measurement.
The final cluster request was 16.3% faster than its previous measurement.
The tuned cluster was 17.9% slower than the tuned single GPU on this workload.
These are individual measurements, with different outputs and possible cache
behavior differences. They do not establish a universal parameter optimum or
an equivalent-work speedup. Server startup is excluded from request latency.

## Larger workloads within the budget

Contract-NLI full dataset: 607 contracts. Both the single-GPU and cluster
attempts exceeded the 150-second per-request cap and were stopped. No full
latency comparison is available. The raw service logs and GPU samples are in
[the final run](runpod-20261012T034346.308312Z/report.md).

BioDEX full dataset: 500 articles and 11,271 reaction labels. An exploratory CPU
index build consumed time before inference; that run was interrupted to
prioritize Contract-NLI. BioDEX was blocked after the Contract-NLI timeout in
the final suite. No BioDEX speedup was measured. The runner now supports
--icp-gpu for a future GPU embedding run, but this timed experiment did not
complete that comparison.

## Reproducible artifacts

- [Final one-GPU vs cluster comparison](runpod-20261012T034346.308312Z/comparison.md)
- [Final combined report](runpod-20261012T034346.308312Z/report.json)
- Tuning runs and complete HTTP responses: tuning-a40/seq32 and tuning-a40/seq128.
- Each final scenario includes GPU utilization/memory samples in gpu.csv.
- Local validation: nine runner tests passed; shell syntax and diff checks passed.
