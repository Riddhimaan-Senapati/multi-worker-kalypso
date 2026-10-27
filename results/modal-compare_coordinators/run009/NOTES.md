# Full FEVER baseline, single-GPU fallback

Status: stopped at 18:53 UTC. The ICP finished loading, then the local CLI
client disconnected and the CLI stopped the app. No benchmark trial ran. This
was not an out-of-memory failure.

- Config: `.vllm_bench/configs/modal_full_fever_single.yaml`
- Corpus: full 5.4M-document index in the `kalypso-fever` volume
- Claims: 1,000, no cascade
- Model: Qwen2.5-7B-Instruct, float16
- Layout: one L40S. The leader uses `gpu_memory_utilization: 0.5` and ColBERT
  shares GPU 0. This is a capacity fallback, not the separate-GPU layout.
- Timings are not directly comparable to the paper or to the three-GPU config.
- App: ap-jXnGMWZhcPo9e4Zaz5dxSe
- Config name at launch: compare_coordinators (before the config was renamed)

Read `reports/summary.json`, `runs.csv`, and `engines.csv` after completion.
