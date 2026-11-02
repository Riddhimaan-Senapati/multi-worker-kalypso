# Handoff

State as of 2026-11-01. Branch `fever/harness` at `1fe1a71`. One open draft PR,
#64. The results data is local and ignored; the figure index is tracked.

## Start here: the open bug

`modal_fever/fever_benchmark.py:268` requests `{GPU}:3` for the `benchmark`
function regardless of `--scenarios`. `modal_fever/run_action.py:32` pins
ColBERT and the cascade to GPU 2. So `--scenarios single_gpu` still asks for
three GPUs, leaves GPU 1 idle, and cannot use the paper's 1-GPU shared layout.
On L40S:3 it inherits the capacity shortage. The 1- and 2-GPU paper cells came
from the external CLI, not this harness.

The fix is to derive the GPU request and `SERVICE_GPU` from the scenarios. A
`single_gpu` run needs the leader and ColBERT on one card with a 0.5 reserve.
The cluster cells need the dedicated layout. `modal_fever/run_action.py:99`
only checks `device_count() >= 1`, so the mismatch is never caught before a paid
run.

The sample has a second gap. `fever_benchmark.py` forwards only
`--engine-memory`; `run_action.py:200-201` never passes `max_model_len`,
`max_num_seqs`, or `max_num_batched_tokens`. The `a40-7b` profile wins:
0.95, 32768, 128, 16384. The paper cells use 0.5, 8192, 8, 1024 shared and 0.9
dedicated. The sample is not the paper cell.

## The cascade bug we fixed

The sample first failed with `ModuleNotFoundError: litellm`. After installing
it, a 2,226-token prompt hit the 2048 cascade context. Fixed by `litellm` in the
harness image and `requirements/kalypso-icp.txt`, `api_key="EMPTY"` for hosted
vLLM, and `MAX_MODEL_LEN=32768` for the cascade. Run
`20261028T174341Z-3dd284a2` on A100-80GB:3 completed. Both scenarios are `ok`;
10 inputs each, 0 rows kept.

Still open: the full-corpus cascade, a live cascade test, and any proof that
the filter accepts a row. The harness always uses the cascade and does not
record the flag. The paper runs are no-cascade. Do not drop harness runs into
the paper tables.

## Where things stand

| Item | State |
| --- | --- |
| PR | [#64](https://github.com/Riddhimaan-Senapati/multi-worker-kalypso/pull/64), draft, `main` base |
| Branch | `fever/harness`, the only branch |
| Diff | 73 files, about +5.6k / −1.0k |
| Tests | 79, about 1.5 s |
| Results PR | #55 closed; `fever/results` deleted |
| Runs | local `results-riddhimaan/`, about 91 MB, ignored |
| Figures | `figures/fever/summary.md` tracked; PNGs ignored and absent |
| External CLI | `viniciusCSreis/vllm_benchmark` at `a8a94f1` plus the fork patch |

The PR carries the serving metrics, the Modal harness, the configs, the tooling,
the cleanup, the docs, and the figure index. The 935-file results data is not in
the PR.

## What the work is

Run FEVER on Modal against the full 5.4M-document ColBERT index. One thousand
claims per run, three repeats per scenario, Qwen2.5-7B, no cascade. Six cells:
1, 2, and 3 GPUs on A100-40GB and L40S.

## What the data says

Layout is worth 2.0 % on L40S and 3.9 % on A100. GPU class is worth about 20 %.
A100-40GB leads at every layout. The four coordinators all roughly double the
baseline and do not separate. `cost_aware` was best on one sample at 2.09x in
`modal-full_fever/run002` and is the slowest across three at 1.88x.

Part of each cluster speedup is a doubled admission budget, because
`api_server.py:1572` multiplies the per-GPU KV budget by the worker count. The
Kalypso queue-wait column is admission wait only and swings 0.5 s to 27 s
between repeats. Do not publish it. Four of the 18 A100 trials got an 80 GiB
card under a 40 GiB request; latency did not track the larger card.

## Where the data and figures live

- Local: `results-riddhimaan/`, about 91 MB, 18 run dirs, the 10 paper runs,
  130 per-run charts, and the combined chart. The folder is ignored by git.
  `results-riddhimaan/PAPER_TABLES.md` and `modal-paper-summary/summary.md`
  are the full tables.
- Durable: the `kalypso-fever` volume under `results/modal/`. It has 27 run
  dirs: 12 pre-paper, the 10 paper runs, the paper-table index, and four from
  Oct 28. Those four are the probe `7cdf6764`, failed samples `3fe79226` and
  `6a8ab177`, and the successful cascade sample `3dd284a2`.
- Zip: `~/Downloads/results-riddhimaan.zip`, 23 MB, 1,472 entries, 131 PNGs,
  18 run dirs. The snapshot is 17:11 on Oct 28, so it predates the 17:46
  successful sample.
- Tracked index: `figures/fever/summary.md`. It has the layout and coordinator
  tables, the failed trials, a table of the 13 chart files, the run-to-folder
  map, and 130 image links. The PNGs are ignored and absent, so the links are
  broken in a clone. The 130 source charts are in
  `results-riddhimaan/<run>/reports/`. Copy them into the variant folders, or
  commit them with a negation in `figures/fever/.gitignore`.
- The results data and the zip are not in the PR.

## How to run

Tests.

```bash
.venv/bin/python -m unittest discover -s tests/kalypso
```

The external CLI is not in this repo. The temp venv at
`/private/var/folders/5p/lfrs00fd0w94kttwx47pd57h0000gn/T/opencode/vbench` no
longer has `vllm-benchmark`. Rebuild it.

```bash
git clone https://github.com/viniciusCSreis/vllm_benchmark
cd vllm_benchmark && git checkout a8a94f1
git apply -p1 /path/to/multi-worker-kalypso/docs/patches/vllm-benchmark-kalypso-fork.patch
python -m pip install '.[modal]'
cd tests && python -m unittest discover -s .
```

The patch carries two changes: the `kalypso:*` metrics in `parse_metrics` and
the report maps, and `App.lookup` in `run_session`. The 27 CLI tests passed on
Oct 28; re-run them from the checkout.

Smoke, 20 claims on one A100-40GB, about $0.05.

```bash
vllm_bench run_scenarios --config modal_full_fever_smoke \
  --benchmark fever_no_cascade_model --scenario baseline
```

The recorded `modal-validate_app_fix/run001` is `ok`, 0 rows, 5.0 s.

Sample, the harness path. It requests three GPUs and runs the cascade. Use
A100-80GB:3 when L40S:3 has no capacity.

```bash
KALYPSO_MODAL_GPU=A100-80GB modal run --detach \
  modal_fever/fever_benchmark.py --action sample
```

Tables, from the external CLI layout.

```bash
python modal_fever/summarize_runs.py
```

The script reads `results-riddhimaan/` and writes
`results-riddhimaan/modal-paper-summary/`. It does not read harness runs such as
`3dd284a2`; their layout is `runpod-<stamp>/report.json` and `config.json`, not
`config.yaml` and `data/*/*/run_*/result.json`.

Figures.

```bash
vllm_bench report results-riddhimaan/<run>
cp results-riddhimaan/<run>/reports/*.png figures/fever/<folder>/
```

The run-to-folder map is in `figures/fever/summary.md`.

## Next work, in order

1. Fix the three-GPU sample. Derive the GPU request and `SERVICE_GPU` from the
   scenarios, and pass the cell's four engine limits. Prove `single_gpu` on one
   GPU.
2. Land #64, or restore the figure PNGs before review. The index is usable as a
   table and run map only.
3. Add a full-corpus `fever_with_cascade_model` entry. Record whether a run used
   the cascade. Add a live cascade test.
4. Make `summarize_runs.py` read harness runs, or keep the harness out of the
   paper tables.
5. Pin the A100 size, or report the 80 GiB mix. Revisit the queue-wait metric.
   Add repeats before claiming small differences.
6. Fix the small bugs: `fever_benchmark.py:227-235` writes
   `results_committed: true` on failure; half-set cascade thresholds silently
   delegate; `tools/serve_fever_icp.sh:20` still names Llama; the tests do not
   cover the GPU request or the cascade context.

## Gotchas

- Capacity is shape-specific. L40S:3 sat at 0 tasks for 84 s; L40S:1/2 and
  A100-40GB:1/2/3 scheduled in seconds.
- Long Modal actions must use `.spawn()`. A blocking `.remote()` is killed with
  the client.
- `max_num_seqs` does not size the KV cache. `gpu_memory_utilization` does.
- Each trial is a fresh sandbox on fresh physical GPUs.
- `project.zip` is the 80 MB upload and is excluded. `project.sha256`
  identifies the tree.
- The harness image is `viniciuscsreis/kalypso-runpod:modal-base` plus the nvcc
  and litellm layers. The paper runs used the CLI image
  `viniciuscsreis/kalypso-bench@sha256:5dea2538...`.
- `AGENTS.md` is gitignored (`.gitignore:192`). The updated file is local; this
  handoff is the portable copy.
- The results folder and the figure PNGs are ignored. A fresh clone has the
  code and the index, not the data or images.

## What was deleted and closed

- #55 closed; `fever/results` deleted. The data is local and on the volume.
- The vendored CLI went to an external checkout plus the patch. The BioDEX
  preflight, the SSH copy, `comparison.md`, the `a40-0.5b` profile, the A40
  estimate, `paper_table.py`, the local comparison tool, and the extra volume
  patch are gone.
- The per-run PNGs were removed from git. They are local, in the zip, and
  regenerable.

## Cost

About $23.50 of Modal GPU time for the paper batch. The cascade samples and the
probe add a few dollars. No app or container is running.
