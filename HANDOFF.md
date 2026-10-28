# Handoff

State as of 2026-10-28. Read this first, then `modal_fever/HANDOFF.md` for the
harness in detail.

## Where things stand

One draft pull request, nothing merged. The results PR #55 was closed. Its run
data stays local and ignored, and the figure index rides with #64.

| PR | Branch | Base | Contents | Files |
| --- | --- | --- | --- | --- |
| [#64](https://github.com/Riddhimaan-Senapati/multi-worker-kalypso/pull/64) | `fever/harness` | `main` | Serving metrics, harness, configs, tooling, cleanup, docs, figure index | 73, +5.6k / −1.0k |

The cleanup deletes four modules no caller imports and folds the duplicated
benchmark client code into `vllm/kalypso/benchmark/builder.py`. It also fixes a
break that deletion would have caused. `docker/kalypso/prepare.py` still read
`vllm/kalypso/sem_ops/endpoint.py` as a patch target, so this branch drops it
from the list. Without the fix, the next image build on `main` fails at prepare.

PRs #48, #49, #51, #52, #53 and #55 are closed, along with the seven-PR stack
#56 to #62. The code and the figure index are in #64; the #55 run data is local
and on the volume.

## The branch

`fever/harness` is the one branch. It roots on `main` and carries the code, the
recorded runs, and the figures. The `fever/results` branch was deleted with
#55.

79 tests pass on `fever/harness` with
`.venv/bin/python -m unittest discover -s tests/kalypso`.

## What the work is

Run the FEVER benchmark on Modal against the full 5.4M-document ColBERT index,
across six hardware cells, and compare the four coordinators. One thousand
claims per run, three repeats per scenario, Qwen2.5-7B, no cascade.

The data says three things.

- **Layout barely matters.** 1, 2 or 3 GPUs spans 2.0 % on L40S and 3.9 % on
  A100. Giving ColBERT its own card does not pay for itself.
- **GPU class matters, by about 20 %.** A100-40GB leads L40S at every layout.
- **The coordinators do not separate.** All three roughly double the baseline
  and sit within noise of each other. `cost_aware` looked best on one sample at
  2.09x and is the slowest across three at 1.88x.

The tracked tables are in `figures/fever/summary.md`. The full tables and the
combined chart are in the local, ignored `results-riddhimaan/`;
`modal_fever/summarize_runs.py` rebuilds them into
`results-riddhimaan/modal-paper-summary/summary.md`.

## Next work, in order

1. **Land #64.** The results and figures ride with the code PR.
2. **The queue-wait column is not publishable.** Kalypso's
   `task_queue_wait` measures admission wait only, not time queued inside vLLM,
   and swings 0.5 s to 27 s between repeats of the same scenario. Reproduce with
   `runs.csv` in the summary folder before using the column.
3. **Four of nineteen A100 trials ran on 80 GiB cards** although the config
   asked for `A100-40GB`. Latency did not track the larger card, but the A100
   cells are not uniform hardware. Either pin the GPU size or report the mix.
4. **The cascade has run on the 10-claim sample.** Both scenarios returned `ok`
   on the fixed image. The sample kept 0 of 10 rows, which fits the 5 % keep
   rate but is one sample. A full-corpus `fever_with_cascade_model` entry is
   still missing.
5. **Only three repeats exist.** Enough to see the spread, not enough for a
   paper claim on small differences.

## How to run anything

The vllm-bench CLI is **not in this repo**. Build it from upstream plus the
patch, then install:

```bash
git clone https://github.com/viniciusCSreis/vllm_benchmark
cd vllm_benchmark && git checkout a8a94f1
git apply -p1 /path/to/multi-worker-kalypso/docs/patches/vllm-benchmark-kalypso-fork.patch
python -m pip install '.[modal]'
```

The host venv at `/private/var/folders/5p/lfrs00fd0w94kttwx47pd57h0000gn/T/opencode/vbench`
already has that fork installed as a wheel and also has matplotlib, which
`.venv` does not. Use it for the table scripts.

```bash
# cheapest end to end check, 20 claims, about 2 minutes and $0.05
/private/var/folders/5p/lfrs00fd0w94kttwx47pd57h0000gn/T/opencode/vbench/bin/vllm_bench \
  run_scenarios --config modal_full_fever_smoke \
  --benchmark fever_no_cascade_model --scenario baseline

# rebuild the tables and the combined chart from recorded runs
python modal_fever/summarize_runs.py --out results-riddhimaan/modal-paper-summary
```

Every run needs a Modal app and a sandbox. Launch long cells under a
`launchd` job, not `nohup`. The scripts under `results-riddhimaan/run_*.sh` show
the shape.

## Where the data lives

- Local working copy: `results-riddhimaan/modal-<config>/runNNN/`, ignored by
  git. It holds one directory per config invocation, with `run.json` listing
  its trials.
- The figure index is `figures/fever/summary.md`; the PNGs are generated and
  ignored, with the folder layout kept by `.gitkeep` files.
- On the Modal volume `kalypso-fever` at `results/modal/<run-id>/`, a second copy
  of the ten paper runs plus the harness-era runs. `modal_fever/HANDOFF.md` maps
  cell to run id, and `results/modal/20261027T140644Z-papertable/RUNS.md` has the
  same inside the volume.

`project.zip` is excluded from git in both places. It is the 80 MB source
snapshot uploaded to each sandbox, 2.3 GB across the batch, and GitHub rejects
pushes over 2 GB. `project.sha256` in each run identifies the tree. The root `.gitignore` ignores
`results-riddhimaan/`; `figures/fever/.gitignore` keeps the curated PNGs out.

## Gotchas that cost time

- **An ephemeral Modal app dies with the client connection.** The CLI used
  `App(...).run()`, so a connection drop stopped the app, killed the sandbox mid
  benchmark, and failed every later trial in that invocation with
  `App ... is stopped or disabled`. Three cells were lost to it. The patch
  switches to `App.lookup`, which returns a deployed app. If a run has no
  `.vllm_bench/state.json` after two minutes, check `modal container list`.
- **L40S:3 capacity comes and goes.** On 2026-10-26 it would not schedule for
  hours and then did. A100-40GB:1, :2 and :3 all scheduled within seconds.
- **`max_num_seqs` does not size the KV cache.** `gpu_memory_utilization` does.
  Setting `max_num_seqs: 1` cost 3.17x on the 1-GPU cell with identical work.
- **Each trial is a fresh sandbox on fresh physical GPUs**, so the repeat
  spreads include hardware variation, not just batching noise.
- **The results rules in `.gitignore` are narrow on purpose.** `/results/` is not
  ignored, `project.zip` and per-run `reports/*.png` are, and the summary CSVs
  are re-included explicitly.

## What was deleted, and why

The vendored CLI went to an external checkout plus a patch. The RunPod era
went too: deployment images, A40 tuning scripts, the unused A40 runtime
estimate, and the a40, run_pod_me and runpod-stamped results. So did the
reduced-corpus runs, the runs with no passing trial, the per-run chart PNGs, and
four files the reading-order guide already called dead. The results PR #55 was
closed. Its runs stay in the local ignored `results-riddhimaan/` and on the
volume; the figure index rides in `figures/fever/`.
The old paper-table script went when `summarize_runs.py` absorbed the table
code, and `tools/run_and_report_benchmarks.py`, the local coordinator comparison
script, went with it. The branch also drops the standalone copy of the volume
patch; that change lives in the fork patch. The removals are spread across the
branch's refactor commits, and each diff lists its own. The Modal harness is the
benchmark path, and `tools/kalypso_bench/run_matrix.py` still compares
coordinators locally.

## Cost

About $23.50 of Modal GPU time across the whole effort, most of it the two
three-repeat coordinator cells. Volume storage is negligible. No app is running.
Two deployed apps sit at zero tasks, `vllm-bench-validate` and
`kalypso-lookup-probe`.
