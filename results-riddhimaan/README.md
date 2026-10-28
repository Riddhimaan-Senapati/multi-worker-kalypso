# FEVER benchmark runs

Every completed FEVER run is stored here, one directory per config invocation.
The dataset is FEVER at full scale: 1,000 claims per run, the 5.4M-document
ColBERT index, Qwen2.5-7B, and three repeats per scenario.

```
results-riddhimaan/
  modal-<config name>/
    runNNN/                 # one invocation; run.json lists its trials
      config.yaml           # the effective config, merged over .vllm_bench/configs/base.yaml
      run.json              # every planned trial
      project.sha256        # identifies the archived source tree
      reports/              # summary.json, runs.csv, engines.csv (no charts, by design)
      data/<benchmark>/<scenario>/run_<n>/
        result.json         # status, latency, rows, per-engine counters
        response.json       # the rows the client kept
        metrics_before.json metrics_after.json metrics_samples.jsonl
        benchmark.log
        services/<service>/ # container.log, gpu_samples.jsonl
```

Per-run charts are not kept under `results-riddhimaan/`. Each `reports/` folder
holds only the tables. The figure index is `../figures/fever/summary.md`. The
PNGs are generated and ignored in git, and the folder layout is kept with
`.gitkeep` files. The combined four-panel chart is at
`modal-paper-summary/charts.png`.
`vllm_bench report <run dir>` regenerates a run's own charts if one is ever
needed on its own.

A trial is one `(benchmark, scenario, repeat)`. One run holds `runs:` repeats of
each scenario, and each trial gets its own Modal sandbox, so repeats are separate
machines rather than separate processes.

`project.zip` is not committed. It is the source snapshot uploaded to Modal, 80 MB
per run, and the same tree is identified by `project.sha256`. The archives and a
second copy of every run are on the `kalypso-fever` volume under
`results/modal/<run-id>/`, catalogued in `modal_fever/HANDOFF.md`.

`modal-paper-summary/summary.md` collects the whole batch into one file: the
layout and coordinator tables, work per engine, and one four-panel chart.
Regenerate it with `python modal_fever/summarize_runs.py`.

## Figures

`figures/fever/summary.md` embeds the 13 per-run charts for each GPU variant and
lists the run that produces each set. The PNGs are generated and ignored; the
folders are `figures/fever/a100-40gb-1gpu/`, `l40s-1gpu/`, `a100-40gb-2gpu/`,
`l40s-2gpu/`, `a100-40gb-3gpu/`, and `l40s-3gpu/<run>/`.

## Full FEVER, layout by GPU

The paper table comes from six cells at `runs: 3`. Regenerate it with
`python modal_fever/summarize_runs.py`, which reads the runs listed in
`PAPER_RUNS`.

| Cell | Runs |
| --- | --- |
| 1 GPU A100-40GB shared | `modal-full_fever_single_a100/run002` |
| 1 GPU L40S shared | `modal-full_fever_single/run004` |
| 2 GPU A100-40GB | `modal-full_fever_baseline/run002` |
| 2 GPU L40S | `modal-full_fever_baseline_l40s/run002` |
| 3 GPU A100-40GB, four coordinators | `modal-full_fever/run003` |
| 3 GPU L40S, four coordinators | `modal-full_fever_l40s/run003` to `run008` |

The L40S 3-GPU cell is spread over five runs because it lost trials to capacity
errors and Modal app stops.

## Other directories

- `modal-full_fever_single/run002`: the `max_num_seqs: 1` run that took 648 s,
  kept only as the before side of the 3.17x concurrency comparison.
- `modal-validate_app_fix/`: 20 claims on one A100, the smoke run that validated
  the deployed-app fix.

The reduced-corpus runs, which used the 7,298-page index instead of the full
5.4M-document one, and every run that produced no passing trial, were deleted on
2026-10-27 and are not part of this tree.

The RunPod-era results that predate the Modal work were deleted on 2026-10-28.

The `*.out` and `*.err` files are LaunchAgent logs, and the `run_*.sh` scripts are
the launch scripts that produced them.
