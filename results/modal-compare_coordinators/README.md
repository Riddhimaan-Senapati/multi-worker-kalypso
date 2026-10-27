# Coordinator runs

Reduced-corpus runs used `modal_0_5b`: 50 claims, 0.5B, the bundled 7,298-page
index, T4. Full-corpus runs use the 5.4M-document index in `kalypso-fever`.

| Run | Benchmark | Layout | Status |
| --- | --- | --- | --- |
| run001 | fever_no_cascade_model baseline | 0.5B, T4:2, reduced index | ok, 49 rows |
| run002 | fever_with_cascade_model baseline | 0.5B, T4:2, reduced index | ok, 33 rows |
| run003 | no-cascade, four coordinators | 0.5B, T4:2, reduced index | ok |
| run004 | no-cascade baseline | L40S:3, full index | stopped while queued, no trial |
| run005 | no-cascade baseline | L40S:2, full index | stopped while queued, no trial |
| run006 | no-cascade baseline | A100-80GB:2, full index | stopped while queued, no trial |
| run007 | no-cascade baseline | A100-40GB:2, full index | stopped while queued, no trial |
| run008 | no-cascade baseline | L40S:1, full index | failed at ICP startup, wrapper API |
| run009 | no-cascade baseline | L40S:1 shared, full index | stopped at startup, client disconnected |

Full-corpus single-GPU runs live under `results/modal-full_fever_single/`.
`run001` failed on a 4,278-token prompt against a 4096 context; `run002` uses
8192 context and one sequence.

run009 was started with `modal_full_fever_single` before that config was given
its own `name`, so it lives under `modal-compare_coordinators`. Future full runs
land under `results/modal-full_fever/`, `results/modal-full_fever_baseline/`, or
`results/modal-full_fever_single/`.

Each completed run has `config.yaml`, `run.json`, `project.zip`, the trial's
`response.json`, `metrics_before.json`, `metrics_after.json`, and
`reports/summary.json` plus charts.
