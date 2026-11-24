# Handoff: lmetric and PR #73 FEVER reruns

Snapshot: 2026-11-24. The runs have finished or failed; see Outcome.

## Goal

Rerun the L40S FEVER matrix on current main after PR #73, which fixed the
multi-worker admission and tokenization bug. Two layouts were in flight:

- The original 3-GPU cell, so the pre-#73 table can be compared directly.
- PR #73's 4-GPU, 3-worker layout, for the coordinator separation the PR
  describes.

The `lmetric` coordinator is in the reruns. The old results stay untouched.

## Code state

- `main` is `8c092c325`. PR #73 (`MAX_ACTIVE_TASKS` + CPU-parallel
  tokenization) is merged. PR #70 (lmetric coordinator and harness wiring)
  is merged. The served-model fix from PR #71 is on main.
- Local branch `feat/unity-4w-layout`:
  - `06730f581` adds the 4-GPU/3-worker Unity layout.
  - `c5b026b8a` makes the smoke health wait fail fast on an engine-core error.
  - `3ae5fd083` adds this handoff.
- Draft PR #74: https://github.com/Riddhimaan-Senapati/multi-worker-kalypso/pull/74
- The lmetric code itself is unchanged on main. The 4w change is harness only.

## Cluster state

Workspace: `/project/pi_dagarwal_umass_edu/project_4/kalypso` on `unity`.

- `src/` is the old `fever/harness` c9dc992 tree plus the hand-applied
  served-model fix and the lmetric patch. It holds the pre-#73 3-GPU results
  in `src/results/unity_l40s`.
- `src_pr73/` is a `git archive` of main `8c092c325`. The 0.13.0rc4 compiled
  extensions were copied from `src/vllm`: `*.so`, `_version.py`, and a
  symlink `vllm_flash_attn -> src/vllm/vllm_flash_attn`. The configs were
  generated with `prep_configs.sh`.
- Select the tree with `SRC=$PWD/src_pr73`. `run_scenario.sh` puts it first
  on `PYTHONPATH`.
- The cluster root `unity_scripts` were synced from `feat/unity-4w-layout`.
- `SRC=$PWD/src_pr73 bash verify_setup.sh` passed every check.
- The 3-GPU smoke passed, so the old extensions are compatible with the main
  Python tree.

## Layouts

| Layout | Worker GPUs | Leader | ColBERT | GPUs | Config | Results class |
|---|---|---|---|---|---|---|
| 3gpu | 0 | 2 | GPU 1 | 3 | `slurm_full_<scenario>_l40s` | `l40s` |
| 4w | 0,1,2 | 3 | CPU | 4 | `slurm_full_<scenario>_l40s_4w` | `l40s_4w` |

- `LAYOUT` defaults to `3gpu`. `kalypso_full_4w.sbatch` sets `LAYOUT=4w`.
- The 4w configs set `services.worker.replicas: 3`. The 3gpu configs use one
  worker.
- The 4w baseline reserves four GPUs but starts only one engine on GPU 3.
  The coordinators start three workers plus the leader.
- The 4w rows are not directly comparable to the old 3-GPU table because
  ColBERT moved from GPU 1 to CPU and the baseline changed engine count.

## First attempt and the bad node

The first smokes were `2133289` (4w) and `2135616` (3gpu). Both landed on
`gpu031` and timed out at one hour. All dependent cells were cancelled:
`2133323`-`2133327` (4w) and `2135659`-`2135663` (3gpu).

Root cause: worker 0's engine core failed with

```
torch.AcceleratorError: CUDA error: CUDA-capable device(s) is/are busy or unavailable
```

on GPU 0 of `gpu031`. The leader and the other workers loaded the same model
and tree on GPUs 1-3. `gpu031` is `IDLE+RESERVED`; GPU 0 is the bad device.
The fan-out and the main code are not implicated.

The health wait also kept looping because the worker API server stayed alive
after its engine core died. `wait_http` now checks the engine log for
`EngineCore failed to start` or `Engine core initialization failed` and
returns early. That is commit `c5b026b8a`.

## Relaunched jobs and outcome

All smokes and cells used `--exclude=gpu031`.

| Cell | 4-GPU layout | State | 3-GPU rerun | State |
|---|---|---|---|---|
| smoke | `2141131` | completed 14:30, but see below | `2141132` | completed 15:08, pass |
| baseline | `2141133` | failed 36:04 | `2141138` | failed 22:12 |
| round_robin | `2141134` | failed 1:25 | `2141139` | completed 7:33 |
| affinity_hash | `2141135` | failed 1:24 | `2141140` | completed 7:09 |
| cost_aware | `2141136` | failed 1:20 | `2141141` | completed 7:23 |
| lmetric | `2141137` | failed 1:20 | `2141142` | completed 7:21 |

### 3-GPU coordinators on current main

| Scenario | Trials (s) | Mean | Rows |
|---|---:|---:|---:|
| round_robin | 88.611, 88.788, 90.044 | 89.148 | 50 |
| affinity_hash | 85.298, 85.206, 85.140 | 85.215 | 50 |
| cost_aware | 87.430, 87.492, 88.785 | 87.902 | 51 |
| lmetric | 87.262, 88.098, 88.385 | 87.915 | 49-51 |

All trials are `ok`. The coordinator spread is 4.4 percent (85.215 to
89.148), up from 1.8 percent in the pre-#73 table. Affinity hash is best.
Cost aware and lmetric are tied within 0.013 s. Round robin is last. The PR
#73 claim of larger coordinator differences holds in this cell.

The new coordinator times are about 10 percent lower than the old 97-99 s.
The 3-GPU baseline is missing, so there is no current speedup number. The old
187.74 baseline is old-code data and must not be used for a new speedup.

The 3-GPU `src_pr73/results/unity_l40s` has 12 trials, the four coordinators
times three repeats. There is no baseline trial. `fever_figures.py` expects
all five scenarios and will raise on this directory.

### 3-GPU baseline failure

Job `2141138` failed after 22:12. The benchmark trial ran 39.68 s and the
client got a 500. The leader log has

```
ValueError: 'max_tokens' or 'max_completion_tokens' is too large: 8192.
This model's maximum context length is 8192 tokens and your request has 255
input tokens (8192 > 8192 - 255).
```

The baseline is the only path that uses the leader's in-process
`VLLMExecutor`; the coordinators send the map calls to remote workers. The map
request is built with `max_tokens=8192` on a 255-token prompt. The map
estimator or the executor must cap it to the remaining context. This is a
current-main regression for the single-worker path, not a Unity or lmetric
issue. The 4-GPU baseline fails the same way.

### 4-GPU cells

- The 4-GPU smoke `2141131` completed, but it did **not** run the 4w layout.
  Its result directory is `external-slurm_smoke_lmetric`, with one worker, so
  `LAYOUT=4w` did not reach `run_scenario.sh`. The smoke passed as a 3-GPU
  run and did not test the 3-worker wiring.
- The 4-GPU full coordinators `2141134`-`2141137` started three workers and
  the leader, then failed at about 1:20 with

```
Error: Repeated service URL: worker
```

from the external `vllm_bench` 0.1.1 (`vllm_bench_src/vllm_bench/external.py:23`).
`run_scenario.sh` passes `--service-url worker=...` three times; the CLI
rejects the repeated name. There is no `unity_l40s_4w` result directory. Only
`external-slurm_full_baseline_l40s_4w/run001` exists.
- The 4-GPU baseline `2141133` ran 36:04 and failed with the same
  `max_tokens` 500. The 36 minutes against 22 for the 3-GPU baseline is
  consistent with the full ColBERT index on CPU.

## What to fix before rerunning

1. Baseline `max_tokens`. The in-process executor sends 8192 on a 255-token
   prompt. Cap the map request to the remaining model context, or to
   `SemMap.MAX_TOKEN_LIMIT`, and add a test where input tokens plus max_tokens
   exceed `max_model_len`. The coordinators avoid the error; check why their
   map `max_tokens` differs.
2. 4w service URLs. `vllm_bench` 0.1.1 rejects repeated `worker` URLs. The
   `install_cli.sh` pins v0.1.4, but the Unity venv still has 0.1.1. Check
   whether 0.1.4 supports multiple replicas for `run_only`, or add a supported
   service URL list. A single `worker` URL would collect metrics for only one
   worker.
3. 4w smoke layout. Add a dedicated 4w smoke sbatch that exports `LAYOUT=4w`
   inside the script, the way `kalypso_full_4w.sbatch` does. Do not rely on
   `LAYOUT` surviving `sbatch` from the submitting shell.
4. 4w retrieval. The full ColBERT index runs on CPU in the 4w layout, and the
   baseline job is 14 minutes slower than the 3-GPU baseline. Confirm the
   layout is worth keeping, or give ColBERT a GPU in a 5-GPU layout.
5. Figure input. `fever_figures.py` expects all five scenarios. With the
   baseline missing it raises. Rerun the baseline, or make the figure handle a
   missing scenario if only the coordinator table is needed.

## Rerun plan

- Fix the baseline `max_tokens` first. Rerun the 3-GPU five cells after the
  fix. The current coordinator numbers are a preview; the map path is shared,
  so the fix can move them.
- Install or verify `vllm_bench` 0.1.4, fix the 4w smoke layout, then rerun the
  4w smoke and five cells. The 4w results need all three worker metrics for
  the figure.
- Keep `src_pr73/results/unity_l40s` and `_4w` separate from the old
  `src/results` and `results-riddhimaan`.

## Old pre-#73 numbers, for comparison

3-GPU L40S, three repeats, from the old `src/`:

| Scenario | Mean latency | Speedup | Cache hit |
|---|---:|---:|---:|
| baseline | 187.74 | 1.00x | 11.52% |
| round_robin | 98.93 | 1.90x | 8.55% |
| affinity_hash | 97.15 | 1.93x | 11.93% |
| cost_aware | 97.78 | 1.92x | 8.84% |
| lmetric | 98.58 | 1.90x | 8.98% |

All lmetric trials were `ok`, 50 rows kept, zero retries, zero failed tasks.
It did not separate from the other four. The new 3-GPU coordinators do
separate, but the baseline is missing.

## Caveats for the write-up

- The new 3-GPU run has the same topology as the old table, so the delta is
  the code from PR #71 and PR #73, provided the baseline is rerun on the
  current code. Do not mix the old baseline with the new coordinator times.
- `MAX_ACTIVE_TASKS` and parallel tokenization are gated on `multi_worker`.
  The single-worker baseline does not get them. A new speedup-vs-baseline
  number includes that admission-policy difference, not only GPU count.
- The 4w layout runs ColBERT on CPU. The 4w baseline job is 14 minutes slower
  than the 3-GPU baseline. The 4w coordinators never reached the benchmark.
- `src_pr73` uses the old 0.13.0rc4 compiled extensions. The 3-GPU smoke
  passed, so the compatibility is proven for the 3-GPU path. The 4-GPU smoke
  was a 3-GPU run by mistake, so the 4w fan-out is unproven at the benchmark
  level.
- No A100 runs are in scope.
- `AGENTS.md` is stale. The served-model fix is now on main, `op_usage.py`
  records usage, and there are five coordinators. Update it separately.
