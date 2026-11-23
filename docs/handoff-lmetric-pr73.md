# Handoff: lmetric and PR #73 FEVER reruns

Snapshot: 2026-11-23. Read the live queue first; the state below moves.

## Goal

Rerun the L40S FEVER matrix on current main after PR #73, which fixed the
multi-worker admission and tokenization bug. Two layouts are in flight:

- The original 3-GPU cell, so the pre-#73 table can be compared directly.
- PR #73's 4-GPU, 3-worker layout, for the coordinator separation the PR
  describes.

The `lmetric` coordinator is in the reruns. The old results stay untouched.

## Code state

- `main` is `8c092c325`. PR #73 (`MAX_ACTIVE_TASKS` + CPU-parallel
  tokenization) is merged. PR #70 (lmetric coordinator and harness wiring)
  is merged. The served-model fix from PR #71 is on main.
- Local branch `feat/unity-4w-layout`, two commits:
  - `06730f581` adds the 4-GPU/3-worker Unity layout.
  - `c5b026b8a` makes the smoke health wait fail fast on an engine-core error.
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

## Relaunched jobs

All smokes and cells use `--exclude=gpu031`.

| Cell | 4-GPU layout | 3-GPU rerun |
|---|---|---|
| smoke | `2141131` | `2141132` |
| baseline | `2141133` | `2141138` |
| round_robin | `2141134` | `2141139` |
| affinity_hash | `2141135` | `2141140` |
| cost_aware | `2141136` | `2141141` |
| lmetric | `2141137` | `2141142` |

At the snapshot:

- `2141132` (3-GPU smoke) completed on `gpu030` in 15:08, `SMOKE PASS`, 20
  claims, 9.297 s, 0 rows kept. The 3-GPU cells are eligible and pending at
  `Priority`.
- `2141131` (4-GPU smoke) is pending at `Priority`. It needs a node with
  four free L40S GPUs. The 4-GPU cells are pending on `afterok:2141131`.
- No result directories exist yet: `src_pr73/results/unity_l40s` and
  `src_pr73/results/unity_l40s_4w` are absent.

## Next steps

1. Check the live queue and accounting:

```bash
ssh unity
cd /project/pi_dagarwal_umass_edu/project_4/kalypso
squeue -u rsenapati_umass_edu -o "%.12i %.18j %.8T %.10M %.22R"
sacct -j 2141131,2141132,2141133,2141134,2141135,2141136,2141137,2141138,2141139,2141140,2141141,2141142
```

2. Tail the smoke and cell logs:

```bash
tail -f logs/slurm-smoke-2141131.out
tail -f logs/slurm-smoke-2141132.out
tail -f logs/slurm-kalypso-full-4w-<id>.out
tail -f logs/slurm-kalypso-full-<id>.out
```

If a smoke fails, its five cells stay pending. Cancel them with
`scancel <id> ...`. If the smoke fails on a different node with the same CUDA
error, exclude that node as well. The fail-fast log names the failing worker.

3. When a cell finishes, `run_scenario.sh` calls `collect_results.py` and
files its three repeats into:

- `src_pr73/results/unity_l40s/` for the new 3-GPU run.
- `src_pr73/results/unity_l40s_4w/` for the 4w run.

The old pre-#73 data remains in `src/results/unity_l40s` and locally in
`results-riddhimaan/unity_l40s`.

4. Draw the new figures on the machine with matplotlib:

```bash
python fever_figures.py src_pr73/results l40s
python fever_figures.py src_pr73/results l40s_4w
```

`fever_figures.py` supports the `l40s_4w` class, stacks workers 1-3, and
labels the four-GPU layout. The 3-GPU figure is a regression-checked layout.

5. Download the new results without overwriting the old local copy. Use a
new local root, for example:

```bash
mkdir -p results-riddhimaan/pr73
rsync -a unity:/project/pi_dagarwal_umass_edu/project_4/kalypso/src_pr73/results/unity_l40s/ \
  results-riddhimaan/pr73/unity_l40s/
rsync -a unity:/project/pi_dagarwal_umass_edu/project_4/kalypso/src_pr73/results/unity_l40s_4w/ \
  results-riddhimaan/pr73/unity_l40s_4w/
python fever_figures.py results-riddhimaan/pr73 l40s
python fever_figures.py results-riddhimaan/pr73 l40s_4w
```

The old figures stay at `results-riddhimaan/unity_l40s/paper_figures/`.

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
It did not separate from the other four. The new 3-GPU run tests whether PR
#73 changes that. The PR body claims the coordinator differences become
larger after the tokenization fix.

## Caveats for the write-up

- The new 3-GPU run has the same topology as the old table, so the delta is
  the code from PR #71 and PR #73. The new 4w run is a different topology and
  a different retrieval placement.
- `MAX_ACTIVE_TASKS` and parallel tokenization are gated on `multi_worker`.
  The single-worker baseline does not get them. A new speedup-vs-baseline
  number includes that admission-policy difference, not only GPU count.
- The 4w layout runs ColBERT on CPU. Retrieval may become the bottleneck.
- `src_pr73` uses the old 0.13.0rc4 compiled extensions. The 3-GPU smoke
  passed, so the compatibility is proven for the 3-GPU path. The 4w smoke is
  still the proof for the 4w fan-out.
- No A100 runs are in scope.
- `AGENTS.md` is stale. The served-model fix is now on main, `op_usage.py`
  records usage, and there are five coordinators. Update it separately.
