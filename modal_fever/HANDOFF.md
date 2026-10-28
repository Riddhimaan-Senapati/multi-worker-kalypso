# Handoff: FEVER on Modal, full index, and the vllm-bench CLI

Snapshot: 2026-10-26 16:31 EDT (20:31 UTC).

Repo: `/Users/ridd/Projects/multi-worker-kalypso`
Branch: `fever/docs` (PR #62), the top of stack #63. The
repository-level handoff is `../HANDOFF.md`; this file covers the harness in
detail.
CLI: external `vllm-benchmark` + `docs/patches/vllm-benchmark-kalypso-fork.patch`. Not in this repo.

No RunPod resources exist. Modal is authenticated as `rsenapati`. The full
baseline is running under a LaunchAgent; see State right now.

State is changing while the baseline runs. Check the live app and volume
before trusting the ETA below.

## What this branch is for

The branch runs the FEVER benchmark on Modal through the upload transport from
PR #25. A prebuilt dependency image holds the CUDA and vLLM stack. The working
tree is archived and uploaded per run, so source edits do not rebuild a 9 GB
image. `runpod.py` and the pod scripts remain the reference implementation.

The branch also ports PR #25's Kalypso scheduler metrics and captures them per
FEVER repeat.

## State right now

- Full index build completed at 18:11:50 UTC. The index has `metadata.json` and
  the 1.29 GB `ivf.pid.pt`.
- Two early failures were recorded and then deleted with the empty runs, so
  their directories no longer exist. The findings stand. An early L40S:1 run
  stopped without a trial: the sandbox exited and the CLI could not collect its
  output, with no cause named, which a client disconnect explains. An early run
  with `max_model_len: 4096` served 112 requests before a 4,278-token prompt was
  rejected, and was not an OOM. The 8192 context in the configs comes from that.
- The single-GPU config uses `max_model_len: 8192`, `max_num_seqs: 1`, and
  `max_num_batched_tokens: 1024`. The `max_num_seqs: 1` is not justified by
  memory. See the concurrency warning under Known issues.
- `run002` (`modal-full_fever_single/run002`) **completed** at 20:12 UTC. Full
  1,000-claim baseline, one L40S shared by the leader and ColBERT. Reports:
  `results/modal-full_fever_single/run002/reports/`. App
  `ap-NiU8BO7b99ppaRdMrJcVNq`, run under LaunchAgent `com.kalypso.fullfever`.
- `modal-full_fever_baseline/run001` **completed** at 20:29 UTC. The same
  1,000-claim baseline on the separate-GPU layout, A100-40GB:2. Reports:
  `results/modal-full_fever_baseline/run001/reports/`. App
  `ap-gPBCXtJmBg8sJKUt4tBsuN`, run under LaunchAgent
  `com.kalypso.fullfever.a100`.
- `modal-full_fever/run002` **completed** at 17:13 UTC. All four coordinators
  on the full 1,000-claim corpus, `A100-40GB:3`. Reports:
  `results/modal-full_fever/run002/reports/`. App `ap-IOCRelHlha7HZZ33rrLcB2`,
  run under LaunchAgent `com.kalypso.coordinators`. `run001` under the same
  config is the abandoned attempt described under Known issues.
- The remaining matrix cells completed between 17:45 and 18:22 UTC under
  LaunchAgent `com.kalypso.gpu-gamut`, script `results/run_gpu_gamut.sh`. Those
  runs are `modal-full_fever_single_a100/run001` (A100-40GB:1),
  `modal-full_fever_baseline_l40s/run001` (L40S:2),
  `modal-full_fever_single/run003` (L40S:1 at `max_num_seqs: 8`), and
  `modal-full_fever_l40s/run001` (L40S:3, four coordinators).
- **The paper table is complete.** Three repeats of all six cells, 24 trials on
  the two coordinator cells and 3 on each baseline cell, all `ok`. About $23.50
  and roughly 7 hours of wall time, including three attempts at the L40S 3-GPU
  cell. The numbers are in the two tables below; regenerate them with
  `python3 modal_fever/paper_table.py`. The L40S cell took four extra runs to
  finish, so `PAPER_RUNS` in `paper_table.py` names every run the batch uses.
- No app is running. Seven LaunchAgents are loaded but all have exited; the
  commands to remove them are under Next steps.

### Coordinator comparison, full corpus

Three repeats per scenario, 1,000 claims, one repeat being one trial in its own
sandbox. The baseline scenario runs the leader alone; the other three add the
worker. These are the numbers to quote.

| Scenario | A100-40GB:3 | L40S:3 | Speedup A / L | n A / L |
| --- | --- | --- | --- | --- |
| baseline | 160.7 ± 10.9 s | 194.6 ± 1.4 s | 1.00 / 1.00 | 3 / 3 |
| round_robin | 79.9 ± 4.3 s | 101.4 ± 0.9 s | 2.01 / 1.92 | 3 / 3 |
| affinity_hash | 80.3 ± 0.9 s | 99.2 ± 1.3 s | 2.00 / 1.96 | 3 / 3 |
| cost_aware | 85.4 ± 4.4 s | 100.4 ± 2.3 s | 1.88 / 1.94 | 3 / 3 |

All 24 trials are `ok`. No forced admissions, no failed or cancelled tasks, and
no remote transport retries. Task retries were 9 for the A100 baseline and 5 for
each cluster scenario.

- All three coordinators beat the baseline by roughly 2x and do not separate
  from each other on either GPU class. On L40S the three cluster means span
  2.2 s. The single-sample ranking, where `cost_aware` led at 2.09x on A100, does
  not survive repeats: across three it is the slowest at 1.88x.
- `affinity_hash` has the tightest spread of anything measured, 0.9 s, and the
  highest cache hit rate at 13.0 %, but its latency equals `round_robin`'s. The
  extra cache hits are not converting into wall-clock time, which points at the
  low absolute hit rate as the limiter.
- A cluster scenario admits against 2x the budget, because
  `api_server.py:1570` multiplies the per-GPU KV budget by the worker count. The
  baseline admits against 11.3 GB, the cluster against 22.7 GB, so part of the
  speedup is extra admitted concurrency rather than only the second GPU.
- The Kalypso queue-wait column is not usable. Its per-repeat range is 0.56 to
  27.3 s on baseline and 0.49 to 6.69 s on `round_robin`, while `affinity_hash`
  stayed at 6.13 to 6.30 s. It measures admission wait only, not time queued
  inside vLLM, so a repeat that admits everything at once reports near zero.
  Investigate before publishing that column.

### Full-corpus baseline: the layout by GPU matrix

Every cell runs `fever_no_cascade_model`, `baseline`, 1,000 claims, Qwen2.5-7B,
no cascade, `max_model_len: 8192`, `max_num_seqs: 8`, three repeats each.

| Layout | A100-40GB | L40S |
| --- | --- | --- |
| 1 GPU shared | 162.1 ± 2.0 s | 198.5 ± 2.6 s |
| 2 GPU | 156.0 ± 3.9 s | 195.4 ± 4.3 s |
| 3 GPU | 160.7 ± 10.9 s | 194.6 ± 1.4 s |

- Layout is worth single digits. The whole 1 to 3 GPU range spans 3.9 s (2.0 %)
  on L40S and 6.1 s (3.9 %) on A100. Giving ColBERT its own GPU does not pay for
  itself on this workload.
- GPU class is worth about 20 %. A100 leads L40S at every layout, by 18 to 22 %.
- The baseline is not GPU-bound. It spends its time in Kalypso admission and in
  vLLM's internal queue, which is why extra hardware does not move it.

Kept rows are 51 everywhere except the L40S 1-GPU cell, which ranged 49 to 51.
Prompt and generation token totals agree to within 0.1 %, so every cell did the
same work and a few verdicts drifted. That is the numeric drift recorded for the
reduced corpus, not a layout difference.

`modal-full_fever_single/run002` is the same 1-GPU L40S cell at
`max_num_seqs: 1` and took 648.4 s against `run003`'s 204.3 s. That 3.17x is the
cost of serializing requests, with identical work: 1,890,143 and 1,891,264
prompt tokens.

Regenerate both tables with `python3 modal_fever/paper_table.py`.

### Where the paper data lives

The ten runs behind the tables are on the `kalypso-fever` volume under
`results/modal/`, alongside the twelve earlier harness runs, in the same shape:
`run.json`, `config.yaml`, `project.sha256`, `reports/`, `data/` and a
`MANIFEST.md` listing every trial. About 71 MB in total. `project.zip` is not
uploaded; `project.sha256` identifies the archived tree.

| Run on the volume | Cell | Local directory |
| --- | --- | --- |
| `20261026T222543Z-64910522` | 3 GPU A100-40GB, four coordinators | `modal-full_fever/run003` |
| `20261026T234553Z-e63f710a` | 2 GPU A100-40GB, baseline | `modal-full_fever_baseline/run002` |
| `20261027T000836Z-942468f3` | 2 GPU L40S, baseline | `modal-full_fever_baseline_l40s/run002` |
| `20261027T003721Z-fb0f3dff` | 1 GPU A100-40GB shared, baseline | `modal-full_fever_single_a100/run002` |
| `20261027T005108Z-3b1f4e65` | 1 GPU L40S shared, baseline | `modal-full_fever_single/run004` |
| `20261027T014237Z-f4199792` | 3 GPU L40S, baseline | `modal-full_fever_l40s/run003` |
| `20261027T015749Z-48bf90cf` | 3 GPU L40S, round_robin | `modal-full_fever_l40s/run004` |
| `20261027T023754Z-e079b0f9` | 3 GPU L40S, affinity_hash | `modal-full_fever_l40s/run005` |
| `20261027T025236Z-370cbb33` | 3 GPU L40S, cost_aware | `modal-full_fever_l40s/run006` |
| `20261027T124018Z-4b72c534` | 3 GPU L40S, round_robin retry | `modal-full_fever_l40s/run008` |
| `20261027T140644Z-papertable` | the tables and this run index | none |

```bash
modal volume get kalypso-fever results/modal/20261027T140644Z-papertable ./paper
modal volume get kalypso-fever results/modal/20261026T222543Z-64910522 ./results/modal
```

`results/modal-paper-summary/summary.md` is the one-file view: both tables, work
per engine, and one four-panel chart: latency by cell, coordinators by GPU class,
memory reserved against used, and peak KV occupancy. Build it with `python modal_fever/summarize_runs.py`.

That summary surfaced one hardware fact worth knowing: 4 of the 19 A100 trials
reported an 80 GiB card while the request was A100-40GB:2 or :3. Their latency
does not track the larger card, but the A100 cells are not strictly uniform
hardware and the memory column must be read per card, which is why its chart
plots one dot per repeat instead of an average.

The L40S 3-GPU cell is spread over five volume runs because it lost trials to
capacity errors and app stops. `20261027T140644Z-papertable/RUNS.md` carries the
same mapping inside the volume.

### GPU capacity, measured 2026-10-26 16:18-16:20 EDT

A throwaway Modal function requested each shape and reported `nvidia-smi`.

| Request | Result |
| --- | --- |
| `L40S:3` | No capacity. App sat at 0 tasks for 84 s until killed. |
| `L40S:2` | Scheduled in 31 s, two L40S |
| `L40S:1` | Scheduled in 3.6 s, one L40S |
| `A100-40GB:2` | Scheduled in 5 s, two A100-SXM4-40GB |
| `A100-40GB:3` | Scheduled in 6.9 s, three A100-SXM4-40GB |

The shortage is specific to three L40S. `modal_full_fever_baseline` runs as
written. The cluster comparison can run on `A100-40GB:3` by changing the `gpu`
field of `modal_full_fever.yaml`; the service-level `CUDA_VISIBLE_DEVICES`
pins stay valid because only the GPU class changes.

Volume `kalypso-fever` is mounted at `/fever`:

```
/fever/
  fever_icp/
    venv/                     # ColBERT environment, persisted
    wiki-pages.zip
    collections/wikipedia.tsv # ~5.4M passages
    indexes/wikipedia/indexes/fever_factool_wikipedia_colbert/
  .cache/huggingface/
  .cache/vllm/
  .cache/torch_extensions/    # compiled ColBERT CUDA extensions
  results/
    modal/<run-id>/
      console.log
      server.log
      run.json
      completion.json
      runpod-<stamp>/         # when runpod.py produced results
```

The final index files are not present until the build completes. A cancelled
build can leave a partial directory. Remove it before rerunning:

```bash
modal volume rm -r kalypso-fever \
  fever_icp/indexes/wikipedia/indexes/fever_factool_wikipedia_colbert
```

## Commits in this chat

| Commit | What |
| --- | --- |
| `f03835e` | Run FEVER through the Modal upload image instead of baking the checkout |
| `6e818a3` | Port pipeline metrics from PR #25 and snapshot them per repeat |
| `fb68e40` | Nest `runpod-*` results under the Modal run ID |
| `17d3ae6` | Install nvcc for ColBERT's CUDA extension (user commit) |
| `45286a4` | Merge `origin/main` (PR #43 and the vllm-bench CLI) |
| `b19aa96` | Add the full-FEVER CLI config and the CLI volume patch |
| `abb68c2` | Submit long Modal actions with `.spawn()` so the client cannot cancel them |
| `77d42f1` | Resolve both ColBERT index layouts and use the current config API |
| `639e5e0` | Separate full-FEVER configs and run storage |
| `24aa65f` | Vendor vllm-benchmark with `modal.volumes` on this branch |
| `7d4c362` | Record an early client disconnect and the terminal run path |
| `c03d0ae` | Use 8192 context for the full FEVER baseline |
| `9e5a1e3` | Record the completed full-corpus baselines and GPU capacity |
| `9c78c36` | Capture Kalypso scheduler metrics in the CLI report |
| `97f7653` | Schedule the full cluster config on three A100-40GB |
| `2e2cbee` | Cover the full FEVER layout and GPU matrix |

The CLI is no longer vendored. Its local changes now live in
`docs/patches/vllm-benchmark-kalypso-fork.patch`.

PR #25 is still open. We did not merge it. We took its upload transport and
metrics, and ported the metrics by hand onto this branch.

## The Modal harness

Files:

- `modal_fever/fever_benchmark.py`: launcher. Builds the archive, defines the
  image, mounts `kalypso-fever` at `/fever`, submits actions, writes
  `run.json` and `completion.json`, commits the volume in `finally`.
- `modal_fever/run_action.py`: action argv parser and service orchestration.
  Starts ColBERT on 8081 and the cascade on 8004, then calls `runpod.py`.
- `modal_fever/container_startup.sh`: installs the uploaded checkout with
  `tools/setup_runpod.sh`, sets `VLLM_VERSION_OVERRIDE=0.13.0rc4`, then calls
  `run_action.py`.
- `container_startup.sh` (root): shim required by the upload server.
- `tools/upload_project.py`, `docker/upload/server.py`,
  `docker/Dockerfile.waiting_http_server`: transport copied from PR #25.

Image: `viniciuscsreis/kalypso-runpod:modal-base`.
Volume: `kalypso-fever` at `/fever`.
GPU: `KALYPSO_MODAL_GPU`, default `L40S`. Modal has no A40.

Actions:

```bash
modal run modal_fever/fever_benchmark.py --action probe
modal run --detach modal_fever/fever_benchmark.py --action build
modal run --detach modal_fever/fever_benchmark.py --action sample
modal run --detach modal_fever/fever_benchmark.py --action full
```

`build`, `sample`, and `full` call `.spawn()` and return immediately. This is
deliberate. A blocking `.remote()` kept the local `modal run` client alive for
hours, and cancelling that client cancelled the app during k-means. Probe still
uses `.remote()` because it finishes in about a minute.

Follow a run with:

```bash
modal app list
modal app logs <app-id>
```

## Pipeline metrics

Ported from PR #25 (`vllm/kalypso/metrics.py`):

- `kalypso:tasks_started_total`
- `kalypso:tasks_completed_total`
- `kalypso:task_retries_total`
- `kalypso:tasks_failed_total`
- `kalypso:tasks_cancelled_total`
- `kalypso:forced_admissions_total`
- `kalypso:tasks_queued`, `tasks_running`, `deferred_parents`
- `kalypso:task_queue_wait_seconds`, `task_execution_seconds`
- `kalypso:remote_transport_retries_total`,
  `remote_transport_failures_total`

`AsyncPipelineExecutor` records events. `QueryProcessor` registers the registry
before the first query. `RemoteExecutor` retries selected transport errors on
the same worker and counts them.

`runpod.py` snapshots every engine's `/metrics` before and after each repeat,
writes `metrics_before.json` and `metrics_after.json`, and adds per-engine
deltas to `report.md` and `report.json`. The leader carries `kalypso:*`; the
worker carries `vllm:*` only.

Scheduler series are labeled by stage ID, so they first appear after the first
query. The first repeat's before snapshot may only contain
`kalypso:scheduler_info`; a missing before value is treated as zero.

## Main merge

Merged `origin/main` at `b460ee5` (PR #43, the vllm-bench CLI).

Main brought:

- `.vllm_bench` configs and scripts.
- Pinned benchmark image `viniciuscsreis/kalypso-bench@sha256:5dea2538...`.
- Reduced FEVER archive `data/full/fever_with_indexes.zip`, 7,298 pages.
- Benchmark Dockerfile with nvcc and precompiled ColBERT extensions.
- `FEVER_USE_CASCADE` and `KALYPSO_RESULT_PATH` in the FEVER client.
- Full-URL ICP support.
- Fractional CPU KV-cache budgets.

Conflicts and resolutions:

| File | Resolution |
| --- | --- |
| `.gitignore` | Main's `/results/` and `.vllm_bench` rules |
| `requirements/kalypso-icp.txt` | Kept `matplotlib` for `run_and_report_benchmarks.py` |
| `tools/serve_gpu.sh`, `serve_cpu.sh` | Main's `VLLM_PYTHON` launcher, plus `--model` shim and venv fallbacks |
| `client_biodex_map_icp.py` | Accepts both `KALYPSO_RESULT_PATH` and `BIODEX_RESULT_PATH` |

Compatibility fixes after the merge:

- `runpod.py` and `modal_fever/run_action.py` set `VLLM_PYTHON=sys.executable`.
- `KALYPSO_ICP_HTTP_TIMEOUT` remains configurable on top of main's full-URL
  change.
- The serving-script test checks `python -m vllm.entrypoints.cli.main serve`.
- The RunPod image README, which made those claims, was deleted with the rest of
  the RunPod deployment.

### Why the `--model` shim is still there

Main removed the shim. Our branch keeps it because
`tools/start_cluster_1w.sh`, `tools/start_cluster_2w.sh`, their README examples,
and `tests/kalypso/test_runpod_runner.py` expose `--model`. Removing it requires
migrating those callers to `MODEL=...`. That is a separate interface change.
The shim only parses `--model` and `--model=`, sets `MODEL`, then runs vLLM
with the positional model.

## The vllm-bench CLI dependency

The CLI is **not in this repository any more**. The vendored `vllm_benchmark/`
tree was removed; the configs under `.vllm_bench/` still need it, so it is now an
external checkout carrying one patch.

Rebuild it from upstream `9d6fed8` plus every local change:

```bash
git clone https://github.com/viniciusCSreis/vllm_benchmark
cd vllm_benchmark && git checkout 9d6fed8
git apply -p1 /path/to/multi-worker-kalypso/docs/patches/vllm-benchmark-kalypso-fork.patch
python -m pip install '.[modal]'
cd tests && python -m unittest discover -s .
```

`docs/patches/vllm-benchmark-kalypso-fork.patch` carries three changes:

- `modal.volumes` maps an absolute container path to an existing Volume name.
  Config validation requires absolute, non-empty, non-nested paths, the provider
  mounts them next to the model cache, and it rejects overlap with
  `/mnt/vllm-bench-cache`. Extra Volumes must already exist.
- The `kalypso:*` series survive `parse_metrics` and reach `engines.csv`.
- `run_session` uses `App.lookup` instead of an ephemeral `App(...).run()`.

`docs/patches/vllm-benchmark-extra-volumes.patch` holds the `modal.volumes`
change alone and is the one to send upstream.

The host venv at `/private/var/folders/5p/lfrs00fd0w94kttwx47pd57h0000gn/T/opencode/vbench`
has this fork installed by wheel, not editable, so it keeps working now that the
source tree is gone. Reinstall it after any change to the patch.

The published `vllm-benchmark 0.1.1` release rejects unknown `ModalSettings`
fields, so `pip install vllm-benchmark` will not run these configs.

## Full-FEVER config

Three configs use the full 5.4M-document index:

| Config | Layout | Use |
| --- | --- | --- |
| `modal_full_fever` | L40S:3, ColBERT GPU 1, worker GPU 0, leader last | Cluster comparison |
| `modal_full_fever_baseline` | A100-40GB:2, leader and ColBERT | Baseline with separate GPUs |
| `modal_full_fever_single` | L40S:1, leader and ColBERT share GPU 0 | Capacity fallback, slower |

All run 1,000 claims, Qwen2.5-7B, no cascade. They mount the `kalypso-fever`
volume at `/fever` and set `services.fever_icp.service_args.icl_gpu: true`. The
`FEVER_COLBERT_*` paths point at `/fever/fever_icp` and
`/workspace/project/vllm/kalypso/icp/colbert_wiki`.

Run the baseline:

```bash
vllm_bench run_scenarios --config modal_full_fever_baseline \
  --benchmark fever_no_cascade_model --scenario baseline
```

Then the four coordinators with the three-GPU config:

```bash
vllm_bench run_scenarios --config modal_full_fever \
  --benchmark fever_no_cascade_model \
  --scenario baseline round_robin affinity_hash cost_aware
```

Use `modal_full_fever_single` when high-end multi-GPU sandboxes stay queued.
Its timings are not comparable to the separate-GPU layouts.

The configs set their own `name`, so future runs land under
`results/modal-full_fever*/runNNN/`. The reduced-corpus runs that predate the
rename were deleted along with the attempts that produced no data.

The cascade is not in these configs yet. A cascade cluster needs a fourth GPU
and per-service GPU pinning, which is not implemented. The baseline cascade can
run with three GPUs (leader, cascade, ColBERT) if needed.

## Reduced-corpus results already measured

Config `modal_0_5b`, 50 claims, 0.5B, reduced 7,298-page index, T4.

`run003`, `fever_no_cascade_model`, one repeat:

| Scenario | Latency (s) | Outputs | Cache hit leader / worker |
| --- | --- | --- | --- |
| baseline | 26.06 | 49 | 26.0% |
| round_robin | 17.14 | 50 | 10.5% / 10.4% |
| affinity_hash | 17.26 | 49 | 25.2% / 26.6% |
| cost_aware | 16.64 | 50 | 20.9% / 20.4% |

All 49 shared verdicts agree. The only difference is claim `idx 44`, which
baseline and affinity filtered out and the other two kept. Generated search
queries differ on 9 of 49 rows, which is numeric drift from batching and
routing. One repeat is not enough for a reported comparison.

`run002`, `fever_with_cascade_model` baseline, 50 claims: 31.98 seconds, 33
outputs. Cascade stats: 50 calls, 17 helper-rejected, 33 fallback-accepted, 0
helper-accepted. The 0.5B helper is weak, so this is a pipeline result, not an
accuracy result.

The KeyboardInterrupt tracebacks in the CLI logs are the Modal sandbox runtime
being interrupted during shutdown. The trial status is `ok`.

## What is verified

- `probe` on L40S, repeatedly, including the merged tree. It pulls the image,
  uploads the archive, installs the checkout, compiles the ColBERT CUDA
  extensions, sees one GPU, and commits the completion marker.
- 84 tests in this repo.
- 27 tests in the external CLI checkout, run from its `tests/` directory.
- Reduced FEVER no-cascade and cascade runs through the CLI.
- Full config parses and merges with the external CLI checkout.
- The full index build completed through k-means, encoding, IVF optimization,
  and metadata. The index has `metadata.json` and `ivf.pid.pt`.
- The full-index wrapper loads both the flat reduced layout and the nested
  full-corpus layout.
- The single-GPU fallback started the 7B leader, loaded the full index, and
  served 112 benchmark requests in `run001`. It failed only on the 4096 context
  limit, not on memory or the index.
- A completed full 1,000-claim run on every cell of the layout by GPU matrix:
  1, 2, and 3 GPUs, on both A100-40GB and L40S.
- The full ColBERT index and the 7B leader fitting together on one 40 GB
  A100-40GB and on one 48 GB L40S, in both cases with the leader at half the
  card. No preemptions in any cell.
- ColBERT retrieval on the full index returns on-topic passages. Spot-checking
  the kept rows shows the expected Wikipedia article for each claim.
- The four coordinators on the full corpus on both 3-GPU cells, once each, all
  `ok` (see the comparison table).
- `kalypso:*` metrics in a full FEVER run. The CLI captures task counts,
  retries, forced admissions, and per-task queue wait.
- `max_num_seqs: 8` versus `1` on the same 1-GPU L40S cell: 204.3 s against
  648.4 s.
- The deployed-app fix (`fe1ea79`) on a real run: `modal_full_fever_smoke`, 20
  claims, status `ok`, 40 requests, 0 retries, 5.0 s. The log shows
  `Using Modal app` and `Finished with Modal app` instead of the old
  `Started fresh` / `Stopping`, and the app still resolved by name after the
  client exited, which is the property that was missing.

Not verified:

- A full cascade run.
- More than one repeat of any full-corpus scenario. Every number above is n=1,
  and the `cost_aware` result already reverses sign between GPU classes.
- Why the prefix cache hit rate stays under 14 % on the full corpus, or whether
  that changes with real pinning.
- Whether a worker fits in a 2-GPU layout by sharing a card with ColBERT. No
  config attempts it, because ColBERT's index plus a 0.9-utilization engine
  would not fit together.

## Known issues and gotchas

- **Long Modal actions must use `.spawn()`.** A blocking `.remote()` keeps the
  local client alive and a cancellation kills the app. This cancelled two
  builds during k-means before `abb68c2`.
- **A cancelled build leaves a partial index.** The build removes a partial
  index on exceptions, but not on SIGTERM or client cancellation. Always remove
  the index directory before rerunning.
- **Capacity depends on the exact shape, and on Functions versus Sandboxes.**
  Three L40S Functions would not schedule on 2026-10-26 afternoon. L40S:1,
  L40S:2, A100-40GB:2, and A100-40GB:3 did. The CLI uses `Sandbox.create`, so
  probe the sandbox lane before planning a run; see the capacity table above.
- **The app was ephemeral, so a dropped client connection killed a whole cell.
  Fixed in `fe1ea79`.** `ModalProvider.run_session` entered
  `modal.App(name).run()`, which makes an *ephemeral* app. Modal's own docs say
  an ephemeral app is stopped "when the server detects that the client is no
  longer connected" (`references/guide/apps.md` in the Modal skill). One trial's
  app logged `Stopping app - local client disconnected` seconds before the
  sandbox died with a `KeyboardInterrupt` in `modal_runtime`, and every later
  trial in that invocation then failed with `App ... is stopped or disabled`,
  because `run_session` handed the same stopped app handle to `start()` for the
  rest of the cell. The `vllm_bench` process itself never exited, which is why
  the following cells ran normally. This cost three separate attempts on the
  L40S 3-GPU cell.
  `run_session` now uses `App.lookup(name, create_if_missing=True)`, which
  returns a deployed app that outlives the client. Verified by probe: two
  separate processes get the same app id, and after `modal app stop` the next
  lookup returns a new id and sandboxes work, so a stale stopped app self-heals.
  `tests/test_modal.py` asserts lookup is used and `run` is not.
- **App creation is rate limited, and a stalled run looks like a capacity
  wait.** The first attempt at `modal-full_fever/run002` sat for seven minutes
  with no container, near-zero CPU, and no `.vllm_bench/state.json` before it
  was killed. It was not capacity. The same sandbox request, with 3 GPU, 16
  CPUs, 64 GB, and the bench image, started in 15.6 s when probed directly, and
  the relaunch worked. A concurrent probe did receive `RESOURCE_EXHAUSTED ...
  App create rate limit exceeded`, so rapid app creation is the likely cause,
  though the stalled client's own log was block-buffered and never showed it.
  If a run has no `state.json` after two minutes, check `modal container list`
  for an empty table and relaunch rather than waiting. A killed client leaves
  the sandbox behind, so terminate it by ID.
- **`max_num_seqs: 1` in the single-GPU config costs throughput for no memory.**
  `gpu_memory_utilization` sizes the KV cache, not `max_num_seqs`, so lowering
  the sequence limit saves no memory. In `run002` the mean request latency was
  64.9 s and 64.5 s of it was queue time, with the engine's KV cache at 0.2 %
  usage. Every other config uses `max_num_seqs: 8`. Raise it, then measure.
- **Full-corpus prompts exceed 4096 tokens.** One prompt was 4,278 tokens.
  Both full configs use 8192 context. If a prompt exceeds 8192, raise the limit
  or reduce retrieved passages.
- **A plain `screen` or `nohup` CLI client dies with the agent turn.** The
  LaunchAgent is the reliable path. Its stdout and stderr must be separate
  files; the same-file configuration lost the startup log.
- **`kalypso:*` is captured now, but only on the leader.** `parse_metrics` used
  to keep only `vllm:` names. Commit `9c78c36` accepts `kalypso:` and adds the
  scheduler counters and histograms to the report maps, so `engines.csv` now
  carries ten `kalypso_*` columns. The engine rows are engine-scoped: the
  worker exposes only `vllm:*`, so its `kalypso_*` cells stay empty. Read the
  scheduler numbers from the leader row.
- **A cluster scenario doubles Kalypso's admission budget.**
  `api_server.py:1570` multiplies the per-GPU KV budget by the worker count.
  Baseline admits against 11.3 GB, the cluster against 22.7 GB. Latency
  comparisons across scenarios therefore mix a second GPU with more admitted
  concurrency.
- **Engine services ignore a configured GPU pin.** `bench_util.start_engine`
  overwrites `CUDA_VISIBLE_DEVICES` with `count - 1` for the leader and
  `(replica - 1) % count` for everything else
  (`vllm_bench/bench_util.py:237-242` in the CLI checkout). Because `replica` counts
  within a service, every single-replica service computes GPU 0. The ICP path
  is different: `start_icp.py` keeps the value from `services.<name>.environment`.
  That is why the ColBERT pins work and a `cascade` service would collide with
  the worker.
- **The full configs do not exercise the cascade.** `base.yaml` defines
  `fever_with_cascade_model` with `dataset_percentage: 0.01`, and the full
  configs override only `fever_no_cascade_model`. Passing
  `--benchmark fever_with_cascade_model` with a full config would run 10 claims,
  not 1,000.
- **The reduced corpus is not paper-comparable.** 7,298 pages versus 5,416,568.
  The README in `data/fever_readme.md` says this explicitly.
- **The root `container_startup.sh` collides with PR #25's BioDEX script.** Both
  branches add that filename. A merge needs one dispatcher.
- **`AGENTS.md` is gitignored.** The metrics and `/fever` edits there are local,
  not committed.
- **The CLI 0.1.1 package rejects `volumes`.** Use the patched checkout.
- **`modal app logs kalypso-fever` fails after the app stops.** Use the app ID.
- **The full config needs the patched CLI.** The published 0.1.1 wheel cannot
  read `modal.volumes`. Build the checkout with
  `docs/patches/vllm-benchmark-kalypso-fork.patch`; see the CLI dependency
  section above.

## Next steps

1. Wait for the paper-table run, then build the tables:
   ```bash
   python3 modal_fever/paper_table.py
   ```
   It reads the newest run of each cell, requires the repeats it finds, prints
   Markdown for the layout matrix and the coordinator comparison, and names the
   run directories it used. Check that every cell reports n=3 before quoting a
   number. The first full matrix was n=1 throughout, and `cost_aware` already
   changed rank between GPU classes.
2. Explain the cache hit rate. It stays at 6 to 13 % on 1.89M prompt tokens,
   which is the number Milestone 2 and 3 are about. The samples in
   `metrics_samples.jsonl` now include `kalypso:*` gauges, and `vllm:*`
   per-engine counters are already there.
3. The cascade is the last item. It needs a fourth GPU plus engine-side pinning
   (see Known issues), and a full-corpus `fever_with_cascade_model` entry. The
   paper table above is the no-cascade baseline.
4. Remove the loaded-but-exited LaunchAgents, then the volume when the study is
   over:
   ```bash
   for label in paper-table paper-l40s3 paper-rr-l40s3 paper-rr-retry \
                gpu-gamut coordinators fullfever.a100 fullfever; do
     launchctl bootout gui/$(id -u)/com.kalypso.$label 2>/dev/null
   done
   modal volume rm -r kalypso-fever
   ```

## Commands and costs

- Build: about $4 to $5 on one L40S.
- Full baseline, single L40S: 14 minutes wall in
  `modal-full_fever_single/run002`, so about $0.45 at the L40S rate. The
  `max_num_seqs: 8` rerun in the same config directory, `run003`, took 5.4
  minutes and about $0.18.
- Full baseline, two A100-40GB: 10 minutes wall in
  `modal-full_fever_baseline/run001`, so about $0.70 at the rate below.
- Four coordinators, three A100-40GB: 26 minutes wall in
  `modal-full_fever/run002`, so about $2.70. Each scenario pays its own
  startup because `run_trial` creates fresh services per trial.
- Four coordinators, three L40S: 21 minutes wall in
  `modal-full_fever_l40s/run001`, so about $2.05.
- The three baseline cells that completed the matrix ran back to back in 16
  minutes and about $0.70: 4.4 minutes for A100-40GB:1, 5.5 for L40S:2, and
  5.4 for L40S:1.
- Startup is 2 to 6 minutes before the benchmark starts. The full ColBERT index
  load ranged from 166 s on L40S in `modal-full_fever_single/run002` to 363 s
  on A100 in `modal-full_fever_baseline/run001`. The 7B engine was healthy at
  120 s. A warm volume is much faster: the matrix cells started in about 100 s.
- L40S: $1.95 per GPU-hour. Three GPUs: $5.85 per hour.
- A100-40GB: $0.000583 per second, so $2.10 per GPU-hour. Modal's published
  list price, read from `modal.com/pricing` on 2026-10-26. Three GPUs:
  $6.30 per hour.
- Volume: $0.09/GiB/month.
- Test suite: `.venv/bin/python -m unittest discover -s tests/kalypso` (84).
- CLI tests: `cd vllm_benchmark && python -m unittest discover -s tests` (26).
- Download a run:
  ```bash
  modal volume get kalypso-fever results/modal/<run-id> ./results/modal
  ```

## Where to read

- `modal_fever/paper_table.py`: builds the layout and coordinator tables from
  recorded runs. `python3 modal_fever/paper_table.py`.
- `modal_fever/README.md`: Modal harness usage, actions, volume layout, costs.
- `modal_fever/fever_benchmark.py`, `modal_fever/run_action.py`: the harness.
- `vllm/kalypso/metrics.py`: scheduler metrics.
- `runpod.py`: benchmark runner and metrics capture.
- `.vllm_bench/README.md`: CLI configs, including the full-FEVER section.
- `.vllm_bench/configs/modal_full_fever.yaml`: the full config.
- `docs/patches/vllm-benchmark-kalypso-fork.patch`: the CLI's local changes.
- `.vllm_bench/README.md`: config matrix and CLI install steps.
- `docs/patches/vllm-benchmark-extra-volumes.patch`: the CLI volume patch.
- `data/fever_readme.md`: reduced corpus provenance and limitation.
- `AGENTS.md`: repo conventions and the request path.
