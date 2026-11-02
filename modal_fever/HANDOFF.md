# Handoff: FEVER on Modal, full index, and the vllm-bench CLI

Snapshot: 2026-10-28; revised 2026-11-01.

Repo: `/Users/ridd/Projects/multi-worker-kalypso`
Branch: `fever/harness` (PR #64). The repository-level
handoff is `../HANDOFF.md`; this file covers the harness in detail.
CLI: external `vllm-benchmark` + `docs/patches/vllm-benchmark-kalypso-fork.patch`. Not in this repo.

No RunPod resources exist. Modal is authenticated as `rsenapati`. No benchmark
is running. The local working copy of the recorded results is
`results-riddhimaan/`, ignored by git; the durable copy is on the `kalypso-fever`
volume. The figure index is `figures/fever/summary.md`; the PNGs are generated
and ignored.

## What this branch is for

The branch runs the FEVER benchmark on Modal through the upload transport from
PR #25. A prebuilt dependency image holds the CUDA and vLLM stack. The working
tree is archived and uploaded per run, so source edits do not rebuild a 9 GB
image. `runpod.py` and the pod scripts remain the reference implementation.

The branch also ports PR #25's Kalypso scheduler metrics and captures them per
FEVER repeat.

## Where the paper data lives

The ten runs behind the tables are on the `kalypso-fever` volume under
`results/modal/`, in the same shape: `run.json`, `config.yaml`,
`project.sha256`, `reports/`, `data/`, and a `MANIFEST.md` listing every trial.
The volume has 27 run dirs: 12 pre-paper, the 10 paper runs, the paper-table
index, and four from Oct 28. Those four are the probe `7cdf6764`, failed samples
`3fe79226` and `6a8ab177`, and the successful cascade sample `3dd284a2`. The
local working copy is about 91 MB. `project.zip` is not uploaded;
`project.sha256` identifies the archived tree.

On this machine, the working copy is `results-riddhimaan/`, ignored by git.

The layout and coordinator tables are in `figures/fever/summary.md`. The full
tables and `results-riddhimaan/modal-paper-summary/summary.md` are in the local
folder; that file is the one-file view: both tables, work per engine, and one
four-panel chart: latency by cell, coordinators
by GPU class, memory reserved against used, and peak KV occupancy. Build it with
`python modal_fever/summarize_runs.py`; that also writes `runs.csv`,
`per_engine.csv`, and `charts.png` when matplotlib is available.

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

That summary surfaced one hardware fact worth knowing: 4 of the 18 A100 trials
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

Volume `kalypso-fever` is mounted at `/fever`.

The final index files are not present until the build completes. A cancelled
build can leave a partial directory. Remove it before rerunning:

```bash
modal volume rm -r kalypso-fever \
  fever_icp/indexes/wikipedia/indexes/fever_factool_wikipedia_colbert
```

## Why the `--model` shim is still there

Main removed the shim. Our branch keeps it because
`tools/start_cluster_1w.sh`, `tools/start_cluster_2w.sh`, their README examples,
and `tests/kalypso/test_runpod_runner.py` expose `--model`. Removing it requires
migrating those callers to `MODEL=...`. That is a separate interface change.
The shim only parses `--model` and `--model=`, sets `MODEL`, then runs vLLM
with the positional model.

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

Image: `viniciuscsreis/kalypso-runpod:modal-base` plus the nvcc and litellm
layers. The paper runs used the CLI image
`viniciuscsreis/kalypso-bench@sha256:5dea2538...`.
Volume: `kalypso-fever` at `/fever`.
GPU: `KALYPSO_MODAL_GPU`, default `L40S`. Modal has no A40.

`build`, `sample`, and `full` call `.spawn()` and return immediately. Follow a
run with `modal app list`, then `modal app logs <app-id>`. The failure modes
below explain why a blocking call is not safe.

## The vllm-bench CLI dependency

The CLI is **not in this repository any more**. The vendored `vllm_benchmark/`
tree was removed; the configs under `.vllm_bench/` still need it, so it is now an
external checkout carrying one patch.

Rebuild it from upstream `a8a94f1` plus the local change:

```bash
git clone https://github.com/viniciusCSreis/vllm_benchmark
cd vllm_benchmark && git checkout a8a94f1
git apply -p1 /path/to/multi-worker-kalypso/docs/patches/vllm-benchmark-kalypso-fork.patch
python -m pip install '.[modal]'
cd tests && python -m unittest discover -s .
```

`docs/patches/vllm-benchmark-kalypso-fork.patch` carries two changes:

- The `kalypso:*` series survive `parse_metrics` and reach `engines.csv`.
- `run_session` uses `App.lookup` instead of an ephemeral `App(...).run()`.

The `modal.volumes` change merged upstream in `a8a94f1`, so the fork patch no
longer carries it.

The temp venv at `/private/var/folders/5p/lfrs00fd0w94kttwx47pd57h0000gn/T/opencode/vbench`
no longer has `vllm-benchmark`. Rebuild it with the clone, the `a8a94f1`
checkout, the patch, and the install.

The published `vllm-benchmark 0.1.1` release rejects unknown `ModalSettings`
fields, so `pip install vllm-benchmark` will not run these configs.

## Known issues and gotchas

The harness path has four open gaps:

- `fever_benchmark.py:268` requests `GPU:3` for `single_gpu`; `run_action.py:32`
  pins the services to GPU 2. The 1- and 2-GPU paper cells use the CLI.
- The sample inherits the `a40-7b` limits (0.95/32768/128/16384), not the paper
  cell (0.5/8192/8/1024 shared, 0.9 dedicated).
- The cascade is always on and not recorded; the paper runs are no-cascade.
- `summarize_runs.py` reads only the CLI layout; harness runs are not in the
  paper tables.

Smaller bugs and gaps:

- `fever_benchmark.py:227-235` writes `results_committed: true` on failure.
- `tools/serve_fever_icp.sh:20` still names Llama 3.1 while the harness serves
  Qwen2.5-7B.
- No test covers the GPU request or the cascade context. The harness test only
  parses argv, and the cascade test fakes litellm.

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
- **The cascade helper needs `litellm` and a 32k context.** The harness image
  installs `litellm`, and the ICP requirements list it. `run_action.py` starts
  the cascade with `MAX_MODEL_LEN=32768`; 2048 rejected a 2,226-token FEVER
  prompt. The 10-claim sample now returns `ok` on both scenarios.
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
  `api_server.py:1572` multiplies the per-GPU KV budget by the worker count.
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
- **The published 0.1.1 package rejects `volumes`.** Use a checkout at
  `a8a94f1` or later, plus the patch.
- **`modal app logs kalypso-fever` fails after the app stops.** Use the app ID.
- **The full config needs a checkout at `a8a94f1` or later.** The published
  0.1.1 wheel cannot read `modal.volumes`. Build the checkout with
  `docs/patches/vllm-benchmark-kalypso-fork.patch`; see the CLI dependency
  section above.

## Where to read

- `modal_fever/summarize_runs.py`: builds the layout and coordinator tables
  from recorded runs into `results-riddhimaan/modal-paper-summary/`.
- `figures/fever/summary.md`: embeds the 13 per-run charts for each GPU variant
  and names the run and the data folder each came from.
- `modal_fever/README.md`: Modal harness usage, actions, volume layout, costs.
- `modal_fever/fever_benchmark.py`, `modal_fever/run_action.py`: the harness.
- `vllm/kalypso/metrics.py`: scheduler metrics.
- `runpod.py`: benchmark runner and metrics capture.
- `.vllm_bench/configs/modal_full_fever.yaml`: the full config.
- `docs/patches/vllm-benchmark-kalypso-fork.patch`: the CLI's local changes.
- `.vllm_bench/README.md`: config matrix and CLI install steps.
- `data/fever_readme.md`: reduced corpus provenance and limitation.
- `AGENTS.md`: repo conventions and the request path.
