# Handoff: FEVER on Modal, full index, and the vllm-bench CLI

Snapshot: 2026-10-26 15:58 EDT (19:58 UTC).

Repo: `/Users/ridd/Projects/multi-worker-kalypso`
Branch: `feat/fever-modal-upload`, pushed to origin.
CLI: vendored at `vllm_benchmark/` in this repo.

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
- `run009` failed at startup after the ICP loaded. The local CLI client
  disconnected and stopped the app. It was not an OOM.
- `run001` (`modal-full_fever_single/run001`) reached the benchmark. The leader
  served 112 requests, then a 4,278-token prompt exceeded `max_model_len: 4096`
  and vLLM rejected it. The trial failed with `Benchmark exited with 1`. It was
  not an OOM. `launch.log`, `launch.err`, and the failed result are kept there.
- The single-GPU config now uses `max_model_len: 8192`, `max_num_seqs: 1`, and
  `max_num_batched_tokens: 1024` so the leader and ColBERT fit on one L40S.
- `run002` is running under LaunchAgent `com.kalypso.fullfever`, PID 37930,
  app `ap-NiU8BO7b99ppaRdMrJcVNq`, started 15:58 EDT. Services are up and the
  ICP is loading. Results: `results/modal-full_fever_single/run002/`. Logs:
  `results/full-fever-single.out` and `.err`.
- No other app is running. The LaunchAgent is independent of the agent session.
  A plain `screen` or `nohup` CLI client is killed when the conversation turns
  over.
- High-end multi-GPU sandboxes (`L40S:3`, `L40S:2`, `A100-80GB:2`,
  `A100-40GB:2`) stayed at zero tasks. The single-GPU config is the fallback.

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
| `7d4c362` | Record the run009 disconnect and terminal run path |

CLI commit `a4478d0` is vendored at `vllm_benchmark/`; it adds `modal.volumes`.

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
- `docker/runpod/README.md` no longer claims the serve script checks the
  editable install or defaults batch tokens to 512.

### Why the `--model` shim is still there

Main removed the shim. Our branch keeps it because
`tools/start_cluster_1w.sh`, `tools/start_cluster_2w.sh`, their README examples,
and `tests/kalypso/test_runpod_runner.py` expose `--model`. Removing it requires
migrating those callers to `MODEL=...`. That is a separate interface change.
The shim only parses `--model` and `--model=`, sets `MODEL`, then runs vLLM
with the positional model.

## The vllm-bench CLI extension

The CLI is a separate package, vendored at `vllm_benchmark/` in this repo so the
extension is part of this branch. It is upstream `9d6fed8` plus commit
`a4478d0`.

The published `vllm-benchmark 0.1.1` rejects unknown `ModalSettings` fields, so
the full-FEVER configs need the vendored copy.

Change in `vllm_benchmark/`:

- `modal.volumes` maps an absolute container path to an existing Volume name.
- Config validation requires absolute, non-empty, non-nested paths.
- The provider mounts extra Volumes next to the model cache and rejects overlap
  with `/mnt/vllm-bench-cache`.
- Extra Volumes must already exist; they are not created silently.
- Tests added in `tests/test_cli.py` and `tests/test_modal.py`.

Install the vendored copy editable:

```bash
python -m pip install -e 'vllm_benchmark[modal]'
```

Run its tests:

```bash
cd vllm_benchmark
python -m unittest discover -s tests
```

The upstream patch is at `docs/patches/vllm-benchmark-extra-volumes.patch`. It
is not required for this branch.

The temp venv now has the vendored copy installed editable, and the launchd
baseline uses it. The earlier external checkout and the fork under
`Riddhimaan-Senapati` are redundant; this branch is the source of truth.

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
`results/modal-full_fever*/runNNN/`. `run009` was started before the rename and
stays under `results/modal-compare_coordinators/`. Its `NOTES.md` records the
single-GPU layout and caveat.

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
- 26 tests in the vendored CLI.
- Reduced FEVER no-cascade and cascade runs through the CLI.
- Full config parses and merges with the vendored CLI.
- The full index build completed through k-means, encoding, IVF optimization,
  and metadata. The index has `metadata.json` and `ivf.pid.pt`.
- The full-index wrapper loads both the flat reduced layout and the nested
  full-corpus layout.
- The single-GPU fallback started the 7B leader, loaded the full index, and
  served 112 benchmark requests in `run001`. It failed only on the 4096 context
  limit, not on memory or the index.

Not verified:

- A completed full 1,000-claim run.
- The full ColBERT index and 7B leader fitting together on one 48 GB L40S.
- A full cascade run.
- `kalypso:*` metrics in a full FEVER run.

## Known issues and gotchas

- **Long Modal actions must use `.spawn()`.** A blocking `.remote()` keeps the
  local client alive and a cancellation kills the app. This cancelled two
  builds during k-means before `abb68c2`.
- **A cancelled build leaves a partial index.** The build removes a partial
  index on exceptions, but not on SIGTERM or client cancellation. Always remove
  the index directory before rerunning.
- **High-end multi-GPU capacity is unreliable.** L40S:3, L40S:2, A100-80GB:2,
  and A100-40GB:2 all queued at zero tasks. The single-GPU fallback is slower
  and not comparable to the separate-GPU layout.
- **Full-corpus prompts exceed 4096 tokens.** One prompt was 4,278 tokens.
  The single-GPU config now uses 8192 context and one sequence. If a prompt
  exceeds 8192, raise the limit or reduce retrieved passages.
- **A plain `screen` or `nohup` CLI client dies with the agent turn.** The
  LaunchAgent is the reliable path. Its stdout and stderr must be separate
  files; the same-file configuration lost the startup log.
- **The CLI parser ignores `kalypso:*`.** Its metrics module only keeps
  `vllm:*`. Our `runpod.py` report has the pipeline table.
- **The reduced corpus is not paper-comparable.** 7,298 pages versus 5,416,568.
  The README in `data/fever_readme.md` says this explicitly.
- **The root `container_startup.sh` collides with PR #25's BioDEX script.** Both
  branches add that filename. A merge needs one dispatcher.
- **`AGENTS.md` is gitignored.** The metrics and `/fever` edits there are local,
  not committed.
- **The CLI 0.1.1 package rejects `volumes`.** Use the patched checkout.
- **`modal app logs kalypso-fever` fails after the app stops.** Use the app ID.
- **The full config needs the vendored CLI.** Install
  `-e vllm_benchmark[modal]`; the upstream patch is in `docs/patches`.

## Next steps

1. Monitor `run002`:
   ```bash
   tail -f results/full-fever-single.out
   launchctl list | grep kalypso
   ```
2. When it finishes, read `results/modal-full_fever_single/run002/reports/`.
   The trial files are under
   `results/modal-full_fever_single/run002/data/fever_no_cascade_model/baseline/run_1/`.
3. If a prompt exceeds 8192, raise `max_model_len` or reduce the number of
   retrieved passages. Keep `max_num_seqs` low enough for the shared GPU.
4. Retry `modal_full_fever_baseline` for the separate-GPU layout when Modal
   capacity frees. The single-GPU timings are not comparable.
5. Run the four coordinators on the full no-cascade benchmark with
   `modal_full_fever` when three GPUs schedule.
6. If the paper needs the cascade, add a fourth GPU and per-service GPU pinning.
7. For paper numbers, use the full corpus, the paper cascade, and multiple
   repeats. The reduced runs are integration evidence only.
8. Clean up when done:
   ```bash
   launchctl bootout gui/$(id -u)/com.kalypso.fullfever
   modal app stop <app-id>
   modal volume rm -r kalypso-fever
   ```

## Commands and costs

- Build: about $4 to $5 on one L40S.
- Full baseline, single L40S fallback: 20 to 40 minutes, about $1 to $2.
- Full baseline, three L40S: 25 to 45 minutes, about $4 to $6.
- L40S: $1.95 per GPU-hour. Three GPUs: $5.85 per hour.
- Volume: $0.09/GiB/month.
- Test suite: `.venv/bin/python -m unittest discover -s tests/kalypso` (84).
- CLI tests: `cd vllm_benchmark && python -m unittest discover -s tests` (26).
- Download a run:
  ```bash
  modal volume get kalypso-fever results/modal/<run-id> ./results/modal
  ```

## Where to read

- `modal_fever/README.md`: Modal harness usage, actions, volume layout, costs.
- `modal_fever/fever_benchmark.py`, `modal_fever/run_action.py`: the harness.
- `vllm/kalypso/metrics.py`: scheduler metrics.
- `runpod.py`: benchmark runner and metrics capture.
- `.vllm_bench/README.md`: CLI configs, including the full-FEVER section.
- `.vllm_bench/configs/modal_full_fever.yaml`: the full config.
- `vllm_benchmark/VENDORED.md`: provenance and install steps for the CLI.
- `docs/patches/vllm-benchmark-extra-volumes.patch`: the CLI volume patch.
- `data/fever_readme.md`: reduced corpus provenance and limitation.
- `AGENTS.md`: repo conventions and the request path.
