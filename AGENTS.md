# AGENTS.md

Notes for AI agents working in this repo. Read this before changing code.

## What this repo is

A fork of vLLM that adds Kalypso, a serving layer for semantic query operators.
Semantic operators (sem_filter, sem_map, sem_join, and friends) issue one LLM
call per row. Kalypso runs one row's operators back to back so each call reuses
the previous call's prompt prefix in the vLLM KV cache.

The fork extends Kalypso with multi-worker serving. Operators call a coordinator
instead of vLLM directly. The coordinator picks a worker: the leader's
in-process engine, or a remote vLLM server over HTTP. This is R.S.'s CS 692S
Project 2.

## What the work is

FEVER against the full 5.4M-document ColBERT index: 1,000 claims per run,
three repeats per scenario, Qwen2.5-7B, no cascade. The claim is that
multi-worker Kalypso roughly doubles FEVER throughput and that the four
coordinators do not separate.

Two tracks produced numbers:

1. The paper matrix on Modal, through the external `vllm_bench` CLI and the
   `.vllm_bench/configs/modal_full_fever*.yaml` configs: 1, 2 and 3 GPUs on
   A100-40GB and L40S.
2. The Unity replication (November 2026): the 3-GPU coordinator cell on a Slurm
   cluster, all four coordinators on L40S and A100-40GB. It checks that the
   claim does not depend on one provider.

## State of the project

As of 2026-11-03: branch `fever/harness`, draft PR #64 into `main`. The branch
carries the scheduler metrics, remote retries, the shared benchmark client
builder, the FEVER index tools, the Modal CLI configs and patch, the Unity
scripts, and the served-model fix. The Modal harness (`modal_fever/`,
`runpod.py`, the upload server) and the Modal figure index were removed; no
published number came from them.

`main` has Milestones 1 and 2 (round robin and cost-aware routing, PRs #23 and
#24). Milestone 3 landed only partly: `vllm/kalypso/metrics.py` exposes the
scheduler metrics, but `CompletionResult` drops vLLM's usage block, so the
cost-model weights cannot be fitted, and there is no per-worker speed estimate.

## Results

Unity, means of three repeats, seconds. All 24 runs `ok`, 0 failed tasks.

| Cell | A100-40GB | Speedup | L40S | Speedup |
|---|---|---|---|---|
| baseline | 172.2 | 1.00x | 187.7 | 1.00x |
| round_robin | 89.8 | 1.92x | 98.9 | 1.90x |
| affinity_hash | 88.7 | 1.94x | 97.2 | 1.93x |
| cost_aware | 89.8 | 1.92x | 97.8 | 1.92x |

Rows kept 48 to 52 of 1,000. Cache hit 7.6 to 12.1 %. Against the Modal paper
row, A100 is 5 to 12 % slower (paper: 160.7 / 79.9 / 80.3 / 85.4) and L40S 2 to
3.5 % faster (paper: 194.6 / 101.4 / 99.2 / 100.4). Modal had `cost_aware`
slowest on A100, within one standard deviation; Unity does not reproduce it.

On Modal, layout was worth 2.0 % on L40S and 3.9 % on A100, and GPU class about
20 %. Part of each cluster speedup is a doubled admission budget, because
`api_server.py:1572` multiplies the per-GPU KV budget by the worker count. The
Kalypso queue-wait metric is admission wait only and swings 0.5 s to 27 s
between repeats; do not publish it. Four of 18 Modal A100 trials got an 80 GiB
card under a 40 GiB request.

The L40S figures also show that queueing dominates engine-request latency
(40.9 of 41.4 s for baseline, about 16.6 of 17.1 s for the coordinators), that
affinity hash keeps the best cache hit rate (11.9 % against 8.5 % for round
robin), and that only the baseline retries tasks (9 per repeat).

## Unity cluster runs

Workspace `/project/pi_dagarwal_umass_edu/project_4/kalypso` on `unity`
(`ssh unity`). Paths below are relative to it.

- `src/`: this branch at `c9dc992` via `git archive` (no `.git`), installed
  editable into `venv/`, plus the served-model fix applied by hand.
- `venv/`: Python 3.12, torch 2.9.0+cu129, the vLLM 0.13.0rc4 wheel for
  `vllm._C`, the repo as the `vllm` package, ColBERT, and the patched
  `vllm_bench` 0.1.1 from `vllm_bench_src/`.
- `fever_assets/full/`: the full index and `wikipedia.tsv`, copied from the
  `kalypso-fever` Modal volume. `fever_assets/fever/`: the bundled 1,000-claim
  minimal index, used only by the smoke gate.
- Model and ColBERT checkpoint: the offline cache at
  `/work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/hf_cache`.
- Results: `src/results/unity_<class>/`, one vllm_bench run directory per GPU
  class holding every scenario and repeat. `run_only` still writes one
  `external-slurm_full_<scenario>_<class>/runNNN/` per repeat;
  `collect_results.py` files those into the combined directory, and
  `sources.json` maps each trial back.

### Scripts

`unity_scripts/` in this repo is the source of truth; copy it to the workspace
root (command in `unity_scripts/README.md`) and never edit the cluster copy
alone. The pre-2026-11-03 originals are in `scripts_backup_20261103/` there.
`kalypso_cell.sbatch` is still on the cluster but was deleted here; it asked
for two GPUs while the layout needs three.

- `setup_kalypso.sh`, `install_cli.sh`, `fetch_model.sh`: rebuild the venv, the
  patched CLI, and the checkpoint cache.
- `prep_configs.sh`: writes `slurm_full_<scenario>_<class>.yaml`.
- `run_scenario.sh`: starts ColBERT once, then per repeat restarts the leader
  and worker (cold prefix cache), runs `vllm_bench run_only`, prints the
  summary, and calls `collect_results.py`.
- `collect_results.py`: replaces a scenario's trials in `unity_<class>/` under
  a lock; `--all` backfills from the last three complete runs per scenario.
- `fever_figures.py`: the two-page BioDEX-format report figures (PDF, a PNG
  per page, `analysis.json`) in `unity_<class>/paper_figures/`. Defaults to
  `l40s`; only L40S goes in the report for now.
- `kalypso_full.sbatch`, `smoke_gate.sh`, `kalypso_smoke_gate.sbatch`,
  `verify_setup.sh`: the job template, the one-GPU gate, and login-node checks.

Layout: worker GPU 0, ColBERT GPU 1, leader GPU 2. The baseline starts no
worker. Ports derive from `SLURM_JOB_ID`. Submit one job per scenario:

```bash
sbatch kalypso_smoke_gate.sbatch
sbatch kalypso_full.sbatch round_robin
sbatch --gres=gpu:a100:3 --constraint=a100-40g kalypso_full.sbatch round_robin
```

The template defaults to `gpu-highvram`, 3 L40S, 8 cores, 120 GB, four hours.

### Environment and scheduling

- Never run `docker/kalypso/prepare.py` against the 0.13.0rc4 wheel; it fails
  at `v1/core/sched/scheduler.py`.
- Batch jobs have no Lmod. `CUDA_HOME=/modules/uri_apps/software/CUDA/12.8.0`
  is hardcoded; torch 2.9 (built for 12.9) accepts it with a warning.
- ColBERT JIT-builds `decompress_residuals` once per arch under `flock` into
  `colbert_extensions/cuda-<arch>`. L40S is 8.9, A100 8.0.
- Jobs run with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
- General-access A100-40GB is 8 cards on three nodes; only `uri-gpu017` has
  four, so 3-GPU A100 jobs queue for that node. `--constraint=a100-40g` is
  required, since `a100` also matches 80 GB. The account allows two 3-GPU jobs.
- A cold `uri-gpu017` takes 15 to 20 minutes to stream the index from NFS, so
  the `fever_icp` health wait is 60 minutes.
- The Unity venv has `vllm_bench` 0.1.1; `reports_v2` needs 0.1.4, which was
  run locally from a throwaway venv. `vllm_bench report` takes one run
  directory containing `run.json`.

## The served-model bug

It only appears off Modal and blocked every Unity run. `api_server.py` sets
`model_name` to the resolved cache path (`/work/.../snapshots/a09a354...`), and
the local `VLLMExecutor` sent that as the model name. vLLM answered 404 at
`serving_engine.py:825`, a name check, and `vllm_executor.py:109` then raised
`KeyError: 'id'`, so the client saw a 500. "The model `<path>` does not exist"
is that name check, not a missing cache.

The fix (`83969a9`) uses `served_model_names[0]` for the local executor and
replaces the default `SingleWorkerCoordinator` after `QueryProcessor` builds
it, mirroring `docker/kalypso/init_api.py`. A cleaner fix gives
`QueryProcessor` a served-model argument, which also makes a regression test a
plain unit test; that touches `main`'s code, so it is left for a separate PR.

`init_api.py` omits the 0.5 factor that `api_server.py:1572` applies to the
budget, and the report's "Memory budget" section shows the formula without it,
so the report text does not match the code that produced the numbers.

## Modal paper path

The CLI is external. Clone `github.com/viniciusCSreis/vllm_benchmark`, check
out `a8a94f1`, apply `docs/patches/vllm-benchmark-kalypso-fork.patch`, and
`pip install '.[modal]'`. The patch keeps `kalypso:*` metrics through
`parse_metrics` and makes `run_session` use `App.lookup`.

The seven `modal_full_fever*.yaml` configs extend `modal_full_fever.yaml` (the
A100-40GB:3 cell) and override only GPU, app name, ColBERT device and memory
share; see `.vllm_bench/README.md`. The index lives in the `kalypso-fever`
volume; `tools/build_fever_icp.sh` rebuilds it. Modal-era results are in
`results-riddhimaan-old/`, with the paper tables in `PAPER_TABLES.md`. About
$23.50 of Modal time went into the paper batch.

## Request path

POST /v1/semantic/query reaches QueryProcessor.execute, which builds a
SemanticPlan and runs it on AsyncPipelineExecutor. Operators call
`ctx.state.coordinator.execute`, which picks a Worker: `VLLMExecutor` in
process or `RemoteExecutor` over HTTP. `RemoteExecutor` retries connect, read,
write and protocol errors on the same worker with jittered backoff.

The leader's `/metrics` adds `kalypso:tasks_*`, task histograms and remote
transport retries from `vllm/kalypso/metrics.py`.

- `vllm/kalypso/coordinator/`: single_worker, round_robin, affinity_hash,
  cost_aware.
- `vllm/kalypso/controller/plan.py`: operator list to stages.
- `vllm/kalypso/execution/pipeline_execution.py`: the scheduler loop.
- `vllm/kalypso/sem_ops/`: the operators; each LLM operator calls the
  coordinator once per tuple, classify twice, joins none.
- `vllm/kalypso/data/data.py`: SemContexts and per-row affinity keys.
- `vllm/kalypso/benchmark/builder.py`: the request, timer and summary shared
  by the four benchmark clients.

`docs/getting_started/kalypso_reading_order.md` maps the files but is stale on
some line numbers and omits affinity_hash and `metrics.py`.

## Cost-aware routing

cost(r, w) = A * uncached_input_tokens(r, w) + B * max_tokens(r), A = 1,
B = 40; the request goes to the lowest outstanding_cost(w) + cost(r, w), ties
to the lower index. affinity_key = (id(raw_request), row index) marks requests
that share a prefix. The key is recorded only after a successful call, the
outstanding cost is released in `finally`, and nothing awaits between choose()
and the bookkeeping. Routing hints never reach executors. Virtual pinning only.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests/kalypso
```

61 tests, unittest not pytest. Run them before pushing.

## Next work

1. Put `results-riddhimaan/unity_l40s/paper_figures/fever_l40s.pdf` into the
   report's FEVER section on page 9.
2. Settle the 0.5 budget factor between the report, `api_server.py` and
   `init_api.py`.
3. In a separate PR: the `QueryProcessor` served-model argument with a
   regression test; `POST /v1/semantic/query_ref` calls a missing
   `processor.execute_ref`; `QueryProcessor.parse`, `plan` and `_data_source`
   are dead stubs.
4. Add a full-corpus `fever_with_cascade_model` run and record whether a run
   used the cascade. Half-set cascade thresholds silently delegate.
5. Pin the A100 size on Modal or report the 80 GiB mix. Add repeats before
   claiming small differences.

## Gotchas

- plan.py drops the first join's fan-out when a plan has two joins in a row.
- A freed request's id() can be reused, so an affinity key can alias a new
  query for one wrong discount.
- sem_agg and sem_topk get no affinity key by design.
- Every server needs `--enable-prefix-caching`.
- `max_num_seqs` does not size the KV cache; `gpu_memory_utilization` does.
- The results data is local and ignored; a fresh clone lacks it.
- Read Unity results from `unity_<class>/`, never the per-scenario `runNNN`
  directories, which hold one trial each.
- The Unity `src/` has no `.git`; mirror any edit there back by hand.

## Conventions

- Conventional commits: feat(scope):, fix(scope):, docs:.
- Match the surrounding vLLM style, including the SPDX headers.
