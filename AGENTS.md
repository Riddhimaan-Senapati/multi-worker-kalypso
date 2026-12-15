# AGENTS.md

Notes for AI agents working in this repo. Read this before changing code.

## What this repo is

A fork of vLLM that adds Kalypso, a serving layer for semantic query operators.
Semantic operators (sem_filter, sem_map, sem_join, and friends) issue one LLM
call per row (sem_agg and sem_topk make several). Kalypso runs one row's
operators back to back so each call reuses the previous call's prompt prefix in
the vLLM KV cache.

The fork extends Kalypso with multi-worker serving. Operators call a coordinator
instead of vLLM directly. The coordinator picks a worker: the leader's
in-process engine, or a remote vLLM server over HTTP. This is R.S.'s CS 692S
Project 2.

## What the work is

The claim covers every benchmark dataset: MedEC, BioDEX, Contract-NLI and
FEVER. FEVER is the one with unique parts (the full 5.4M-document ColBERT
index in a Modal volume, retrieval on its own GPU), and so far the only one
with published multi-worker numbers: 1,000 claims per run, three repeats per
scenario, Qwen2.5-7B, no cascade, where multi-worker Kalypso roughly doubles
throughput and the four coordinators do not separate. The open question is
how it behaves when workers sit on different GPU types (see "Mixed GPU types
on Modal").

Two tracks produced the FEVER numbers:

1. The paper matrix on Modal, through the external `vllm_bench` CLI and the
   `.vllm_bench/configs/modal_full_fever*.yaml` configs: 1, 2 and 3 GPUs on
   A100-40GB and L40S.
2. The Unity replication (November 2026): the 3-GPU coordinator cell on a Slurm
   cluster, all four coordinators on L40S and A100-40GB. It checks that the
   claim does not depend on one provider.

## State of the project

As of 2026-11-06: PR #64 (`fever/harness`) is merged into `main` as
`2fcddd89e`. It brought remote retries, the FEVER index tools, the Modal CLI
configs and the Unity scripts. The served-model fix was reverted before the
merge and relanded on 2026-11-09 in a cleaner form (see below), with the 0.5
budget headroom dropped the same day. The Modal harness (`modal_fever/`, `runpod.py`, the upload
server) and the Modal figure index were removed; no published number came from
them. PR #68 added the November 4 graded milestone PDF.

`main` has Milestones 1 and 2 (round robin and cost-aware routing, PRs #23 and
#24). Milestone 3 has not landed: there are no Kalypso scheduler metrics
(`vllm/kalypso/metrics.py` was removed), `CompletionResult` drops vLLM's usage
block, so the cost-model weights cannot be fitted, and there is no per-worker
speed estimate.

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
20 %. Part of each cluster speedup is a doubled admission budget, because the
leader multiplied the per-GPU KV budget by the worker count. All published
numbers also carried a 0.5 headroom factor that `0789acfc9` removed, so runs on
current code admit twice the budget and are not comparable to the table above;
rerun the matching baseline and paper cell as a control. The
Kalypso queue-wait metric is admission wait only and swings 0.5 s to 27 s
between repeats; do not publish it. Four of 18 Modal A100 trials got an 80 GiB
card under a 40 GiB request.

The L40S figures also show that queueing dominates engine-request latency
(40.9 of 41.4 s for baseline, about 16.6 of 17.1 s for the coordinators), that
affinity hash keeps the best cache hit rate (11.9 % against 8.5 % for round
robin), and that only the baseline retries tasks (9 per repeat).

## Unity cluster runs

Workspace `/project/pi_dagarwal_umass_edu/project_4/kalypso` on `unity`
(`ssh unity`). `unity_scripts/README.md` covers its layout, the GPU layout, the
scripts and how to submit. `unity_scripts/` in this repo is the source of
truth; never edit the cluster copy alone. The pre-2026-11-03 originals are in
`scripts_backup_20261103/` there. `kalypso_cell.sbatch` is still on the cluster
but was deleted here; it asked for two GPUs while the layout needs three.

- `src/` is `fever/harness` at `c9dc992` via `git archive` (no `.git`), plus
  the served-model fix applied by hand; mirror any edit there back here. It is
  15 commits behind the merged branch.
- Results: `src/results/unity_<class>/`, one vllm_bench run directory per GPU
  class holding every scenario and repeat, filed by `collect_results.py` from
  the per-repeat `external-slurm_full_<scenario>_<class>/runNNN/` directories.
- `fever_figures.py` draws the two-page BioDEX-format report figures into
  `unity_<class>/paper_figures/`; only L40S goes in the report for now.

### Environment and scheduling

- Batch jobs have no Lmod. `CUDA_HOME=/modules/uri_apps/software/CUDA/12.8.0`
  is hardcoded; torch 2.9 (built for 12.9) accepts it with a warning.
- ColBERT JIT-builds `decompress_residuals` once per arch under `flock` into
  `colbert_extensions/cuda-<arch>`. L40S is 8.9, A100 8.0.
- Jobs run with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
- General-access A100-40GB is 8 cards on three nodes; only `uri-gpu017` has
  four, so 3-GPU A100 jobs queue for that node. The account allows two 3-GPU
  jobs.
- A cold `uri-gpu017` takes 15 to 20 minutes to stream the index from NFS, so
  the `fever_icp` health wait is 60 minutes.
- The Unity venv has `vllm_bench` 0.1.1; `reports_v2` needs 0.1.4, which was
  run locally from a throwaway venv. `install_cli.sh` now pins `v0.1.4` but has
  not been rerun there. `vllm_bench report` takes one run directory
  containing `run.json`.
- The cluster gotchas in `unity_scripts/README.md` also apply, notably never
  running `docker/kalypso/prepare.py` against the 0.13.0rc4 wheel.

## The served-model bug (fixed)

It only appeared off Modal and blocked every Unity run. `api_server.py` sets
`model_name` to the resolved cache path (`/work/.../snapshots/a09a354...`), and
the local `VLLMExecutor` sent that as the model name. vLLM answered 404 at
`serving_engine.py:825`, a name check, and `vllm_executor.py:109` then raised
`KeyError: 'id'`, so the client saw a 500. "The model `<path>` does not exist"
is that name check, not a missing cache.

`181d2aa4e` fixed it on `main`: `QueryProcessor` takes a `served_model`
argument for the local executor, `api_server.py` and `init_api.py` pass
`served_model_names[0]`, and `test_upstream_integration.py` covers it. The
Unity `src/` predates it and carries the older hand fix (`83969a9`); a fresh
`SRC=` tree from `main` or later no longer needs that patch.

## KV admission budget

`0789acfc9` dropped the 0.5 headroom, so `api_server.py` and `init_api.py`
agree with the report's "Memory budget" formula. `feat/kalypso-worker-budget`
then makes the budget the sum of each engine's own: the leader's per-GPU budget
x TP x PP (`vllm/kalypso/startup.py:engine_kv_budget`) plus what each worker
reports at `GET /v1/kalypso/kv_budget`, fetched at startup with retries until
the workers are up. Workers with other TP sizes, memory shares or GPUs are
counted as they are, not assumed to match the leader. Every worker must run
this fork; a stock vLLM worker fails leader startup with an HTTP error. The
fetch also retries 502, 503 and 504, which a Modal tunnel answers until the
worker behind it listens.

## Mixed GPU types on Modal

`feat/modal-mixed-gpu` adds `tools/modal_mixed_gpu.py`, a wrapper around the
vllm_bench CLI that starts each `service_args.modal_gpu` replica in its own
sandbox of that GPU type, reached by Modal tunnel; see
`.vllm_bench/README.md` and the four `modal_mixed_*` configs. It reuses
vllm_bench 0.1.4's `ModalProvider` internals and makes its container paths
POSIX, since on Windows they come out with backslashes. Expect the
coordinators to separate here: admission pools every worker's budget, and
round robin and affinity hash split work evenly whatever a worker's speed,
while cost-aware's outstanding cost drains faster on the faster worker.
`tests/kalypso/test_modal_mixed_gpu.py` checks the wiring against a fake
Modal SDK; it has not run on Modal yet.

## Modal paper path

The CLI is external. Clone `github.com/viniciusCSreis/vllm_benchmark`, check
out `v0.1.4`, and `pip install '.[modal]'`. The paper runs used `a8a94f1` with
a fork patch for `kalypso:*` metrics and `App.lookup`; v0.1.4 has `App.lookup`
upstream, and the metrics are gone with `metrics.py`, so the patch was deleted.

The six other `modal_full_fever*.yaml` configs extend `modal_full_fever.yaml`
(the A100-40GB:3 cell), directly or through another cell; see
`.vllm_bench/README.md`. The index lives in the `kalypso-fever`
volume; `tools/build_fever_icp.sh` builds the same index locally under
`$FEVER_ROOT`. Modal-era results are in
`results-riddhimaan-old/`, with the paper tables in `PAPER_TABLES.md`. About
$23.50 of Modal time went into the paper batch.

## Request path

POST /v1/semantic/query reaches QueryProcessor.execute, which builds a
SemanticPlan and runs it on AsyncPipelineExecutor. Operators call
`ctx.state.coordinator.execute`, which picks a Worker: `VLLMExecutor` in
process or `RemoteExecutor` over HTTP. `RemoteExecutor` retries connect, read,
write and protocol errors on the same worker with jittered backoff.

The Unity runs were measured with `vllm/kalypso/metrics.py`, since removed, so
their `kalypso_*` fields (task retries, failed tasks) exist; new runs report
only vLLM's own metrics, and `fever_figures.py` would show zero retries for
them.

- `vllm/kalypso/coordinator/`: single_worker, round_robin, affinity_hash,
  cost_aware.
- `vllm/kalypso/controller/plan.py`: operator list to stages.
- `vllm/kalypso/execution/pipeline_execution.py`: the scheduler loop.
- `vllm/kalypso/sem_ops/`: the operators. sem_filter and sem_map call the
  coordinator once per tuple (sem_map again after a length cutoff), classify
  twice. Join operators make no call, but copy the left row's affinity key into
  each pair; a sem_join plans as a cartesian product plus a SemFilter that calls
  once per pair. sem_agg and sem_topk call per chunk or comparison.
- `vllm/kalypso/data/data.py`: SemContexts and per-row affinity keys.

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

67 tests, unittest not pytest. Run them before pushing.

## Next work

1. Put `results-riddhimaan/unity_l40s/paper_figures/fever_l40s.pdf` into the
   report's FEVER section on page 9.
2. Run the Modal hardware and model matrix: `modal_full_fever_l40s` and its
   baseline on current code as the control, then the 7B and 14B TP=2 L40S
   cells (`.vllm_bench/README.md`). Draw each with
   `unity_scripts/fever_figures.py --runs <cell run> <baseline run>`.
3. `POST /v1/semantic/query_ref` builds `QueryProcessor()` without its
   required arguments, then calls a missing `execute_ref`.
   `QueryProcessor.parse` and `plan` are dead stubs; `_data_source` is dead
   and calls an undefined `self._csv_reader`.
4. Add a full-corpus `fever_with_cascade_model` run and record whether a run
   used the cascade. Half-set cascade thresholds silently delegate.
5. Pin the A100 size on Modal; the figures now flag a mix of card sizes. Add
   repeats before claiming small differences.
6. Unity with several workers: vllm_bench scrapes only the leader and the
   first worker there, so its `engines` rows and the figures undercount; the
   full counts are in each trial's `engine_metrics/` snapshots, which nothing
   reads yet. Modal scrapes every engine. GH200 (sm_9.0) and A100-80GB have no
   GPU class in `run_scenario.sh` or `prep_configs.sh`.

## Gotchas

- plan.py drops the first join's fan-out when a plan has two joins in a row.
- A freed request's id() can be reused, so an affinity key can alias a new
  query for one wrong discount.
- sem_agg and sem_topk get no affinity key by design.
- Every server needs `--enable-prefix-caching`.
- Launch Modal trials from WSL, Linux or macOS. vllm_bench builds container
  paths with `pathlib.Path`, so from Windows the dataset paths it sends the
  servers have backslashes.
- The `siley` Modal workspace has no `kalypso-fever` volume, so the
  `modal_full_fever*` configs fail there at startup.
- `max_num_seqs` does not size the KV cache; `gpu_memory_utilization` does.
- The results data is local and ignored; a fresh clone lacks it.
- Read Unity results from `unity_<class>/`, never the per-scenario `runNNN`
  directories, which hold one trial each.

## Conventions

- Conventional commits: feat(scope):, fix(scope):, docs:.
- Match the surrounding vLLM style, including the SPDX headers.
