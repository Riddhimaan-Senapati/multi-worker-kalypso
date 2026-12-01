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

As of 2026-11-06: PR #64 (`fever/harness`) is merged into `main` as
`2fcddd89e`. It brought remote retries, the FEVER index tools, the Modal CLI
configs and the Unity scripts. The served-model fix was reverted before the
merge (see below). The Modal harness (`modal_fever/`, `runpod.py`, the upload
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

## The served-model bug

It only appears off Modal and blocked every Unity run. `api_server.py` sets
`model_name` to the resolved cache path (`/work/.../snapshots/a09a354...`), and
the local `VLLMExecutor` sent that as the model name. vLLM answered 404 at
`serving_engine.py:825`, a name check, and `vllm_executor.py:109` then raised
`KeyError: 'id'`, so the client saw a 500. "The model `<path>` does not exist"
is that name check, not a missing cache.

The fix (`83969a9`) used `served_model_names[0]` for the local executor and
replaced the default `SingleWorkerCoordinator`, mirroring
`docker/kalypso/init_api.py`. It was reverted on 2026-11-03 after review
(PR #64, comment r4461480128), so `main`'s `api_server.py` has the pre-fix code
and any run with `HF_HUB_OFFLINE=1` or a local-path `--model` hits the 404
again. The Unity `src/` still carries the fix by hand, so do not redeploy
`src/` from `main` until it is settled. A cleaner fix gives
`QueryProcessor` a served-model argument, which also makes a regression test a
plain unit test.

`init_api.py` omits the 0.5 factor that `api_server.py:1572` applies to the
budget, and the report's "Memory budget" section shows the formula without it,
so the report text does not match the code that produced the numbers.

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

## Sampling and sem_map output limits

Executors send temperature 0, seed 42 and `frequency_penalty=0.1`
(`VLLMExecutor.FREQUENCY_PENALTY`), which counts output tokens only. Until
2026-11-30 they sent `repetition_penalty=1.3` and `frequency_penalty=0.5`,
set by the original Kalypso author in May 2026 (`08d300595d`, `901d5668db`,
"Update params", no stated reason; added together with the 8192-token cap,
so probably against greedy loops). vLLM applies
the repetition penalty to prompt tokens too, which includes the chat
template's `<|im_end|>`, so the model had trouble stopping. In the MedEC
run004/run005 merge, 11 to 20 of about 1,950 map outputs turned into word
salad, made up 64 to 76 % of generated text, and were retried to 8192 tokens.
Each one took about two minutes to decode, so total query latency depended on
which rows ran on (batch nondeterminism) and where they landed. Results from
before this change are not comparable to new ones; rerun the baseline.

A sem_map op takes an optional `max_tokens` arg, a hard output limit
(capped at 8192). Planned max_tokens never exceed it, a length-truncated
answer is retried at most up to it, and truncation at the limit is kept
rather than retried. The MedEC client sets 16 for the sentence-ID map and 256
for the correction map (`MEDEC_ID_MAP_MAX_TOKENS`,
`MEDEC_CORRECTION_MAP_MAX_TOKENS`). Each query's `OP_TOKEN_STATS` log line
counts `map_retries` and `map_cap_hits` per operator; report them next to
latency.

## Modal capacity retries and merging runs

L40S:4 sandboxes are often unavailable ("Insufficient capacity to create
sandbox.", not billed). `tools/modal_capacity_retry.py` runs
`vllm_bench run_scenarios` and reruns only the capacity-failed scenarios after
a 20-minute cool-down; each launch makes its own `runNNN`.
`tools/merge_modal_runs.py run006 run007` combines them into
`merged_run006_run007` (best trial per scenario, same project snapshot
required) and regenerates the reports. From WSL, point Modal at the Windows
credentials with `MODAL_CONFIG_PATH=/mnt/c/Users/<you>/.modal.toml`.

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

79 tests, unittest not pytest. Run them before pushing.

## Next work

1. Put `results-riddhimaan/unity_l40s/paper_figures/fever_l40s.pdf` into the
   report's FEVER section on page 9.
2. Settle the 0.5 budget factor between the report, `api_server.py` and
   `init_api.py`.
3. In a separate PR: the served-model fix, as a `QueryProcessor` served-model
   argument with a regression test. `POST /v1/semantic/query_ref` builds
   `QueryProcessor()` without its required arguments, then calls a missing
   `execute_ref`. `QueryProcessor.parse` and `plan` are dead stubs;
   `_data_source` is dead and calls an undefined `self._csv_reader`.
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

## Conventions

- Conventional commits: feat(scope):, fix(scope):, docs:.
- Match the surrounding vLLM style, including the SPDX headers.
