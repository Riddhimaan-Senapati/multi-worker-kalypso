# AGENTS.md

Notes for AI agents working in this repo. Read this before changing code.

## What this repo is

A fork of vLLM that adds Kalypso, a serving layer for semantic query operators.
Semantic operators (sem_filter, sem_map, sem_join, and friends) issue one LLM
call per row. Kalypso runs one row's operators back to back so each call reuses
the previous call's prompt prefix in the vLLM KV cache.

The fork extends Kalypso with multi-worker serving. Operators call a coordinator
instead of vLLM directly. The coordinator picks a worker: the leader's
in-process engine, or a remote vLLM server over HTTP. This is R.S.'s
CS 692S Project 2.

## What the work is

Run FEVER on Modal against the full 5.4M-document ColBERT index. One thousand
claims per run, three repeats per scenario, Qwen2.5-7B, no cascade. Six cells:
1, 2, and 3 GPUs on A100-40GB and L40S.

## State of the project

State as of 2026-11-01. Branch `fever/harness`, merged up to `main` at `3dc3791`
through `e731ec4`. One open draft PR, nothing merged: #64 `fever/harness` ->
`main`, 73 files, +5,633 / -1,044. It carries the serving metrics, the Modal
harness, the configs, tooling, cleanup, docs, and the figure index. Results PR
#55 is closed and `fever/results` is deleted; its runs stay local and on the
volume. The 935-file results data is not in the PR.

`main` has Milestones 1 and 2 (round robin and cost-aware routing, PRs #23 and
#24) and builds the Docker image through build-kalypso.yml on arm64. Milestone 3
landed only partly here: `vllm/kalypso/metrics.py` exposes the scheduler and KV
metrics, but `CompletionResult` still drops vLLM's usage block, so A and B
cannot be fitted, and no per-worker speed estimate exists.

The external `vllm_bench` CLI is the paper path. It mounts `kalypso-fever` at
`/fever` and runs the configs. `modal_fever/` is the Modal harness for `probe`,
`build`, `sample`, and `full`. `runpod.py` is the in-container driver for both.
The pod path remains the reference. This branch trimmed the BioDEX and SSH-only
parts.

## Start here: the open bugs

**Three GPUs for every scenario.** `modal_fever/fever_benchmark.py:268` requests
`{GPU}:3` for the `benchmark` function regardless of `--scenarios`.
`modal_fever/run_action.py:32` pins ColBERT and the cascade to GPU 2. So
`--scenarios single_gpu` still asks for three GPUs, leaves GPU 1 idle, and
cannot use the paper's 1-GPU shared layout. On L40S:3 it inherits the capacity
shortage. The 1- and 2-GPU paper cells came from the external CLI, not this
harness.

The fix is to derive the GPU request and `SERVICE_GPU` from the scenarios. A
`single_gpu` run needs the leader and ColBERT on one card with a 0.5 reserve.
The cluster cells need the dedicated layout. `modal_fever/run_action.py:99` only
checks `device_count() >= 1`, so the mismatch is never caught before a paid run.

**The sample runs the wrong limits.** `fever_benchmark.py` forwards only
`--engine-memory`; `run_action.py:200-201` never passes `max_model_len`,
`max_num_seqs`, or `max_num_batched_tokens`. The `a40-7b` profile wins: 0.95,
32768, 128, 16384. The paper cells use 0.5, 8192, 8, 1024 shared and 0.9
dedicated. The sample is not the paper cell.

## The cascade bug we fixed

The sample first failed with `ModuleNotFoundError: litellm`. After installing
it, a 2,226-token prompt hit the 2048 cascade context. Fixed by `litellm` in the
harness image and `requirements/kalypso-icp.txt`, `api_key="EMPTY"` for hosted
vLLM, and `MAX_MODEL_LEN=32768` for the cascade. Run
`20261028T174341Z-3dd284a2` on A100-80GB:3 completed. Both scenarios are `ok`;
10 inputs each, 0 rows kept.

Still open: the full-corpus cascade, a live cascade test, and any proof that the
filter accepts a row. The harness always uses the cascade and does not record
the flag. The paper runs are no-cascade. Do not drop harness runs into the paper
tables.

## Running tests

```
.venv/bin/python -m unittest discover -s tests/kalypso
```

82 tests pass in about 1.5 s with `.venv/bin/python -m unittest discover -s
tests/kalypso`. They use unittest, not pytest. Run them before pushing. The
Docker image builds on main through .github/workflows/build-kalypso.yml on a
native arm64 runner.

## Results and figures

FEVER, 1,000 claims per run, full 5.4M-document ColBERT index, Qwen2.5-7B,
8192 context, three repeats per scenario, no cascade.

Local working copy: `results-riddhimaan/`, about 91 MB, ignored by git. It has
18 run dirs, the 10 paper runs, 130 per-run charts, and the combined chart.
`results-riddhimaan/PAPER_TABLES.md` and `modal-paper-summary/summary.md` hold
the full tables.

Durable copy: the `kalypso-fever` volume under `results/modal/<run-id>/`, 27
dirs: 12 pre-paper, the 10 paper runs, the paper-table index, and four from
Oct 28. Those four are the probe `7cdf6764`, failed samples `3fe79226` and
`6a8ab177`, and the successful cascade sample `3dd284a2`. `project.zip` is the
80 MB upload and is excluded; `project.sha256` identifies the tree.

Zip: `~/Downloads/results-riddhimaan.zip`, 23 MB, 1,472 entries, 131 PNGs, 18
run dirs. The snapshot is 17:11 on Oct 28, so it predates the 17:46 successful
sample.

Tracked: `figures/fever/summary.md`, the index with the layout and coordinator
tables, the failed trials, a table of the 13 chart files, six variant sections,
the run-to-folder map, and 130 image links. The PNGs are ignored and absent, so
the links are broken in a fresh clone. The 130 source charts are in
`results-riddhimaan/<run>/reports/`; copy them into the variant folders, or
commit them with a negation in `figures/fever/.gitignore`. The combined chart
and the CSVs are local. Regenerate with
`vllm_bench report results-riddhimaan/<run>` then
`cp results-riddhimaan/<run>/reports/*.png figures/fever/<folder>/`.

The results data and the zip are not in the PR.

## What the data says

Layout is worth 2.0 % on L40S and 3.9 % on A100. GPU class is worth about 20 %.
A100-40GB leads at every layout. The four coordinators all roughly double the
baseline and do not separate. `cost_aware` was best on one sample at 2.09x in
`modal-full_fever/run002` and is the slowest across three at 1.88x.

Part of each cluster speedup is a doubled admission budget, because
`api_server.py:1572` multiplies the per-GPU KV budget by the worker count. The
Kalypso queue-wait column is admission wait only and swings 0.5 s to 27 s
between repeats. Do not publish it. Four of the 18 A100 trials got an 80 GiB
card under a 40 GiB request; latency did not track the larger card.

## Request path

POST /v1/semantic/query reaches QueryProcessor.execute, which builds a
SemanticPlan (parse_ops, then stages) and runs it on AsyncPipelineExecutor.
Operators call ctx.state.coordinator.execute. The coordinator picks a Worker,
which is either VLLMExecutor in process or RemoteExecutor over HTTP.

The leader's `/metrics` exposes the scheduler series from
`vllm/kalypso/metrics.py` (`kalypso:tasks_*`, task histograms, remote transport
retries). `runpod.py` snapshots every engine before and after each benchmark
repeat into `metrics_before.json` and `metrics_after.json`, and reports the
counter deltas per engine.

Files that matter most:
- vllm/kalypso/coordinator/: the Coordinator interface and its four
  implementations: single_worker, round_robin, affinity_hash, and cost_aware.
  cost_aware_coordinator.py is Milestone 2. `docs/getting_started/kalypso_reading_order.md`
  omits affinity_hash.
- vllm/kalypso/controller/plan.py: turns an operator list into stages.
- vllm/kalypso/execution/pipeline_execution.py: the scheduler loop.
- vllm/kalypso/sem_ops/: the operators. Each LLM operator calls the
  coordinator once per tuple. classify calls twice, joins call none.
- vllm/kalypso/data/data.py: builds SemContexts and per-row affinity keys.
- vllm/kalypso/metrics.py: the scheduler and KV metrics.
- modal_fever/: the Modal harness, its README, and its detailed handoff.
- figures/fever/summary.md: the per-GPU figure index.
- docs/patches/vllm-benchmark-kalypso-fork.patch: the external CLI changes.

Start with docs/getting_started/kalypso_reading_order.md. It maps every file
with line anchors and marks the dead ones, but it is stale on some line numbers
and predates `metrics.py`, `runpod.py`, and `modal_fever/`.

## How to run

Tests.

```bash
.venv/bin/python -m unittest discover -s tests/kalypso
```

The external CLI is not in this repo. The temp venv at
`/private/var/folders/5p/lfrs00fd0w94kttwx47pd57h0000gn/T/opencode/vbench` no
longer has `vllm-benchmark`. Rebuild it.

```bash
git clone https://github.com/viniciusCSreis/vllm_benchmark
cd vllm_benchmark && git checkout a8a94f1
git apply -p1 /path/to/multi-worker-kalypso/docs/patches/vllm-benchmark-kalypso-fork.patch
python -m pip install '.[modal]'
cd tests && python -m unittest discover -s .
```

The patch carries two changes: the `kalypso:*` metrics in `parse_metrics` and
the report maps, and `App.lookup` in `run_session`. The published 0.1.1 rejects
these configs. The 27 CLI tests passed on Oct 28; re-run them from the checkout.

Smoke, 20 claims on one A100-40GB, about $0.05.

```bash
vllm_bench run_scenarios --config modal_full_fever_smoke \
  --benchmark fever_no_cascade_model --scenario baseline
```

The recorded `modal-validate_app_fix/run001` is `ok`, 0 rows, 5.0 s.

Sample, the harness path. It requests three GPUs and runs the cascade. Use
A100-80GB:3 when L40S:3 has no capacity.

```bash
KALYPSO_MODAL_GPU=A100-80GB modal run --detach \
  modal_fever/fever_benchmark.py --action sample
```

Tables, from the external CLI layout.

```bash
python modal_fever/summarize_runs.py
```

The script reads `results-riddhimaan/` and writes
`results-riddhimaan/modal-paper-summary/`. It does not read harness runs such as
`3dd284a2`; their layout is `runpod-<stamp>/report.json` and `config.json`, not
`config.yaml` and `data/*/*/run_*/result.json`.

Figures.

```bash
vllm_bench report results-riddhimaan/<run>
cp results-riddhimaan/<run>/reports/*.png figures/fever/<folder>/
```

The run-to-folder map is in `figures/fever/summary.md`.

## Benchmark path

The `vllm_bench` CLI is not in this repo. Clone
`github.com/viniciusCSreis/vllm_benchmark`, check out `a8a94f1`, apply
`docs/patches/vllm-benchmark-kalypso-fork.patch`, and run
`pip install '.[modal]'`. The patch does two things: the `kalypso:*` names
survive `parse_metrics` into `engines.csv`, and `run_session` uses `App.lookup`
instead of an ephemeral `App(...).run()`.

- `.vllm_bench/configs/modal_full_fever*.yaml`: the six cells plus the smoke.
  All six use 8192 context, 8 sequences, 1024 batched tokens.
- `modal_fever/fever_benchmark.py`: the launcher; archive, image, volume, spawn,
  `run.json`, and the volume commit in `finally`.
- `modal_fever/run_action.py`: the action parser and services; ColBERT on 8081,
  cascade on 8004, then `runpod.py`.
- `runpod.py`: the runner and metrics capture.
- `vllm/kalypso/metrics.py`, `modal_fever/summarize_runs.py`,
  `figures/fever/summary.md`.

The cascade needs `litellm` in the image and `MAX_MODEL_LEN=32768`
(`run_action.py:157`). The 10-claim sample returns `ok` on both scenarios but
kept 0 of 10 rows. The full-corpus cascade has not run. The harness always uses
the cascade and does not record the flag; the paper runs are no-cascade.

## Cost-aware routing (Milestone 2)

cost(r, w) = A * uncached_input_tokens(r, w) + B * max_tokens(r), with A = 1
and B = 40. total(r, w) = outstanding_cost(w) + cost(r, w). The request goes
to the lowest total, ties to the lower index.

- affinity_key = (id(raw_request), row index). It is a hint that requests with
  this key share a prompt prefix. The worker that last served the key probably
  still holds that prefix in its cache, so it pays for fewer input tokens.
- The coordinator records the key only after a successful call, releases the
  outstanding cost in a finally block, and never awaits between choose() and
  the bookkeeping. One asyncio event loop makes this safe without a lock.
- Routing hints (affinity_key, input_tokens) are never forwarded to executors.
  The tests assert the exact call arguments.
- Virtual pinning only. pin, unpin, and abort raise NotImplementedError.
- Operators now pass a real `input_tokens` (`sem_ops/base.py:44`, cached per
  rendered prompt on `SemanticInput.prompt_token_cache`), so the coordinator no
  longer has to tokenize the prompt itself.

Known gaps, tracked for later milestones:
- The affinity map is unbounded by choice. A dropped key would only lose a
  discount, so capacity is not worth tuning yet. Clearing a query's keys in
  QueryProcessor.execute's finally block is the fix if memory ever matters.
- CompletionResult drops vLLM's usage block, so A and B cannot be fitted yet.
- The stuck-scheduler monitor watches only the leader's engine.

## Next work, in order

1. Fix the three-GPU sample. Derive the GPU request and `SERVICE_GPU` from the
   scenarios, and pass the cell's four engine limits. Prove `single_gpu` on one
   GPU.
2. Land #64, or restore the figure PNGs before review. The index is usable as a
   table and run map only.
3. Add a full-corpus `fever_with_cascade_model` entry. Record whether a run used
   the cascade. Add a live cascade test.
4. Make `summarize_runs.py` read harness runs, or keep the harness out of the
   paper tables.
5. Pin the A100 size, or report the 80 GiB mix. Revisit the queue-wait metric.
   Add repeats before claiming small differences.
6. Fix the small bugs: `fever_benchmark.py:227-235` writes
   `results_committed: true` on failure; half-set cascade thresholds silently
   delegate; `tools/serve_fever_icp.sh:20` still names Llama; the tests do not
   cover the GPU request or the cascade context; `POST /v1/semantic/query_ref`
   (`api_server.py:743`) calls a `processor.execute_ref` that does not exist;
   `QueryProcessor.parse` and `plan` are unused stubs with a debug print.

## Gotchas

- plan.py drops the first join's fan-out when a plan has two joins in a row.
- Python can reuse a freed request's id(), so an affinity key can alias a new
  query. The effect is one wrong discount. A per-query UUID fixes it if it
  starts to matter.
- sem_agg and sem_topk get no affinity key by design. Leave reducers.py alone
  in affinity work.
- Every server needs --enable-prefix-caching or none of this works.
- `--action sample` and `--action full` always request three GPUs. The
  `single_gpu` scenario still uses a 3-GPU sandbox and leaves GPU 1 idle.
- The sample inherits `a40-7b` (0.95/32768/128/16384), not the paper cell
  (0.5/8192/8/1024 shared, 0.9 dedicated).
- The harness always uses the cascade and does not record the flag.
- The external CLI is pinned at `a8a94f1`; the temp venv may be empty.
- The results data and figure PNGs are local and ignored; a fresh clone lacks
  them.
- Four of 18 A100 trials got 80 GiB under a 40 GiB request.
- The queue-wait is admission wait only; it swings 0.5 to 27 s.
- Three repeats; each trial is a fresh sandbox.
- Capacity is shape-specific. L40S:3 sat at 0 tasks for 84 s; L40S:1/2 and
  A100-40GB:1/2/3 scheduled in seconds.
- Long Modal actions must use `.spawn()`. A blocking `.remote()` is killed with
  the client.
- `max_num_seqs` does not size the KV cache. `gpu_memory_utilization` does.
- `project.zip` is the 80 MB upload and is excluded. `project.sha256`
  identifies the tree.
- The harness image is `viniciuscsreis/kalypso-runpod:modal-base` plus the nvcc
  and litellm layers. The paper runs used the CLI image
  `viniciuscsreis/kalypso-bench@sha256:5dea2538...`.
- `AGENTS.md` is tracked as of the handoff fold. `modal_fever/HANDOFF.md` is
  the harness-level handoff.

## What was deleted and closed

- #55 closed; `fever/results` deleted. The data is local and on the volume.
- The vendored CLI went to an external checkout plus the patch. The BioDEX
  preflight, the SSH copy, `comparison.md`, the `a40-0.5b` profile, the A40
  estimate, `paper_table.py`, the local comparison tool, and the extra volume
  patch are gone.
- The per-run PNGs were removed from git. They are local, in the zip, and
  regenerable.
- `vllm/kalypso/controller/pipeline.py`, `vllm/kalypso/sem_ops/endpoint.py`,
  `vllm/kalypso/test.py`, and `kalypso-guide.html` were deleted in this branch.
  Nothing imports them.

## Cost

About $23.50 of Modal GPU time for the paper batch. The cascade samples and the
probe add a few dollars. No app or container is running.

## Conventions

- Commit messages follow conventional commits: feat(scope):, fix(scope):, docs:.
- Match the surrounding vLLM style, including the SPDX headers.
