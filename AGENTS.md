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

Run FEVER against the full 5.4M-document ColBERT index. One thousand claims per
run, three repeats per scenario, Qwen2.5-7B, no cascade. Six cells: 1, 2, and 3
GPUs on A100-40GB and L40S.

Two tracks exist.

1. The paper matrix, run on Modal through the external `vllm_bench` CLI. That is
   the source of the published numbers.
2. The Unity replication (November 2026), which reruns the 3-GPU coordinator
   cell on a Slurm cluster so the coordinator result does not depend on Modal.
   It covers all four coordinators on L40S and A100-40GB with three repeats
   each. See "Unity cluster runs" below.

Why the second track matters: the paper's main claim is that multi-worker
Kalypso roughly doubles FEVER throughput and that the coordinators do not
separate. A result that holds only on one provider is weak evidence. The Unity
matrix checks the claim on different hardware, a different scheduler, and a
second GPU class.

## State of the project

State as of 2026-11-03. Branch `fever/harness`, merged up to `main` at `3dc3791`
through `e731ec4`. One open draft PR, nothing merged: #64 `fever/harness` ->
`main`, 73 files, +5,633 / -1,044. It carries the serving metrics, the Modal
harness, the configs, tooling, cleanup, docs, and the figure index. Results PR
#55 is closed and `fever/results` is deleted; its runs stay local and on the
volume. The 935-file results data is not in the PR.

Two local commits sit on top of origin and are **not pushed**, so
`fever/harness` is 2 ahead:

- `83969a9` `fix(kalypso): use the served alias for local semantic requests`,
  the served-model fix described below. It has no regression test yet.
- `c859568` `docs: hand off the Unity replication`, this file and the
  `/results-riddhimaan-old/` ignore.

`unity_scripts/` is new and uncommitted. It is the source of truth for the
Unity workspace scripts, and it adds `collect_results.py` (one result directory
per GPU class) and `fever_figures.py` (the report figures). See "Unity cluster
runs" and "Paper figures from reports_v2".

A full Unity matrix finished on 2026-11-03: 24 runs, all `ok`, zero failed
tasks. Its numbers are in "Unity cluster runs". The local results folder was
swapped, so `results-riddhimaan/` now holds the Unity runs and the Modal-era
data moved to `results-riddhimaan-old/`.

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

## Unity cluster runs (November 2026)

Goal: reproduce the 3-GPU coordinator cell off Modal, on a Slurm cluster, so the
coordinator finding does not rest on one provider. Same workload as the paper
cell: 1,000 FEVER claims, full 5.4M-document index, Qwen2.5-7B float16, 8,192
context, 8 sequences, 1,024 batched tokens, no cascade, three repeats per
coordinator. Two GPU classes, L40S and A100-40GB, so the GPU-class effect can be
checked as well.

This track also produced the served-model fix in `api_server.py`, which the
Modal path never exercised.

### Where it lives

Workspace: `/project/pi_dagarwal_umass_edu/project_4/kalypso` on `unity`,
reachable with `ssh unity`. Paths below are relative to it.

- `src/` is this branch at `c9dc992`, unpacked with `git archive` (no `.git`),
  installed editable into `venv/`. It also carries the api_server fix, now
  committed here as `83969a9`; the cluster copy was edited by hand.
- `venv/` is Python 3.12 with torch 2.9.0+cu129, the vLLM 0.13.0rc4 wheel that
  supplies `vllm._C`, the repo as the `vllm` package, ColBERT, and `vllm_bench`
  0.1.1 from the patched checkout in `vllm_bench_src/`.
- `fever_assets/full/` is the full corpus copied from the `kalypso-fever` Modal
  volume: the index (870 files, 10,459,829,497 bytes, 216 chunks, 454,287,626
  embeddings, `colbert-ir/colbertv2.0`, document length 180) and the collection
  (`wikipedia.tsv`, 3,028,639,880 bytes, 5,396,106 lines). Byte counts were
  checked on both ends.
- `fever_assets/fever/` is the bundled minimal 1,000-claim index. Only the smoke
  gate uses it.
- The model and the ColBERT checkpoint come from the lab's offline cache at
  `/work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/hf_cache`.
- `logs/` holds per-job Slurm stdout and per-engine logs.
- Results: `src/results/unity_<class>/`, one vllm_bench run directory per GPU
  class holding every scenario and repeat. `vllm_bench run_only` still writes
  `src/results/external-slurm_full_<scenario>_<class>/runNNN/` for each repeat.
  `collect_results.py` copies those into the combined directory, and
  `sources.json` maps each combined trial back to its run.

### Environment notes

- Do **not** run `docker/kalypso/prepare.py` against the 0.13.0rc4 wheel. It
  fails at `v1/core/sched/scheduler.py`. The repo source is the engine and the
  wheel only supplies the compiled extension.
- Batch jobs have no Lmod, so `module load cuda` is unavailable. Set
  `CUDA_HOME=/modules/uri_apps/software/CUDA/12.8.0` and put its `bin` on PATH.
  Torch 2.9 is built against 12.9 and accepts 12.8 with a warning because only
  the major version is enforced.
- ColBERT JIT-builds `decompress_residuals` on first load. `run_scenario.sh`
  compiles it once per arch under `flock` into `colbert_extensions/cuda-<arch>`,
  with `TORCH_CUDA_ARCH_LIST` from the allocated device. L40S is 8.9, A100 8.0.
- Jobs run with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Both
  checkpoints must already be in the cache.

### Scripts

The scripts live in this repo under `unity_scripts/` and are deployed to the
workspace root. Edit them here and copy them over; never edit the cluster copy
alone. `unity_scripts/README.md` has the copy command. The originals from
before 2026-11-03 are in `scripts_backup_20261103/` on the cluster.

- `setup_kalypso.sh`: rebuilds the venv from scratch. Wheel download, torch,
  requirements, editable install, ColBERT, CLI, checkpoint prefetch.
- `install_cli.sh`: clones `vllm_benchmark` at `a8a94f1`, applies
  `docs/patches/vllm-benchmark-kalypso-fork.patch`, installs it editable.
- `fetch_model.sh`: prefetches the ColBERT checkpoint into the shared cache.
- `prep_configs.sh`: writes `slurm_full_<scenario>_<class>.yaml` and
  `slurm_smoke_<scenario>.yaml` into `src/.vllm_bench/configs/`.
- `run_scenario.sh`: runs the whole trial. Starts ColBERT, starts the leader and
  the worker, waits for health, runs `vllm_bench run_only` three times, restarts
  the engines before each repeat so the prefix cache starts cold, then prints
  the per-run summary (`latency_sec`, fixed 2026-11-03) and calls
  `collect_results.py`.
- `collect_results.py`: files one scenario's repeats into
  `src/results/unity_<class>/` under a lock. It replaces that scenario's earlier
  trials, so a rerun never mixes with the old one, and it rebuilds `run.json`
  in scenario order. `--all` backfills a class from the last three complete
  `runNNN` directories of each scenario.
- `fever_figures.py`: the BioDEX-format report figures from the combined
  directory. See "Paper figures from reports_v2".
- `kalypso_full.sbatch`: the job template, one scenario, three repeats.
- `smoke_gate.sh` and `kalypso_smoke_gate.sbatch`: the one-GPU gate.
- `verify_setup.sh`: login-node-safe static checks.

### Layout and GPU use

Three GPUs per job, matching the paper: worker on GPU 0, ColBERT on GPU 1,
leader on GPU 2. The baseline starts no worker, so GPU 0 idles exactly as in the
paper sandbox. Ports derive from `SLURM_JOB_ID`, so co-scheduled jobs never
collide. ColBERT starts once and stays up across repeats; the engines restart.

### Submit

```bash
cd /project/pi_dagarwal_umass_edu/project_4/kalypso
sbatch kalypso_full.sbatch baseline
sbatch kalypso_full.sbatch round_robin
sbatch kalypso_full.sbatch affinity_hash
sbatch kalypso_full.sbatch cost_aware
sbatch --gres=gpu:a100:3 --constraint=a100-40g kalypso_full.sbatch baseline
sbatch --gres=gpu:a100:3 --constraint=a100-40g kalypso_full.sbatch round_robin
sbatch --gres=gpu:a100:3 --constraint=a100-40g kalypso_full.sbatch affinity_hash
sbatch --gres=gpu:a100:3 --constraint=a100-40g kalypso_full.sbatch cost_aware
```

The template defaults to `gpu-highvram`, `--nodes=1`, `--gres=gpu:l40s:3`,
`--constraint=l40s`, 8 cores, 120 GB, four hours. The A100 override swaps the
GPU flags only.

Run the smoke gate before a full submission:

```bash
sbatch kalypso_smoke_gate.sbatch
```

It takes one L40S, runs the baseline on the minimal index with 20 claims, and
fails on a missing completed task, any failed task, a served-model 404, or a
500. Zero rows kept is expected at 20 claims and is not a failure. About 5 % of
claims pass, so zero happens about a third of the time.

### GPU pools and scheduling

- General-access A100-40GB is only 8 GPUs on three nodes: `uri-gpu015` and
  `uri-gpu016` with 2 each, `uri-gpu017` with 4. A 3-GPU job can only land on
  `uri-gpu017`, so the A100 cell is a single-node bottleneck.
- L40S is plentiful and is the template default.
- The account allowed two 3-GPU jobs at once (`MaxGRESPerAccount`).
- A cold `uri-gpu017` spends 15 to 20 minutes streaming the index from NFS. The
  `fever_icp` health wait is 60 minutes for that reason.
- `--constraint=a100-40g` is required. `a100` alone matches both 40 and 80 GB.

### Results

Means of three repeats, seconds. All 24 runs are `ok` with 0 failed tasks.

| Cell | A100-40GB | Speedup | L40S | Speedup |
|---|---|---|---|---|
| baseline | 172.2 | 1.00x | 187.7 | 1.00x |
| round_robin | 89.8 | 1.92x | 98.9 | 1.90x |
| affinity_hash | 88.7 | 1.94x | 97.2 | 1.93x |
| cost_aware | 89.8 | 1.92x | 97.8 | 1.92x |

Rows kept 48 to 52 of 1,000. Cache hit 7.6 to 12.1 %.

Against the Modal paper row, A100 is 5 to 12 % slower (paper: 160.7 / 79.9 /
80.3 / 85.4) and L40S is 2 to 3.5 % faster (paper: 194.6 / 101.4 / 99.2 /
100.4). `cost_aware` does not separate from `round_robin` on A100 here, where
the paper had it slowest. That paper gap was within one standard deviation, so
it may be noise.

### Reports and the vllm_bench upgrade

`vllm_bench` 0.1.4 adds `reports_v2`: `summary.json`, `summary.csv`,
`report.pdf`, and seven PNGs per run. It was run locally for all 24 runs with a
throwaway venv at
`/private/var/folders/5p/lfrs00fd0w94kttwx47pd57h0000gn/T/opencode/vbench014`.
The Unity venv still has the patched 0.1.1, which is what produced the runs.

`vllm_bench report <run dir>` accepts only a single run directory containing
`run.json`. A cell directory holding three runs fails with a missing `run.json`.

### Paper figures from reports_v2

Goal: FEVER figures for the report in the same format as the BioDEX figures in
the project report PDF. Those are two US-letter pages titled "Coordinator
performance" and "Execution and result validity", with one bar per policy in
fixed colors (baseline grey, round robin blue, affinity hash teal, cost aware
amber) and leader/worker stacked bars. The current report is
`~/Downloads/CS 692S Project proposal.pdf`, 10 pages, with BioDEX results on
pages 7-8. The copy tracked in the repo root is older and differs. The FEVER
section on page 9 has the setup text but no graphic. MEDEC and Contract-NLI
still say `[INSERT GRAPHIC HERE]`.

The per-run `reports_v2` folders cannot produce that figure, because each
`runNNN` holds one scenario and one repeat, so every chart is a single bar with
`n=1`. That was the issue: `vllm_bench run_only` writes a fresh `runNNN` on
every call, and each scenario runs as its own Slurm job. `collect_results.py`
fixes it at the source by filing every job's repeats into
`src/results/unity_<class>/`, a normal run directory that lists all 12 trials.
Both classes were backfilled on Unity and locally on 2026-11-03.

```bash
vllm_bench report results-riddhimaan/unity_l40s          # stock 0.1.4 pages, n=3
<vbench014>/bin/python unity_scripts/fever_figures.py results-riddhimaan
```

The stock CLI pages are not the BioDEX format. They use a 2 x 2 grid with only
three panels on page 1, have no headline, and say "Provider: external". The
BioDEX figure itself was not made by the CLI. Its footnote cites
`reports/paper/analysis.json` from run049, and no script for it exists in this
repo or under `~/Projects`.

`unity_scripts/fever_figures.py` draws the BioDEX format. It needs only
matplotlib, reads `unity_<class>/run.json`, and uses the `v2.py` palette. It
writes `unity_<class>/paper_figures/`, which holds `fever_<class>.pdf` (both
pages in one file), a 200 dpi PNG for each page, and `analysis.json` with every
derived value. The class defaults to `l40s`. Only L40S goes in the report for
now. Pass `a100-40g` to draw it.

- Page 1, "Coordinator performance", panels (a)-(f): query latency, prefix-cache
  hit rate, claims per query-second, LLM requests per benchmark-second, mean
  engine-request latency split into queue and other time, and TTFT. Request
  means are weighted by request count, and the cache rate is weighted by
  queried tokens.
- Page 2, "Execution and result validity": prompt tokens and requests stacked
  by leader and worker, uncached prefix-query tokens, Kalypso task retries,
  generated tokens, and rows kept. Retries replace BioDEX's semantic-map
  retries. Rows kept replace the ICP oracle panel, which does not apply because
  FEVER runs without the cascade.
- Bars are means of the 3 trials, and the dots are the individual trials.
  BioDEX had n = 1 and no dots.
- The headlines are computed from the data. On L40S they read "Affinity hash:
  1.93x vs baseline | coordinators within 1.8% of each other" and "Same 1,000
  claims | 48-51 rows kept | 0 failed tasks | 0 preemptions".

What the L40S figure shows that the table does not: queueing dominates
engine-request latency (40.9 of 41.4 s for baseline, about 16.6 of 17.1 s for
the coordinators). Affinity hash keeps the best cache hit rate (11.9 % against
8.5 % for round robin). Baseline is the only L40S policy with task retries, 9
in every repeat.

### Local data

- `results-riddhimaan/`: the Unity matrix, 24 runs, 53 MB, with both `reports`
  and `reports_v2`. Ignored by git. `unity_l40s/` and `unity_a100-40g/` are the
  combined directories. The L40S figures are in `unity_l40s/paper_figures/`.
- `results-riddhimaan-old/`: the Modal-era runs, 91 MB. Ignored by git.
- `~/Downloads/results-riddhimaan.zip`: 26 MB, 1,161 files, regenerated from the
  Unity tree on 2026-11-03.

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

## The served-model bug we fixed

This one only appears off Modal, and it blocked every Unity run until it was
found.

`api_server.py:1563` sets `model_name` to
`engine_client.vllm_config.model_config.model`, which is the resolved cache path
such as `/work/.../snapshots/a09a354...`. The served alias is `args.model`, the
repo id `Qwen/Qwen2.5-7B-Instruct`. `api_server.py:1590` gave the local
`VLLMExecutor` the resolved path, so the in-process chat call asked for a model
name the server does not advertise. vLLM answered 404, `serving_engine.py:825`,
and `vllm_executor.py:109` then raised `KeyError: 'id'` because the error body
has no `id`. The client saw only a 500.

The fix mirrors `docker/kalypso/init_api.py:26-35`: use `served_model_names[0]`
for the local executor and for the `SingleWorkerCoordinator` used when
`--workers` is absent. Committed as `83969a9`, not pushed.

The fix works around the cause instead of removing it. `QueryProcessor`
([query_processor.py:36-38](vllm/kalypso/query_processor.py)) still builds a
`SingleWorkerCoordinator` from `model_name`, which is the resolved path. Then
`api_server.py:1600-1611` and `init_api.py` each replace it. The cleaner fix is
to give `QueryProcessor` a separate served-model argument. That would also make
the regression test a plain unit test of `QueryProcessor`, since
`init_app_state` needs a live engine client.

The two startup paths also set different budgets. `api_server.py:1572`
computes `per_gpu * tp * 0.5 * worker_count` (the 0.5 came in with
`fb58484e`). `docker/kalypso/init_api.py` omits the 0.5. The report PDF's
"Memory budget" section shows the formula without it as well. So the Docker
image admits twice the work of the repo server, and the report text does not
match the code that produced the numbers.

A useful symptom to remember: "The model `<path>` does not exist" is
`serving_engine.py:825`, a name check, not `os.path.exists`. Do not go looking
for a missing cache.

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

Two result sets are local. `results-riddhimaan/` holds the Unity matrix, 24 runs
described under "Unity cluster runs". `results-riddhimaan-old/` holds the
Modal-era runs. The rest of this section describes the Modal set, which the
tracked figure index still references.

FEVER, 1,000 claims per run, full 5.4M-document ColBERT index, Qwen2.5-7B,
8192 context, three repeats per scenario, no cascade.

Modal working copy: `results-riddhimaan-old/`, about 91 MB, ignored by git. It
has 18 run dirs, the 10 paper runs, 130 per-run charts, and the combined chart.
`results-riddhimaan-old/PAPER_TABLES.md` and `modal-paper-summary/summary.md`
hold the full tables.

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
`results-riddhimaan-old/<run>/reports/`; copy them into the variant folders, or
commit them with a negation in `figures/fever/.gitignore`. The combined chart
and the CSVs are local. Regenerate with
`vllm_bench report results-riddhimaan-old/<run>` then
`cp results-riddhimaan-old/<run>/reports/*.png figures/fever/<folder>/`.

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

The Unity matrix reproduces the shape on both classes. Coordinators land at
1.90x to 1.94x, and A100-40GB is 9 % ahead at every coordinator. It does not
reproduce `cost_aware` being the slowest; there it ties `round_robin` on A100.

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

1. Add the served-model regression test. The fix is committed (`83969a9`) but
   has no test. Prefer giving `QueryProcessor` a served-model argument and
   asserting that the coordinator's `VLLMExecutor.model` is the alias when
   `model_name` is a resolved path. Without the test, the bug can come back
   silently. Then push.
2. Put `results-riddhimaan/unity_l40s/paper_figures/fever_l40s.pdf` (or its
   two PNGs) into the report's FEVER section on page 9, then commit
   `unity_scripts/`.
   A100 waits until it is wanted in the report.
3. Decide whether the report's memory-budget formula or `api_server.py:1572`
   is right about the 0.5 factor, and make `init_api.py` agree with it.
4. Decide where the Unity matrix goes. The runs are ignored, so either paste the
   table into `figures/fever/summary.md` or commit a small summary CSV. Keep it
   separate from the Modal rows and label the column set.
5. Fix the three-GPU sample. Derive the GPU request and `SERVICE_GPU` from the
   scenarios, and pass the cell's four engine limits. Prove `single_gpu` on one
   GPU.
6. Land #64, or restore the figure PNGs before review. The index is usable as a
   table and run map only.
7. Add a full-corpus `fever_with_cascade_model` entry. Record whether a run used
   the cascade. Add a live cascade test.
8. Make `summarize_runs.py` read harness runs, or keep the harness out of the
   paper tables.
9. Pin the A100 size, or report the 80 GiB mix. Revisit the queue-wait metric.
   Add repeats before claiming small differences.
10. Fix the small bugs: `fever_benchmark.py:227-235` writes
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
- The Unity `src/` is a `git archive` copytree with no `.git`. Edits made there
  are local to the cluster and must be mirrored back to this repo by hand. The
  workspace-root scripts are different: `unity_scripts/` here is their source.
- Read results from `src/results/unity_<class>/`, not from the per-scenario
  `external-slurm_full_*` directories. Those hold one trial each and cannot be
  compared by any report.
- Unity batch jobs have no Lmod. `module load cuda` does not exist there;
  hardcode `CUDA_HOME=/modules/uri_apps/software/CUDA/12.8.0`.
- Never run `docker/kalypso/prepare.py` against the 0.13.0rc4 wheel. It fails at
  `v1/core/sched/scheduler.py`.
- Only `uri-gpu017` has four A100-40GB cards. A 3-GPU A100 job waits for that
  one node, so it can queue for a long time.
- A cold `uri-gpu017` needs 15 to 20 minutes to stream the index from NFS. The
  `fever_icp` health wait is 60 minutes. A 30-minute wait already lost one job.
- `vllm_bench report` takes a single run directory with `run.json`. A cell
  directory with three runs fails.
- The Unity venv still holds the patched `vllm_bench` 0.1.1. The `reports_v2`
  folders came from a separate local 0.1.4 venv.
- `results-riddhimaan/` is the Unity matrix now. The Modal-era data is in
  `results-riddhimaan-old/`, and `figures/fever/summary.md` still points at the
  old paths.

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

The Unity runs used the lab's Slurm allocation, so they carry no dollar cost.
Nothing is queued there now.

## Conventions

- Commit messages follow conventional commits: feat(scope):, fix(scope):, docs:.
- Match the surrounding vLLM style, including the SPDX headers.
