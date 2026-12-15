# Kalypso on Unity

Workspace: `/project/pi_dagarwal_umass_edu/project_4/kalypso`.

## Layout

- `src/` is the `fever/harness` tree at `c9dc992`, installed editable.
- `venv/` is Python 3.12 with torch 2.9.0+cu129, the vLLM 0.13.0rc4 wheel for
  `vllm._C`, the repo as the vllm package, ColBERT, and the benchmark CLI 0.1.1.
- `vllm_bench_src/` is the external CLI. It is still `a8a94f1` with the old fork
  patch; `install_cli.sh` now moves it to release `v0.1.4`.
- `fever_assets/full/` holds the 5.4M-document ColBERT index and its collection,
  copied from the `kalypso-fever` Modal volume.
- `fever_assets/fever/` keeps the bundled 1000-claim minimal index for smoke runs.
- `logs/` holds the Slurm and engine logs.
- `src/results/unity_<class>/` (class `l40s` or `a100-40g`, from the detected
  compute capability) holds every scenario and repeat of a GPU class; see
  "Results and figures".

## Source of truth

These scripts live in the repo under `unity_scripts/`. Edit them there and copy
them to the workspace root; do not edit the cluster copy alone.

```bash
cd unity_scripts
COPYFILE_DISABLE=1 tar --no-xattrs -cf - *.sh *.sbatch *.py README.md | ssh unity 'cd /project/pi_dagarwal_umass_edu/project_4/kalypso && tar xf -'
```

The model and the ColBERT checkpoint read from the existing offline cache at
`/work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/hf_cache`.

`bash verify_setup.sh` is a login-node-safe check that skips `import vllm`.

## Full-corpus runs (paper cells)

One job per coordinator, three repeats each, in the paper's 3-GPU layout:
worker on GPU 0, ColBERT on GPU 1, leader on GPU 2. The baseline starts no
worker, so GPU 0 idles as in the paper sandbox. Engines restart before each
repeat so the prefix cache starts cold. Each job is 3 GPUs on one node, 8
cores, 120 GB, four hours, with the paper cell's limits: 8192 context, 8
sequences, 1024 batched tokens, 0.9 GPU memory.

The template defaults to L40S: only one node has four general-access
A100-40GB cards, so 3-GPU A100 jobs serialize there.

```bash
cd /project/pi_dagarwal_umass_edu/project_4/kalypso
sbatch kalypso_full.sbatch baseline
sbatch kalypso_full.sbatch round_robin
sbatch kalypso_full.sbatch affinity_hash
sbatch kalypso_full.sbatch cost_aware
sbatch kalypso_full.sbatch lmetric
```

For the A100-40GB cell, add the override to each line:

```bash
sbatch --gres=gpu:a100:3 --constraint=a100-40g kalypso_full.sbatch baseline
```

### Worker layouts

`WORKERS` sets the worker engines and `LEADER` the leader, one `GPUS:MEMORY`
entry per engine: a comma list of GPUs and that engine's
`--gpu-memory-utilization` on each. An engine on two or more GPUs runs
tensor-parallel across them. The defaults, `WORKERS="0:0.9"` and
`LEADER="2:0.9"`, are the paper layout. `ICP_GPU` moves ColBERT off GPU 1.
Engines may share a GPU when their shares sum to at most 1. ColBERT's memory
is not in that check, so the script only warns when an engine shares its GPU.

Two engines on GPU 0 and one on GPU 3, with ColBERT on 1 and the leader on 2:

```bash
sbatch --gres=gpu:l40s:4 --export=ALL,WORKERS="0:0.45 0:0.45 3:0.9" \
    kalypso_full.sbatch round_robin
```

One TP=2 worker and a TP=2 leader, ColBERT moved to GPU 2, five GPUs:

```bash
sbatch --gres=gpu:l40s:5 \
    --export=ALL,WORKERS="0,1:0.9",LEADER="3,4:0.9",ICP_GPU=2 \
    kalypso_full.sbatch round_robin
sbatch --gres=gpu:l40s:3 \
    --export=ALL,LEADER="1,2:0.9",ICP_GPU=0,LAYOUT_TAG="w0+1-0.9_l3+4-0.9" \
    kalypso_full.sbatch baseline
```

The baseline needs only ColBERT and the leader, hence three GPUs and another
`LEADER`. `LAYOUT_TAG` files it with the coordinators it belongs to.

A larger model needs `MODEL`, its configs and the offline cache:

```bash
MODEL=Qwen/Qwen2.5-14B-Instruct bash fetch_model.sh      # login node, online
MODEL=Qwen/Qwen2.5-14B-Instruct bash prep_configs.sh
sbatch --gres=gpu:l40s:5 \
    --export=ALL,MODEL=Qwen/Qwen2.5-14B-Instruct,WORKERS="0,1:0.9",LEADER="3,4:0.9",ICP_GPU=2 \
    kalypso_full.sbatch round_robin
```

Engines that share a GPU start one after another, each after the earlier one
is healthy, so vLLM's memory profiling never sees a neighbour still loading.
The leader sums the KV budget each worker reports at `/v1/kalypso/kv_budget`,
which already counts TP. A non-default model or layout files into
`unity_<class>[_<model>][_<layout>]`, for example
`unity_l40s_qwen2_5-14b-instruct_w0+1-0.9_l3+4-0.9`. The baseline starts no
worker; give it the coordinators' `MODEL`, and their `LAYOUT_TAG` when its
`LEADER` differs.

vllm_bench takes one URL per service, so its `engines` rows cover the leader
and the first worker only. `run_scenario.sh` therefore saves every engine's
`/metrics` before and after each repeat, plus a `layout.txt` of GPUs, shares
and ports, in each trial's `engine_metrics/`.

### 4-GPU, 3-worker layout

The 4w layout runs three workers on GPUs 0-2, the leader on GPU 3, and ColBERT
on CPU. It mirrors PR #73's 7B configuration. `kalypso_full_4w.sbatch` sets
`LAYOUT=4w`, a preset that changes the `WORKERS` and `LEADER` defaults to
`"0:0.9 1:0.9 2:0.9"` and `"3:0.9"`; `run_scenario.sh` starts the three workers
and passes all three to the leader and to vllm_bench. Results land under `src/results/unity_l40s_4w/`, so the 3-GPU
matrix is untouched. Generate the configs in the selected tree first with
`SRC=$PWD/src_pr73 bash prep_configs.sh`.

```bash
SRC=$PWD/src_pr73 sbatch --export=ALL kalypso_full_4w.sbatch baseline
SRC=$PWD/src_pr73 sbatch --export=ALL kalypso_full_4w.sbatch round_robin
SRC=$PWD/src_pr73 sbatch --export=ALL kalypso_full_4w.sbatch affinity_hash
SRC=$PWD/src_pr73 sbatch --export=ALL kalypso_full_4w.sbatch cost_aware
SRC=$PWD/src_pr73 sbatch --export=ALL kalypso_full_4w.sbatch lmetric
```

Smoke-test a tree with the 4-GPU gate before the full jobs:

```bash
SRC=$PWD/src_pr73 LAYOUT=4w sbatch --gres=gpu:l40s:4 --export=ALL \
  kalypso_smoke_gate.sbatch lmetric
```

## Results and figures

`vllm_bench run_only` writes one
`src/results/external-slurm_full_<scenario>_<class>/runNNN/` per repeat.
`run_scenario.sh` ends by calling `collect_results.py`, which replaces that
scenario's trials in `src/results/unity_<class>/` under a lock, a normal
vllm_bench run directory whose `sources.json` maps each trial back. To rebuild a
class from the last three complete runs of each scenario:

```bash
venv/bin/python collect_results.py src/results l40s --all
```

Report and figures, from the combined directory:

```bash
vllm_bench report src/results/unity_l40s
python fever_figures.py src/results l40s
```

For the 4w layout, use `src/results/unity_l40s_4w` and pass `l40s_4w` to the
figure script:

```bash
vllm_bench report src/results/unity_l40s_4w
python fever_figures.py src/results l40s_4w
```

`fever_figures.py` writes the BioDEX-format two-page PDF, one PNG per page, and
`analysis.json` to `src/results/unity_<class>/paper_figures/`. `reports_v2`
needs vllm_bench 0.1.4; the venv here has the patched 0.1.1.

## Smoke gate (bundled minimal index)

```bash
sbatch kalypso_smoke_gate.sbatch                                  # baseline, one L40S
sbatch --gres=gpu:l40s:2 kalypso_smoke_gate.sbatch round_robin    # or affinity_hash, cost_aware
```

20 claims, one repeat: `SMOKE=1 run_scenario.sh <scenario> 1`, with ColBERT on
the CPU. The baseline puts the leader on GPU 0; a coordinator puts the worker on
GPU 0 and the leader on GPU 1. It fails on a failed run, no completed LLM
request, a served-model 404 from the leader or worker, or a 500, and files
nothing into `unity_<class>/`. Zero rows kept is normal at 20 claims.
`prep_configs.sh` writes the four `slurm_smoke_<scenario>` configs.

To smoke-test a branch without touching `src/`, extract it beside it, copy the
compiled extensions from `src/vllm/` (`*.so`, `vllm_flash_attn/`, `_version.py`),
write its configs, and point `SRC` at it. `run_scenario.sh` puts `SRC` first on
`PYTHONPATH`, and results land under that tree:

```bash
SRC=$PWD/src_pr71 bash prep_configs.sh
SRC=$PWD/src_pr71 sbatch kalypso_smoke_gate.sbatch
```

## Container smoke (vLLM 0.29, GH200)

`container_build.sbatch` builds `docker/kalypso.def` into
`kalypso_container/kalypso_arm64.sif` under the `/work` storage dir, on an `arm`
build node. `container_smoke.sbatch` runs it offline on one `arm-gpu` GH200: a
single engine, then a leader plus one worker sharing the GPU at 0.4 each. It
fails on a non-200 query, a served-model 404 in any log, or a server that does
not start. `SRC` selects the tree to build and `SIF` the image:

```bash
b=$(SRC=$PWD/src_pr71 sbatch --parsable container_build.sbatch)
sbatch -d afterok:$b container_smoke.sbatch
```

The image ships its own vLLM, so `src/`'s venv and wheel do not matter here.
Apptainer ignores `--env HOME`, so the smoke mounts a per-job home with
`--home`; the servers need `--no-async-scheduling`.

## Watch

```bash
squeue -u $USER
tail -f logs/slurm-kalypso-full-<jobid>.out
```

## Gotchas

- Do not run `docker/kalypso/prepare.py` against the 0.13.0rc4 wheel; it fails at
  `v1/core/sched/scheduler.py`.
- `gpu` has no A100 or L40S. Use `gpu-highvram`.
- `a100` matches both 40 GB and 80 GB cards. Pin `--constraint=a100-40g`.
- More than one GPU needs `--nodes=1`.
- Ports derive from `SLURM_JOB_ID`, so co-scheduled jobs never collide.
