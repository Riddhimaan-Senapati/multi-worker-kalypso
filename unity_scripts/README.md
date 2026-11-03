# Kalypso on Unity

Workspace: `/project/pi_dagarwal_umass_edu/project_4/kalypso`.

## Layout

- `src/` is the `fever/harness` tree at `c9dc992`, installed editable.
- `venv/` is Python 3.12 with torch 2.9.0+cu129, the vLLM 0.13.0rc4 wheel for
  `vllm._C`, the repo as the vllm package, ColBERT, and the benchmark CLI 0.1.1.
- `vllm_bench_src/` is the external CLI at `a8a94f1` with the fork patch applied.
- `fever_assets/full/` holds the 5.4M-document ColBERT index and its collection,
  copied from the `kalypso-fever` Modal volume.
- `fever_assets/` also keeps the bundled 1000-claim minimal index for smoke runs.
- `logs/` holds the Slurm and engine logs.
- Results: each job's repeats are filed into one directory per GPU class,
  `src/results/unity_<class>/`, where class is `l40s` or `a100-40g` from the
  detected compute capability. It is a normal vllm_bench run directory holding
  every scenario, so one report compares the whole matrix. `vllm_bench run_only`
  still writes its own `src/results/external-slurm_full_<scenario>_<class>/runNNN/`
  per repeat; `sources.json` maps each combined trial back to one of those.

## Source of truth

These scripts live in the repo under `unity_scripts/`. Edit them there and copy
them to the workspace root; do not edit the cluster copy alone.

```bash
cd unity_scripts
COPYFILE_DISABLE=1 tar --no-xattrs -cf - *.sh *.sbatch *.py README.md | ssh unity 'cd /project/pi_dagarwal_umass_edu/project_4/kalypso && tar xf -'
```

The model and the ColBERT checkpoint read from the existing offline cache at
`/work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/hf_cache`.

## Checks

```bash
bash verify_setup.sh
```

This is login-node safe and skips `import vllm`. GPU imports are checked by the
job itself.

## Full-corpus runs (paper cells)

Four jobs, one per coordinator, three repeats each. Each job asks for three
GPUs on one node and uses the paper's 3-GPU layout: worker on GPU 0, ColBERT on
GPU 1, leader on GPU 2. The baseline starts no worker, so GPU 0 stays idle
exactly as in the paper sandbox. Engines restart before each repeat so the
prefix cache starts cold.

The template defaults to L40S, because the general-access A100-40GB pool is only
8 cards on 3 nodes and just one node has 4, so four 3-GPU jobs serialize there.
Use the A100 override if you want the 40 GB cell and accept the queue.

```bash
cd /project/pi_dagarwal_umass_edu/project_4/kalypso
sbatch kalypso_full.sbatch baseline
sbatch kalypso_full.sbatch round_robin
sbatch kalypso_full.sbatch affinity_hash
sbatch kalypso_full.sbatch cost_aware
```

For the A100-40GB cell, add the override to each line:

```bash
sbatch --gres=gpu:a100:3 --constraint=a100-40g kalypso_full.sbatch baseline
```

Each job is 3 GPUs, 8 cores, 120 GB, four hours. Model limits are the paper
cell: 8192 context, 8 sequences, 1024 batched tokens, 0.9 GPU memory.

## Results and figures

`run_scenario.sh` ends by calling `collect_results.py`, which replaces that
scenario's trials in `src/results/unity_<class>/` under a lock, so a rerun never
mixes with the old one and co-finishing jobs do not race. To rebuild a class from
the per-scenario directories (the last three complete runs of each scenario):

```bash
venv/bin/python collect_results.py src/results l40s --all
```

Report and figures, from the combined directory:

```bash
vllm_bench report src/results/unity_l40s
python fever_figures.py src/results l40s
```

`fever_figures.py` writes the BioDEX-format two-page PDF, one PNG per page, and
`analysis.json` to `src/results/unity_<class>/paper_figures/`. `reports_v2`
needs vllm_bench 0.1.4; the venv here has the patched 0.1.1.

## Smoke runs (bundled minimal index)

```bash
sbatch --gres=gpu:a100:1 kalypso_cell.sbatch baseline
sbatch kalypso_cell.sbatch round_robin
```

The smoke template is `gpu-highvram`, two A100-40GB, one hour, 20 claims. Its
results validate the coordinator path, not the paper numbers.

## Watch

```bash
squeue -u $USER
tail -f logs/slurm-kalypso-full-<jobid>.out
```

## Gotchas

- Do not run `docker/kalypso/prepare.py` against the 0.13.0rc4 wheel. It fails at
  `v1/core/sched/scheduler.py`. The repo source is the engine.
- `gpu` has no A100 or L40S. Use `gpu-highvram`.
- `a100` matches both 40 GB and 80 GB cards. Pin `--constraint=a100-40g`.
- More than one GPU needs `--nodes=1`.
- Ports derive from `SLURM_JOB_ID`, so co-scheduled jobs never collide.
