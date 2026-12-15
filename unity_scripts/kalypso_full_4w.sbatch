#!/usr/bin/env bash
# One Slurm job per FEVER scenario, three repeats, 4-GPU 3-worker layout.
# Submit with: SRC=<tree> sbatch --export=ALL kalypso_full_4w.sbatch <scenario>
# Workers on GPUs 0-2, leader on GPU 3, ColBERT on CPU.
#SBATCH -J kalypso-full-4w
#SBATCH -p gpu-highvram
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:4
#SBATCH --constraint=l40s
#SBATCH -c 16
#SBATCH --mem=120g
#SBATCH -t 04:00:00
#SBATCH -o /project/pi_dagarwal_umass_edu/project_4/kalypso/logs/slurm-%x-%j.out
#SBATCH -e /project/pi_dagarwal_umass_edu/project_4/kalypso/logs/slurm-%x-%j.err
set -euo pipefail

root=/project/pi_dagarwal_umass_edu/project_4/kalypso
scenario="${1:?scenario name}"
export LAYOUT=4w

echo "job $SLURM_JOB_ID scenario $scenario layout $LAYOUT on $(hostname)"
nvidia-smi -L
source "$root/venv/bin/activate"
bash "$root/run_scenario.sh" "$scenario" 3
