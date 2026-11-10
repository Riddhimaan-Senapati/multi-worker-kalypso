#!/usr/bin/env bash
# One Slurm job per FEVER scenario, three repeats, paper 3-GPU layout.
# Submit with: sbatch kalypso_full.sbatch <scenario>
# Default target is L40S, which is a paper cell and has enough nodes to run all
# four scenarios at once. For the A100-40GB cell, override the GPU flags:
#   sbatch --gres=gpu:a100:3 --constraint=a100-40g kalypso_full.sbatch <scenario>
#SBATCH -J kalypso-full
#SBATCH -p gpu-highvram
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:3
#SBATCH --constraint=l40s
#SBATCH -c 8
#SBATCH --mem=120g
#SBATCH -t 04:00:00
#SBATCH -o /project/pi_dagarwal_umass_edu/project_4/kalypso/logs/slurm-%x-%j.out
#SBATCH -e /project/pi_dagarwal_umass_edu/project_4/kalypso/logs/slurm-%x-%j.err
set -euo pipefail

root=/project/pi_dagarwal_umass_edu/project_4/kalypso
scenario="${1:?scenario name}"

echo "job $SLURM_JOB_ID scenario $scenario on $(hostname)"
nvidia-smi -L
source "$root/venv/bin/activate"
bash "$root/run_scenario.sh" "$scenario" 3
