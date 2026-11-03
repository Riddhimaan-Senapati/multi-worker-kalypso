#!/usr/bin/env bash
# One Slurm job per FEVER scenario. Submit with: sbatch kalypso_cell.sbatch <scenario>
#SBATCH -J kalypso-smoke
#SBATCH -p gpu-highvram
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --constraint=a100-40g
#SBATCH -c 8
#SBATCH --mem=80g
#SBATCH -t 02:00:00
#SBATCH -o /project/pi_dagarwal_umass_edu/project_4/kalypso/logs/slurm-%x-%j.out
#SBATCH -e /project/pi_dagarwal_umass_edu/project_4/kalypso/logs/slurm-%x-%j.err
set -euo pipefail

root=/project/pi_dagarwal_umass_edu/project_4/kalypso
scenario="${1:?scenario name}"

echo "job $SLURM_JOB_ID scenario $scenario on $(hostname)"
nvidia-smi -L
source "$root/venv/bin/activate"
bash "$root/run_scenario.sh" "$scenario"
