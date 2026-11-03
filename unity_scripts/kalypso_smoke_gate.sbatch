#!/usr/bin/env bash
# One L40S for the semantic-query smoke gate.
#SBATCH -J kalypso-smoke-gate
#SBATCH -p gpu-highvram
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --constraint=l40s
#SBATCH -c 8
#SBATCH --mem=64g
#SBATCH -t 01:00:00
#SBATCH -o /project/pi_dagarwal_umass_edu/project_4/kalypso/logs/slurm-smoke-%j.out
#SBATCH -e /project/pi_dagarwal_umass_edu/project_4/kalypso/logs/slurm-smoke-%j.err
set -euo pipefail

root=/project/pi_dagarwal_umass_edu/project_4/kalypso
echo "smoke gate on $(hostname) job $SLURM_JOB_ID"
nvidia-smi -L
source "$root/venv/bin/activate"
SMOKE=1 bash "$root/run_scenario.sh" baseline 1
