#!/usr/bin/env bash
# Build the vLLM 0.29 Kalypso container (docker/kalypso.def) on an ARM node, for
# the GH200s in arm-gpu. SRC selects the source tree (default src/); SIF names
# the image.
#   SRC=$PWD/src_pr71 sbatch container_build.sbatch
#SBATCH -J kalypso-ctr-build
#SBATCH -p arm
#SBATCH --constraint=neoverse_v2
#SBATCH -c 8
#SBATCH --mem=48g
#SBATCH -t 02:00:00
#SBATCH -o /work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/kalypso_container/build-%j.out
set -euo pipefail

root=/project/pi_dagarwal_umass_edu/project_4/kalypso
dir=/work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/kalypso_container
src="${SRC:-$root/src}"
sif="${SIF:-$dir/kalypso_arm64.sif}"
# /tmp on the build nodes is too small for the image layers.
export APPTAINER_CACHEDIR="$dir/cache" APPTAINER_TMPDIR="$dir/tmp"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
echo "building $sif from $src on $(hostname)"
cd "$src"   # %files paths in kalypso.def are relative to the repo root
apptainer build --force "$sif" docker/kalypso.def
apptainer test "$sif"
echo BUILD OK
