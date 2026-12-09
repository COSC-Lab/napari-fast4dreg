#!/bin/bash -l
# Build both validation environments (v0.3 and the v0.2.7 baseline) as a job,
# so nothing heavy runs on the login node. Submit from the repository root:
#   sbatch --account=<your-credit-account> vsc/setup_envs.sbatch
# and chain the validation jobs on it, e.g.
#   sbatch --dependency=afterok:<jobid> --account=... vsc/validate_cpu.sbatch
#SBATCH --clusters=mindwell
#SBATCH --partition=interactive
#SBATCH --job-name=f4dreg_setup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
set -euo pipefail

REPO="${FAST4DREG_REPO:-$SLURM_SUBMIT_DIR}"
# micromamba is a shell function in interactive shells only; use the binary.
export MAMBA_EXE="${MAMBA_EXE:-$VSC_DATA/software/micromamba/bin/micromamba}"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$VSC_DATA/software/micromamba}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$VSC_SCRATCH_GPFS1/pip_cache}"

bash "$REPO/vsc/setup_env.sh"
bash "$REPO/vsc/setup_env_baseline.sh"
