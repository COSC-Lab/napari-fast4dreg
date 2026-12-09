#!/bin/bash -l
# Synthetic round-trip validation on an NVIDIA GPU (Mindwell).
#
# Uses the free `interactive` partition (RTX 5000 Ada, max 8 cores, 16 h).
# For a B200 instead: --partition=gpu_b200 (billed) or
# --partition=dedicated_big_gpu_b200 --account=lp_big_mindwell_gpu_b200 (free,
# if your group has that association). Override on the command line, e.g.
#   sbatch --account=<your-credit-account> vsc/validate_gpu.sbatch
#SBATCH --clusters=mindwell
#SBATCH --partition=interactive
#SBATCH --job-name=f4dreg_val_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
set -euo pipefail

REPO="${FAST4DREG_REPO:-$SLURM_SUBMIT_DIR}"
ENV_PREFIX="${FAST4DREG_ENV:-$VSC_DATA/envs/fast4dreg-v03}"
OUT="$VSC_SCRATCH_GPFS1/fast4dreg_validation/gpu_${SLURM_JOB_ID}"
mkdir -p "$OUT"

nvidia-smi | tee "$OUT/nvidia-smi.txt"
export FAST4DREG_TEST_DEVICE=cuda
export FAST4DREG_SUMMARY="$OUT/summary.json"
export MPLBACKEND=Agg
git -C "$REPO" log -1 --oneline | tee "$OUT/commit.txt"

cd "$OUT"
set +e   # collect the pytest status instead of aborting
"$ENV_PREFIX/bin/python" -m pytest "$REPO/src/napari_fast4dreg/_tests" \
    --ignore="$REPO/src/napari_fast4dreg/_tests/test_widget.py" \
    -v -rA --durations=20 \
    --basetemp="$OUT/pytest_tmp" \
    --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
status=${PIPESTATUS[0]}
set -e
echo "Results in $OUT (pytest exit status $status)"
exit "$status"
