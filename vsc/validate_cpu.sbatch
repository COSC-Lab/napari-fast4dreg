#!/bin/bash -l
# Synthetic round-trip validation on CPU (Mindwell).
#
# Submit from the repository root:
#   sbatch --account=<your-credit-account> vsc/validate_cpu.sbatch
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --job-name=f4dreg_val_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4000M
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
set -euo pipefail

REPO="${FAST4DREG_REPO:-$SLURM_SUBMIT_DIR}"
ENV_PREFIX="${FAST4DREG_ENV:-$VSC_DATA/envs/fast4dreg-v03}"
OUT="$VSC_SCRATCH_GPFS1/fast4dreg_validation/cpu_${SLURM_JOB_ID}"
mkdir -p "$OUT"

export FAST4DREG_TEST_DEVICE=cpu
export FAST4DREG_SUMMARY="$OUT/summary.json"
export MPLBACKEND=Agg
git -C "$REPO" log -1 --oneline | tee "$OUT/commit.txt"

cd "$OUT"
set +e   # collect the pytest status instead of aborting   # keep any stray files out of the repository
"$ENV_PREFIX/bin/python" -m pytest "$REPO/src/napari_fast4dreg/_tests" \
    --ignore="$REPO/src/napari_fast4dreg/_tests/test_widget.py" \
    -m "not gpu" -v -rA --durations=20 \
    --basetemp="$OUT/pytest_tmp" \
    --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
status=${PIPESTATUS[0]}
set -e
echo "Results in $OUT (pytest exit status $status)"
exit "$status"
