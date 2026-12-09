#!/bin/bash -l
# Run the NEW round-trip tests against the OLD release (v0.2.7, CPU path).
# Failures here are expected: they document the bugs fixed in 0.3.
#
# Prerequisite: bash vsc/setup_env_baseline.sh
# Submit from the repository root:
#   sbatch --account=<your-credit-account> vsc/validate_baseline.sbatch
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --job-name=f4dreg_val_baseline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4000M
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
set -euo pipefail

REPO="${FAST4DREG_REPO:-$SLURM_SUBMIT_DIR}"
ENV_PREFIX="${FAST4DREG_BASELINE_ENV:-$VSC_DATA/envs/fast4dreg-v027}"
SRC="${FAST4DREG_BASELINE_SRC:-$VSC_SCRATCH_GPFS1/fast4dreg_v027_src}"
OUT="$VSC_SCRATCH_GPFS1/fast4dreg_validation/baseline_${SLURM_JOB_ID}"
mkdir -p "$OUT"

# Copy the current round-trip tests into the old source tree.
TESTS="$SRC/src/napari_fast4dreg/_tests"
cp "$REPO/src/napari_fast4dreg/_tests/"{test_roundtrip.py,synthetic.py,conftest.py} "$TESTS/"

export FAST4DREG_SUMMARY="$OUT/summary.json"
export MPLBACKEND=Agg
git -C "$SRC" log -1 --oneline | tee "$OUT/commit.txt"

cd "$OUT"   # the old release writes drift SVGs to the working directory
"$ENV_PREFIX/bin/python" -m pytest "$TESTS/test_roundtrip.py" \
    -v -rA --durations=20 \
    --basetemp="$OUT/pytest_tmp" \
    --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log" || true
echo "Baseline results in $OUT (failures are expected)"
