#!/bin/bash -l
# Out-of-memory validation: register stacks larger than the job's memory.
#
# The job gets 4000 MiB in total, less than one float32 volume of either
# synthetic case (wide: 6 GiB, deep: 4 GiB). It passes if both registrations
# finish inside that limit, peak RSS stays below one float32 volume, and the
# injected drift is recovered. Needs ~40 GiB of scratch while running.
#
# Submit from the repository root:
#   sbatch --account=<your-credit-account> vsc/validate_memory.sbatch
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --job-name=f4dreg_val_mem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=500M
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
set -euo pipefail

REPO="${FAST4DREG_REPO:-$SLURM_SUBMIT_DIR}"
ENV_PREFIX="${FAST4DREG_ENV:-$VSC_DATA/envs/fast4dreg-v03}"
OUT="$VSC_SCRATCH_GPFS1/fast4dreg_validation/memory_${SLURM_JOB_ID}"
mkdir -p "$OUT"
export MPLBACKEND=Agg
export FAST4DREG_TEST_DEVICE="${FAST4DREG_TEST_DEVICE:-cpu}"
git -C "$REPO" log -1 --oneline | tee "$OUT/commit.txt"

cd "$OUT"
set +e
"$ENV_PREFIX/bin/python" "$REPO/vsc/memory_check.py" all --out "$OUT" 2>&1 | tee "$OUT/memory.log"
status=${PIPESTATUS[0]}
set -e
# keep the summary, drop the large synthetic data
rm -rf "$OUT"/*_input.zarr "$OUT"/*_out/*.zarr "$OUT"/*_out/*_tmp
echo "Results in $OUT/memory_summary.json (exit status $status)"
exit "$status"
