#!/bin/bash -l
# Speed comparison: the current checkout against an older commit, same node.
#
# Needs the old version as a separate copy, e.g.
#   mkdir ../napari-fast4dreg-old && git archive 80d2878 | tar -x -C ../napari-fast4dreg-old
#   echo 80d2878 > ../napari-fast4dreg-old/COMMIT
#   sbatch --account=<acct> --export=ALL,OLD_REPO=$PWD/../napari-fast4dreg-old \
#       vsc/benchmark.sbatch
# GPU: add --partition=interactive --gpus-per-node=1 --cpus-per-task=8
#      --export=ALL,OLD_REPO=...,FAST4DREG_TEST_DEVICE=cuda
# Memory is generous on purpose: the old version holds whole volumes.
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --job-name=f4dreg_bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4000M
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
set -euo pipefail

REPO="${FAST4DREG_REPO:-$SLURM_SUBMIT_DIR}"
OLD_REPO="${OLD_REPO:?set OLD_REPO to the older checkout}"
ENV_PREFIX="${FAST4DREG_ENV:-$VSC_DATA/envs/fast4dreg-v03}"
DATA="${BENCH_DATA:-$VSC_SCRATCH_GPFS1/fast4dreg_validation/bench_data}"
DEVICE="${FAST4DREG_TEST_DEVICE:-cpu}"
export MPLBACKEND=Agg
echo "new: $(git -C "$REPO" log -1 --oneline)"
echo "old: $(cat "$OLD_REPO/COMMIT" 2>/dev/null || git -C "$OLD_REPO" log -1 --oneline)"
# Optional third version, e.g. the chunk-wise-only commit: MID_REPO=/path, MID_LABEL=chunked
EXTRA=()
if [ -n "${MID_REPO:-}" ]; then
    EXTRA=(--repo "${MID_LABEL:-mid}=$MID_REPO")
    echo "${MID_LABEL:-mid}: $(cat "$MID_REPO/COMMIT" 2>/dev/null || echo "$MID_REPO")"
fi
[ "$DEVICE" = cpu ] || nvidia-smi -L

PY="$ENV_PREFIX/bin/python"
"$PY" "$REPO/vsc/benchmark.py" gen --data "$DATA" --cases ${BENCH_CASES:-mid deep wide}
"$PY" "$REPO/vsc/benchmark.py" all --data "$DATA" --device "$DEVICE" \
    --repo "old=$OLD_REPO" "${EXTRA[@]}" --repo "new=$REPO" \
    --cases ${BENCH_CASES:-organoid mid deep wide} --reps "${BENCH_REPS:-2}"
echo "Results in $DATA/benchmark_$DEVICE.json"
