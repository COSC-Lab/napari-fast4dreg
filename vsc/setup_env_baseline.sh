#!/bin/bash -l
# Create a v0.2.7 environment to run the new round-trip tests against the old
# code (documents which tests the old release fails).
#
# Run once from the repository root (same interactive node as setup_env.sh):
#   bash vsc/setup_env_baseline.sh
#
# Variables (optional):
#   FAST4DREG_BASELINE_ENV   env prefix  (default $VSC_DATA/envs/fast4dreg-v027)
#   FAST4DREG_BASELINE_SRC   worktree    (default $VSC_SCRATCH_GPFS1/fast4dreg_v027_src)
#   BASELINE_REF             git ref     (default v0.2.7)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PREFIX="${FAST4DREG_BASELINE_ENV:-$VSC_DATA/envs/fast4dreg-v027}"
SRC="${FAST4DREG_BASELINE_SRC:-$VSC_SCRATCH_GPFS1/fast4dreg_v027_src}"
REF="${BASELINE_REF:-v0.2.7}"

git -C "$REPO" fetch --tags --quiet || true
if [[ ! -d "$SRC" ]]; then
    git -C "$REPO" worktree add --detach "$SRC" "$REF"
fi

"$MAMBA_EXE" create -y -p "$ENV_PREFIX" -c conda-forge python=3.11 pip
"$ENV_PREFIX/bin/python" -m pip install --upgrade pip
# Old release: zarr 2, scipy/scikit-image backend, no pyclesperanto (CPU path).
"$ENV_PREFIX/bin/python" -m pip install "zarr<3" tifffile pytest scipy
"$ENV_PREFIX/bin/python" -m pip install -e "$SRC"
echo "Baseline environment ready: $ENV_PREFIX (source: $SRC @ $REF)"
