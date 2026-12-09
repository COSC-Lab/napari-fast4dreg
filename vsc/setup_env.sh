#!/bin/bash -l
# Create the validation environment for napari-fast4dreg >= 0.3 on the VSC.
#
# Run once, from the repository root, on an interactive node (installs are
# heavier than a login node should carry):
#   srun --clusters=mindwell --partition=interactive --account=<acct> \
#        --ntasks=1 --cpus-per-task=4 --time=01:00:00 --pty bash -l
#   bash vsc/setup_env.sh
#
# Variables (optional):
#   FAST4DREG_ENV   env prefix     (default $VSC_DATA/envs/fast4dreg-v03)
#   TORCH_INDEX     torch wheels   (default CUDA 12.8 build; needed for B200,
#                                   also fine for RTX 5000 Ada and on CPU)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PREFIX="${FAST4DREG_ENV:-$VSC_DATA/envs/fast4dreg-v03}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"

if [[ -z "${MAMBA_EXE:-}" ]]; then
    echo "MAMBA_EXE is not set; load micromamba first (see vsc-remote-dev notes)." >&2
    exit 1
fi

"$MAMBA_EXE" create -y -p "$ENV_PREFIX" -c conda-forge python=3.12 pip
"$ENV_PREFIX/bin/python" -m pip install --upgrade pip
"$ENV_PREFIX/bin/python" -m pip install --index-url "$TORCH_INDEX" torch
"$ENV_PREFIX/bin/python" -m pip install -e "$REPO[validation]"

"$ENV_PREFIX/bin/python" - <<'PY'
import torch, zarr, dask
import napari_fast4dreg as f
print("napari-fast4dreg", f.__version__, "| torch", torch.__version__,
      "| zarr", zarr.__version__, "| dask", dask.__version__)
print("CUDA available:", torch.cuda.is_available())
for d in f.list_devices():
    print("  device:", d.label)
PY
echo "Environment ready: $ENV_PREFIX"
