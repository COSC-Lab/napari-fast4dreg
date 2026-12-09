# Validating napari-fast4dreg on the VSC (Mindwell)

The synthetic round-trip suite (`src/napari_fast4dreg/_tests/test_roundtrip.py`)
injects known translations and rotations into generated volumes, registers
them, and checks that the drift is recovered and undone. The unit tests in
`test_core.py` check the transform conventions against scipy, the tiled
resampler (seam test) and device selection, and `test_validation.py` checks
the user-facing error and warning messages. These scripts run all of them
(except the napari widget tests, which need Qt and run in CI) on the
cluster, so nothing heavy runs on a laptop.

All jobs write to `$VSC_SCRATCH_GPFS1/fast4dreg_validation/<kind>_<jobid>/`:
`pytest.log`, `junit.xml`, `summary.json` (recovered vs. true parameters,
correlations, confidences) and `commit.txt`.

## Everything as jobs (simplest)

```bash
cd /path/to/napari-fast4dreg          # this repository, e.g. under $VSC_DATA
S=$(sbatch --parsable --account=<acct> vsc/setup_envs.sbatch | cut -d';' -f1)
for j in cpu gpu baseline; do
    sbatch --dependency=afterok:$S --account=<acct> vsc/validate_$j.sbatch
done
```

`setup_envs.sbatch` builds both environments on the free `interactive`
partition (micromamba from `$VSC_DATA/software/micromamba`), and the three
validation jobs start once it succeeds.

## Out-of-memory check

`validate_memory.sbatch` registers two synthetic stacks inside a 4000 MiB
job: a wide one (3 × 6 × 16384 × 16384) and a deep one (3 × 256 × 2048 ×
2048, with a ZY rotation). Both are larger than the job's memory as float32.
It records the peak RSS and the recovered drift in
`memory_<jobid>/memory_summary.json`, and fails if the peak exceeds one
float32 volume or the drift is off by more than 2 px.

```bash
sbatch --dependency=afterok:$S --account=<acct> vsc/validate_memory.sbatch
```

## One-time setup by hand (on an interactive node)

```bash
srun --clusters=mindwell --partition=interactive --account=<your-credit-account> \
     --ntasks=1 --cpus-per-task=4 --time=01:00:00 --pty bash -l
cd /path/to/napari-fast4dreg          # this repository, on GPFS or $VSC_DATA
git checkout refactor/v0.3-torch-zarr3
bash vsc/setup_env.sh                 # env for the new code (CUDA torch)
bash vsc/setup_env_baseline.sh        # optional: v0.2.7 env for the baseline
```

## Runs

Submit from the repository root (`sam-balance` lists your accounts):

```bash
sbatch --account=<your-credit-account> vsc/validate_cpu.sbatch       # CPU, incl. slow tests
sbatch --account=<your-credit-account> vsc/validate_gpu.sbatch       # RTX 5000 Ada, incl. GPU tests
sbatch --account=<your-credit-account> vsc/validate_baseline.sbatch  # new tests vs v0.2.7
squeue -M mindwell -u $USER
```

The baseline job is expected to fail the sign, thin-stack, anisotropy,
sub-pixel and crop tests: that documents the bugs fixed in 0.3.

## What to look at

- `pytest.log`: pass/fail per test, plus the 20 slowest tests.
- `summary.json`: for every round-trip test the injected and recovered
  drift, the correlation of each frame with frame 0 before and after
  correction, and (for rotations) the estimate per plane. Use it to set
  `min_rotation_confidence` and the test tolerances if a test is marginal.

## Apple Silicon (MPS)

The cluster has no Macs. On an Apple Silicon machine run, once:

```bash
pip install -e ".[validation]"
FAST4DREG_TEST_DEVICE=mps pytest src/napari_fast4dreg/_tests -m "not slow" \
    --ignore=src/napari_fast4dreg/_tests/test_widget.py
```
