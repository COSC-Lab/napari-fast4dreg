# napari-fast4dreg

[![License BSD-3](https://img.shields.io/pypi/l/napari-fast4dreg.svg?color=green)](https://github.com/Macl-I/napari-fast4dreg/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/napari-fast4dreg.svg?color=green)](https://pypi.org/project/napari-fast4dreg)
[![Python Version](https://img.shields.io/pypi/pyversions/napari-fast4dreg.svg?color=green)](https://python.org)
[![tests](https://github.com/Macl-I/napari-fast4dreg/workflows/tests/badge.svg)](https://github.com/Macl-I/napari-fast4dreg/actions)
[![codecov](https://codecov.io/gh/Macl-I/napari-fast4dreg/branch/main/graph/badge.svg)](https://codecov.io/gh/Macl-I/napari-fast4dreg)
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/napari-fast4dreg)](https://napari-hub.org/plugins/napari-fast4dreg)

Drift and rotation correction for 4D (and 2D+t) microscopy, built on torch, dask and zarr: GPU-accelerated on NVIDIA, AMD and Apple Silicon, out-of-memory by design.

This is a Python port of the original Fast4DReg Fiji Plugin, with added rotation correction, support for out-of-memory processing, and advanced registration options.

**Original paper:** [Fast4DReg: fast registration of 4D microscopy](https://journals.biologists.com/jcs/article/136/4/jcs260728/287682/Fast4DReg-fast-registration-of-4D-microscopy)

----------------------------------

## ⚠️ Disclaimer

**For versions > 0.1.0:** AI was used to implement features and improvements in this package. While all changes have been tested, not all features may perform exactly as expected. If you encounter any issues or unexpected behavior, please **immediately raise a GitHub PR** so problems can be fixed as soon as possible. Your feedback helps improve the reliability and quality of this package.

----------------------------------

## ✨ Features

- **Multi-dimensional registration**: XY and Z translation (sub-pixel) and rotation in the XY, ZX and ZY planes
- **Estimate once, resample once**: all corrections are combined into one rigid transform per timepoint and applied in a single interpolation pass (no repeated blurring, far less disk I/O)
- **Seam-free tiled resampling**: each output tile reads exactly the input region it needs, so large volumes are processed in bounded memory without chunk-border artefacts
- **Physical units**: voxel sizes are read from OME-TIFF, ImageJ TIFF and OME-Zarr metadata (or given explicitly), so rotations are correct for anisotropic data
- **Safe rotation**: ZX/ZY rotation is skipped for thin stacks, and implausible or low-confidence angles are rejected with a warning
- **GPU acceleration (torch)**: NVIDIA (CUDA) or AMD (ROCm) GPUs, then Apple Silicon (MPS) or Intel Arc (XPU), then CPU; pick a specific GPU from the widget's dropdown
- **OME-Zarr output**: zarr v3 / OME-Zarr 0.5 with sharding (few files, HPC friendly) and the transforms stored in the metadata
- **Multipage TIFF export** (optional): an ImageJ hyperstack with one page per plane and channel that opens directly in Fiji; written plane by plane, so it works for data larger than memory
- **Flexible projection methods**: Average, Max, Median, or Min projection
- **Reference modes**: Relative (frame-to-frame) or First Frame correction
- **Multi-channel support**: Use multiple reference channels with optional normalization
- **Progress tracking**: real-time progress and ETA, non-blocking napari UI
- **Flexible axis ordering**: any combination of C, T, Z, Y, X (ImageJ TZCYX, CTZYX, TZYX, ZYX, ...)

## Example Results

![3D_plane_registration](./media/3D_plane_registration_scalebar_time_stamped.gif)
![3D_MIP_registration](./media/3D_mip_registration_scalebar_time_stamped.gif)
![drift_results](./media/drift_analysis.png)


## Installation

> **Upgrading from 0.2?** Scripts written for 0.2 keep working unchanged. `register_image`, `register_image_from_file`, `fast4dreg` and `register` keep their 0.2 parameters, defaults, result keys and output file (one plain zarr v2 array in your axis order). The new features (OME-Zarr output, etc.) are in `correct_drift()`.
> **The environment does change:** 0.3 needs Python ≥ 3.11, zarr ≥ 3 and torch, and no longer uses scipy or scikit-image. The napari widget now writes OME-Zarr and has rotation correction off by default. See [CHANGELOG.md](CHANGELOG.md). To stay on 0.2, use `pip install "napari-fast4dreg<0.3"`.

### Quick Install (with pip)

You can install `napari-fast4dreg` via [pip]:

```bash
# full install
pip install napari-fast4dreg

# api-only access (i.e. HPC) 
pip install napari-fast4dreg[api-only]
```

### Recommended: Using Conda/Mamba

For the best experience and easier dependency management, we recommend using [Anaconda](https://www.anaconda.com/download) or [Miniforge/Mambaforge](https://github.com/conda-forge/miniforge):

1. **Install Conda/Mamba** (if not already installed):
   - Download and install [Miniforge](https://github.com/conda-forge/miniforge) (recommended, includes mamba)
   - Or download [Anaconda](https://www.anaconda.com/download) / [Miniconda](https://docs.conda.io/en/latest/miniconda.html)

2. **Create a new environment**:
   ```bash
   conda create -n napari-env python=3.12
   conda activate napari-env
   ```
   
   Or with mamba (faster):
   ```bash
   mamba create -n napari-env python=3.12
   mamba activate napari-env
   ```

3. **Install napari and the plugin**:
   ```bash
   pip install napari[all] napari-fast4dreg
   ```

4. **Launch napari**:
   ```bash
   napari
   ```

### From Source (for development)

```bash
git clone https://github.com/COSC-Lab/napari-fast4dreg.git
cd napari-fast4dreg
pip install -e .
```

### GPU acceleration (torch)

napari-fast4dreg requires Python ≥ 3.11 and uses [PyTorch](https://pytorch.org) for estimation and resampling. **Which GPU is used depends on the torch build you install**; `pip install napari-fast4dreg` pulls the default wheel for your platform:

| Hardware | How to install torch | Device |
|---|---|---|
| NVIDIA GPU | `pip install torch --index-url https://download.pytorch.org/whl/cu128` (or the CUDA version matching your driver) | `cuda:N` |
| AMD GPU (Linux) | `pip install torch --index-url https://download.pytorch.org/whl/rocm6.3` (see pytorch.org for the current ROCm version) | `cuda:N` |
| Apple Silicon | default wheel (`pip install torch`) | `mps` |
| Intel Arc | `pip install torch --index-url https://download.pytorch.org/whl/xpu` | `xpu:N` |
| no GPU | default wheel | `cpu` |

Install torch first, then `pip install napari-fast4dreg`.

Device selection (`device="auto"`): NVIDIA/AMD first (the GPU with the most free memory), then Apple MPS / Intel XPU, then CPU. Each device runs a quick self-test; operations a device lacks fall back to CPU (estimation) or to a portable kernel (resampling). Override with `device="cuda:1"` (API), the **Compute device** dropdown (widget), `set_device("cuda:1")` (default for later runs), or the `FAST4DREG_DEVICE` environment variable; they take precedence in that order.

```python
from napari_fast4dreg import list_devices, set_device
for d in list_devices():
    print(d.id, d.label)    # e.g. "cuda:0 GPU 0: NVIDIA RTX 5000 Ada (32 GB) [cuda:0]", ..., "cpu CPU (16 threads) [cpu]"
set_device("cuda:0")
```

## Usage 

**New to Fast4DReg?** Follow the step-by-step [TUTORIAL.md](TUTORIAL.md), with screenshots, on the example data in this repository.

### Quick Start

1. **Load your image**: Drag and drop your image (or use the test image from this repository) into napari. Don't worry about file size—napari uses dask internally to handle even the largest images.

2. **Open the plugin**: choose **Fast4DReg** in the napari **Plugins** menu.

3. **Configure settings**:

   - **Image Layer**: Select your image from the dropdown menu
   
   - **Reference Channel(s)**: Specify which channel(s) to use for drift detection
     - Single channel: `0` (first channel), `1` (second channel), etc.
     - Multiple channels: `0,3,5` or `0 3 5` (comma or space-separated, sums channels)
     - Example: For a nuclear signal in channel 1, enter `1`
   
   - **Balance brightness of reference channels**: Enable this when using multiple reference channels with different intensity ranges (each is scaled to 0–1 before summing)
   
   - **Projection for drift**: drift is measured on 2D projections of each 3D stack (top view for X/Y, side view for Z); this sets how the stack is flattened:
     - `Average` - mean intensity (default, robust)
     - `Max` - maximum intensity (sparse bright objects)
     - `Median` - median intensity (noisy data, slower)
     - `Min` - minimum intensity
   
   - **Axis order (T, C, Z, Y, X)**: one letter per image dimension, in napari's order (T = time, C = channel, Z = depth, Y/X = image plane):
     - `CTZYX` - Channels, Time, Z, Y, X (default, 5D)
     - `TZCYX` - ImageJ hyperstack order
     - `TZYX` - Time, Z, Y, X (4D, single channel)
     - `ZYX` - Z, Y, X (3D, single timepoint + channel)
     - `ZCYX` - Z, Channels, Y, X
     - `CYX` - Channels, Y, X (2D, single timepoint)
     - `TYX` - 2D time-lapse (no Z: Z drift correction and ZX/ZY rotation are skipped with a message)
     - Any other combination works! Missing dimensions (C, T, Z) are automatically added as singletons
   
   - **Compare each frame with**:
     - *Previous frame (drift adds up)* - frame-to-frame comparison, best when the sample changes over time (default; API: `reference_mode="relative"`)
     - *First frame* - every frame against frame 0, no accumulation; best when the sample looks the same throughout (API: `"first_frame"`)
   
   - **Voxel size: z-step, pixel y, pixel x**: physical size of one voxel, same unit for all three (e.g. µm), e.g. `2, 0.5, 0.5`; prefilled from the layer scale. Only needed for tilt (ZX/ZY) rotation when the z-step differs from the pixel size.

   - **Output Directory**: Specify where to save results and temporary files
   
   - **Align channels instead of timepoints**: for channels that are offset from each other (e.g. two cameras): the channels are aligned to the reference channel instead of the timepoints to each other
   
   - **Corrections**: Select which corrections to apply:
     - ☑ **XY Drift Correction** - Lateral drift
     - ☑ **Z Drift Correction** - Axial drift  
     - ☐ **Rotation Correction** - off by default; tick the planes to correct: *XY* (turning in the image plane), *ZX* / *ZY* (tilt). Tilt is skipped for stacks with fewer z-slices than *Min z-slices for tilt* (default 16), and angles above *Max rotation between frames* are rejected
     - ☐ **Crop Output** - cut away the empty borders the correction shifts in
     - ☑ **Export drift table and plot** - save the drift per frame (CSV), transforms (JSON) and a plot (PNG)
     - ☐ **Also save as multipage TIFF (Fiji)** - also save the result as `<layer>_registered.tif`, an ImageJ hyperstack that opens directly in Fiji

   - **Compute device (GPU / CPU)**: *Auto* or a specific GPU/CPU (use *Refresh devices* after plugging in an eGPU)

   - **Processing**: *In tiles* (default; fastest, works for data larger than memory), *Whole 3D stacks*, or *Auto* (whole stacks if they fit in memory)

   Hover over any entry for an explanation.

4. **Check the status line**: before you run, it already tells you what is wrong or will be skipped for the selected layer, e.g. *"Cannot run: Invalid axis order 'TZYX' for this image: the image has 3 dimensions…"* or *"Note: Z drift correction skipped: the data has no Z axis (axis order 'TYX')…"*. Hover over it for the full text.

5. **Run**: Click the "Run Registration" button and monitor progress with real-time ETA. Problems found while running (e.g. implausible rotation estimates) pop up as napari notifications and are printed to the console.

6. **Results**: The registered image will be automatically added to the napari viewer and saved to your output directory

### Advanced Features

#### Multi-Channel Reference

Use multiple channels for more robust drift detection:
- Enter channels as comma-separated values: `0,2,4`
- Enable "Balance brightness of reference channels" if channels have greatly different brightness ranges.
- The plugin will sum (or normalize+sum) the specified channels before drift detection

#### Progress Tracking

The plugin provides detailed progress updates:
- **Live progress**: per-pass progress (reading, estimation, resampling)
- **Real-time ETA**: Estimated time remaining
- **Completion report**: Total processing time displayed when finished
- **Non-blocking UI**: Continue using napari while processing runs in the background

#### Projection Methods

Different projection types are optimized for different data:
- **Average**: Best for uniform samples, reduces noise
- **Max**: Highlights bright features, good for sparse structures
- **Median**: Robust to outliers, good for noisy data
- **Min**: Highlights dark features, i.e. brightfield

#### Reference Modes

- **Relative** (default): Compares consecutive frames (t → t+1 → t+2...). Best for continuous drift.
- **First Frame**: Compares all frames to t=0. Best for periodic or intermittent drift.

### Programmatic API (No GUI)

Fast4DReg can be integrated into your workflows without the napari GUI using the programmatic API. There are two entry points with the same parameters:

| | `correct_drift()` (new in 0.3) | `register_image()` (0.2 API) |
|---|---|---|
| Output file | OME-Zarr 0.5 (TCZYX, voxel size in metadata) | one plain zarr v2 array in your axis order, as in 0.2 |
| `correct_rotation` default | `False` | `True` |
| Drift table and plot | written | not written (`export_data=True` to write them) |
| Result drift keys | always all five | only for the corrections that ran, as in 0.2 |

Both run the same 0.3 engine and accept every option, so `register_image(..., output_format="ome-zarr")` is the same as `correct_drift(..., correct_rotation=True)`. `register_image_from_file` / `correct_drift_from_file` load a file first; `fast4dreg` and `register` are aliases of `register_image`, as in 0.2.

```python
from napari_fast4dreg import correct_drift

# Load your image (CTZYX format)
import numpy as np
image = np.load("my_timelapse.npy")  # Shape: (C, T, Z, Y, X)

# Run registration
result = correct_drift(
    image,
    ref_channel=0,
    voxel_size=(2.0, 0.3, 0.3),   # z, y, x (e.g. micrometer)
    correct_xy=True,
    correct_z=True,
    correct_rotation=True,        # off by default in correct_drift
    output_dir="./results"
)

# Access results
registered = result['registered_image']
xy_drift = result['xy_drift']
z_drift = result['z_drift']
```

**Or load directly from file:**

```python
from napari_fast4dreg import correct_drift_from_file

result = correct_drift_from_file(
    "my_image.tif",
    axis_order="TZCYX",  # ImageJ format
    ref_channel=1,
    output_dir="./results"
)
```

**With progress tracking:**

```python
def show_progress(message):
    print(f"Progress: {message}")

result = correct_drift(
    image,
    ref_channel=0,
    progress_callback=show_progress,
    output_dir="./results"
)
```

**Advanced options:**

```python
result = correct_drift(
    image,
    ref_channel="0,3,5",  # Multi-channel reference
    normalize_channels=True,
    projection_type='max',
    reference_mode='first_frame',
    correct_rotation=True,
    rotation_planes=("xy",),  # only in-plane rotation
    max_rotation_deg=5.0,     # reject larger per-step angles
    device="cuda:1",          # or "auto", "mps", "cpu"
    keep_temp_files=True,     # Keep temporary files
    export_tiff=True,         # also write registered.tif (ImageJ hyperstack)
    return_drifts=True        # Include drift data in result
)
```

See `examples_api_usage.py` for more examples of programmatic usage.


## Output Files

Written to the output directory (`<name>` is `registered` for the API, `<layer>_registered` in the widget). This is the `correct_drift` / widget output; `register_image` (0.2 API) writes only `registered.zarr`, in the 0.2 layout (last item).

- **`<name>.zarr/`**: the registered image as OME-Zarr 0.5 (zarr v3), array `0`, axes **t, c, z, y, x** with the voxel size in the metadata
  - sharded by output tile (one whole volume, or chunk-wise tiles of ≤ 512 MiB as float32, flat for thin stacks), Blosc/zstd compressed; each tile is written once, as soon as it is resampled
  - open with `da.from_zarr("results/registered.zarr", component="0")`, napari-ome-zarr, or any OME-Zarr 0.5 reader
  - it is also returned as `result["registered_image"]`, a dask array in your input axis order
  - the drift matrices and run parameters are stored under the `fast4dreg` attribute
  - `output_format="legacy"` (the `register_image` default) writes the 0.2 layout instead: one plain zarr **v2** array in your input axis order, readable with zarr 2 and 3 (`zarr.open("results/registered.zarr")`); chunks are the output tiles, Blosc/lz4 compressed, axis names in the `_ARRAY_DIMENSIONS` attribute
- **`<name>_drifts.csv`**: per-frame corrections: `x-drift`, `y-drift`, `z-drift` (pixels), `rotation-xy`, `rotation-zx`, `rotation-zy` (degrees) and the confidence of each estimate
- **`<name>_transforms.json`**: one 4×4 drift matrix per frame (physical units, zyx order; `registered(p) = raw_t(A_t @ p)`)
- **`<name>_drift_analysis.png`**: 4-panel plot of all corrections
- **`<name>.tif`** (with `export_tiff=True`, widget: *Also save as multipage TIFF*): the registered image as a multipage ImageJ hyperstack in **TZCYX** order, one page per z-plane and channel, with the voxel size as ImageJ calibration. It opens directly in Fiji/ImageJ. It is written from the zarr output one z-slab at a time, so it works for data larger than memory. It is uncompressed, so it needs as much disk space as the raw image. Files over 4 GB use ImageJ's large-file layout, which Fiji, tifffile and napari read. ImageJ only stores uint8, uint16, int16 and float32; other types are saved as float32, with a note.
- **`<name>_tmp/`**: staged input and projections while running; removed at the end unless `keep_temp_files=True`

## Performance Tips

- **Disk**: the input is staged once and the output written once; use a fast local or parallel filesystem (SSD/NVMe, or GPFS scratch on HPC) for the output directory.
- **Memory** (`memory_mode`, widget: *Processing*): processing is chunk-wise by default. The input is read in blocks of about `max_tile_mb` (default 512 MiB, lowered automatically, down to 32 MiB, when the free memory cannot hold two such tasks at once), projections are built block by block, and each output tile is written as soon as it is done. No step holds a whole volume or a whole plane, so stacks larger than RAM work, deep or wide, at roughly `workers × ~6 × max_tile_mb` plus about 1.5 GiB. It is also the fastest mode: tiles keep all cores busy even with few timepoints (on a 16-core node, 3–7× faster than whole volumes for stacks of 3 × 4–6 GiB, equal for small stacks). `memory_mode="whole"` processes one whole volume per task; `"auto"` uses whole volumes when they fit in the free memory and restarts chunk-wise after an out-of-memory error. The mode used is in the status line and in `result["memory_mode"]`.
- **Large planes**: when a projection is bigger than one tile, drift is measured coarse to fine (a ≤ 2048 px preview, then a few full-resolution patches), so it is never loaded whole.
- **Input chunks**: uncompressed TIFF and `.npy` are memory-mapped, so any region is read directly. Other inputs are read in their own chunks; if those are very large (e.g. one 16k × 16k compressed TIFF page), each is read whole once and a warning says so.
- **Multi-channel reference**: Enable normalization when channels have vastly different intensities
- **Projection method**: Try Max projection for sparse/bright features, Median for noisy data
- **Reference mode**: Use "First Frame" if drift is periodic or intermittent
- **Rotation**: only enable it when the sample actually rotates; give the voxel size for anisotropic data.
- **Temporary files**: about 1× the input size (compressed) in `<name>_tmp/`

## Messages and Troubleshooting

Fast4DReg checks your settings against the data **before** reading it and tells you what to change. The same checks run in the widget and the API.

**Errors**: the run does not start (the widget shows an error notification; the API raises `ValueError` / `FileNotFoundError`):

| Message starts with | Cause and fix |
|---|---|
| `Invalid axis order 'TZYX' for this image: the image has 3 dimensions…` | One letter per dimension. The message lists suitable orders for the number of dimensions. |
| `Invalid axis order 'TZDC': unknown letter(s) D` / `…appears more than once` / `…has no X` | Use only C, T, Z, Y, X, each once; Y and X are required. |
| `Reference channel(s) [2] do not exist…` | Valid channels are listed. With a single channel and no `C` in the axis order, the hint says you may have to add C. |
| `Rotation correction is switched on, but no rotation plane is selected` | Tick XY, ZX or ZY (or pass `rotation_planes=`), or switch rotation off. |
| `Voxel size must be three positive numbers in z, y, x order` | e.g. `2.0, 0.5, 0.5`. |
| `Device 'cuda' is not available on this computer…` | Lists the available devices and how to install a GPU build of PyTorch; use `auto`. |
| `The output folder … is not writable` / `…is a file, not a folder` | Choose another output directory. |
| `The image is boolean (a mask)` / `Unsupported pixel type` | Register an intensity image (integer or float). |
| `Layer '…' is an RGB image` | Split the RGB layer into channels first. |
| `No output region is valid for every frame…` | Cropping is impossible because the drift is larger than the image; run without *Crop Output* and inspect the drift table. |

**Warnings**: the run continues, but something you asked for is skipped or changed. They appear in the widget status line and as notifications, are sent to `progress_callback` as `"Warning: …"`, are raised as `Fast4DRegWarning`, and are listed in `result["notes"]`:

- **Z drift correction skipped**: the data has no Z axis (e.g. axis order `TYX`) or only one plane.
- **ZX/ZY rotation skipped**: no Z axis, or fewer z-planes than `min_axial_planes` (default 16). Rotating a thin stack in ZX/ZY pushes the data out of the volume, so it is never attempted.
- **No voxel size given**: ZX/ZY rotation assumes cubic voxels.
- **Single timepoint**: nothing to align; check that the time axis is not labelled Z or C.
- **Reference channel empty or uniform in some frames**: their drift cannot be measured and is treated as 0; check `ref_channel` and the axis order.
- **Rotation estimates rejected**: angles above `max_rotation_deg` per frame or with low confidence are set to 0. This usually means the sample does not rotate.
- **No correction enabled** or **Normalize channels with one reference channel**: the setting has no effect.

To turn warnings into errors in a script, use `warnings.simplefilter("error", napari_fast4dreg.Fast4DRegWarning)`.

## Recent Updates

### 0.3.0

The full changelog is in [CHANGELOG.md](CHANGELOG.md).

**Scripts written for 0.2 keep working.** `register_image`, `register_image_from_file`, `fast4dreg` and `register` keep the 0.2 behaviour, enforced by tests:
- the same parameters, in the same order, with the same defaults (including `correct_rotation=True`);
- the same result keys;
- the same output file: `registered.zarr`, one plain zarr v2 array in your axis order.

The new defaults (OME-Zarr output, rotation off, drift table and plot) are in the new `correct_drift()`.

What changes for everyone (environment, not code):
- **Python ≥ 3.11** (was ≥ 3.8)
- **zarr ≥ 3** and **torch** are required (see the table below)
- Temporary files live in `<name>_tmp/` instead of `tmp_data_1.zarr` / `tmp_data_2.zarr` (only visible with `keep_temp_files=True`)
- Results can differ from 0.2 by sub-pixel amounts (new resampling engine), and more where the 0.2 bugs listed under *Fixes* applied
- **Widget:** writes OME-Zarr (`<layer>_registered.zarr`, array `0`, TCZYX), and *Correct rotation* is off by default

Dependencies:

| | 0.2 | 0.3 |
|---|---|---|
| Added | | `torch>=2.3`, `tifffile>=2025.1.10` |
| Raised minimum | `numpy`, `zarr`, `dask` (any version) | `numpy>=1.25`, `zarr>=3.0.8`, `dask[array]>=2025.1.0` |
| Removed | `scikit-image`, `scipy`, `tqdm` (and the optional `pyclesperanto`) | |
| Kept | `pandas`, `matplotlib` | `pandas`, `matplotlib` |

On a GPU machine, install the torch build that matches your driver first (see *GPU acceleration*).

Speed and memory, compared with 0.2. Measured on a VSC Mindwell CPU node (16 cores, 64 GB RAM), best of 2 runs, XY + Z drift, and XY/ZY rotation for *deep*. 0.3 ran chunk-wise with `max_tile_mb=64`:

| Dataset (T × Z × Y × X) | 0.2 time / peak RAM | 0.3 time / peak RAM |
|---|---|---|
| organoid example | 2.7 s / 1.8 GiB | 2.1 s / 1.8 GiB |
| 20 × 64 × 1024 × 1024 | 12.7 s / 7.7 GiB | 10.6 s / 7.7 GiB |
| deep: 3 × 256 × 2048 × 2048, with rotation | 194 s / 13.2 GiB | 40 s / 7.9 GiB (**4.9× faster**) |
| wide: 3 × 6 × 16384 × 16384 | 280 s / 19.5 GiB | 41 s / 6.2 GiB (**6.8× faster**) |

Because processing is chunk-wise, 0.3 also completed *deep* and *wide* inside a 4 GB Slurm memory limit, smaller than one float32 volume (peak 3.0–3.5 GiB).

Also unchanged: the `_fast4Dreg_functions` helpers (including `translate_z_stack`), `set_gpu_acceleration` and `get_gpu_info`. All new parameters are optional keywords.

Fixes:
- Rotation in ZX/ZY was measured on a patch no wider than the number of z-planes, producing random angles (e.g. −161°) on thin stacks and emptying timepoints. It is now measured on the whole projection in physical units, skipped for thin stacks, and implausible angles are rejected.
- ZY rotation was applied in the wrong direction (CPU path); XY/Z drift and XY rotation were applied in the wrong direction on the pyclesperanto GPU path.
- Crop swapped the X and Y limits (wrong for non-square images).
- The returned `registered_image` pointed at deleted temporary files.
- Drift plots were written to the current working directory; X/Y plot labels were swapped.

New:
- `correct_drift()` / `correct_drift_from_file()`: the 0.3 entry points. They write OME-Zarr 0.5, have rotation off, and export the drift table and plot. `output_format=` chooses between OME-Zarr and the 0.2 layout in either API
- One transform per timepoint, single resampling pass, seam-free tiling, sub-pixel translation
- Out-of-memory processing: fully chunk-wise by default, with bounded memory for deep and wide stacks and all cores busy (`max_tile_mb`, `tile_shape`); whole volumes optional (`memory_mode="whole"` / `"auto"`)
- torch backend for NVIDIA/AMD/Apple/Intel GPUs with device dropdown; `list_devices()`, `set_device()`
- Voxel size from file metadata, `voxel_size=` parameter
- Multipage ImageJ TIFF export (`export_tiff=True`; widget checkbox *Also save as multipage TIFF (Fiji)*), written plane by plane for data larger than memory
- Step-by-step [TUTORIAL.md](TUTORIAL.md) with screenshots
- Synthetic round-trip test suite and VSC (Slurm) validation scripts in `vsc/`
- Clear error and warning messages (see *Messages and Troubleshooting*): settings are checked before any data is read, skipped corrections (e.g. Z correction without a Z axis) are reported instead of silently ignored, and the widget shows problems in its status line before you run

### Enhanced Features (2024-2026)

- ✨ **Programmatic API**: Complete API for workflow integration without napari GUI
  - `register_image()` function for direct Python access
  - `register_image_from_file()` for loading and registering in one step
  - Progress callbacks, drift data export, and full parameter control
  - See `API_REFERENCE.md` and `examples_api_usage.py` for details
- ✨ **Zarr-based storage**: Replaced NPY stacks and TIFF output with Zarr for better performance
  - Optimized chunking (1, 1, Z, Y, X) for multi-channel images
  - Built-in compression reduces storage by 2-3×
  - Faster random access for individual channels/timepoints
  - Final output saved as `registered.zarr` instead of TIFF
- ✨ **Multi-channel reference support**: Use multiple channels (e.g., `0,3,5`) with optional normalization
- ✨ **Flexible projection methods**: Choose between Average, Max, Median, or Min projection
- ✨ **Reference mode options**: Select Relative (frame-to-frame) or First Frame correction
- ✨ **Fine-grained progress tracking**: 23 detailed steps with real-time ETA and completion time
- ✨ **Thread-based execution**: Non-blocking UI allows continued napari interaction during processing
- ✨ **Enhanced UI**: Single unified widget with all controls in one place
- ✨ **Improved compatibility**: npe2-compatible plugin architecture

## Roadmap / Future Enhancements

- [x] ~~Implement Zarr storage as alternative to NPY stacks~~ ✅ (Completed 2026)
- [ ] ~~Test alternative affine transform functions (SimpleITK, OpenCV)~~ (Postponed: bottleneck is read-write speed, not transform functions)
- [x] ~~Add CUDA support for GPU acceleration~~ ✅ (torch backend, 0.3.0)
- [ ] Add drift prediction/interpolation for missing frames

## Contributing

Contributions are very welcome! Please feel free to:
- Submit bug reports and feature requests via [GitHub Issues](https://github.com/COSC-Lab/napari-fast4dreg/issues)
- Submit pull requests with enhancements
- Contact: marcel.issler@kuleuven.be

## Credit 
This [napari] plugin was generated with [Cookiecutter] using [@napari]'s [cookiecutter-napari-plugin] template.

## License

Distributed under the terms of the [BSD-3] license,
"napari-fast4dreg" is free and open source software

## Issues

If you encounter any problems, please [file an issue] along with a detailed description.

[napari]: https://github.com/napari/napari
[Cookiecutter]: https://github.com/audreyr/cookiecutter
[@napari]: https://github.com/napari
[MIT]: http://opensource.org/licenses/MIT
[BSD-3]: http://opensource.org/licenses/BSD-3-Clause
[GNU GPL v3.0]: http://www.gnu.org/licenses/gpl-3.0.txt
[GNU LGPL v3.0]: http://www.gnu.org/licenses/lgpl-3.0.txt
[Apache Software License 2.0]: http://www.apache.org/licenses/LICENSE-2.0
[Mozilla Public License 2.0]: https://www.mozilla.org/media/MPL/2.0/index.txt
[cookiecutter-napari-plugin]: https://github.com/napari/cookiecutter-napari-plugin

[napari]: https://github.com/napari/napari
[tox]: https://tox.readthedocs.io/en/latest/
[pip]: https://pypi.org/project/pip/
[PyPI]: https://pypi.org/
