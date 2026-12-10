# Fast4DReg API Quick Reference

## Installation

### Full Installation (with napari GUI plugin)

```bash
pip install napari-fast4dreg
```

### API-Only Installation (lightweight, no GUI dependencies)

```bash
pip install napari-fast4dreg[api-only]
```

Use the API-only installation if you only need programmatic access and want to avoid installing napari and its dependencies.

## Three Ways to Use Fast4DReg

### 1. napari GUI (Interactive)

```python
import napari
viewer = napari.Viewer()
# Load image in viewer, then choose Fast4DReg in the Plugins menu
# (step-by-step walkthrough with screenshots: TUTORIAL.md)
```

### 2. Programmatic API (In Your Script)

There are two functions with the same parameters; only some defaults differ:

| | `correct_drift()` (new in 0.3) | `register_image()` (0.2 API, unchanged) |
|---|---|---|
| Output file | OME-Zarr 0.5, TCZYX, array `0` | one plain zarr v2 array in your axis order (0.2 layout) |
| `correct_rotation` | `False` | `True` |
| `export_data` (CSV, JSON, plot) | `True` | `False` |
| Drift keys in the result | all five | only for the corrections that ran |

`register_image` keeps the 0.2 behaviour, enforced by tests, so scripts written for 0.2 run unchanged:
- the same parameters, in the same order, with the same defaults;
- the same result keys;
- the same output file;
- `crop_output` only crops when both `correct_xy` and `correct_z` are on.

Both accept every option below. `register_image_from_file` / `correct_drift_from_file` load a file first. `fast4dreg` and `register` are aliases of `register_image`. The examples below use `register_image`; replace it with `correct_drift` to get the 0.3 defaults.

```python
from napari_fast4dreg import register_image

# With numpy/dask array - CTZYX format
result = register_image(
    image,  
    axis_order="CTZYX",
    ref_channel=0,
    output_dir="./results"
)

# Or TZYX format (4D, single channel)
result = register_image(
    image,  
    axis_order="TZYX",
    ref_channel=0,
    output_dir="./results"
)

registered = result['registered_image']
xy_drift = result['xy_drift']
```

### 3. Load from File

```python
from napari_fast4dreg import register_image_from_file

# TIFF file (ImageJ format)
result = register_image_from_file(
    "my_image.tif",
    axis_order="TZCYX",  # ImageJ format
    ref_channel=1,
    output_dir="./results"
)

# NumPy binary file
result = register_image_from_file(
    "my_image.npy",
    axis_order="CZYX",
    ref_channel=0,
    output_dir="./results"
)

# Zarr file (chunked)
result = register_image_from_file(
    "my_image.zarr",
    axis_order="CTZYX",
    ref_channel=0,
    output_dir="./results"
)

# Output is always same shape as input shape
registered = result['registered_image']  
xy_drift = result['xy_drift']
```

## Common Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `image` | ndarray/dask | required | Image in specified axis order |
| `axis_order` | str | "CTZYX" | Axis order: CTZYX, TZCYX, TZYX, ZYX, CZYX, CYX, TYX, or YX. Missing axes auto-added |
| `ref_channel` | int/str/list/tuple | 0 | Reference channel(s): int (e.g., `0`), list (e.g., `[0,1,5]`), comma-separated string (e.g., `"0,1,5"`), space-separated (e.g., `"0 1 5"`) |
| `output_dir` | str/Path | "./fast4dreg_output" | Output directory |
| `correct_xy` | bool | True | Apply XY drift correction |
| `correct_z` | bool | True | Apply Z drift correction (skipped with a warning if the data has no Z axis or one plane) |
| `correct_rotation` | bool | False (`correct_drift`), True (`register_image`) | Correct rotation in `rotation_planes` (estimated sequentially: XY→ZX→ZY); error if no plane is given |
| `crop_output` | bool | False | Crop to the region valid in every frame (`register_image`: only with `correct_xy` and `correct_z`, as in 0.2) |
| `projection_type` | str | 'average' | 'average', 'max', 'median', 'min' |
| `reference_mode` | str | 'relative' | 'relative' or 'first_frame' |
| `normalize_channels` | bool | False | Normalize multi-channel reference |
| `progress_callback` | callable | None | Called with each status message; warnings start with `"Warning: "` |
| `return_drifts` | bool | True | Include drift data in result (`registered_image`, `output_path` and `notes` are always included) |
| `keep_temp_files` | bool | False | Keep `<output_name>_tmp/` |

Keyword-only (new in 0.3):

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `voxel_size` | (z, y, x) or "z,y,x" | None (isotropic 1) | Physical voxel size; needed for correct ZX/ZY rotation of anisotropic data. `register_image_from_file` reads it from OME/ImageJ TIFF and OME-Zarr metadata |
| `unit` | str | None | Unit of `voxel_size` for the OME-Zarr metadata, e.g. "micrometer" |
| `device` | str | "auto" | "auto", "cuda:N", "mps", "xpu:N", "cpu". "auto" uses `set_device()`'s choice, else `$FAST4DREG_DEVICE`, else the best device |
| `num_workers` | int | Slurm CPUs / all cores | Parallel dask workers (capped by available memory) |
| `rotation_planes` | tuple | ("xy", "zx", "zy") | Planes corrected when `correct_rotation=True` |
| `max_rotation_deg` | float | 10 | Reject (set to 0, warn) larger per-step angles |
| `min_axial_planes` | int | 16 | Skip ZX/ZY rotation for stacks with fewer z-planes |
| `min_rotation_confidence` | float | 3 | Reject rotation estimates with a weaker correlation peak (z-score; unrelated images score about 2, real rotations 4 and up) |
| `output_chunks` | (z, y, x) | (≤32, ≤256, ≤256) | Chunk shape inside the output shards |
| `tile_shape` | (z, y, x) | from `max_tile_mb` | Output tile = output shard (resampled and written in one go); multiple of `output_chunks` |
| `max_tile_mb` | float | None (512, auto-lowered) | Chunk-wise memory budget per block / tile: 512 MiB, lowered automatically (to ≥ 32 MiB) when the free memory cannot hold two such tasks at once; setting it selects chunk-wise; peak memory ≈ `num_workers × a few × max_tile_mb`, independent of the image size |
| `memory_mode` | str | `"chunked"` | `"chunked"`: tiles of `max_tile_mb`, fastest and lowest memory; `"whole"`: one whole volume per task; `"auto"`: whole volumes when one volume task fits in the free memory, else chunk-wise, with a chunk-wise restart after an out-of-memory error. Returned as `result["memory_mode"]` |
| `output_format` | str | `"ome-zarr"` (`correct_drift`), `"legacy"` (`register_image`) | `"ome-zarr"`: OME-Zarr 0.5 image (TCZYX, data at `<name>.zarr/0`); `"legacy"`: the 0.2 layout, one plain zarr **v2** array in the input's axis order (readable with zarr 2 and 3; axis names in the `_ARRAY_DIMENSIONS` attribute) |
| `output_name` | str | "registered" | Base name of the output files |
| `export_data` | bool | True (`correct_drift`), False (`register_image`) | Write drift CSV, transforms JSON and plot |
| `export_tiff` | bool | False | Also write `<name>.tif`: a multipage ImageJ hyperstack (TZCYX, one page per plane and channel, voxel size as calibration) that opens in Fiji. Written from the zarr output one z-slab at a time (works for data larger than memory). ImageJ stores uint8/uint16/int16/float32; other types are saved as float32, with a note |

## Return Value

Dictionary containing:
```python
{
    'registered_image': dask.array.Array,  # lazy, same axis order as the input
    'output_path': Path,             # <output_dir>/registered.zarr: OME-Zarr group (array "0",
                                     # TCZYX) or, with output_format="legacy", the 0.2 array
    # with return_drifts=True (register_image: drift keys only for the corrections that ran):
    'xy_drift': np.ndarray,          # (T, 2) [y, x] correction in pixels
    'z_drift': np.ndarray,           # (T, 2) [z, 0] correction in pixels
    'rotation_xy': np.ndarray,       # (T,) correction angles, degrees
    'rotation_zx': np.ndarray,       # (T,)
    'rotation_zy': np.ndarray,       # (T,)
    'transforms': np.ndarray,        # (T, 4, 4) drift matrices, physical units, zyx
    'voxel_size': tuple,             # (z, y, x) used
    'confidence': dict,              # per-frame confidence of each estimate
    'crop_box': (lo, hi),            # output region in input voxels (zyx)
    'files': dict,                   # paths of the exported csv / transforms / plot / tiff
    'device': str,                   # device used
    'memory_mode': str,              # 'whole' or 'chunked': how it ran
    'elapsed_s': float,              # run time in seconds
    # always:
    'notes': list,                   # warnings issued during the run (see below)
}
```

Sign convention: the drift values are **corrections** (the negative of the measured drift), as in 0.2. The `transforms` are drift matrices: `registered(p) = raw_t(A_t @ p)`.

### Working with the Registered Image

The `registered_image` is a **dask array**, meaning it's lazy-loaded from Zarr storage:

```python
result = correct_drift(image, ...)
registered = result['registered_image']  # dask.array, not in RAM

# Convert to numpy if needed (loads into memory, make sure it fits)
registered_np = registered.compute()

# Or work with it directly for out-of-memory processing
mip_projection = registered.max(axis = 2).compute()

# Or save chunks back to disk
import dask.array as da
da.to_zarr(registered, "path/to/output.zarr")
```

## Supported Axis Orders

The `axis_order` parameter accepts flexible axis specifications:

| Order | Shape | Description |
|-------|-------|-------------|
| `CTZYX` | (C, T, Z, Y, X) | Standard 5D format |
| `TZYX` | (T, Z, Y, X) | 4D, single channel |
| `ZCYX` | (Z, C, Y, X) | 4D, single timepoint |
| `CZYX` | (C, Z, Y, X) | 4D, single timepoint |
| `ZYX` | (Z, Y, X) | 3D single timepoint + channel |
| `TYX` | (T, Y, X) | Time series 2D |
| `CYX` | (C, Y, X) | Multi-channel 2D image (included for pipeline savety) |
| `YX` | (Y, X) | Single 2D image (included for pipeline savety) | 

Missing dimensions are automatically inserted as singletons during processing and removed in the output.

## Examples

### Basic Usage

```python
from napari_fast4dreg import register_image
import numpy as np

image = np.load("my_image.npy")  # TZYX format (4D)
result = register_image(
    image, 
    axis_order="TZYX",
    ref_channel=0
)
registered = result['registered_image']
```

### With Different Axis Orders

```python
# ImageJ format (TZCYX)
result = register_image(
    image, 
    axis_order="TZCYX",
    ref_channel=0
)

# Simple 3D volume (ZYX)
result = register_image(
    image,
    axis_order="ZYX",
    ref_channel=0
)

# 2D time series (TYX)
result = register_image(
    image,
    axis_order="TYX",
    ref_channel=0
)
```

### With Progress Tracking

```python
def show_progress(msg):
    # warnings arrive here too, as "Warning: ..."
    print(f"[{datetime.now()}] {msg}")

result = register_image(
    image,
    ref_channel=0,
    progress_callback=show_progress
)
```

### Only XY Correction (Fast)

```python
result = register_image(
    image,
    ref_channel=0,
    correct_xy=True,
    correct_z=False,
    correct_rotation=False
)
```

### Multi-Channel Reference

```python
# Multiple ways to specify multiple reference channels:

# Option 1: List of integers
result = register_image(
    image,
    ref_channel=[0, 3, 5],  # List of channel indices
    normalize_channels=True,
    projection_type='max'
)

# Option 2: Tuple of integers
result = register_image(
    image,
    ref_channel=(0, 3, 5),  # Tuple - same as list
    normalize_channels=True,
    projection_type='max'
)

# Option 3: Comma-separated string
result = register_image(
    image,
    ref_channel="0,3,5",  # Comma-separated string
    normalize_channels=True,
    projection_type='max'
)

# Option 4: Space-separated string
result = register_image(
    image,
    ref_channel="0 3 5",  # Space-separated string
    normalize_channels=True,
    projection_type='max'
)
```

All formats above produce the same result: channels 0, 3, and 5 are summed together for drift detection.

### Integration into Workflow

```python
from napari_fast4dreg import register_image
import numpy as np

# Step 1: Your preprocessing
preprocessed = your_preprocessing_function(raw_data)

# Step 2: Registration
result = register_image(
    preprocessed,
    ref_channel=1,
    output_dir="./registration_output",
    return_drifts=True
)

# Step 3: Your postprocessing
final = your_postprocessing_function(result['registered_image'])

# Step 4: Analyze drift
xy_drift = result['xy_drift']
max_drift = np.sqrt(xy_drift[:, 0]**2 + xy_drift[:, 1]**2).max()
print(f"Maximum drift: {max_drift:.2f} pixels")
```

### From TIFF File (ImageJ Format)

```python
from napari_fast4dreg import register_image_from_file

# ImageJ format (TZCYX) - Output will be TZCYX
result = register_image_from_file(
    "timelapse.tif",
    axis_order="TZCYX",  # Time, Z, Channel, Y, X (default for TIFF)
    ref_channel=1,
    output_dir="./results"
)
registered = result['registered_image']  # Shape: (T, Z, C, Y, X)

# Single channel TIFF (TZYX) - Output will be TZYX  
result = register_image_from_file(
    "timelapse.tif",
    axis_order="TZYX",   # Time, Z, Y, X
    ref_channel=0,
    output_dir="./results"
)
registered = result['registered_image']  # Shape: (T, Z, Y, X)

# NumPy array file (.npy)
result = register_image_from_file(
    "image_stack.npy",
    axis_order="CZYX",   # Channels, Z, Y, X
    ref_channel="0,1",
    output_dir="./results"
)
registered = result['registered_image']  # Shape: (C, Z, Y, X)
```

### Batch Processing

```python
from napari_fast4dreg import register_image_from_file
from pathlib import Path

input_dir = Path("./raw_data")
output_dir = Path("./registered")

for tif_file in input_dir.glob("*.tif"):
    print(f"Processing {tif_file.name}...")
    
    result = register_image_from_file(
        tif_file,
        axis_order="TZCYX",
        ref_channel=0,
        output_dir=output_dir / tif_file.stem,
        progress_callback=lambda msg: print(f"  {msg}")
    )
    
    print(f"  Saved to: {result['output_path']}\n")
```

## Axis Order Formats

Fast4DReg processes images in **CTZYX** format internally, but input and output formats are flexible.

### Input/Output Axis Orders
- **register_image()**: Input in format X, output in format X (same as input)
- **register_image_from_file()**: Input in format X, output in format X (same as input file)

### Supported Formats
- `CTZYX` - Standard 5D (Channels, Time, Z, Y, X)
- `TZCYX` - ImageJ/Fiji format (Time, Z, Channels, Y, X) [DEFAULT for register_image_from_file]
- `TZYX` - Single channel time series (Time, Z, Y, X)
- `CZYX` - Multi-channel single timepoint (Channels, Z, Y, X)
- `ZYX` - Single timepoint single channel volume (Z, Y, X)
- `CYX` - Multi-channel 2D image (Channels, Y, X)
- `TYX` - 2D time series (Time, Y, X)
- `YX` - Single 2D image

Missing dimensions (C, T, Z) are automatically inserted as singletons during processing.

### Example: Axis Order Preservation

```python
from napari_fast4dreg import register_image, register_image_from_file
import numpy as np

# register_image preserves input format
image_tzyx = np.load("data.npy")  # Shape: (T, Z, Y, X)
result = register_image(image_tzyx, axis_order="TZYX")
output = result['registered_image']  # Still TZYX: (T, Z, Y, X)

# register_image_from_file preserves file format
# File is TZCYX, output is TZCYX
result = register_image_from_file("data.tif", axis_order="TZCYX")
output = result['registered_image']  # TZCYX: (T, Z, C, Y, X)

# Custom format also preserved
result = register_image_from_file("data.npy", axis_order="CZYX")
output = result['registered_image']  # CZYX: (C, Z, Y, X)
```

## Output Files

When registration completes, the output directory contains (`<name>` = `output_name`, default `registered`):
- `<name>.zarr/`: OME-Zarr 0.5 (zarr v3), image at array `0`, axes **t, c, z, y, x**, voxel size in the metadata, transforms under the `fast4dreg` attribute
- `<name>_drifts.csv`, `<name>_transforms.json`, `<name>_drift_analysis.png` (with `export_data=True`)
- `<name>_tmp/`: temporary stores (deleted unless `keep_temp_files=True`)

Load and work with the output:
```python
# From the result dictionary: same axis order as your input
result = register_image_from_file("data.tif", axis_order="TZCYX")
registered = result['registered_image']  # dask.array in TZCYX format

# Or load from disk (always TCZYX on disk)
import dask.array as da
registered = da.from_zarr("./results/registered.zarr", component="0")

# Process without loading everything into RAM
mip = registered.max(axis=2).compute()

# View in napari (napari accepts dask arrays directly)
import napari
viewer = napari.view_image(registered)
```

## Errors and Warnings

Settings are checked against the data before anything is read or written. The widget uses the same checks and messages.

### Errors (the run does not start)

`register_image` raises `ValueError` (or `FileNotFoundError` from `register_image_from_file`) with a message that says what to change:

| Cause | Example message |
|---|---|
| Axis order does not match the data | `Invalid axis order 'TZYX' for this image: the image has 3 dimensions (shape (4, 32, 32)) but the axis order has 4 letters. Give one letter per dimension, e.g. 'ZYX' (one volume) or 'TYX' (2D time-lapse).` |
| Bad axis letters, duplicates, no Y/X | `Invalid axis order 'TZDC': unknown letter(s) D. Use only C (channel), T (time), Z, Y and X…` |
| Reference channel does not exist | `Reference channel(s) [1] do not exist. The data has a single channel, so the only valid reference channel is 0. The axis order 'TZYX' has no C: if the image has several channels, add C at the right position.` |
| Rotation on, no plane | `Rotation correction is switched on, but no rotation plane is selected…` |
| Unknown option value | `Unknown projection type 'sum'. Use one of: average, max, median, min.` (same for `reference_mode`, `rotation_planes`) |
| Out-of-range numbers | `max_rotation_deg` (0–90], `min_axial_planes` ≥ 2, `num_workers` ≥ 1, `output_chunks` three positive ints |
| Voxel size | `Voxel size must be three positive numbers in z, y, x order, e.g. '2.0, 0.5, 0.5'…` |
| Device | `Device 'cuda' is not available on this computer. Available: cpu. The installed PyTorch is a CPU-only build; …` |
| Output folder | `The output folder '…' is not writable…` / `…is a file, not a folder` |
| Pixel type | `The image is boolean (a mask)…` / `Unsupported pixel type complex64…` |
| File | `Image file not found: '…'` / `Unsupported file format '.czi'…` |
| Crop impossible | `No output region is valid for every frame… Largest estimated drift (z, y, x): […] pixels…` |

### Warnings (the run continues)

When a requested correction is skipped or changed, Fast4DReg issues a `Fast4DRegWarning` (a `UserWarning`), sends the text to `progress_callback` prefixed with `"Warning: "`, and lists it in `result["notes"]`:

| Situation | What happens |
|---|---|
| `correct_z=True` but no Z axis / one plane | Z correction skipped: *"Z drift correction skipped: the data has no Z axis (axis order 'TYX'). If the image has z-planes, add Z to the axis order."* |
| ZX/ZY rotation without Z, or Z < `min_axial_planes` | Those planes are skipped (XY rotation still runs) |
| ZX/ZY rotation without `voxel_size` | Cubic voxels assumed |
| Single timepoint | Output is a copy; hint to check the T axis |
| Reference channel empty/uniform in some frames | Their drift is treated as 0 |
| Rotation estimate > `max_rotation_deg` or confidence < `min_rotation_confidence` | Set to 0 |
| No correction enabled; `normalize_channels` with one reference | Setting has no effect |
| GPU estimation fails mid-run | Continues on the CPU |

```python
import warnings
from napari_fast4dreg import Fast4DRegWarning, register_image

result = register_image(image, axis_order="TYX", correct_z=True)
for note in result["notes"]:
    print(note)

# or make them errors, e.g. in a batch pipeline:
with warnings.catch_warnings():
    warnings.simplefilter("error", Fast4DRegWarning)
    register_image(image, axis_order="TZYX")
```

## Tips

1. **Large datasets**: processing is chunk-wise (blocks/tiles of `max_tile_mb`), so data larger than RAM works; pass dask arrays or file paths (TIFF/npy are memory-mapped, zarr read by chunk) instead of loading into RAM
2. **Speed**: Disable rotation correction if not needed
3. **Accuracy**: Use max projection for sparse bright features
4. **Multi-channel**: Enable normalization if intensities differ greatly
5. **Storage**: Clean up temp files with `keep_temp_files=False` (default)
6. **Rotation**: Rotations are estimated sequentially (XY, then ZX, then ZY on data with the earlier angles undone), combined with the translation and applied in one resampling pass
7. **GPU Acceleration**: torch; NVIDIA/AMD first, then Apple MPS / Intel XPU, then CPU
8. **Thin stacks**: ZX/ZY rotation needs depth; it is skipped below `min_axial_planes` z-planes

## GPU Acceleration

Estimation (FFT phase correlation) and resampling run in [PyTorch](https://pytorch.org). The GPU backend comes from the torch wheel you install (see the README install table): CUDA (NVIDIA), ROCm (AMD, Linux), MPS (Apple Silicon), XPU (Intel Arc).

```python
from napari_fast4dreg import list_devices, set_device, get_device, register_image

for d in list_devices():           # auto-selection order, CPU last
    print(d.id, "|", d.label)

set_device("cuda:1")               # default for later calls
result = register_image(image, device="auto")   # or per call
print(result["device"])
```

Auto priority:
1. **NVIDIA / AMD** (`cuda:N`; with several GPUs, the one with most free memory)
2. **Apple MPS / Intel XPU**
3. **CPU**

Every device runs a quick self-test before use. If FFTs fail on a device, estimation runs on the CPU; if 3D `grid_sample` is missing (historically on MPS), resampling uses a portable gather-based kernel; if the device fails entirely, the next one is used with a warning. Precedence: an explicit `device=` argument (or a specific choice in the widget dropdown) > `set_device(...)` > the `FAST4DREG_DEVICE` environment variable (e.g. `FAST4DREG_DEVICE=cpu` on shared machines) > automatic selection. `FAST4DREG_GPU_CONCURRENCY` (default 2) limits concurrent GPU tasks.

`set_gpu_acceleration(True/False)` and `get_gpu_info()` still work: they map to `set_device("auto"/"cpu")` and the active device label.

## Need Help?

- Full documentation: README.md
- Example scripts: `examples_api_usage.py`
- Issues: https://github.com/COSC-Lab/napari-fast4dreg/issues
- Contact: marcel.issler@kuleuven.be
