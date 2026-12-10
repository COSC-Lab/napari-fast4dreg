# Changelog

All notable changes to napari-fast4dreg. The project follows [semantic versioning](https://semver.org/); while the major version is 0, a minor release (0.x.0) may break compatibility.

## [0.3.0] – 2026-12

**Scripts written for 0.2 keep working without changes.** The environment does change: read *Changes for everyone* and *Dependencies* before upgrading. To stay on the old version, pin `napari-fast4dreg<0.3`.

### Compatibility: the 0.2 API is unchanged

`register_image`, `register_image_from_file`, `fast4dreg` and `register` keep the 0.2 behaviour. Tests check it against 0.2.7:
- **Parameters and defaults:** the same names, order and defaults, including `correct_rotation=True`.
- **Result keys:**
  - `registered_image` in your axis order;
  - `output_path`;
  - with `return_drifts`, the drift keys only for the corrections that ran, with the 0.2 shapes and signs.
- **Output file:** `output_dir/registered.zarr`, one plain zarr **v2** array in your axis order. Zarr 2 and zarr 3 can both open it.
- **Unchanged behaviour:**
  - `crop_output` only crops when both `correct_xy` and `correct_z` are on;
  - no drift table or plot is written.
- **Helpers still present:** the `_fast4Dreg_functions` helpers (including `translate_z_stack`), `set_gpu_acceleration` and `get_gpu_info`.

These functions now run on the 0.3 engine, so they get its speed and its bug fixes. New features are opt-in keywords. For example, `register_image(..., output_format="ome-zarr", voxel_size=(2, 0.3, 0.3))` uses them.

The new defaults are in a new function, `correct_drift()` / `correct_drift_from_file()`. It takes the same parameters, but writes OME-Zarr 0.5 (TCZYX, voxel size in the metadata), has rotation correction off, and writes the drift table and plot.

### Changes for everyone

- **Python ≥ 3.11** is required (was ≥ 3.8).
- **zarr ≥ 3 and torch** are required (see *Dependencies*). zarr 3 still reads zarr v2 stores, so existing data stays readable.
- **Results can differ** from 0.2 by sub-pixel amounts, because the resampling engine is new. They can differ more where the 0.2 bugs listed under *Fixed* applied.
- **Temporary files** are written to `<name>_tmp/` instead of `tmp_data_1.zarr` / `tmp_data_2.zarr`. You only see them with `keep_temp_files=True`.
- **GUI install:** the `napari` extra installs **PyQt6** instead of PyQt5, because napari ≥ 0.10 needs Qt ≥ 6.7. An environment that already has PyQt5 and an older napari keeps working.
- **napari widget:**
  - it writes OME-Zarr (`<layer>_registered.zarr`, array `0`, TCZYX);
  - *Correct rotation* is off by default;
  - the controls have new, plain-language labels.

### Dependencies

| | 0.2.x | 0.3.0 |
|---|---|---|
| Python | ≥ 3.8 | **≥ 3.11** |
| Added | | `torch>=2.3`, `tifffile>=2025.1.10` |
| Minimum raised | `numpy`, `zarr`, `dask` (any version) | `numpy>=1.25`, `zarr>=3.0.8`, `dask[array]>=2025.1.0` |
| Removed | `scikit-image`, `scipy`, `tqdm`, optional `pyclesperanto` | |
| Unchanged | `pandas`, `matplotlib` | `pandas`, `matplotlib` |

On a GPU machine, install the torch build that matches your driver before napari-fast4dreg (see *GPU acceleration* in the README).

### Performance

The results below are from a VSC Mindwell CPU node (16 cores, 64 GB RAM), best of 2 runs. 0.3 ran `correct_drift` chunk-wise with `max_tile_mb=64`.

| Dataset (T × Z × Y × X) | 0.2 time / peak RAM | 0.3 time / peak RAM |
|---|---|---|
| organoid example | 2.7 s / 1.8 GiB | 2.1 s / 1.8 GiB |
| 20 × 64 × 1024 × 1024 | 12.7 s / 7.7 GiB | 10.6 s / 7.7 GiB |
| 3 × 256 × 2048 × 2048, with rotation | 194 s / 13.2 GiB | 40 s / 7.9 GiB (4.9× faster) |
| 3 × 6 × 16384 × 16384 | 280 s / 19.5 GiB | 41 s / 6.2 GiB (6.8× faster) |

Processing is chunk-wise by default. Peak memory follows the tile size, not the volume size. The two large cases completed under a 4 GB Slurm memory limit, which is smaller than one float32 volume.

### Added

- `correct_drift()` / `correct_drift_from_file()`: the 0.3 entry points (OME-Zarr output, rotation off, drift table and plot exported).
- Out-of-memory, chunk-wise processing. New keywords: `max_tile_mb`, `tile_shape`, and `memory_mode` (`"chunked"` default, `"whole"`, `"auto"`). `"auto"` falls back to chunk-wise processing when the data does not fit in memory.
- Multipage ImageJ TIFF export: `export_tiff=True`, or the widget checkbox *Also save as multipage TIFF (Fiji)*. It writes `<name>.tif`, a TZCYX hyperstack with one page per plane and channel and the voxel size as calibration. It is written plane by plane from the zarr output, so it works for data larger than memory.
- `TUTORIAL.md`: a step-by-step walkthrough with screenshots of the plugin and the Python API.
- `output_format`: `"ome-zarr"`, or `"legacy"` for the 0.2 layout in zarr v2. `"legacy"` is the default of `register_image`.
- GPU support through torch (NVIDIA, AMD, Apple, Intel). The widget has a device dropdown, and the API adds `list_devices()` and `set_device()`.
- Voxel size is read from file metadata. A `voxel_size=` parameter sets it by hand.
- One transform per timepoint, a single resampling pass, seam-free tiling, and sub-pixel translation.
- Clear errors and warnings (`Fast4DRegWarning`). Settings are checked before any data is read.
- Widget: every control has a plain-language label and a tooltip.
- A synthetic round-trip test suite, and VSC (Slurm) validation and benchmark scripts in `vsc/`.

### Fixed

- ZX/ZY rotation was measured on a patch no wider than the number of z-planes. This produced random angles (e.g. −161°) on thin stacks and could empty timepoints.
- ZY rotation was applied in the wrong direction on the CPU path.
- On the pyclesperanto GPU path, XY/Z drift and XY rotation were applied in the wrong direction.
- Cropping swapped the X and Y limits, which was wrong for non-square images.
- The returned `registered_image` pointed at temporary files that had been deleted.
- Drift plots were written to the current working directory, and their X/Y labels were swapped.

## [0.2.7] and earlier

See the git history and the *Recent Updates* section of the README.
