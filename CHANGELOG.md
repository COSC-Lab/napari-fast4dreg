# Changelog

All notable changes to napari-fast4dreg. The project follows [semantic versioning](https://semver.org/); while the major version is 0, a minor release (0.x.0) may break compatibility.

## [0.3.0] – 2026-12

**⚠️ Breaking release.** Read the *Breaking changes* and *Dependencies* sections before upgrading from 0.2.x. To stay on the old version, pin `napari-fast4dreg<0.3`.

### Breaking changes

- **Python ≥ 3.11** is required (was ≥ 3.8).
- **zarr ≥ 3** is required. zarr 2 cannot open the files 0.3 writes, and 0.3 writes no zarr v2 files.
- **New output format.** `registered.zarr` is now an OME-Zarr 0.5 group, with the image in array `0` in **TCZYX** order. In 0.2 it was one plain array in your input axis order. To keep the old layout (still zarr v3), pass `output_format="legacy"`. The `registered_image` returned by `register_image` is still in your input axis order.
- **`correct_rotation` defaults to `False`**, in both the API and the widget (it was `True`). Pass `correct_rotation=True` to get rotation correction again.
- **Temporary files** are written to `<name>_tmp/` instead of `tmp_data_1.zarr` / `tmp_data_2.zarr`. Scripts that read those files directly need updating.
- **Backend.** All transformations run on torch. scipy, scikit-image and the optional pyclesperanto GPU path are gone. Results can differ from 0.2 by sub-pixel amounts. 0.3 also fixes the 0.2 bugs listed under *Fixed*, so its results can differ more where those bugs applied.

### Dependencies

| | 0.2.x | 0.3.0 |
|---|---|---|
| Python | ≥ 3.8 | **≥ 3.11** |
| Added | | `torch>=2.3`, `tifffile>=2025.1.10` |
| Minimum raised | `numpy`, `zarr`, `dask` (any version) | `numpy>=1.25`, `zarr>=3.0.8`, `dask[array]>=2025.1.0` |
| Removed | `scikit-image`, `scipy`, `tqdm`, optional `pyclesperanto` | |
| Unchanged | `pandas`, `matplotlib` | `pandas`, `matplotlib` |

On a GPU machine, install the torch build that matches your driver before napari-fast4dreg (see *GPU acceleration* in the README).

### Unchanged (API compatibility)

These all still exist with the same parameter names and order, and tests check them against 0.2:
- every 0.2 public function: `register_image`, `register_image_from_file`, `fast4dreg`, `register`, and the `_fast4Dreg_functions` helpers, including `translate_z_stack`;
- every 0.2 parameter;
- every 0.2 result key.

All new parameters are optional keywords. Their defaults keep 0.2 behaviour, except for the changes listed above.

### Performance

The results below are from a VSC Mindwell CPU node (16 cores, 64 GB RAM), best of 2 runs. 0.3 ran chunk-wise with `max_tile_mb=64`.

| Dataset (T × Z × Y × X) | 0.2 time / peak RAM | 0.3 time / peak RAM |
|---|---|---|
| organoid example | 2.7 s / 1.8 GiB | 2.1 s / 1.8 GiB |
| 20 × 64 × 1024 × 1024 | 12.7 s / 7.7 GiB | 10.6 s / 7.7 GiB |
| 3 × 256 × 2048 × 2048, with rotation | 194 s / 13.2 GiB | 40 s / 7.9 GiB (4.9× faster) |
| 3 × 6 × 16384 × 16384 | 280 s / 19.5 GiB | 41 s / 6.2 GiB (6.8× faster) |

Processing is chunk-wise by default. Peak memory follows the tile size, not the volume size. The two large cases completed under a 4 GB Slurm memory limit, which is smaller than one float32 volume.

### Added

- Out-of-memory, chunk-wise processing. New keywords: `max_tile_mb`, `tile_shape`, and `memory_mode` (`"chunked"` default, `"whole"`, `"auto"`). `"auto"` falls back to chunk-wise processing when the data does not fit in memory.
- `output_format` (`"ome-zarr"` default, `"legacy"`).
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
