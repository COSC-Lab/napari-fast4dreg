"""
Programmatic API for napari-fast4dreg.

Two entry points:

- :func:`correct_drift` (new in 0.3): writes an OME-Zarr 0.5 image, rotation
  correction off by default.
- :func:`register_image` (0.2 API, unchanged): same parameters, defaults,
  result keys and output file (one plain zarr v2 array in your axis order)
  as napari-fast4dreg 0.2. Existing scripts keep working without changes.
  ``fast4dreg`` and ``register`` are aliases of it, as in 0.2.

Example usage:
    >>> import numpy as np
    >>> from napari_fast4dreg import correct_drift
    >>>
    >>> image = np.load("my_image.npy")          # CTZYX
    >>> result = correct_drift(
    ...     image,
    ...     ref_channel=0,
    ...     voxel_size=(2.0, 0.3, 0.3),          # z, y, x in micrometer
    ...     output_dir="./results",
    ... )
    >>> registered = result["registered_image"]  # same axis order as input
    >>> xy_drift = result["xy_drift"]
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Optional, Union

import dask.array as da
import numpy as np

from ._io import read_image
from ._pipeline import run_registration
from ._validation import Fast4DRegWarning

__all__ = ["correct_drift", "correct_drift_from_file", "register_image",
           "register_image_from_file", "fast4dreg", "register", "Fast4DRegWarning"]


def correct_drift(
    image: Union[np.ndarray, da.Array],
    axis_order: str = "CTZYX",
    ref_channel: Union[int, str, list, tuple] = 0,
    output_dir: Union[str, Path] = "./fast4dreg_output",
    correct_xy: bool = True,
    correct_z: bool = True,
    correct_rotation: bool = False,
    crop_output: bool = False,
    projection_type: str = "average",
    reference_mode: str = "relative",
    normalize_channels: bool = False,
    keep_temp_files: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
    return_drifts: bool = True,
    *,
    voxel_size: Optional[Union[Sequence[float], str]] = None,
    unit: Optional[str] = None,
    device: str = "auto",
    num_workers: Optional[int] = None,
    rotation_planes: Sequence[str] = ("xy", "zx", "zy"),
    max_rotation_deg: float = 10.0,
    min_axial_planes: int = 16,
    min_rotation_confidence: float = 3.0,
    output_chunks: Optional[Sequence[int]] = None,
    tile_shape: Optional[Sequence[int]] = None,
    max_tile_mb: Optional[float] = None,
    memory_mode: str = "chunked",
    output_format: str = "ome-zarr",
    output_name: str = "registered",
    export_data: bool = True,
    export_tiff: bool = False,
) -> dict[str, Any]:
    """
    Register a multi-dimensional image with the Fast4DReg algorithm (0.3 API).

    Same parameters as :func:`register_image` (the 0.2 API) plus the
    keyword-only options below; it differs only in its defaults: the output
    is an OME-Zarr 0.5 image, rotation correction is off, and the drift
    table and plot are exported.

    All drift (translation and, optionally, rotation) is estimated first and
    combined into one rigid transform per timepoint; the data is then
    resampled once, tile by tile, into an OME-Zarr store.

    Processing is chunk-wise by default: the input is read in blocks of
    about ``max_tile_mb``, projections are built block by block, and each
    output tile is written as soon as it is done. Neither whole volumes nor
    whole planes are held in memory, so stacks larger than RAM work, deep or
    wide, and all cores stay busy even with few timepoints (benchmarked
    faster than whole volumes on every test case). ``memory_mode="whole"``
    processes one whole volume per task instead.

    Parameters
    ----------
    image : np.ndarray or dask.array.Array
        Input image in the order given by ``axis_order``. Dask arrays are
        processed out of memory.
    axis_order : str, default "CTZYX"
        Any combination of C, T, Z, Y, X (Y and X required), e.g. "TZCYX"
        (ImageJ), "TZYX", "ZYX". Missing axes are added as singletons.
    ref_channel : int, str, list or tuple, default 0
        Channel(s) used to measure drift: 0, [0, 3], (0, 3), "0,3" or "0 3".
        Several channels are summed.
    output_dir : str or Path
        Output directory (registered OME-Zarr, drift table, transforms, plot,
        and temporary files while running).
    correct_xy, correct_z : bool, default True
        Correct lateral / axial translation.
    correct_rotation : bool, default False
        Correct rotation in the planes listed in ``rotation_planes``.
    crop_output : bool, default False
        Crop to the region that contains data in every timepoint.
    projection_type : {"average", "max", "median", "min"}
        Projection used for drift estimation.
    reference_mode : {"relative", "first_frame"}
        Compare consecutive frames (accumulated) or every frame to frame 0.
    normalize_channels : bool, default False
        Scale each reference channel to 0-1 before summing (one extra read
        pass over the reference channels).
    keep_temp_files : bool, default False
        Keep ``<output_name>_tmp/`` (staged input, projections) afterwards.
    progress_callback : callable, optional
        Called with a status message string as the run progresses; warnings
        arrive as messages starting with "Warning: ".
    return_drifts : bool, default True
        Include drift values and transforms in the result.
    voxel_size : (z, y, x) or "z,y,x", optional
        Physical voxel size. Needed for correct ZX/ZY rotation of anisotropic
        data; written to the OME-Zarr metadata. Defaults to isotropic 1.
    unit : str, optional
        Unit of ``voxel_size`` for the OME-Zarr metadata, e.g. "micrometer".
    device : str, default "auto"
        "auto" (NVIDIA/AMD GPU, then Apple MPS / Intel XPU, then CPU), or a
        torch device such as "cuda:1", "mps", "xpu:0", "cpu".
        "auto" uses, in order: the device chosen with ``set_device()``, the
        ``$FAST4DREG_DEVICE`` environment variable, the best available device.
    num_workers : int, optional
        Parallel dask workers (default: Slurm CPUs or all cores).
    rotation_planes : sequence of {"xy", "zx", "zy"}
        Planes to correct when ``correct_rotation`` is True.
    max_rotation_deg : float, default 10
        Per-step angle limit; larger estimates are rejected (set to 0) with
        a warning.
    min_axial_planes : int, default 16
        ZX/ZY rotation is skipped (with a warning) for stacks with fewer
        z-planes: they cannot be measured or applied reliably.
    min_rotation_confidence : float, default 3
        Minimum correlation-peak z-score for a rotation estimate.
    output_chunks : (z, y, x), optional
        Chunk shape inside the output shards (default up to 32 x 256 x 256).
    tile_shape : (z, y, x), optional
        Output tile = output shard: the unit that is resampled and written in
        one go. Default: chosen from ``max_tile_mb``, close to cubic (flat
        for thin stacks). Must be a multiple of ``output_chunks``.
    max_tile_mb : float, optional
        Memory budget for one block / tile (float32) in chunk-wise mode.
        Default 512 MiB, lowered automatically (down to 32 MiB) when the free
        memory cannot hold two such tasks at once. Every step works
        on blocks of about this size, so peak memory is roughly
        ``workers x ~6 x max_tile_mb`` plus about 1.5 GiB, regardless of the
        image size. Setting it with ``memory_mode="auto"`` selects chunk-wise
        processing.
    memory_mode : {"chunked", "whole", "auto"}, default "chunked"
        ``"chunked"``: tiles of ``max_tile_mb`` (fastest in benchmarks, lowest
        memory). ``"whole"``: one whole volume per task (needs about 5-6
        float32 volumes of memory per worker; fails if memory runs out).
        ``"auto"``: whole volumes when one volume task fits in the free memory
        (on a GPU also ~3 volumes of free GPU memory), else chunk-wise, and a
        chunk-wise restart if a whole-volume run runs out of memory. The mode
        used is returned as ``memory_mode``.
    output_format : {"ome-zarr", "legacy"}, default "ome-zarr"
        ``"ome-zarr"``: ``<output_name>.zarr`` is an OME-Zarr 0.5 image (zarr
        v3, TCZYX, voxel size in the metadata; data at ``<name>.zarr/0``).
        ``"legacy"``: ``<output_name>.zarr`` is one plain zarr v2 array in the
        input's axis order, as written by napari-fast4dreg 0.2 (the default
        of :func:`register_image`).
        ``registered_image`` is in the input's axis order either way.
    output_name : str, default "registered"
        Base name of the output files.
    export_data : bool, default True
        Write ``<name>_drifts.csv``, ``<name>_transforms.json`` and
        ``<name>_drift_analysis.png`` to ``output_dir``.
    export_tiff : bool, default False
        Also write ``<name>.tif``: a multipage ImageJ hyperstack (TZCYX, one
        page per plane and channel, voxel size as ImageJ calibration) that
        opens directly in Fiji/ImageJ. It is written from the zarr output one
        z-slab at a time, so it works for data larger than memory. ImageJ
        stores uint8, uint16, int16 and float32; other data types are saved
        as float32 (int8 as int16, bool as uint8) with a note. Files over 4 GB
        use the ImageJ layout for large files (Fiji, tifffile and napari read
        it).

    Returns
    -------
    dict
        - ``registered_image``: dask array in the input axis order, backed by
          the output OME-Zarr (stays valid after temp files are removed).
        - ``output_path``: Path of the OME-Zarr group (array "0", TCZYX).
        With ``return_drifts`` also:
        - ``xy_drift`` (T, 2): [y, x] correction in pixels.
        - ``z_drift`` (T, 2): [z, 0] correction in pixels.
        - ``rotation_xy``, ``rotation_zx``, ``rotation_zy`` (T,): correction
          angles in degrees.
        - ``transforms`` (T, 4, 4): drift matrices (physical units, zyx);
          registered(p) = raw_t(A_t @ p).
        - ``voxel_size``, ``confidence``, ``crop_box``, ``files`` (paths of
          the exported csv / transforms / plot / tiff), ``device``,
          ``memory_mode`` ("whole" or "chunked"), ``elapsed_s``.
        Always:
        - ``notes``: list of warnings issued during the run (empty if none).

    Raises
    ------
    ValueError
        Before any data is read, with a message saying what to change, when
        the request cannot run: axis order that does not match the image,
        reference channel that does not exist, rotation switched on with no
        plane selected, unknown projection / reference mode, invalid voxel
        size, unwritable output folder, unavailable device, unknown
        ``memory_mode`` / ``output_format``, or an image that is not numeric. Also when
        ``crop_output`` finds no region that is valid in every frame.

    Warns
    -----
    Fast4DRegWarning
        When a requested correction is skipped or changed, e.g. Z correction
        on data without a Z axis, ZX/ZY rotation on a stack thinner than
        ``min_axial_planes``, a single timepoint, an empty reference channel
        in some frames, or implausible rotation estimates set to 0. The same
        messages go to ``progress_callback`` (prefixed "Warning: ") and are
        listed in ``result["notes"]``.

    Notes
    -----
    Drift and rotation values are corrections (the negative of the measured
    drift), with the same sign convention as napari-fast4dreg 0.2.
    """
    gen = run_registration(
        image,
        axis_order=axis_order,
        ref_channel=ref_channel,
        output_dir=output_dir,
        output_name=output_name,
        correct_xy=correct_xy,
        correct_z=correct_z,
        correct_rotation=correct_rotation,
        rotation_planes=rotation_planes,
        crop_output=crop_output,
        projection_type=projection_type,
        reference_mode=reference_mode,
        normalize_channels=normalize_channels,
        voxel_size=voxel_size,
        unit=unit,
        device=device,
        num_workers=num_workers,
        max_rotation_deg=max_rotation_deg,
        min_axial_planes=min_axial_planes,
        min_rotation_confidence=min_rotation_confidence,
        output_chunks=output_chunks,
        tile_shape=tile_shape,
        max_tile_mb=max_tile_mb,
        memory_mode=memory_mode,
        output_format=output_format,
        keep_temp_files=keep_temp_files,
        export_data=export_data,
        export_tiff=export_tiff,
    )
    while True:
        try:
            _, _, message = next(gen)
        except StopIteration as stop:
            result = stop.value
            break
        if progress_callback is not None:
            progress_callback(message)

    if not return_drifts:
        result = {k: result[k] for k in ("registered_image", "output_path", "notes")}
    return result


def correct_drift_from_file(
    filepath: Union[str, Path],
    axis_order: str = "TZCYX",
    **kwargs,
) -> dict[str, Any]:
    """
    Load an image file and register it with :func:`correct_drift`.

    Parameters
    ----------
    filepath : str or Path
        TIFF / OME-TIFF (``.tif``, ``.tiff``), NumPy (``.npy``) or Zarr
        (``.zarr``, v2 or v3, including OME-Zarr).
    axis_order : str, default "TZCYX"
        Axis order of the file (ImageJ hyperstacks are TZCYX).
    **kwargs
        Passed to :func:`correct_drift`. ``voxel_size`` and ``unit`` are
        taken from the file metadata (OME, ImageJ, OME-Zarr) unless given.

    Raises
    ------
    FileNotFoundError
        If ``filepath`` does not exist.
    ValueError
        For unsupported formats, and everything :func:`correct_drift` raises.

    Returns
    -------
    dict
        As :func:`correct_drift`; ``registered_image`` is in ``axis_order``.
    """
    image, voxel, unit = read_image(filepath)
    if kwargs.get("voxel_size") is None and voxel is not None:
        kwargs["voxel_size"] = voxel
        if kwargs.get("unit") is None and unit is not None:
            kwargs["unit"] = unit
    return correct_drift(image, axis_order=axis_order, **kwargs)


# ---------------------------------------------------------------------------
# 0.2 API: unchanged names, parameters, defaults, result keys and output file
# ---------------------------------------------------------------------------

def register_image(
    image: Union[np.ndarray, da.Array],
    axis_order: str = "CTZYX",
    ref_channel: Union[int, str, list, tuple] = 0,
    output_dir: Union[str, Path] = "./fast4dreg_output",
    correct_xy: bool = True,
    correct_z: bool = True,
    correct_rotation: bool = True,
    crop_output: bool = False,
    projection_type: str = "average",
    reference_mode: str = "relative",
    normalize_channels: bool = False,
    keep_temp_files: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
    return_drifts: bool = True,
    *,
    output_format: str = "legacy",
    export_data: bool = False,
    **options: Any,
) -> dict[str, Any]:
    """
    Register a multi-dimensional image (napari-fast4dreg 0.2 API).

    Calls written for 0.2 behave as in 0.2:

    - same parameters, in the same order, with the same defaults
      (``correct_rotation=True``);
    - ``output_dir/registered.zarr`` is one plain zarr **v2** array in the
      input's axis order, readable with zarr 2 and zarr 3;
    - the result has ``registered_image`` (input axis order), ``output_path``
      and, with ``return_drifts``, the drift keys of the corrections that
      were run (``xy_drift``, ``z_drift``, ``rotation_xy``, ``rotation_zx``,
      ``rotation_zy``), with the 0.2 shapes and signs;
    - ``crop_output`` only crops when both ``correct_xy`` and ``correct_z``
      are on;
    - no drift table or plot is written.

    The computation is the 0.3 engine (one resampling pass, chunk-wise, GPU
    via torch), so it is faster and fixes the 0.2 rotation and crop bugs; the
    result can therefore differ from 0.2 by sub-pixel amounts, and more where
    those bugs applied. The result also holds the new keys of
    :func:`correct_drift` (``transforms``, ``notes``, ...).

    Every keyword-only option of :func:`correct_drift` is accepted, for
    example ``voxel_size``, ``device`` or ``max_tile_mb``;
    ``output_format="ome-zarr"`` writes OME-Zarr instead and
    ``export_data=True`` writes the drift table and plot.

    See :func:`correct_drift` for the parameters, result and errors.
    """
    result = correct_drift(
        image, axis_order, ref_channel, output_dir, correct_xy, correct_z,
        correct_rotation, crop_output and correct_xy and correct_z, projection_type,
        reference_mode, normalize_channels, keep_temp_files, progress_callback,
        return_drifts, output_format=output_format, export_data=export_data, **options)
    if return_drifts:
        ran = {"xy_drift": correct_xy, "z_drift": correct_z,
               "rotation_xy": correct_rotation, "rotation_zx": correct_rotation,
               "rotation_zy": correct_rotation}
        for key, done in ran.items():
            if not done:
                result.pop(key, None)
    return result


def register_image_from_file(
    filepath: Union[str, Path],
    axis_order: str = "TZCYX",
    **kwargs,
) -> dict[str, Any]:
    """
    Load an image file and register it with :func:`register_image` (0.2 API,
    0.2 defaults and output layout).

    Parameters
    ----------
    filepath : str or Path
        TIFF / OME-TIFF (``.tif``, ``.tiff``), NumPy (``.npy``) or Zarr
        (``.zarr``, v2 or v3, including OME-Zarr).
    axis_order : str, default "TZCYX"
        Axis order of the file (ImageJ hyperstacks are TZCYX).
    **kwargs
        Passed to :func:`register_image`. ``voxel_size`` and ``unit`` are
        taken from the file metadata (OME, ImageJ, OME-Zarr) unless given.

    Returns
    -------
    dict
        As :func:`register_image`; ``registered_image`` is in ``axis_order``.
    """
    image, voxel, unit = read_image(filepath)
    if kwargs.get("voxel_size") is None and voxel is not None:
        kwargs["voxel_size"] = voxel
        if kwargs.get("unit") is None and unit is not None:
            kwargs["unit"] = unit
    return register_image(image, axis_order=axis_order, **kwargs)


# Convenience aliases (0.2)
fast4dreg = register_image
register = register_image
