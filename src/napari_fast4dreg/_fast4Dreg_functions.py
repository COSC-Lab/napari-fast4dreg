"""Deprecated 0.2.x function-level API.

These functions keep their 0.2 signatures and return-value conventions
(drift values are corrections in pixels / degrees), but are implemented on
the 0.3 modules, so they no longer have the 0.2 sign errors. New code should
use :func:`napari_fast4dreg.register_image`, which estimates everything
first and resamples once.

They assume isotropic voxels and write nothing to the working directory.
"""

from __future__ import annotations

import warnings

import dask
import dask.array as da
import numpy as np
import torch

from . import _transforms as tf
from ._device import get_device, probe, set_device
from ._estimate import estimate_rotation, estimate_series, phase_correlation
from ._resample import resample_volume
from ._validation import parse_ref_channels

MIN_AXIAL_PLANES = 16


def __getattr__(name):
    # Lazy, so importing the package does not initialise GPUs.
    if name == "USE_GPU_ACCELERATION":
        return not get_device().is_cpu
    if name == "GPU_INFO":
        return get_device().label
    raise AttributeError(name)


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

def get_gpu_info():
    """Label of the active torch device."""
    return get_device().label


def set_gpu_acceleration(enabled=True):
    """Use the best accelerator ("auto") or the CPU. Returns True on a GPU."""
    dev = set_device("auto" if enabled else "cpu")
    return not dev.is_cpu


def _est_device():
    dev = get_device()
    return dev.torch_device if probe(dev.id).fft else torch.device("cpu")


# ---------------------------------------------------------------------------
# Projections and reference data (unchanged from 0.2)
# ---------------------------------------------------------------------------

def apply_projection(data, axis, projection_type="average"):
    """Projection along ``axis``: 'average', 'max', 'median' or 'min'."""
    if projection_type == "average":
        return da.average(data, axis=axis)
    if projection_type == "max":
        return da.max(data, axis=axis)
    if projection_type == "median":
        return da.median(data, axis=axis)
    if projection_type == "min":
        return da.min(data, axis=axis)
    raise ValueError(f"Unknown projection type: {projection_type}")


def get_reference_data(_data, ref_channel, normalize_channels=False):
    """Reference channel(s) of a CTZYX array as (T, Z, Y, X); several are summed."""
    refs = parse_ref_channels(ref_channel)
    if len(refs) == 1:
        return _data[refs[0]]
    combined = None
    for ch in refs:
        channel = _data[ch]
        if normalize_channels:
            lo, hi = da.min(channel), da.max(channel)
            channel = (channel - lo) / (hi - lo + 1e-10)
        combined = channel if combined is None else combined + channel
    return combined


def _projections(_data, ref_channel, projection_type, normalize_channels, axis):
    ref = get_reference_data(_data, ref_channel, normalize_channels).astype(np.float32)
    return np.asarray(apply_projection(ref, axis=axis, projection_type=projection_type))


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

def get_xy_drift(_data, ref_channel, projection_type="average",
                 reference_mode="relative", normalize_channels=False):
    """(T, 2) [y, x] correction in pixels."""
    proj = _projections(_data, ref_channel, projection_type, normalize_channels, 1)
    dev = _est_device()
    vals, _ = estimate_series(lambda t: proj[t], len(proj), reference_mode,
                              lambda a, b: phase_correlation(a, b, device=dev), np.zeros(2))
    return -vals


def get_z_drift(_data, ref_channel, projection_type="average",
                reference_mode="relative", normalize_channels=False):
    """(T, 2) [z, 0] correction in pixels."""
    proj = _projections(_data, ref_channel, projection_type, normalize_channels, 2)
    dev = _est_device()
    vals, _ = estimate_series(lambda t: proj[t], len(proj), reference_mode,
                              lambda a, b: phase_correlation(a, b, device=dev), np.zeros(2))
    return np.stack([-vals[:, 0], np.zeros(len(vals))], axis=1)


def _lazy_apply(_data, mats):
    """Apply one voxel-space matrix per timepoint to a CTZYX dask array."""
    dev = get_device()
    _data = da.asarray(_data)
    n_c, n_t = _data.shape[:2]
    shape = tuple(_data.shape[2:])

    def fn(block, M):
        vol = np.asarray(block)
        return resample_volume(lambda sl: vol[sl], vol.shape, M, vol.shape,
                               device=dev, out_dtype=vol.dtype)

    rows = []
    for c in range(n_c):
        rows.append(da.stack([
            da.from_delayed(dask.delayed(fn)(_data[c, t], mats[t]), shape=shape, dtype=_data.dtype)
            for t in range(n_t)
        ]))
    return da.stack(rows)


def apply_xy_drift(_data, xy_drift):
    """Apply a (T, 2) [y, x] correction (pixels) to a CTZYX array (lazy)."""
    mats = [tf.translation((0.0, -float(d[0]), -float(d[1]))) for d in np.asarray(xy_drift)]
    return _lazy_apply(_data, mats)


def apply_z_drift(_data, z_drift):
    """Apply a (T, 2) [z, 0] correction (pixels) to a CTZYX array (lazy)."""
    mats = [tf.translation((-float(d[0]), 0.0, 0.0)) for d in np.asarray(z_drift)]
    return _lazy_apply(_data, mats)


def crop_data(data, xy_drift, z_drift):
    """Crop a CTZYX array to the region valid in every timepoint."""
    xy = np.asarray(xy_drift, float)
    z = np.asarray(z_drift, float)
    n_t = max(len(xy), len(z))
    if len(xy) != n_t:
        xy = np.zeros((n_t, 2))
    if len(z) != n_t:
        z = np.zeros((n_t, 2))
    mats = [tf.translation((-z[t, 0], -xy[t, 0], -xy[t, 1])) for t in range(n_t)]
    lo, hi = tf.valid_output_box(mats, data.shape[-3:])
    return data[..., lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]


# ---------------------------------------------------------------------------
# Rotation (isotropic voxels assumed)
# ---------------------------------------------------------------------------

def _rotation_series(proj, reference_mode):
    dev = _est_device()
    vals, _ = estimate_series(lambda t: proj[t], len(proj), reference_mode,
                              lambda a, b: estimate_rotation(a, b, device=dev), 0.0)
    return -vals


def get_rotation_alpha(data, ref_channel, projection_type="average",
                       reference_mode="relative", normalize_channels=False):
    """(T,) XY-plane correction angles in degrees."""
    proj = _projections(data, ref_channel, projection_type, normalize_channels, 1)
    return _rotation_series(proj, reference_mode)


def _axial_ok(data):
    if data.shape[2] < MIN_AXIAL_PLANES:
        warnings.warn(
            f"Stack has {data.shape[2]} z-planes (< {MIN_AXIAL_PLANES}); "
            "ZX/ZY rotation is not estimated.", stacklevel=3)
        return False
    return True


def get_rotation_beta(data, ref_channel, projection_type="average",
                      reference_mode="relative", normalize_channels=False):
    """(T,) ZX-plane correction angles in degrees."""
    if not _axial_ok(data):
        return np.zeros(data.shape[1])
    proj = _projections(data, ref_channel, projection_type, normalize_channels, 2)
    return _rotation_series(proj, reference_mode)


def get_rotation_gamma(data, ref_channel, projection_type="average",
                       reference_mode="relative", normalize_channels=False):
    """(T,) ZY-plane correction angles in degrees."""
    if not _axial_ok(data):
        return np.zeros(data.shape[1])
    proj = _projections(data, ref_channel, projection_type, normalize_channels, 3)
    return _rotation_series(proj, reference_mode)


def get_rotation(data, ref_channel, projection_type="average",
                 reference_mode="relative", normalize_channels=False):
    """(alpha_xy, beta_zx, gamma_zy) correction angles, estimated independently."""
    args = (data, ref_channel, projection_type, reference_mode, normalize_channels)
    return get_rotation_alpha(*args), get_rotation_beta(*args), get_rotation_gamma(*args)


def _apply_rotation(_data, angles, plane):
    shape = da.asarray(_data).shape[2:]
    center = tf.volume_center(shape, (1.0, 1.0, 1.0))
    mats = [tf.about_center(tf.plane_rotation(-float(a), plane), center) for a in np.asarray(angles)]
    return _lazy_apply(_data, mats)


def apply_alpha_drift(_data, alpha_xy):
    """Apply XY-plane correction angles (degrees) to a CTZYX array (lazy)."""
    return _apply_rotation(_data, alpha_xy, "xy")


def apply_beta_drift(_data, beta_zx):
    """Apply ZX-plane correction angles (degrees) to a CTZYX array (lazy)."""
    return _apply_rotation(_data, beta_zx, "zx")


def apply_gamma_drift(_data, gamma_zy):
    """Apply ZY-plane correction angles (degrees) to a CTZYX array (lazy)."""
    return _apply_rotation(_data, gamma_zy, "zy")


_ROTATION_TYPES = {"alpha": "xy", "beta": "zx", "gamma": "zy"}


def translate_z_stack(_image, _shift, transform_type="z"):
    """v0.2 helper: apply one correction to a whole z-stack.

    ``_image`` is one (Z, Y, X) stack or a (C, Z, Y, X) stack of channels;
    ``transform_type`` and ``_shift`` (pixels / degrees, as returned by the
    ``get_*`` functions) are:

    * ``'z'``: ``[shift_z, shift_x]`` (ZX-projection correction)
    * ``'xy'``: ``[shift_y, shift_x]``
    * ``'alpha'`` / ``'beta'`` / ``'gamma'``: angle in the XY / ZX / ZY plane,
      about the volume centre.

    As in v0.2, a NumPy (Z, Y, X) input returns a NumPy array and anything
    else a dask array. Linear interpolation, zeros outside.
    """
    if transform_type in ("z", "xy"):
        s = np.ravel(np.asarray(_shift, float))
        a, b = (float(s[0]), float(s[1]) if s.size > 1 else 0.0)
        shift = (a, 0.0, b) if transform_type == "z" else (0.0, a, b)
        mat = tf.translation(tuple(-v for v in shift))
    elif transform_type in _ROTATION_TYPES:
        angle = float(np.ravel(np.asarray(_shift, float))[0])
        center = tf.volume_center(tuple(_image.shape[-3:]), (1.0, 1.0, 1.0))
        mat = tf.about_center(tf.plane_rotation(-angle, _ROTATION_TYPES[transform_type]),
                              center)
    else:
        raise ValueError(f"Unknown transform_type: {transform_type}. "
                         "Supported: 'z', 'xy', 'alpha', 'beta', 'gamma'")
    single = getattr(_image, "ndim", np.ndim(_image)) == 3
    stack = da.asarray(_image)
    stack = stack[None] if single else stack                     # (C, Z, Y, X)
    out = _lazy_apply(stack[:, None], [mat])[:, 0]               # CTZYX with T = 1
    if single:
        out = out[0]
        if isinstance(_image, np.ndarray):
            return np.asarray(out.compute())
    return out


# ---------------------------------------------------------------------------
# Temporary storage
# ---------------------------------------------------------------------------

def write_tmp_data_to_disk(_path, _file, _new_shape=None):
    """Write a dask array to zarr and return it reloaded from disk."""
    if _new_shape is None:
        s = _file.shape
        _new_shape = (1, 1, *s[2:])
    _file.rechunk(_new_shape).to_zarr(str(_path), overwrite=True)
    return da.from_zarr(str(_path)).rechunk(_new_shape)


def read_tmp_data(_path, _new_shape=None):
    """Load a zarr array as dask, optionally rechunked."""
    data = da.from_zarr(str(_path))
    return data.rechunk(_new_shape) if _new_shape is not None else data
