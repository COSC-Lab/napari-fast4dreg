"""Input checks with messages that say what is wrong and how to fix it.

Two kinds of problems:

* Errors (``ValueError``): the request cannot be run as given, e.g. the
  axis order does not match the data, a reference channel does not exist,
  or no rotation plane is selected. Raised before any data is read.
* Warnings (``Fast4DRegWarning``): the run can continue but something the
  user asked for will not happen, e.g. Z correction on data without a Z
  axis, or rotation in ZX/ZY on a 5-plane stack. They are issued with
  ``warnings.warn``, sent to the progress callback / widget as
  "Warning: ..." messages, and listed in ``result["notes"]``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

PROJECTIONS = ("average", "max", "median", "min")
MODES = ("relative", "first_frame")
PLANES = ("xy", "zx", "zy")

_EXAMPLE_ORDERS = {
    2: "'YX'",
    3: "'ZYX' (one volume) or 'TYX' (2D time-lapse)",
    4: "'TZYX' (single-channel time-lapse) or 'CZYX'",
    5: "'TZCYX' (ImageJ hyperstack) or 'CTZYX'",
}


class Fast4DRegWarning(UserWarning):
    """A requested correction was skipped or adjusted (see the message)."""


def example_axis_orders(ndim: int) -> str:
    return _EXAMPLE_ORDERS.get(ndim, "one letter per dimension from C, T, Z, Y, X")


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------

def check_options(*, projection_type, reference_mode, rotation_planes,
                  correct_rotation, max_rotation_deg, min_axial_planes,
                  min_rotation_confidence, num_workers, output_chunks,
                  tile_shape):
    """Validate scalar options; return normalised (projection, mode, planes)."""
    proj = str(projection_type).strip().lower()
    if proj == "mean":
        proj = "average"
    if proj not in PROJECTIONS:
        raise ValueError(
            f"Unknown projection type {projection_type!r}. "
            f"Use one of: {', '.join(PROJECTIONS)}.")

    mode = str(reference_mode).strip().lower().replace(" ", "_").replace("-", "_")
    if mode not in MODES:
        raise ValueError(
            f"Unknown reference mode {reference_mode!r}. Use 'relative' "
            "(compare consecutive frames) or 'first_frame' (compare every frame to frame 0).")

    if isinstance(rotation_planes, str):
        rotation_planes = [p for p in rotation_planes.replace(",", " ").split() if p]
    planes = [str(p).strip().lower() for p in (rotation_planes or ())]
    unknown = sorted(set(planes) - set(PLANES))
    if unknown:
        raise ValueError(
            f"Unknown rotation plane(s) {unknown}. Use any of 'xy', 'zx', 'zy'.")
    planes = [p for p in PLANES if p in planes]          # canonical order, no duplicates
    if correct_rotation and not planes:
        raise ValueError(
            "Rotation correction is switched on, but no rotation plane is selected. "
            "Select at least one of XY, ZX, ZY (rotation_planes=...) or switch "
            "rotation correction off.")

    if not 0 < float(max_rotation_deg) <= 90:
        raise ValueError(
            f"max_rotation_deg must be between 0 and 90 degrees, got {max_rotation_deg}.")
    if int(min_axial_planes) < 2:
        raise ValueError(f"min_axial_planes must be at least 2, got {min_axial_planes}.")
    if float(min_rotation_confidence) < 0:
        raise ValueError(
            f"min_rotation_confidence must be >= 0, got {min_rotation_confidence}.")
    if num_workers is not None and int(num_workers) < 1:
        raise ValueError(f"num_workers must be at least 1, got {num_workers}.")
    for name, value in (("output_chunks", output_chunks), ("tile_shape", tile_shape)):
        if value is None:
            continue
        vals = tuple(value)
        if len(vals) != 3 or any(int(v) < 1 for v in vals):
            raise ValueError(
                f"{name} must be three positive integers (z, y, x), got {value!r}.")
    return proj, mode, planes


def check_dtype(dtype) -> np.dtype:
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        raise ValueError(
            "The image is boolean (a mask). Fast4DReg needs an intensity image; "
            "convert it first, e.g. image.astype('uint8').")
    if dtype.kind not in "iuf":
        raise ValueError(
            f"Unsupported pixel type {dtype}: Fast4DReg needs an integer or "
            "floating-point image.")
    return dtype


# ---------------------------------------------------------------------------
# Reference channels
# ---------------------------------------------------------------------------

def parse_ref_channels(ref_channel, n_channels=None, axis_order=None,
                       channels_are_time=False):
    """0, [0, 2], (0, 2), "0,2" or "0 2" -> [0, 2], with helpful errors."""
    what = "timepoint" if channels_are_time else "channel"
    try:
        if isinstance(ref_channel, str):
            text = ref_channel.strip().strip("[]()")
            chans = [int(p) for p in text.replace(",", " ").replace(";", " ").split() if p]
        elif isinstance(ref_channel, (list, tuple, np.ndarray)):
            chans = [int(c) for c in ref_channel]
        else:
            chans = [int(ref_channel)]
    except (TypeError, ValueError):
        raise ValueError(
            f"Reference channel {ref_channel!r} is not valid. Use a channel number "
            "(0), a list ([0, 2]) or text such as '0,2' or '0 2'.") from None
    if not chans:
        raise ValueError(
            "No reference channel given. Enter at least one channel number, e.g. 0.")
    chans = list(dict.fromkeys(chans))                    # drop duplicates, keep order

    if n_channels is not None:
        bad = [c for c in chans if c < 0 or c >= n_channels]
        if bad:
            if channels_are_time:
                hint = (f"In multichannel mode the reference is a timepoint; the data "
                        f"has {n_channels} timepoint(s) (valid: 0-{n_channels - 1}).")
            elif n_channels == 1:
                hint = ("The data has a single channel, so the only valid reference "
                        "channel is 0.")
                if axis_order and "C" not in axis_order.upper():
                    hint += (f" The axis order '{axis_order}' has no C: if the image "
                             "has several channels, add C at the right position.")
            else:
                hint = f"The data has {n_channels} channels (valid: 0-{n_channels - 1})."
            raise ValueError(f"Reference {what}(s) {bad} do not exist. {hint}")
    return chans


# ---------------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------------

def check_output_dir(path) -> Path:
    path = Path(path).expanduser()
    if path.exists() and not path.is_dir():
        raise ValueError(
            f"The output path '{path}' is a file, not a folder. Choose a folder.")
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValueError(
            f"Cannot create the output folder '{path}': {exc.strerror or exc}. "
            "Choose a folder you can write to.") from exc
    if not os.access(path, os.W_OK):
        raise ValueError(
            f"The output folder '{path}' is not writable. Choose a folder you can write to.")
    return path


# ---------------------------------------------------------------------------
# Which corrections can actually run on this data
# ---------------------------------------------------------------------------

def plan_corrections(*, shape_tczyx, axis_order, correct_xy, correct_z,
                     rot_planes, min_axial_planes, voxel_known,
                     normalize_channels, n_refs, channels_are_time=False):
    """Drop corrections the data cannot support; return them plus warnings."""
    n_t, _, n_z, _, _ = shape_tczyx
    order = axis_order.upper().strip()
    has_z = "Z" in order
    notes = []
    rot_planes = list(rot_planes)

    if n_t < 2:
        if channels_are_time:
            notes.append(
                "Multichannel mode aligns the channels to each other, but the data has "
                "a single channel: there is nothing to align and the output is a copy "
                "of the input.")
        else:
            msg = ("The data has a single timepoint: there is nothing to align and "
                   "the output is a copy of the input.")
            if "T" not in order:
                msg += (f" The axis order '{axis_order}' has no T; if this is a "
                        "time-lapse, add T (e.g. 'TZYX' or 'TZCYX').")
            notes.append(msg)

    if correct_z and n_z < 2:
        correct_z = False
        if has_z:
            notes.append(
                "Z drift correction skipped: the Z axis has only one plane.")
        else:
            notes.append(
                f"Z drift correction skipped: the data has no Z axis (axis order "
                f"'{axis_order}'). If the image has z-planes, add Z to the axis order.")

    axial = [p for p in rot_planes if p in ("zx", "zy")]
    if axial:
        names = "/".join(p.upper() for p in axial)
        if n_z < 2:
            reason = (f"the data has no Z axis (axis order '{axis_order}')" if not has_z
                      else "the Z axis has only one plane")
            notes.append(f"{names} rotation skipped: {reason}.")
            rot_planes = [p for p in rot_planes if p == "xy"]
        elif n_z < min_axial_planes:
            notes.append(
                f"{names} rotation skipped: the stack has only {n_z} z-planes "
                f"(minimum {min_axial_planes}). Rotating a thin stack in ZX/ZY moves "
                "most of the data out of the volume, and the angle cannot be measured "
                "reliably. Lower min_axial_planes only for stacks that are deep in "
                "physical units.")
            rot_planes = [p for p in rot_planes if p == "xy"]
        elif not voxel_known:
            notes.append(
                "No voxel size given: assuming cubic voxels for ZX/ZY rotation. If the "
                "z-spacing differs from the xy pixel size, set voxel_size (z, y, x), "
                "otherwise the rotation is measured and applied with the wrong geometry.")

    if not (correct_xy or correct_z or rot_planes) and n_t >= 2:
        notes.append(
            "No correction is enabled (XY, Z and rotation are off or not applicable "
            "to this data): the output is a copy of the input.")

    if normalize_channels and n_refs < 2:
        notes.append(
            "'Normalize channels' only applies to several reference channels; "
            "it has no effect with one.")

    return correct_xy, correct_z, rot_planes, notes
