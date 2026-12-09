"""Rigid transforms as 4x4 homogeneous matrices (numpy only).

Single convention used everywhere in the package:

* Coordinates are ordered (z, y, x).
* A *drift matrix* ``A_t`` is in physical units and maps a position ``p`` in
  the registered (reference) frame to the position in raw frame ``t`` where
  that content is found. Registration pulls: ``out(p) = raw_t(A_t @ p)``.
* A rotation by ``theta`` in plane (a, b) turns the +a axis towards the +b
  axis. alpha = XY plane (y, x), beta = ZX plane (z, x), gamma = ZY plane
  (z, y). All angles are drift angles in degrees.
* The legacy return values (``xy_drift``, ``z_drift``, ``rotation_*``) are
  corrections, i.e. the negatives of the measured drift, in pixels / degrees,
  exactly as in versions <= 0.2.
"""

from __future__ import annotations

import itertools
import json
from functools import reduce

import numpy as np

PLANE_AXES = {"xy": (1, 2), "zx": (0, 2), "zy": (0, 1)}
PLANE_ANGLE = {"xy": "alpha", "zx": "beta", "zy": "gamma"}


def plane_rotation(theta_deg: float, plane: str) -> np.ndarray:
    """3x3 rotation by ``theta_deg`` in ``plane`` ("xy", "zx" or "zy")."""
    a, b = PLANE_AXES[plane]
    t = np.deg2rad(float(theta_deg))
    R = np.eye(3)
    R[a, a] = np.cos(t)
    R[a, b] = -np.sin(t)
    R[b, a] = np.sin(t)
    R[b, b] = np.cos(t)
    return R


def rotation_from_angles(alpha=0.0, beta=0.0, gamma=0.0) -> np.ndarray:
    """R = R_xy(alpha) @ R_zx(beta) @ R_zy(gamma).

    This is the order in which the angles are estimated: alpha on the raw
    data, beta after undoing alpha, gamma after undoing alpha and beta.
    """
    return (plane_rotation(alpha, "xy") @ plane_rotation(beta, "zx")
            @ plane_rotation(gamma, "zy"))


def homogeneous(R=None, t=None) -> np.ndarray:
    A = np.eye(4)
    if R is not None:
        A[:3, :3] = np.asarray(R, float)
    if t is not None:
        A[:3, 3] = np.asarray(t, float)
    return A


def translation(t) -> np.ndarray:
    return homogeneous(t=t)


def about_center(R, center) -> np.ndarray:
    """p -> R (p - c) + c."""
    c = np.asarray(center, float)
    R = np.asarray(R, float)
    return homogeneous(R, c - R @ c)


def compose(*mats) -> np.ndarray:
    """compose(A, B, C) = A @ B @ C, i.e. C is applied to a point first."""
    return reduce(np.matmul, [np.asarray(m, float) for m in mats], np.eye(4))


def volume_center(shape_zyx, voxel_size) -> np.ndarray:
    """Physical position of the volume centre (voxel centres at i * v)."""
    return (np.asarray(shape_zyx, float) - 1.0) / 2.0 * np.asarray(voxel_size, float)


def to_voxel(A_phys, voxel_size, out_offset=None) -> np.ndarray:
    """Voxel-space matrix: output voxel index -> input voxel index.

    ``out_offset`` (voxels) shifts the output grid, e.g. for a cropped output
    whose index 0 corresponds to full-grid index ``out_offset``.
    """
    v = np.asarray(voxel_size, float)
    V = np.diag(np.r_[v, 1.0])
    Vinv = np.diag(np.r_[1.0 / v, 1.0])
    M = Vinv @ np.asarray(A_phys, float) @ V
    if out_offset is not None:
        M = M @ translation(np.asarray(out_offset, float))
    return M


def drift_matrix(shape_zyx, voxel_size, *, alpha=0.0, beta=0.0, gamma=0.0,
                 shift_zyx=(0.0, 0.0, 0.0)) -> np.ndarray:
    """A = about_center(R(alpha, beta, gamma)) @ T(shift).

    ``shift_zyx`` (physical) is the translation measured *after* the rotation
    has been undone, which is how the pipeline estimates it.
    """
    c = volume_center(shape_zyx, voxel_size)
    return compose(about_center(rotation_from_angles(alpha, beta, gamma), c),
                   translation(shift_zyx))


# ---------------------------------------------------------------------------
# Valid region (crop)
# ---------------------------------------------------------------------------

def _corners(lo, hi):
    return np.array(list(itertools.product(*zip(lo, hi))), float)


def valid_output_box(mats_vox, in_shape, max_iter=None):
    """Largest axis-aligned output box valid for every frame.

    ``mats_vox`` are voxel-space matrices (output index -> input index) on the
    full output grid. A box is valid when all 8 corners map inside the input
    volume for every frame; the image of a box under an affine map is convex,
    so this guarantees the whole box is valid. Faces are moved inwards one
    voxel at a time until no corner violates (exact for translations,
    conservative for small rotations).

    Returns ``(lo, hi)`` integer arrays, ``hi`` exclusive.
    """
    in_shape = np.asarray(in_shape, float)
    upper = in_shape - 1.0
    lo = np.zeros(3)
    hi = upper.copy()                 # inclusive
    eps = 1e-6
    mats = [np.asarray(m, float) for m in mats_vox]
    max_iter = int(max_iter or in_shape.sum() + 10)
    for _ in range(max_iter):
        if np.any(hi < lo):
            break
        corners = _corners(lo, hi)            # (8, 3)
        move_lo = np.zeros(3, bool)
        move_hi = np.zeros(3, bool)
        for M in mats:
            mapped = corners @ M[:3, :3].T + M[:3, 3]
            bad = (mapped < -eps) | (mapped > upper + eps)       # (8, 3)
            for ci, k in zip(*np.nonzero(bad)):
                # Blame the output face on the same axis as the violation
                # (exact for translations, a good heuristic for small angles).
                if corners[ci, k] == lo[k] and corners[ci, k] != hi[k]:
                    move_lo[k] = True
                elif corners[ci, k] == hi[k] and corners[ci, k] != lo[k]:
                    move_hi[k] = True
                else:  # degenerate axis; shrink from both sides
                    move_lo[k] = move_hi[k] = True
        if not (move_lo.any() or move_hi.any()):
            return lo.astype(int), hi.astype(int) + 1
        lo = lo + move_lo
        hi = hi - move_hi
    raise ValueError(
        "No output region is valid for every frame: the drift is larger "
        "than the image. Disable cropping or check the estimated drift."
    )


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------

def to_json(transforms, *, voxel_size, shape_zyx, extra=None) -> str:
    doc = {
        "convention": (
            "4x4 drift matrices A_t, physical units, (z, y, x) order; "
            "registered(p) = raw_t(A_t @ p)"
        ),
        "voxel_size_zyx": [float(v) for v in voxel_size],
        "shape_zyx": [int(s) for s in shape_zyx],
        "transforms": [np.asarray(A, float).tolist() for A in transforms],
    }
    if extra:
        doc.update(extra)
    return json.dumps(doc, indent=2)


def from_json(text: str) -> dict:
    doc = json.loads(text)
    doc["transforms"] = np.asarray(doc["transforms"], float)
    return doc
