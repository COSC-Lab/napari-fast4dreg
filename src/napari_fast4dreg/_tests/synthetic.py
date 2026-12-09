"""Synthetic data with known drift, for round-trip tests.

Everything here is plain numpy/scipy and deliberately independent of the
package code, so it can act as an oracle (and also runs against older
versions of the package for baseline comparisons).

Conventions used by the helpers (zyx order everywhere):

* A *drift matrix* ``A`` is a 4x4 homogeneous matrix in physical units that
  maps reference-frame coordinates to raw-frame coordinates: the content at
  physical position ``p`` in the reference frame appears at ``A @ p`` in the
  drifted frame.
* A rotation in plane ``(a, b)`` by ``theta`` turns the ``+a`` axis towards
  the ``+b`` axis. Planes: ``xy`` = (y, x), ``zx`` = (z, x), ``zy`` = (z, y).
"""

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter

PLANE_AXES = {"xy": (1, 2), "zx": (0, 2), "zy": (0, 1)}


def blobs(shape, n=200, sigma=2.0, seed=0, margin=0.2, amplitude=1000.0):
    """Random Gaussian blobs, kept away from the borders by ``margin``."""
    rng = np.random.default_rng(seed)
    vol = np.zeros(shape, np.float32)
    lo = [int(s * margin) if s > 4 else 0 for s in shape]
    hi = [max(lo_i + 1, int(s * (1 - margin))) if s > 4 else s
          for lo_i, s in zip(lo, shape)]
    for _ in range(n):
        idx = tuple(int(rng.integers(a, b)) for a, b in zip(lo, hi))
        vol[idx] += amplitude * rng.uniform(0.5, 1.5)
    if np.isscalar(sigma):
        sigma = [sigma] * len(shape)
    sigma = [0 if s == 1 else sg for s, sg in zip(shape, sigma)]
    vol = gaussian_filter(vol, sigma)
    return (vol / vol.max() * amplitude).astype(np.float32)


def rotation_zyx(plane, theta_deg):
    """3x3 rotation in zyx coordinates turning +a towards +b."""
    a, b = PLANE_AXES[plane]
    t = np.deg2rad(theta_deg)
    R = np.eye(3)
    R[a, a] = np.cos(t)
    R[a, b] = -np.sin(t)
    R[b, a] = np.sin(t)
    R[b, b] = np.cos(t)
    return R


def drift_matrix(shape, voxel_size=(1.0, 1.0, 1.0), R=None, d=(0.0, 0.0, 0.0)):
    """Physical drift matrix: p -> R (p - c) + c + d, c = volume centre."""
    v = np.asarray(voxel_size, float)
    c = (np.asarray(shape, float) - 1) / 2 * v
    R = np.eye(3) if R is None else np.asarray(R, float)
    A = np.eye(4)
    A[:3, :3] = R
    A[:3, 3] = c - R @ c + np.asarray(d, float)
    return A


def apply_drift(vol, A, voxel_size=(1.0, 1.0, 1.0), order=3):
    """Return the drifted frame f with f(A p) = vol(p).

    scipy's affine_transform pulls: out[o] = in[M o + offset], so we pass the
    voxel-space inverse of A.
    """
    v = np.asarray(voxel_size, float)
    V = np.diag(np.r_[v, 1.0])
    Vinv = np.diag(np.r_[1.0 / v, 1.0])
    M = Vinv @ np.linalg.inv(A) @ V
    out = affine_transform(
        vol.astype(np.float32), M[:3, :3], offset=M[:3, 3],
        order=order, mode="constant", cval=0.0,
    )
    return np.clip(out, 0, None).astype(np.float32)


def central_corr(a, b, frac=0.15):
    """Pearson correlation over the central region (ignores zero-filled borders)."""
    sl = tuple(
        slice(int(s * frac), s - int(s * frac)) if s >= 8 else slice(None)
        for s in a.shape
    )
    a = np.asarray(a, np.float64)[sl].ravel()
    b = np.asarray(b, np.float64)[sl].ravel()
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0
