"""Drift estimation in torch: sub-pixel translation and in-plane rotation.

Sign convention: every estimator returns the *content shift* of ``mov``
relative to ``ref`` (drift), i.e. ``mov(x) ~= ref(x - d)`` for a translation
and "content rotated by +theta, turning +a towards +b" for a rotation in the
(a, b) = (rows, cols) plane of the 2D arrays. See ``_transforms``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "phase_correlation",
    "coarse_to_fine_shift",
    "estimate_rotation",
    "resize_isotropic",
    "estimate_series",
]


def _as_tensor(a, device) -> torch.Tensor:
    if isinstance(a, torch.Tensor):
        return a.to(device=device, dtype=torch.float32)
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)


def _tukey_1d(n: int, alpha: float) -> np.ndarray:
    if n < 3 or alpha <= 0:
        return np.ones(n)
    alpha = min(alpha, 1.0)
    x = np.linspace(0.0, 1.0, n)
    w = np.ones(n)
    left = x < alpha / 2
    right = x > 1 - alpha / 2
    w[left] = 0.5 * (1 + np.cos(np.pi * (2 * x[left] / alpha - 1)))
    w[right] = 0.5 * (1 + np.cos(np.pi * (2 * x[right] / alpha - 2 / alpha + 1)))
    return w


def tukey_window(shape, alpha, device) -> torch.Tensor:
    w = np.ones(())
    for n in shape:
        w = np.multiply.outer(w, _tukey_1d(int(n), alpha))
    return torch.as_tensor(w, dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# Phase correlation (port of the scikit-image algorithm, Guizar-Sicairos
# upsampled DFT for sub-pixel precision)
# ---------------------------------------------------------------------------

def _upsampled_dft(data: torch.Tensor, region: int, factor: int, offsets) -> torch.Tensor:
    dev = data.device
    for n_items, off in list(zip(data.shape, offsets))[::-1]:
        freqs = torch.fft.fftfreq(n_items, d=float(factor), device=dev).to(torch.float32)
        k = (torch.arange(region, device=dev, dtype=torch.float32) - float(off))[:, None] * freqs[None, :]
        phase = -2.0 * math.pi * k
        kernel = torch.complex(torch.cos(phase), torch.sin(phase))
        data = torch.tensordot(kernel, data, dims=([1], [data.ndim - 1]))
    return data


def _shift_from_cross_power(product: torch.Tensor, upsample_factor: int):
    """Shift (scikit-image convention: register mov onto ref) and confidence.

    ``product`` is F(ref) * conj(F(mov)). Confidence is the z-score of the
    correlation peak, (max - mean) / std, on the integer-pixel surface.
    """
    shape = np.array(product.shape)
    cc = torch.fft.ifftn(product).abs()
    if not float(cc.max().item()) > 0:      # empty / uniform frame: nothing to measure
        return np.zeros(len(shape)), 0.0
    peak = int(torch.argmax(cc).item())
    conf = float(((cc.max() - cc.mean()) / (cc.std() + 1e-12)).item())
    maxima = np.array(np.unravel_index(peak, tuple(shape)), dtype=float)
    mid = np.trunc(shape / 2)
    wrap = maxima > mid
    maxima[wrap] -= shape[wrap]

    shifts = maxima
    if upsample_factor > 1:
        uf = float(upsample_factor)
        shifts = np.round(maxima * uf) / uf
        region = int(math.ceil(uf * 1.5))
        dftshift = np.trunc(region / 2.0)
        offsets = dftshift - shifts * uf
        up = _upsampled_dft(product.conj(), region, int(uf), offsets).conj().abs()
        idx = np.array(np.unravel_index(int(torch.argmax(up).item()), tuple(up.shape)), float)
        shifts = shifts + (idx - dftshift) / uf
    shifts = np.where(shape == 1, 0.0, shifts)
    return shifts, conf


def phase_correlation(ref, mov, *, device="cpu", upsample_factor: int = 20,
                      window_alpha: float = 0.2):
    """Translation of ``mov`` relative to ``ref`` (content shift) in pixels.

    Plain cross-correlation of mean-subtracted, Tukey-windowed images with
    upsampled-DFT refinement (1/``upsample_factor`` px). Works for any ndim.
    Returns ``(shift ndarray, confidence)``.
    """
    with torch.no_grad():
        r = _as_tensor(ref, device)
        m = _as_tensor(mov, device)
        win = tukey_window(r.shape, window_alpha, r.device)
        R = torch.fft.fftn((r - r.mean()) * win)
        M = torch.fft.fftn((m - m.mean()) * win)
        shift, conf = _shift_from_cross_power(R * M.conj(), upsample_factor)
    return -shift, conf


# ---------------------------------------------------------------------------
# Rotation (Fourier-Mellin, rotation only)
# ---------------------------------------------------------------------------

def resize_isotropic(img: torch.Tensor, spacing, max_size: int = 1024):
    """Resample a 2D image to square pixels, longest side <= ``max_size``."""
    sa, sb = float(spacing[0]), float(spacing[1])
    na, nb = img.shape
    ext_a, ext_b = na * sa, nb * sb
    s = max(min(sa, sb), max(ext_a, ext_b) / max_size)
    ta = max(2, int(round(ext_a / s)))
    tb = max(2, int(round(ext_b / s)))
    if (ta, tb) == (na, nb):
        return img, (sa, sb)
    x = img[None, None]
    fa, fb = max(1, na // ta), max(1, nb // tb)
    if fa > 1 or fb > 1:  # anti-alias before shrinking
        x = F.avg_pool2d(x, kernel_size=(fa, fb), stride=(fa, fb))
    x = F.interpolate(x, size=(ta, tb), mode="bilinear", align_corners=False)
    return x[0, 0], (ext_a / ta, ext_b / tb)


def _polar_log_spectrum(img: torch.Tensor, n_angles: int, n_radii: int,
                        rmin: float, rmax: float) -> torch.Tensor:
    """log|FFT| of ``img`` (zero-padded square) sampled on a polar grid.

    Rows are radii (cycles/pixel), columns are angles in [0, 180) degrees.
    """
    na, nb = img.shape
    n = max(na, nb)
    n += n % 2
    pad = torch.zeros((n, n), dtype=img.dtype, device=img.device)
    oa, ob = (n - na) // 2, (n - nb) // 2
    pad[oa:oa + na, ob:ob + nb] = img
    spec = torch.log1p(torch.fft.fftshift(torch.fft.fft2(pad)).abs())

    dev = img.device
    theta = torch.arange(n_angles, device=dev, dtype=torch.float32) * (math.pi / n_angles)
    rho = torch.linspace(rmin, rmax, n_radii, device=dev, dtype=torch.float32)
    c = float(n // 2)
    ra = c + rho[:, None] * n * torch.cos(theta)[None, :]   # row (axis a)
    rb = c + rho[:, None] * n * torch.sin(theta)[None, :]   # col (axis b)
    grid = torch.stack([2 * rb / (n - 1) - 1, 2 * ra / (n - 1) - 1], dim=-1)[None]
    polar = F.grid_sample(spec[None, None], grid, mode="bilinear",
                          padding_mode="zeros", align_corners=True)[0, 0]
    return polar - polar.mean(dim=1, keepdim=True)


def estimate_rotation(ref, mov, *, spacing=(1.0, 1.0), device="cpu",
                      n_angles: int = 720, n_radii: int = 128,
                      rmin: float = 0.02, rmax: float = 0.45,
                      max_size: int = 1024, upsample_factor: int = 10,
                      window_alpha: float = 0.5):
    """In-plane rotation of ``mov`` relative to ``ref`` (degrees, drift).

    Fourier-Mellin (rotation part): the magnitude spectrum is translation
    invariant and rotates with the image, so the angle is a shift along the
    angle axis of its polar resampling. Uses the whole (rectangular)
    projection after resampling it to square pixels; only frequencies the
    coarser axis actually resolved are compared. The magnitude spectrum
    has 180 degree symmetry, so the result is in [-90, 90).
    Returns ``(theta_deg, confidence)``.
    """
    with torch.no_grad():
        r = _as_tensor(ref, device)
        m = _as_tensor(mov, device)
        r, new_spacing = resize_isotropic(r, spacing, max_size)
        m, _ = resize_isotropic(m, spacing, max_size)
        # Above the coarse axis' original Nyquist the resized spectrum holds only
        # interpolation artefacts, which are tied to the pixel grid and do not
        # rotate; they would pull the estimate towards 0.
        nyquist = 0.5 * max(new_spacing) / max(float(spacing[0]), float(spacing[1]))
        rmax = min(rmax, 0.9 * nyquist)
        rmin = min(rmin, 0.5 * rmax)
        win = tukey_window(r.shape, window_alpha, r.device)
        pr = _polar_log_spectrum((r - r.mean()) * win, n_angles, n_radii, rmin, rmax)
        pm = _polar_log_spectrum((m - m.mean()) * win, n_angles, n_radii, rmin, rmax)
        product = (torch.fft.fft(pr, dim=1) * torch.fft.fft(pm, dim=1).conj()).sum(dim=0)
        shift, conf = _shift_from_cross_power(product, upsample_factor)
    theta = -float(shift[0]) * 180.0 / n_angles
    theta = (theta + 90.0) % 180.0 - 90.0
    return theta, conf


# ---------------------------------------------------------------------------
# Translation of images too large to hold whole (coarse to fine)
# ---------------------------------------------------------------------------

def _weighted_median(values, weights):
    order = np.argsort(values)
    v, w = np.asarray(values)[order], np.asarray(weights, float)[order]
    if not np.any(w > 0):
        return float(np.median(v))
    cum = np.cumsum(w)
    return float(v[np.searchsorted(cum, 0.5 * cum[-1])])


def _patch_candidates(lo, hi, psize, max_per_axis=16):
    axes = []
    for a, b, p in zip(lo, hi, psize):
        n = min(max_per_axis, max(1, int(math.ceil((b - a) / max(1, p // 2))) + 1))
        axes.append(np.unique(np.linspace(a, b, n).round().astype(int)))
    grids = np.meshgrid(*axes, indexing="ij")
    return np.stack([g.ravel() for g in grids], axis=1)


def coarse_to_fine_shift(prev_ref, prev_mov, factors, read_ref, read_mov, full_shape, *,
                         device="cpu", patch: int = 512, n_patches: int = 4,
                         upsample_factor: int = 20):
    """Content shift of ``mov`` vs ``ref`` without loading either whole.

    1. Coarse: phase correlation of the block-mean previews (``factors`` per
       axis), scaled to full resolution.
    2. Fine: phase correlation on up to ``n_patches`` full-resolution patches
       (``patch`` px per axis, or the whole axis if shorter), read with
       ``read_ref(slices)`` / ``read_mov(slices)``. The moving patch is taken
       at the coarse offset, so each patch measures only the residual. The
       patches with the most structure (preview variance) are used.

    Returns ``(shift, confidence)`` in full-resolution pixels; the confidence
    is the median patch confidence (the coarse one if no patch was usable).
    """
    factors = np.asarray(factors, float)
    shape = np.asarray(full_shape, int)
    s_prev, conf = phase_correlation(prev_ref, prev_mov, device=device,
                                     upsample_factor=upsample_factor)
    coarse = np.asarray(s_prev, float) * factors
    psize = np.minimum(shape, int(patch))
    full_axis = psize >= shape
    # Axes shorter than a patch are read whole; their shift is measured directly.
    k = np.where(full_axis, 0, np.round(coarse)).astype(int)
    lo = np.maximum(0, -k)
    hi = shape - psize - np.maximum(0, k)
    if np.any(hi < lo):
        return coarse, conf

    prev = np.asarray(prev_ref, np.float32)
    scored = []
    for p in _patch_candidates(lo, hi, psize):
        win = tuple(slice(int(a // f), max(int(a // f) + 1, int((a + n) // f)))
                    for a, n, f in zip(p, psize, factors))
        part = prev[win]
        scored.append((float(part.var()) if part.size else 0.0, p))
    scored.sort(key=lambda x: -x[0])

    chosen = []
    for score, p in scored:
        if len(chosen) >= n_patches or score <= 0:
            break
        overlap = [np.prod(np.clip(psize - np.abs(p - q), 0, None)) / np.prod(psize)
                   for q in chosen]
        if all(o <= 0.25 for o in overlap):
            chosen.append(p)

    res, confs = [], []
    for p in chosen:
        sl_ref = tuple(slice(int(a), int(a + n)) for a, n in zip(p, psize))
        sl_mov = tuple(slice(int(a + kk), int(a + kk + n)) for a, kk, n in zip(p, k, psize))
        r, c = phase_correlation(read_ref(sl_ref), read_mov(sl_mov), device=device,
                                 upsample_factor=upsample_factor)
        r = np.asarray(r, float)
        if c > 0 and np.all(np.abs(np.where(full_axis, 0, r)) < psize / 4):
            res.append(r)
            confs.append(c)
    if not res:
        return coarse, conf
    res = np.array(res)
    fine = np.array([_weighted_median(res[:, ax], confs) for ax in range(res.shape[1])])
    return k + fine, float(np.median(confs))


# ---------------------------------------------------------------------------
# Time series
# ---------------------------------------------------------------------------

def estimate_series(get_frame: Callable[[int], np.ndarray], n: int, mode: str,
                    pair_fn: Callable, zero):
    """Run ``pair_fn(ref, mov) -> (value, confidence)`` over a time series.

    ``relative``: consecutive pairs, accumulated. ``first_frame``: every frame
    against frame 0. Returns ``(values, confidences)`` with frame 0 = ``zero``.
    """
    zero = np.asarray(zero, float)
    values = [zero.copy()]
    confs = [float("inf")]
    if n <= 1:
        return np.array(values), np.array(confs)
    mode = mode.lower().replace(" ", "_")
    if mode == "relative":
        prev = get_frame(0)
        for t in range(1, n):
            cur = get_frame(t)
            v, c = pair_fn(prev, cur)
            values.append(values[-1] + np.asarray(v, float))
            confs.append(float(c))
            prev = cur
    elif mode == "first_frame":
        ref = get_frame(0)
        for t in range(1, n):
            v, c = pair_fn(ref, get_frame(t))
            values.append(np.asarray(v, float))
            confs.append(float(c))
    else:
        raise ValueError(f"Unknown reference mode: {mode!r} (use 'relative' or 'first_frame')")
    return np.array(values), np.array(confs)
