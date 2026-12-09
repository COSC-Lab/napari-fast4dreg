"""Seam-free tiled resampling of volumes under an affine (rigid) transform.

``out[o] = in[M @ o]`` (trilinear, zero outside), where ``M`` maps output
voxel indices to input voxel indices (see ``_transforms.to_voxel``).

The output is processed tile by tile. For each output tile the 8 corners are
mapped through ``M`` to find the input region it needs, that region plus a
1-voxel halo is read (zero-filled outside the volume), and the tile is
interpolated from it. Every output voxel sees all the input it depends on,
so the result does not depend on the tile size: no seams, bounded memory.
"""

from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn.functional as F

from ._device import DeviceInfo, device_semaphore, probe, resolve_device

__all__ = ["resample_volume", "resample_array", "project", "tile_grid", "DEFAULT_TILE"]

DEFAULT_TILE = (64, 256, 256)
SAMPLE_VOXELS = 1 << 22         # voxels interpolated per step inside a tile (~4 M)


def tile_grid(shape_zyx, tile, region=None):
    """Tiles of the regular grid with origin 0 and step ``tile`` that meet
    ``region`` (default: the whole shape). Yields ``(o0, o1)`` clipped to it."""
    shape = tuple(int(s) for s in shape_zyx)
    r0, r1 = region if region is not None else ((0, 0, 0), shape)
    ranges = []
    for a, b, t in zip(r0, r1, tile):
        a, b, t = int(a), int(b), max(1, int(t))
        ranges.append([(max(s, a), min(s + t, b)) for s in range((a // t) * t, b, t)])
    for idx in itertools.product(*[range(len(r)) for r in ranges]):
        yield (tuple(ranges[k][i][0] for k, i in enumerate(idx)),
               tuple(ranges[k][i][1] for k, i in enumerate(idx)))


def _corner_bbox(M, o0, o1):
    """Input index bounding box [lo, hi) needed by output tile [o0, o1)."""
    corners = np.array(list(itertools.product(*[(a, b - 1) for a, b in zip(o0, o1)])), float)
    mapped = corners @ M[:3, :3].T + M[:3, 3]
    lo = np.floor(mapped.min(axis=0)).astype(np.int64) - 1
    hi = np.floor(mapped.max(axis=0)).astype(np.int64) + 2
    return lo, hi


def _fetch_slab(read, in_shape, lo, hi):
    """Read input[lo:hi] as float32, zero-filled outside the volume."""
    slab = np.zeros(tuple(int(x) for x in hi - lo), np.float32)
    clo = np.maximum(lo, 0)
    chi = np.minimum(hi, np.asarray(in_shape))
    if np.any(chi <= clo):
        return slab, False
    dst = tuple(slice(int(a - o), int(b - o)) for a, b, o in zip(clo, chi, lo))
    src = tuple(slice(int(a), int(b)) for a, b in zip(clo, chi))
    slab[dst] = read(src)
    return slab, True


def _local_coords(M, o0, shape, lo, device):
    """Input coordinates (relative to the slab origin) of an output tile."""
    lin = np.asarray(M[:3, :3], float)
    off = lin @ np.asarray(o0, float) + M[:3, 3] - np.asarray(lo, float)
    ax = [torch.arange(int(n), dtype=torch.float32, device=device) for n in shape]
    coords = []
    for k in range(3):
        coords.append(
            float(lin[k, 0]) * ax[0][:, None, None]
            + float(lin[k, 1]) * ax[1][None, :, None]
            + float(lin[k, 2]) * ax[2][None, None, :]
            + float(off[k])
        )
    return coords


def _sample_grid_sample(slab: torch.Tensor, coords) -> torch.Tensor:
    d, h, w = slab.shape
    gz = coords[0] * (2.0 / (d - 1)) - 1.0
    gy = coords[1] * (2.0 / (h - 1)) - 1.0
    gx = coords[2] * (2.0 / (w - 1)) - 1.0
    grid = torch.stack([gx, gy, gz], dim=-1)[None]
    out = F.grid_sample(slab[None, None], grid, mode="bilinear",
                        padding_mode="zeros", align_corners=True)
    return out[0, 0]


def _sample_gather(slab: torch.Tensor, coords, chunk: int = 1 << 22) -> torch.Tensor:
    """Trilinear interpolation by explicit gathers (works on any device)."""
    d, h, w = slab.shape
    flat = slab.reshape(-1)
    cz, cy, cx = (c.reshape(-1) for c in coords)
    out = torch.empty_like(cz)
    for s in range(0, cz.numel(), chunk):
        z, y, x = cz[s:s + chunk], cy[s:s + chunk], cx[s:s + chunk]
        valid = (z >= 0) & (z <= d - 1) & (y >= 0) & (y <= h - 1) & (x >= 0) & (x <= w - 1)
        z0 = torch.floor(z).clamp(0, d - 2)
        y0 = torch.floor(y).clamp(0, h - 2)
        x0 = torch.floor(x).clamp(0, w - 2)
        fz = (z - z0).clamp(0, 1)
        fy = (y - y0).clamp(0, 1)
        fx = (x - x0).clamp(0, 1)
        base = (z0.long() * h + y0.long()) * w + x0.long()

        def g(dz, dy, dx, base=base):
            return flat[base + (dz * h + dy) * w + dx]

        v = ((g(0, 0, 0) * (1 - fx) + g(0, 0, 1) * fx) * (1 - fy)
             + (g(0, 1, 0) * (1 - fx) + g(0, 1, 1) * fx) * fy) * (1 - fz) \
            + ((g(1, 0, 0) * (1 - fx) + g(1, 0, 1) * fx) * (1 - fy)
               + (g(1, 1, 0) * (1 - fx) + g(1, 1, 1) * fx) * fy) * fz
        out[s:s + chunk] = torch.where(valid, v, torch.zeros_like(v))
    return out.reshape(coords[0].shape)


def _cast(arr: np.ndarray, dtype) -> np.ndarray:
    dtype = np.dtype(dtype)
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        return np.clip(np.rint(arr), info.min, info.max).astype(dtype)
    if dtype.kind == "b":
        return arr > 0.5
    return arr.astype(dtype, copy=False)


def _sample_tile(st, M, o0, shape, lo, use_grid_sample, device):
    """Interpolate one output tile from the slab ``st`` in bounded steps.

    The coordinate grids cost about six float32 values per voxel, so the tile
    is processed in pieces of at most ``SAMPLE_VOXELS`` voxels along its
    first axes.
    """
    out = torch.empty(tuple(int(n) for n in shape), dtype=torch.float32, device=device)
    plane = max(1, int(shape[1]) * int(shape[2]))
    if plane <= SAMPLE_VOXELS:
        dz = max(1, SAMPLE_VOXELS // plane)
        pieces = [((z, 0), (min(z + dz, shape[0]), shape[1])) for z in range(0, shape[0], dz)]
    else:
        dy = max(1, SAMPLE_VOXELS // max(1, int(shape[2])))
        pieces = [((z, y), (z + 1, min(y + dy, shape[1])))
                  for z in range(shape[0]) for y in range(0, shape[1], dy)]
    for (z0, y0), (z1, y1) in pieces:
        sub = (z1 - z0, y1 - y0, shape[2])
        coords = _local_coords(M, (o0[0] + z0, o0[1] + y0, o0[2]), sub, lo, device)
        vals = _sample_grid_sample(st, coords) if use_grid_sample else _sample_gather(st, coords)
        out[z0:z1, y0:y1] = vals
    return out


def resample_volume(read, in_shape, M, out_shape, *, device: DeviceInfo,
                    tile_shape=DEFAULT_TILE, out_dtype=np.float32,
                    use_grid_sample: bool | None = None, region=None, sink=None):
    """Resample one 3D volume, tile by tile.

    ``read(slices) -> ndarray`` returns ``input[slices]`` (any dtype); it is
    only called for regions inside the volume. ``M`` is the 4x4 voxel-space
    matrix (output index -> input index).

    Tiles lie on the regular grid with origin 0 and step ``tile_shape``
    (``None``: one tile), intersected with ``region = (o0, o1)`` (default:
    the whole output). Each tile reads only the input it needs.

    With ``sink``, every finished tile is handed to ``sink(o0, o1, tile)``
    and dropped, so memory is one tile; nothing is returned. Without it the
    region is assembled and returned (for small volumes and tests).
    """
    in_shape = tuple(int(s) for s in in_shape)
    out_shape = tuple(int(s) for s in out_shape)
    M = np.asarray(M, float)
    r0, r1 = region if region is not None else ((0, 0, 0), out_shape)
    r0 = tuple(int(a) for a in r0)
    r1 = tuple(int(b) for b in r1)
    rshape = tuple(b - a for a, b in zip(r0, r1))
    out = None
    if sink is None:
        out = np.zeros(rshape, dtype=out_dtype)
    if min(rshape) <= 0:
        return out
    tile = rshape if tile_shape is None else tuple(max(1, int(t)) for t in tile_shape)
    if use_grid_sample is None:
        use_grid_sample = probe(device.id).grid_sample_3d
    tdev = device.torch_device

    grid_region = (r0, r1)
    if tile_shape is None:            # one tile = the region itself
        tiles = [(r0, r1)]
    else:
        tiles = tile_grid(out_shape, tile, grid_region)
    for o0, o1 in tiles:
        shape = tuple(b - a for a, b in zip(o0, o1))
        lo, hi = _corner_bbox(M, o0, o1)
        slab, has_data = _fetch_slab(read, in_shape, lo, hi)
        if has_data:
            with device_semaphore(device), torch.no_grad():
                st = torch.from_numpy(slab).to(tdev)
                del slab
                res = _sample_tile(st, M, o0, shape, lo, use_grid_sample, tdev).cpu().numpy()
            res = _cast(res, out_dtype)
        else:
            res = np.zeros(shape, dtype=out_dtype)
        if sink is not None:
            sink(o0, o1, res)
        else:
            out[tuple(slice(a - b0, c - b0) for a, c, b0 in zip(o0, o1, r0))] = res
    return out


def resample_array(vol, M, out_shape=None, *, device="cpu",
                   tile_shape=DEFAULT_TILE, out_dtype=None,
                   use_grid_sample: bool | None = None) -> np.ndarray:
    """Convenience wrapper for an in-memory 3D numpy array."""
    vol = np.asarray(vol)
    dev = device if isinstance(device, DeviceInfo) else resolve_device(device)
    return resample_volume(
        lambda sl: vol[sl], vol.shape, M, out_shape or vol.shape, device=dev,
        tile_shape=tile_shape, out_dtype=out_dtype or vol.dtype,
        use_grid_sample=use_grid_sample,
    )


def project(vol: np.ndarray, axis: int, kind: str = "average") -> np.ndarray:
    """Projection of a numpy volume along ``axis`` as float32."""
    kind = kind.lower()
    if kind in ("average", "mean"):
        return np.mean(vol, axis=axis, dtype=np.float32)
    if kind == "max":
        return np.max(vol, axis=axis).astype(np.float32)
    if kind == "median":
        return np.median(vol, axis=axis).astype(np.float32)
    if kind == "min":
        return np.min(vol, axis=axis).astype(np.float32)
    raise ValueError(f"Unknown projection type: {kind}")
