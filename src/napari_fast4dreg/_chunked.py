"""Chunk planning and chunk-wise reductions with bounded memory.

Nothing here ever holds a whole (z, y, x) volume or a whole (y, x) plane:

* ``tile_plan`` picks the output tile (= output shard) within a byte budget.
* ``block_plan`` picks the regular block grid the input is read in: the
  input's own chunks, split when too large and merged when tiny.
* ``projection_arrays`` turns a reference volume (dask, any regular block
  grid) into XY / ZX projections by tree reductions over its blocks, plus
  the block-mean proxy when the blocks are aligned to the proxy factors.
* ``median_columns`` computes exact median projections from column reads.
* ``preview`` block-means a stored 2D projection to a small image in bands.
"""

from __future__ import annotations

import math

import dask.array as da
import numpy as np

from ._resample import project, tile_grid  # noqa: F401  (re-exported)

__all__ = [
    "MiB",
    "INNER",
    "inner_chunks",
    "tile_plan",
    "block_plan",
    "shard_for",
    "tile_grid",
    "reduce_projection",
    "block_proxy",
    "median_column_tiles",
    "median_columns",
    "preview_factors",
    "preview",
]

MiB = 1 << 20
INNER = (32, 256, 256)           # inner (zarr) chunk, upper bound per axis


def _prod(xs):
    return int(np.prod([int(x) for x in xs], dtype=np.int64))


def _round_up(a, m):
    return -(-int(a) // int(m)) * int(m)


def inner_chunks(shape_zyx, budget_bytes=None, itemsize=4, inner=None):
    """Inner chunk shape: at most ``inner`` (default ``INNER``) and the shape,
    halved on its largest axis until it fits in ``budget_bytes``."""
    c = [max(1, min(int(a), int(s))) for a, s in zip(inner or INNER, shape_zyx)]
    if budget_bytes:
        vox = max(1, int(budget_bytes) // int(itemsize))
        while _prod(c) > vox and max(c) > 1:
            i = int(np.argmax(c))
            c[i] = max(1, c[i] // 2)
    return tuple(c)


def shard_for(block, shape, inner):
    """Shard shape for a block grid: the block, rounded up to the inner chunk
    when the block spans the whole axis (zarr needs shard % chunk == 0)."""
    return tuple(_round_up(b, c) for b, c in zip(block, inner))


def tile_plan(shape_zyx, budget_bytes=64 * MiB, itemsize=4, inner=None):
    """Output tile (= shard) and inner chunk for a volume of ``shape_zyx``.

    The tile is a multiple of the inner chunk on every axis, holds at most
    ``budget_bytes`` (``itemsize`` bytes per voxel, float32 by default) and is
    kept close to cubic in voxels: thin stacks get flat tiles, deep stacks
    tall ones. Returns ``(tile, inner)``.
    """
    shape = tuple(max(1, int(s)) for s in shape_zyx)
    inner = inner_chunks(shape, budget_bytes, itemsize, inner)
    cap = tuple(_round_up(s, c) for s, c in zip(shape, inner))
    vox = max(1, int(budget_bytes) // int(itemsize))

    def eff(t):
        return _prod(min(a, s) for a, s in zip(t, shape))

    tile = list(inner)
    while True:
        for i in sorted(range(3), key=lambda k: min(tile[k], shape[k])):
            if tile[i] >= cap[i]:
                continue
            cand = list(tile)
            cand[i] = min(cap[i], tile[i] + inner[i])
            if eff(cand) <= vox:
                tile = cand
                break
        else:
            break
    return tuple(tile), inner


def block_plan(native_zyx, shape_zyx, budget_bytes=64 * MiB, itemsize=4, inner=None,
               multiple_of=(1, 1, 1)):
    """Regular (z, y, x) block grid for reading the input chunk-wise.

    Starts from the input's own chunk size, splits blocks that exceed the
    budget, merges tiny ones up to about half of it, and keeps every block a
    multiple of the inner chunk and of ``multiple_of`` (proxy factors), or
    the whole axis. Returns ``(block, inner)``.
    """
    shape = tuple(max(1, int(s)) for s in shape_zyx)
    inner = inner_chunks(shape, budget_bytes, itemsize, inner)
    step = tuple(c * m // math.gcd(c, m) for c, m in zip(inner, multiple_of))
    vox = max(1, int(budget_bytes) // int(itemsize))

    def snap(b, i):
        if b >= shape[i]:
            return shape[i]
        return max(step[i], (int(b) // step[i]) * step[i])

    b = [snap(max(1, int(n)), i) for i, n in enumerate(native_zyx)]

    def eff(bb):
        return _prod(min(a, s) for a, s in zip(bb, shape))

    while eff(b) > vox:                                   # split
        cands = [i for i in range(3) if b[i] > step[i] and b[i] > 1]
        if not cands:
            break
        i = max(cands, key=lambda k: min(b[k], shape[k]))
        b[i] = snap(min(b[i], shape[i]) // 2, i)
    while eff(b) * 2 <= vox:                              # merge
        cands = [i for i in range(3) if b[i] < shape[i]]
        if not cands:
            break
        i = min(cands, key=lambda k: b[k])
        new = snap(b[i] * 2, i)
        cand = list(b)
        cand[i] = new
        if new == b[i] or eff(cand) > vox:
            break
        b = cand
    return tuple(int(x) for x in b), inner


# ---------------------------------------------------------------------------
# Projections and proxy from blocks
# ---------------------------------------------------------------------------

def reduce_projection(ref, axis, kind):
    """Projection of a (T, Z, Y, X) dask array along ``axis`` (1=Z, 2=Y) by a
    tree reduction over its blocks. ``median`` is not decomposable: None."""
    kind = kind.lower()
    if kind in ("average", "mean"):
        return da.mean(ref, axis=axis, dtype=np.float32)
    if kind == "max":
        return da.max(ref, axis=axis).astype(np.float32)
    if kind == "min":
        return da.min(ref, axis=axis).astype(np.float32)
    if kind == "median":
        return None
    raise ValueError(f"Unknown projection type: {kind}")


def block_proxy(ref, factors, pshape):
    """Block-mean proxy of a (T, Z, Y, X) dask array, block by block.

    Every block of ``ref`` must start on a multiple of ``factors`` (see
    ``block_plan(multiple_of=...)``), so each block yields whole proxy cells.
    Voxels beyond ``pshape * factors`` are dropped, as in the whole-volume
    block mean.
    """
    f = tuple(int(x) for x in factors)
    P = tuple(int(p) for p in pshape)
    out_chunks = [ref.chunks[0]]
    for ax in range(3):
        sizes, pos = [], 0
        for n in ref.chunks[ax + 1]:
            c0 = pos // f[ax]
            c1 = min((pos + n) // f[ax], P[ax])
            sizes.append(max(0, c1 - c0))
            pos += n
        out_chunks.append(tuple(sizes))

    def fn(block, block_info=None):
        loc = block_info[0]["array-location"]
        v = block[0]
        sl, shp = [], []
        for ax in range(3):
            o = loc[ax + 1][0]
            c0 = o // f[ax]
            c1 = min((o + v.shape[ax]) // f[ax], P[ax])
            n = max(0, c1 - c0)
            sl.append(slice(0, n * f[ax]))
            shp += [n, f[ax]]
        v = v[tuple(sl)].reshape(shp)
        return v.mean(axis=(1, 3, 5), dtype=np.float32)[None]

    return ref.map_blocks(fn, chunks=tuple(out_chunks), dtype=np.float32)


# ---------------------------------------------------------------------------
# Exact median projections (column reads)
# ---------------------------------------------------------------------------

def median_column_tiles(shape_zyx, budget_bytes, itemsize=4):
    """Column tile sizes for median projections.

    XY median reads (Z, cy, cx) columns; ZX median reads (cz, Y, cx).
    Returns ``(xy_tile_yx, zx_tile_zx)`` with each read within the budget.
    """
    z, y, x = (int(s) for s in shape_zyx)
    vox = max(1, int(budget_bytes) // int(itemsize))
    side = max(1, int(math.sqrt(max(1, vox // max(z, 1)))))
    xy = (min(y, side), min(x, side))
    side = max(1, int(math.sqrt(max(1, vox // max(y, 1)))))
    zx = (min(z, side), min(x, side))
    return xy, zx


def median_columns(read, shape_zyx, xy_tile, zx_tile):
    """Exact median projections of one volume, column by column.

    ``read(slices)`` returns ``volume[slices]`` as float32. Yields
    ``("xy", (y0, y1, x0, x1), array)`` and ``("zx", (z0, z1, x0, x1),
    array)`` blocks.
    """
    z, y, x = (int(s) for s in shape_zyx)
    for y0 in range(0, y, xy_tile[0]):
        for x0 in range(0, x, xy_tile[1]):
            y1, x1 = min(y0 + xy_tile[0], y), min(x0 + xy_tile[1], x)
            col = read((slice(0, z), slice(y0, y1), slice(x0, x1)))
            yield "xy", (y0, y1, x0, x1), project(col, 0, "median")
    for z0 in range(0, z, zx_tile[0]):
        for x0 in range(0, x, zx_tile[1]):
            z1, x1 = min(z0 + zx_tile[0], z), min(x0 + zx_tile[1], x)
            col = read((slice(z0, z1), slice(0, y), slice(x0, x1)))
            yield "zx", (z0, z1, x0, x1), project(col, 1, "median")


# ---------------------------------------------------------------------------
# Previews
# ---------------------------------------------------------------------------

def preview_factors(shape_2d, max_side=2048):
    """Integer block-mean factors so each side is <= ``max_side``."""
    return tuple(max(1, -(-int(s) // int(max_side))) for s in shape_2d)


def preview(read_rows, shape_2d, factors, band_rows=None):
    """Block-mean ``factors`` preview of a 2D image read in row bands.

    ``read_rows(r0, r1)`` returns rows ``[r0, r1)`` (all columns). Memory is
    one band (default: about 256 rows, a multiple of the row factor).
    """
    h, w = (int(s) for s in shape_2d)
    fr, fc = (int(f) for f in factors)
    ph, pw = h // fr, w // fc
    out = np.zeros((ph, pw), np.float32)
    if ph == 0 or pw == 0:
        return out
    band = int(band_rows or max(fr, (256 // fr) * fr))
    for r0 in range(0, ph * fr, band):
        r1 = min(r0 + band, ph * fr)
        rows = np.asarray(read_rows(r0, r1), np.float32)[:, :pw * fc]
        n = (r1 - r0) // fr
        out[r0 // fr:r0 // fr + n] = rows.reshape(n, fr, pw, fc).mean(axis=(1, 3))
    return out
