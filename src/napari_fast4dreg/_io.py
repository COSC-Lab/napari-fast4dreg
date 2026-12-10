"""Zarr storage (v3; v2 for the 0.2-compatible output), OME-Zarr output and
file readers with voxel sizes."""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import dask.array as da
import numpy as np
import zarr
from zarr.codecs import BloscCodec

__all__ = [
    "parse_voxel_size",
    "create_volume_array",
    "create_plain_array",
    "create_ome_zarr",
    "read_image",
    "write_imagej_tiff",
]

DIMS_TCZYX = ["t", "c", "z", "y", "x"]


def _compressor():
    return BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")


def parse_voxel_size(voxel_size):
    """None, a 3-sequence or a "z,y,x" string -> (z, y, x) floats or None."""
    if voxel_size is None:
        return None
    if isinstance(voxel_size, str):
        parts = [p for p in re.split(r"[,\s;]+", voxel_size.strip()) if p]
        if not parts:
            return None
        voxel_size = parts
    msg = ("Voxel size must be three positive numbers in z, y, x order, e.g. "
           f"'2.0, 0.5, 0.5' or (2.0, 0.5, 0.5); got {voxel_size!r}.")
    try:
        vals = tuple(float(v) for v in voxel_size)
    except (TypeError, ValueError):
        raise ValueError(msg) from None
    if len(vals) == 2:          # (y, x) for 2D data
        vals = (1.0, *vals)
    if len(vals) != 3 or any(not math.isfinite(v) or v <= 0 for v in vals):
        raise ValueError(msg)
    return vals


def default_inner_chunks(shape_zyx):
    z, y, x = (int(s) for s in shape_zyx)
    return (max(1, min(z, 32)), max(1, min(y, 256)), max(1, min(x, 256)))


def _shard_for(shape_zyx, inner):
    return tuple(int(math.ceil(s / c) * c) for s, c in zip(shape_zyx, inner))


def create_volume_array(store, shape_tczyx, dtype, *, inner=None, shard_zyx=None,
                        name=None, overwrite=True):
    """TCZYX zarr v3 array with chunks ``(1, 1, *inner)`` and shards
    ``(1, 1, *shard_zyx)`` (default: one shard per (t, c) volume).

    Writers that each write whole shards never race on a shard file, and
    whole-shard writes need no read-modify-write. ``shard_zyx`` must be a
    multiple of ``inner``. ``store`` is a path, or a zarr Group when
    ``name`` is given.
    """
    shape_tczyx = tuple(int(s) for s in shape_tczyx)
    inner = tuple(int(c) for c in (inner or default_inner_chunks(shape_tczyx[2:])))
    shard = tuple(int(s) for s in (shard_zyx or _shard_for(shape_tczyx[2:], inner)))
    if any(s % c for s, c in zip(shard, inner)):
        raise ValueError(f"Shard {shard} is not a multiple of the chunk {inner}.")
    kwargs = {
        "shape": shape_tczyx,
        "dtype": np.dtype(dtype),
        "chunks": (1, 1, *inner),
        "shards": (1, 1, *shard),
        "compressors": _compressor(),
        "fill_value": 0,
        "dimension_names": DIMS_TCZYX,
        "overwrite": overwrite,
    }
    if name is not None:
        return store.create_array(name, **kwargs)
    return zarr.create_array(store=str(store), zarr_format=3, **kwargs)


def create_plain_array(store, shape, dtype, chunks, overwrite=True):
    """Unsharded zarr v3 array (projections, proxies: one chunk per frame)."""
    return zarr.create_array(
        store=str(store), shape=tuple(int(s) for s in shape), dtype=np.dtype(dtype),
        chunks=tuple(int(c) for c in chunks), compressors=_compressor(),
        fill_value=0, zarr_format=3, overwrite=overwrite,
    )


class LegacyOutput:
    """The v0.2 ``registered.zarr``: one plain zarr **v2** array in the user's
    axis order, readable by zarr 2 and zarr 3, written through TCZYX-indexed
    tile writes.

    ``out[t, c, z0:z1, y0:y1, x0:x1] = block`` stores ``block`` (ZYX) at the
    matching position of the user-ordered array; axes the user's order lacks
    are dropped. Chunks are the output tile on Z/Y/X and 1 on T/C (zarr v2
    has no shards), so every tile write is one whole chunk. Compression is
    Blosc lz4, zarr 2's default, as in 0.2. Axis names are stored in the
    ``_ARRAY_DIMENSIONS`` attribute (xarray convention).
    """

    def __init__(self, path, axis_order, shape_tczyx, dtype, *, pipeline_axes,
                 shard_zyx, attributes=None):
        from numcodecs import Blosc

        letters = str(axis_order).upper()
        self.shape_tczyx = tuple(int(s) for s in shape_tczyx)
        # pipeline_axes: letter -> axis of the pipeline's TCZYX array
        self.order = [int(pipeline_axes[a]) for a in letters]
        self.missing = [i for i in range(5) if i not in self.order]
        shape = tuple(self.shape_tczyx[i] for i in self.order)
        zyx = {"Z": 0, "Y": 1, "X": 2}
        chunks = tuple(min(int(shard_zyx[zyx[a]]), n) if a in zyx else 1
                       for a, n in zip(letters, shape))
        self.arr = zarr.create_array(
            store=str(path), shape=shape, dtype=np.dtype(dtype), chunks=chunks,
            compressors=Blosc(cname="lz4", clevel=5, shuffle=Blosc.SHUFFLE),
            fill_value=0, zarr_format=2, overwrite=True)
        self.arr.attrs.update({"_ARRAY_DIMENSIONS": [a.lower() for a in letters],
                               **(attributes or {})})
        self.chunks = chunks

    def __setitem__(self, key, value):
        key5 = []
        for k, n in zip(key, self.shape_tczyx):
            if isinstance(k, slice):
                start, stop, _ = k.indices(n)
                key5.append(slice(start, stop))
            else:
                key5.append(slice(int(k), int(k) + 1))
        shape5 = [s.stop - s.start for s in key5]
        v = np.asarray(value).reshape(shape5).transpose(self.order + self.missing)
        self.arr[tuple(key5[i] for i in self.order)] = v.reshape(
            [shape5[i] for i in self.order])

    def __getitem__(self, key):
        """Read with a TCZYX (pipeline order) key; integer keys drop their axis."""
        key = tuple(key) + (slice(None),) * (5 - len(tuple(key)))
        key5, ints = [], []
        for i, (k, n) in enumerate(zip(key, self.shape_tczyx)):
            if isinstance(k, slice):
                start, stop, _ = k.indices(n)
                key5.append(slice(start, stop))
            else:
                key5.append(slice(int(k), int(k) + 1))
                ints.append(i)
        v = np.asarray(self.arr[tuple(key5[i] for i in self.order)])
        v = v.reshape([key5[i].stop - key5[i].start for i in self.order]
                      + [1] * len(self.missing))
        v = v.transpose(np.argsort(self.order + self.missing))
        # an axis the user's data lacks has length 1: an empty slice of it is empty
        v = v[tuple(slice(0, key5[i].stop - key5[i].start) if i in self.missing
                    else slice(None) for i in range(5))]
        return v.squeeze(axis=tuple(ints)) if ints else v


# ImageJ stores 8/16-bit integers and 32-bit floats only.
IMAGEJ_DTYPES = tuple(np.dtype(d) for d in ("uint8", "uint16", "int16", "float32"))
_TIFF_UNITS = {"micrometer": "um", "micron": "um", "µm": "um", "um": "um",
               "nanometer": "nm", "nm": "nm", "millimeter": "mm", "mm": "mm",
               "centimeter": "cm", "cm": "cm", "meter": "m", "m": "m"}


def imagej_dtype(dtype):
    """The data type an ImageJ TIFF stores ``dtype`` as."""
    dtype = np.dtype(dtype)
    if dtype in IMAGEJ_DTYPES:
        return dtype
    if dtype == np.bool_:
        return np.dtype("uint8")
    if dtype == np.int8:
        return np.dtype("int16")
    return np.dtype("float32")


def write_imagej_tiff(path, read, shape, dtype, *, z_step=1, voxel_size=None, unit=None,
                      on_timepoint=None):
    """Write a multipage ImageJ hyperstack (TZCYX), one page per plane and channel.

    ``read(t, z0, z1)`` returns the planes ``z0:z1`` of all channels of
    timepoint ``t`` as a (C, z1 - z0, Y, X) array; only one such slab is in
    memory at a time. ``shape`` is (T, C, Z, Y, X). Files larger than 4 GB
    are written the way ImageJ does (contiguous data after the first page),
    which Fiji/ImageJ, tifffile and napari read. ``on_timepoint(n)`` is
    called after each timepoint.
    """
    import tifffile

    n_t, n_c, n_z, n_y, n_x = (int(s) for s in shape)
    out_dtype = imagej_dtype(dtype)
    z_step = max(1, int(z_step))

    def pages():
        for t in range(n_t):
            for z0 in range(0, n_z, z_step):
                z1 = min(z0 + z_step, n_z)
                slab = np.asarray(read(t, z0, z1))
                for z in range(z1 - z0):
                    for c in range(n_c):
                        yield np.ascontiguousarray(slab[c, z], dtype=out_dtype)
            if on_timepoint is not None:
                on_timepoint(t + 1)

    metadata = {"axes": "TZCYX"}
    kwargs = {}
    if voxel_size is not None:
        vz, vy, vx = (float(v) for v in voxel_size)
        kwargs["resolution"] = (1.0 / vx, 1.0 / vy)
        metadata["spacing"] = vz
        metadata["unit"] = _TIFF_UNITS.get(str(unit).strip().lower(), str(unit)) \
            if unit else "pixel"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*truncating ImageJ file.*")
        tifffile.imwrite(str(path), pages(), shape=(n_t, n_z, n_c, n_y, n_x),
                         dtype=out_dtype, imagej=True, photometric="minisblack",
                         metadata=metadata, **kwargs)
    return out_dtype


def create_ome_zarr(path, shape_tczyx, dtype, *, voxel_size, unit=None,
                    name="registered", inner=None, shard_zyx=None, attributes=None):
    """OME-Zarr 0.5 image (zarr v3, TCZYX) with a single resolution level.

    Returns the full-resolution array (path "0").
    """
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    arr = create_volume_array(root, shape_tczyx, dtype, inner=inner, shard_zyx=shard_zyx,
                              name="0")
    space = {"type": "space"}
    if unit:
        space["unit"] = unit
    axes = [
        {"name": "t", "type": "time"},
        {"name": "c", "type": "channel"},
        {"name": "z", **space},
        {"name": "y", **space},
        {"name": "x", **space},
    ]
    scale = [1.0, 1.0, *[float(v) for v in voxel_size]]
    root.attrs["ome"] = {
        "version": "0.5",
        "multiscales": [{
            "name": name,
            "axes": axes,
            "datasets": [{
                "path": "0",
                "coordinateTransformations": [{"type": "scale", "scale": scale}],
            }],
        }],
    }
    if attributes:
        for key, value in attributes.items():
            root.attrs[key] = value
    return arr


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

_UNIT_ALIASES = {
    "micron": "micrometer", "um": "micrometer", "µm": "micrometer",
    "\\u00b5m": "micrometer", "microns": "micrometer", "micrometer": "micrometer",
    "nm": "nanometer", "nanometer": "nanometer", "mm": "millimeter",
}


def _norm_unit(unit):
    if not unit:
        return None
    return _UNIT_ALIASES.get(str(unit).strip().lower(), str(unit))


def _tiff_voxel_size(tif):
    """(voxel_size_zyx or None, unit or None) from OME or ImageJ metadata."""
    try:
        if tif.is_ome and tif.ome_metadata:
            m = re.search(r"<Pixels\b[^>]*>", tif.ome_metadata)
            if m:
                attrs = dict(re.findall(r'(\w+)="([^"]*)"', m.group(0)))
                xs = attrs.get("PhysicalSizeX")
                ys = attrs.get("PhysicalSizeY")
                zs = attrs.get("PhysicalSizeZ", "1")
                if xs and ys:
                    unit = _norm_unit(attrs.get("PhysicalSizeXUnit", "µm"))
                    return (float(zs), float(ys), float(xs)), unit
        if tif.is_imagej:
            meta = tif.imagej_metadata or {}
            page = tif.pages[0]
            tags = page.tags
            if "XResolution" in tags and "YResolution" in tags:
                xr = tags["XResolution"].value
                yr = tags["YResolution"].value
                vx = xr[1] / xr[0] if xr[0] else None
                vy = yr[1] / yr[0] if yr[0] else None
                if vx and vy:
                    vz = float(meta.get("spacing", 1.0))
                    return (vz, float(vy), float(vx)), _norm_unit(meta.get("unit"))
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"Could not read voxel size from TIFF metadata: {exc}", stacklevel=2)
    return None, None


def _ome_multiscale(attrs):
    ome = attrs.get("ome", attrs)
    ms = ome.get("multiscales") if isinstance(ome, dict) else None
    return ms[0] if ms else None


def _voxel_from_multiscale(ms):
    try:
        names = [a["name"] if isinstance(a, dict) else a for a in ms["axes"]]
        units = [a.get("unit") if isinstance(a, dict) else None for a in ms["axes"]]
        scale = None
        for ct in ms["datasets"][0].get("coordinateTransformations", []):
            if ct.get("type") == "scale":
                scale = ct["scale"]
        if scale is None:
            return None, None
        voxel = tuple(float(scale[names.index(ax)]) if ax in names else 1.0 for ax in "zyx")
        unit = next((u for n, u in zip(names, units) if n in "zyx" and u), None)
        return voxel, _norm_unit(unit)
    except (KeyError, ValueError, IndexError, TypeError):
        return None, None


def _plane_tiles(shape, side=1024):
    """Chunks for memory-mapped data: single planes cut into side x side tiles
    (the pipeline merges them into budget-sized blocks)."""
    shape = tuple(int(s) for s in shape)
    if len(shape) < 2:
        return shape
    return (1,) * (len(shape) - 2) + (min(shape[-2], side), min(shape[-1], side))


def read_image(filepath):
    """Open an image lazily.

    Returns ``(dask_array, voxel_size_zyx or None, unit or None)``. Supports
    TIFF / OME-TIFF (tifffile), NumPy ``.npy`` (memory-mapped) and Zarr v2/v3
    including OME-Zarr groups (the first resolution level is used).
    """
    path = Path(filepath).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: '{path}'.")
    suffix = path.suffix.lower()

    if suffix in (".tif", ".tiff"):
        import tifffile

        with tifffile.TiffFile(str(path)) as tif:
            voxel, unit = _tiff_voxel_size(tif)
        try:
            # Uncompressed contiguous data (e.g. ImageJ hyperstacks): memory-map
            # it, so any sub-region is read without loading whole pages.
            mm = tifffile.memmap(str(path), mode="r")
            return da.from_array(mm, chunks=_plane_tiles(mm.shape)), voxel, unit
        except Exception:  # noqa: BLE001  (compressed / tiled: use the zarr view)
            pass
        try:
            store = tifffile.imread(str(path), aszarr=True)
            z = zarr.open(store, mode="r")
            if isinstance(z, zarr.Group):
                z = z[sorted(z.array_keys())[0]]
            image = da.from_zarr(z)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"Lazy TIFF access failed ({exc}); reading the file into memory.",
                stacklevel=2,
            )
            image = da.from_array(tifffile.imread(str(path)))
        return image, voxel, unit

    if suffix == ".npy":
        mm = np.load(str(path), mmap_mode="r")
        return da.from_array(mm, chunks=_plane_tiles(mm.shape)), None, None

    if suffix == ".zarr" or path.is_dir():
        node = zarr.open(str(path), mode="r")
        voxel = unit = None
        if isinstance(node, zarr.Group):
            ms = _ome_multiscale(dict(node.attrs))
            if ms:
                voxel, unit = _voxel_from_multiscale(ms)
                node = node[ms["datasets"][0]["path"]]
            else:
                keys = sorted(node.array_keys())
                if not keys:
                    raise ValueError(f"The zarr store '{path}' contains no image arrays.")
                node = node[keys[0]]
        return da.from_zarr(node), voxel, unit

    raise ValueError(
        f"Unsupported file format '{path.suffix}' ({path.name}). Fast4DReg reads "
        ".tif/.tiff (incl. OME-TIFF), .npy and .zarr (incl. OME-Zarr). Convert the "
        "file, or open it in napari and use the widget.")
