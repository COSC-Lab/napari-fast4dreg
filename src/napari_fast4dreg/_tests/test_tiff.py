"""Multipage TIFF export (``export_tiff``): an ImageJ hyperstack with one page
per plane and channel, written from the zarr output slab by slab."""

from __future__ import annotations

import os

import numpy as np
import pytest
import tifffile
from scipy.ndimage import shift as nd_shift

from napari_fast4dreg import correct_drift, register_image
from napari_fast4dreg._axis_utils import convert_to_ctzyx
from napari_fast4dreg._io import LegacyOutput, imagej_dtype, write_imagej_tiff

from .synthetic import blobs

DEVICE = os.environ.get("FAST4DREG_TEST_DEVICE", "cpu")


def _tzcyx(arr, axis_order):
    """User-ordered array -> TZCYX (missing axes as singletons)."""
    ctzyx = np.asarray(convert_to_ctzyx(np.asarray(arr), axis_order)[0])
    return ctzyx.transpose(1, 2, 0, 3, 4)


def _read(path):
    with tifffile.TiffFile(str(path)) as tif:
        assert tif.is_imagej
        meta = tif.imagej_metadata
        pages = [p.asarray() for p in tif.pages]
        data = tif.asarray()
        res = tif.pages[0].tags.get("XResolution")
    return data, pages, meta, res


def _stack(dtype=np.uint16):
    ref = blobs((10, 40, 48), n=50, sigma=1.5, seed=4) * 1000
    frames = [ref, nd_shift(ref, (0, 1.0, -2.0), order=1), nd_shift(ref, (1, 2.0, -3.0), order=1)]
    tzyx = np.stack(frames)
    return np.stack([tzyx, 0.5 * tzyx], axis=2).astype(dtype)          # T, Z, C, Y, X


def test_pages_are_planes_and_channels_in_imagej_order(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.integers(0, 60000, (2, 3, 7, 5, 6), dtype=np.uint16)     # T, C, Z, Y, X
    reads = []

    def read(t, z0, z1):
        reads.append((t, z0, z1))
        return data[t, :, z0:z1]

    path = tmp_path / "x.tif"
    done = []
    write_imagej_tiff(path, read, data.shape, data.dtype, z_step=3,
                      voxel_size=(2.0, 0.5, 0.25), unit="micrometer", on_timepoint=done.append)
    assert reads == [(t, z, min(z + 3, 7)) for t in range(2) for z in (0, 3, 6)]
    assert done == [1, 2]
    _, pages, meta, res = _read(path)
    assert len(pages) == 2 * 7 * 3                                       # one page per plane/channel
    for i, page in enumerate(pages):
        t, z, c = np.unravel_index(i, (2, 7, 3))                          # T, Z, C order
        np.testing.assert_array_equal(page, data[t, c, z])
    assert meta["channels"] == 3 and meta["slices"] == 7 and meta["frames"] == 2
    assert meta["spacing"] == pytest.approx(2.0) and meta["unit"] == "um"
    num, den = res.value
    assert num / den == pytest.approx(4.0)                                # 1 / 0.25 um


@pytest.mark.parametrize("dtype,stored", [
    (np.uint8, np.uint8), (np.uint16, np.uint16), (np.int16, np.int16),
    (np.float32, np.float32), (np.float64, np.float32), (np.uint32, np.float32),
    (np.int8, np.int16), (np.bool_, np.uint8),
])
def test_imagej_dtypes(tmp_path, dtype, stored):
    assert imagej_dtype(dtype) == np.dtype(stored)
    data = (np.arange(2 * 4 * 5).reshape(1, 1, 2, 4, 5) % 2).astype(dtype)
    write_imagej_tiff(tmp_path / "d.tif", lambda t, z0, z1: data[t, :, z0:z1],
                      data.shape, data.dtype)
    out = tifffile.imread(str(tmp_path / "d.tif"))
    assert out.dtype == np.dtype(stored)
    np.testing.assert_array_equal(out, data[0, 0].astype(stored))


@pytest.mark.parametrize("letters", ["TZCYX", "CTZYX", "TYX", "ZYX", "CTYX"])
def test_legacy_output_reads_back_in_pipeline_order(tmp_path, letters):
    rng = np.random.default_rng(1)
    shape = (2, 3, 4, 5, 6)                                               # T, C, Z, Y, X
    keep = {a: shape["TCZYX".index(a)] for a in letters}
    tczyx = rng.random(tuple(keep.get(a, 1) for a in "TCZYX")).astype(np.float32)
    axes = {"T": 0, "C": 1, "Z": 2, "Y": 3, "X": 4}
    out = LegacyOutput(tmp_path / "l.zarr", letters, tczyx.shape, np.float32,
                       pipeline_axes=axes, shard_zyx=(2, 5, 6))
    out[:, :, :, :, :] = tczyx
    np.testing.assert_array_equal(out[:, :, :], tczyx)
    np.testing.assert_array_equal(out[1 % tczyx.shape[0], :, 1:3], tczyx[1 % tczyx.shape[0], :, 1:3])
    np.testing.assert_array_equal(out[:, 0, 0:1], tczyx[:, 0, 0:1])


@pytest.mark.parametrize("api,kw", [
    ("new", {}),
    ("new", {"max_tile_mb": 0.01}),                                       # many small tiles
    ("legacy", {}),
    ("legacy", {"max_tile_mb": 0.01}),
])
@pytest.mark.parametrize("axis_order,take", [
    ("TZCYX", lambda a: a),
    ("CTZYX", lambda a: a.transpose(2, 0, 1, 3, 4)),
    ("TZYX", lambda a: a[:, :, 0]),
    ("TCYX", lambda a: a[:, 4]),
])
def test_export_tiff_matches_registered_image(tmp_path, api, kw, axis_order, take):
    img = np.ascontiguousarray(take(_stack()))
    fn = correct_drift if api == "new" else register_image
    res = fn(img, axis_order=axis_order, output_dir=tmp_path, device=DEVICE,
             correct_rotation=False, correct_z="Z" in axis_order, export_data=False,
             export_tiff=True, voxel_size=(2.0, 0.5, 0.5), unit="micrometer", **kw)
    path = res["files"]["tiff"]
    assert path == tmp_path / "registered.tif"
    data, pages, meta, _ = _read(path)
    expected = _tzcyx(res["registered_image"], axis_order)
    assert len(pages) == int(np.prod(expected.shape[:3]))
    np.testing.assert_array_equal(np.squeeze(data), np.squeeze(expected))
    assert data.dtype == np.uint16
    if "Z" in axis_order:
        assert meta["spacing"] == pytest.approx(2.0)


def test_export_tiff_with_swapped_channels_and_time(tmp_path):
    from napari_fast4dreg._pipeline import run_registration

    img = np.ascontiguousarray(_stack()[:, 4].transpose(1, 0, 2, 3))     # C(=time), T, Y, X
    for fmt in ("ome-zarr", "legacy"):
        gen = run_registration(img, axis_order="CTYX", output_dir=tmp_path / fmt,
                               output_format=fmt, device=DEVICE, export_data=False,
                               correct_z=False, swap_channels_and_time=True,
                               export_tiff=True)
        while True:
            try:
                next(gen)
            except StopIteration as stop:
                res = stop.value
                break
        data, pages, meta, _ = _read(res["files"]["tiff"])
        expected = _tzcyx(res["registered_image"], "CTYX")              # user letters
        assert meta["channels"] == img.shape[0] and meta["frames"] == img.shape[1]
        np.testing.assert_array_equal(np.squeeze(data), np.squeeze(expected))


def test_export_tiff_notes_dtype_conversion(tmp_path):
    img = _stack(np.float64)
    res = correct_drift(img, axis_order="TZCYX", output_dir=tmp_path, device=DEVICE,
                        correct_z=False, export_data=False, export_tiff=True)
    assert any("ImageJ TIFF cannot store float64" in n for n in res["notes"])
    data, _, _, _ = _read(res["files"]["tiff"])
    assert data.dtype == np.float32
    np.testing.assert_allclose(np.squeeze(data),
                               np.squeeze(_tzcyx(res["registered_image"], "TZCYX")),
                               rtol=1e-6)


def test_no_tiff_by_default(tmp_path):
    res = correct_drift(_stack(), axis_order="TZCYX", output_dir=tmp_path, device=DEVICE,
                        correct_z=False, export_data=False)
    assert "tiff" not in res["files"]
    assert not list(tmp_path.glob("*.tif"))
