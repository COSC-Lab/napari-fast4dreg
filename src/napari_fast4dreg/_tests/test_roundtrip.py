"""Round-trip tests: inject known drift, register, check it is undone.

These tests go through the public API only (``correct_drift``, or
``register_image`` on releases before 0.3), so the same file also runs
against older releases (keyword arguments an older release does not know are
dropped). Tests that need newer internals skip themselves
when those modules are missing.

Environment variables:
    FAST4DREG_TEST_DEVICE   torch device for the run (default "cpu")
    FAST4DREG_SUMMARY       write recovered-vs-true parameters as JSON here
"""

import inspect
import os

import numpy as np
import pytest

import napari_fast4dreg as nf

from .synthetic import (
    apply_drift,
    blobs,
    central_corr,
    drift_matrix,
    rotation_zyx,
)

DEVICE = os.environ.get("FAST4DREG_TEST_DEVICE", "cpu")
REGISTER = getattr(nf, "correct_drift", None) or nf.register_image   # 0.3 API, else 0.2
_PARAMS = inspect.signature(REGISTER).parameters
NEW_API = "voxel_size" in _PARAMS
ROT_KEYS = {"xy": "rotation_xy", "zx": "rotation_zx", "zy": "rotation_zy"}


def run_register(image, tmp_path, **kwargs):
    """Call the registration API, dropping kwargs this version does not accept."""
    base = {
        "axis_order": "CTZYX",
        "ref_channel": 0,
        "output_dir": tmp_path / "out",
        "keep_temp_files": True,
        "device": DEVICE,
        "export_data": False,
    }
    base.update(kwargs)
    accepted = {k: v for k, v in base.items() if k in _PARAMS}
    result = REGISTER(image, **accepted)
    result["_dropped"] = sorted(set(base) - set(accepted))
    return result


def _tiles(max_tile_mb):
    """Force small blocks/tiles (chunk-wise path) when given."""
    return {} if max_tile_mb is None else {"max_tile_mb": max_tile_mb}


def stack(frames):
    """List of ZYX frames -> CTZYX array with C=1."""
    return np.stack(frames)[None].astype(np.float32)


# --------------------------------------------------------------------------
# 1. Translation
# --------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["relative", "first_frame"])
@pytest.mark.parametrize(
    "shift", [(1.0, 4.0, -9.0), (1.5, -2.25, 3.5)], ids=["integer", "subpixel"]
)
@pytest.mark.parametrize("max_tile_mb", [None, 0.1], ids=["default-tiles", "tiny-tiles"])
def test_translation_roundtrip(tmp_path, record, mode, shift, max_tile_mb):
    ref = blobs((40, 96, 128), n=150, sigma=2.0, seed=1)
    shift = np.asarray(shift)
    shifts = [np.zeros(3), shift, 2 * shift]
    frames = [apply_drift(ref, drift_matrix(ref.shape, d=s)) for s in shifts]

    result = run_register(
        stack(frames), tmp_path,
        correct_xy=True, correct_z=True, correct_rotation=False,
        reference_mode=mode, **_tiles(max_tile_mb),
    )

    # Returned drifts are corrections (negative of the content shift), px.
    expected_xy = -np.array([s[1:] for s in shifts])
    expected_z = -np.array([s[0] for s in shifts])
    err_xy = float(np.abs(result["xy_drift"] - expected_xy).max())
    err_z = float(np.abs(result["z_drift"][:, 0] - expected_z).max())

    reg = np.asarray(result["registered_image"])
    corr_before = [central_corr(frames[0], f) for f in frames]
    corr_after = [central_corr(reg[0, 0], reg[0, t]) for t in range(len(frames))]
    record(
        true_shift_zyx=shifts, xy_drift=result["xy_drift"],
        z_drift=result["z_drift"], err_xy_px=err_xy, err_z_px=err_z,
        corr_before=corr_before, corr_after=corr_after,
        dropped_kwargs=result["_dropped"],
    )
    assert err_xy < 0.15, f"XY drift off by {err_xy:.3f} px"
    # Z has only 40 planes: the Tukey window biases each sub-pixel step by up
    # to ~0.1 px towards 0, and relative mode accumulates two steps.
    assert err_z < 0.25, f"Z drift off by {err_z:.3f} px"
    assert min(corr_after) > 0.99


# --------------------------------------------------------------------------
# 2. Rotation, one plane at a time, isotropic volume
# --------------------------------------------------------------------------

@pytest.mark.parametrize("plane", ["xy", "zx", "zy"])
@pytest.mark.parametrize("angle", [-8.0, -3.0, 3.0, 8.0])
def test_rotation_roundtrip(tmp_path, record, plane, angle):
    _rotation_case(tmp_path, record, plane, angle)


@pytest.mark.parametrize("plane", ["xy", "zy"])
def test_rotation_roundtrip_tiny_tiles(tmp_path, record, plane):
    """Same check with every step forced through small blocks and tiles
    (chunk-wise ingest, tile-wise re-projection and resampling)."""
    _rotation_case(tmp_path, record, plane, 8.0, max_tile_mb=0.2)


def _rotation_case(tmp_path, record, plane, angle, max_tile_mb=None):
    ref = blobs((96, 96, 96), n=400, sigma=2.0, seed=2)
    R = rotation_zyx(plane, angle)
    frames = [ref, apply_drift(ref, drift_matrix(ref.shape, R=R))]

    result = run_register(
        stack(frames), tmp_path,
        correct_xy=True, correct_z=True, correct_rotation=True,
        max_rotation_deg=15.0, min_axial_planes=16, **_tiles(max_tile_mb),
    )

    est = {p: float(result[k][1]) for p, k in ROT_KEYS.items()}
    reg = np.asarray(result["registered_image"])
    corr_before = central_corr(frames[0], frames[1])
    corr_after = central_corr(reg[0, 0], reg[0, 1])
    record(
        plane=plane, true_angle=angle, estimated=est,
        corr_before=corr_before, corr_after=corr_after,
        dropped_kwargs=result["_dropped"],
    )

    assert abs(abs(est[plane]) - abs(angle)) < 0.5, est
    for other, value in est.items():
        if other != plane:
            assert abs(value) < 1.0, est
    # Correlation is sign-convention free: a wrong-direction correction
    # makes it worse, not better.
    assert corr_after > 0.97
    assert corr_after > corr_before + 0.01

    if "transforms" in result:
        # New API: the drift matrix must match the injected rotation.
        np.testing.assert_allclose(
            np.asarray(result["transforms"])[1][:3, :3], R, atol=0.01
        )


# --------------------------------------------------------------------------
# 3. Anisotropic voxels: rotation in physical space
# --------------------------------------------------------------------------

def test_rotation_anisotropic_voxels(tmp_path, record):
    voxel = (2.0, 0.5, 0.5)             # z spacing 4x the xy spacing
    shape = (40, 160, 160)              # 80 um cube
    ref = blobs(shape, n=300, sigma=(0.6, 2.4, 2.4), seed=3)
    R = rotation_zyx("zx", 5.0)
    frames = [ref, apply_drift(ref, drift_matrix(shape, voxel, R=R), voxel)]

    result = run_register(
        stack(frames), tmp_path,
        voxel_size=voxel, correct_xy=True, correct_z=True,
        correct_rotation=True, max_rotation_deg=15.0,
    )
    est = float(result["rotation_zx"][1])
    reg = np.asarray(result["registered_image"])
    corr_before = central_corr(frames[0], frames[1])
    corr_after = central_corr(reg[0, 0], reg[0, 1])
    record(
        true_angle=5.0, estimated_zx=est, corr_before=corr_before,
        corr_after=corr_after, dropped_kwargs=result["_dropped"],
    )
    assert abs(abs(est) - 5.0) < 0.75
    assert corr_after > corr_before + 0.01


# --------------------------------------------------------------------------
# 4. Report 2: thin stack (5 planes) must not be rotated in ZX / ZY
# --------------------------------------------------------------------------

def test_thin_stack_rotation_is_skipped(tmp_path, record):
    rng = np.random.default_rng(4)
    shape = (5, 256, 256)
    ref = blobs(shape, n=600, sigma=(0.8, 2.0, 2.0), seed=4)
    shifts = [(0, 0, 0), (0, 3, -2), (0, -4, 5), (0, 6, 1)]
    frames = []
    for s in shifts:
        f = apply_drift(ref, drift_matrix(shape, d=s))
        f = np.clip(f + rng.normal(0, 2.0, shape), 0, None).astype(np.float32)
        frames.append(f)

    result = run_register(
        stack(frames), tmp_path,
        correct_xy=True, correct_z=False, correct_rotation=True,
    )
    reg = np.asarray(result["registered_image"])
    retained = [float(reg[0, t].sum() / frames[t].sum()) for t in range(len(frames))]
    expected_xy = -np.array([s[1:] for s in shifts], float)
    err_xy = float(np.abs(result["xy_drift"] - expected_xy).max())
    record(
        rotation_xy=result["rotation_xy"], rotation_zx=result["rotation_zx"],
        rotation_zy=result["rotation_zy"], signal_retained=retained,
        err_xy_px=err_xy, dropped_kwargs=result["_dropped"],
    )
    assert np.all(np.asarray(result["rotation_zx"]) == 0)
    assert np.all(np.asarray(result["rotation_zy"]) == 0)
    assert np.all(np.abs(result["rotation_xy"]) < 0.5)
    assert min(retained) > 0.95, retained
    assert err_xy < 0.3


# --------------------------------------------------------------------------
# 5. Report 1: deep stack, rotation estimated on the full projection
# --------------------------------------------------------------------------

@pytest.mark.slow
def test_deep_stack_rotation(tmp_path, record):
    shape = (64, 1024, 1024)
    ref = blobs(shape, n=6000, sigma=2.0, seed=5, margin=0.1)
    R = rotation_zyx("zy", 2.0)
    frames = [ref, apply_drift(ref, drift_matrix(shape, R=R), order=1)]

    result = run_register(
        stack(frames), tmp_path,
        correct_xy=True, correct_z=True, correct_rotation=True,
    )
    est = {p: float(result[k][1]) for p, k in ROT_KEYS.items()}
    reg = np.asarray(result["registered_image"])
    corr_before = central_corr(frames[0], frames[1])
    corr_after = central_corr(reg[0, 0], reg[0, 1])
    record(
        true_angle_zy=2.0, estimated=est, corr_before=corr_before,
        corr_after=corr_after, dropped_kwargs=result["_dropped"],
    )
    assert abs(abs(est["zy"]) - 2.0) < 0.5, est
    assert corr_after > corr_before


# --------------------------------------------------------------------------
# 6. Crop on a non-square volume
# --------------------------------------------------------------------------

def test_crop_non_square(tmp_path, record):
    shape = (10, 100, 300)
    ref = blobs(shape, n=200, sigma=(1.0, 2.0, 2.0), seed=6)
    d = (1.0, 5.0, -7.0)
    frames = [ref, apply_drift(ref, drift_matrix(shape, d=d))]

    result = run_register(
        stack(frames), tmp_path,
        correct_xy=True, correct_z=True, correct_rotation=False,
        crop_output=True,
    )
    out_shape = tuple(result["registered_image"].shape[2:])
    record(out_shape_zyx=out_shape, expected=(9, 95, 293),
           dropped_kwargs=result["_dropped"])
    # Allow one voxel of slack for sub-pixel estimates near integers.
    for got, want in zip(out_shape, (9, 95, 293)):
        assert abs(got - want) <= 1, out_shape


# --------------------------------------------------------------------------
# 7. The returned array must survive temp-file cleanup
# --------------------------------------------------------------------------

def test_registered_image_survives_cleanup(tmp_path):
    ref = blobs((8, 48, 48), n=40, sigma=1.5, seed=7)
    frames = [ref, apply_drift(ref, drift_matrix(ref.shape, d=(0, 2, -3)))]
    result = run_register(
        stack(frames), tmp_path,
        correct_xy=True, correct_z=False, correct_rotation=False,
        keep_temp_files=False,
    )
    reg = np.asarray(result["registered_image"])   # must not raise
    assert reg.shape == (1, 2, 8, 48, 48)


# --------------------------------------------------------------------------
# 8. New-API only: OME-Zarr output, transforms and exports
# --------------------------------------------------------------------------

@pytest.mark.skipif(not NEW_API, reason="needs napari-fast4dreg >= 0.3")
def test_ome_zarr_output(tmp_path):
    import json

    import zarr

    voxel = (2.0, 0.25, 0.25)
    ref = blobs((12, 64, 80), n=60, sigma=(1, 2, 2), seed=8)
    frames = [ref, apply_drift(ref, drift_matrix(ref.shape, voxel, d=(2.0, 0.5, -0.75)), voxel)]
    image = np.stack([stack(frames)[0], stack(frames)[0] * 0.5])  # C=2
    result = run_register(
        image, tmp_path, voxel_size=voxel, export_data=True,
        keep_temp_files=False,
    )
    out = result["output_path"]
    root = zarr.open_group(str(out), mode="r")
    ome = root.attrs["ome"]
    ms = ome["multiscales"][0]
    assert [a["name"] for a in ms["axes"]] == ["t", "c", "z", "y", "x"]
    scale = ms["datasets"][0]["coordinateTransformations"][0]["scale"]
    np.testing.assert_allclose(scale[2:], voxel)
    assert root["0"].shape == (2, 2, 12, 64, 80)          # TCZYX on disk
    assert result["registered_image"].shape == image.shape  # input order
    assert np.asarray(result["transforms"]).shape == (2, 4, 4)

    out_dir = tmp_path / "out"
    assert list(out_dir.glob("*drifts.csv"))
    tf = json.loads(next(out_dir.glob("*transforms.json")).read_text())
    assert len(tf["transforms"]) == 2
    assert not list(out_dir.glob("*_tmp"))
