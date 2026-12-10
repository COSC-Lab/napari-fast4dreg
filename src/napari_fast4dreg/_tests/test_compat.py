"""Backward compatibility with napari-fast4dreg 0.2 ("don't break user
space"): the 0.2 names keep their signatures, defaults, result keys and output
file; the old helper functions still exist."""

from __future__ import annotations

import inspect
import os

import numpy as np
import pytest
import zarr
from scipy.ndimage import shift as nd_shift

import napari_fast4dreg as nf
from napari_fast4dreg import _fast4Dreg_functions as legacy
from napari_fast4dreg import (
    correct_drift,
    register_image,
    register_image_from_file,
)

from .synthetic import blobs

DEVICE = os.environ.get("FAST4DREG_TEST_DEVICE", "cpu")

# Public signatures of v0.2.7 (main): name -> parameters in positional order.
V02_API = {
    "register_image": ["image", "axis_order", "ref_channel", "output_dir", "correct_xy",
                       "correct_z", "correct_rotation", "crop_output", "projection_type",
                       "reference_mode", "normalize_channels", "keep_temp_files",
                       "progress_callback", "return_drifts"],
    "register_image_from_file": ["filepath", "axis_order"],
}
V02_DEFAULTS = {"axis_order": "CTZYX", "ref_channel": 0, "output_dir": "./fast4dreg_output",
                "correct_xy": True, "correct_z": True, "correct_rotation": True,
                "crop_output": False,
                "projection_type": "average", "reference_mode": "relative",
                "normalize_channels": False, "keep_temp_files": False,
                "progress_callback": None, "return_drifts": True}
V02_FUNCTIONS = {
    "get_gpu_info": [], "set_gpu_acceleration": ["enabled"],
    "apply_projection": ["data", "axis", "projection_type"],
    "get_reference_data": ["_data", "ref_channel", "normalize_channels"],
    "get_xy_drift": ["_data", "ref_channel", "projection_type", "reference_mode",
                     "normalize_channels"],
    "get_z_drift": ["_data", "ref_channel", "projection_type", "reference_mode",
                    "normalize_channels"],
    "apply_xy_drift": ["_data", "xy_drift"],
    "translate_z_stack": ["_image", "_shift", "transform_type"],
    "apply_z_drift": ["_data", "z_drift"], "crop_data": ["data", "xy_drift", "z_drift"],
    "get_rotation_alpha": ["data", "ref_channel", "projection_type", "reference_mode",
                           "normalize_channels"],
    "get_rotation_beta": ["data", "ref_channel", "projection_type", "reference_mode",
                          "normalize_channels"],
    "get_rotation_gamma": ["data", "ref_channel", "projection_type", "reference_mode",
                           "normalize_channels"],
    "get_rotation": ["data", "ref_channel", "projection_type", "reference_mode",
                     "normalize_channels"],
    "apply_alpha_drift": ["_data", "alpha_xy"], "apply_beta_drift": ["_data", "beta_zx"],
    "apply_gamma_drift": ["_data", "gamma_zy"],
    "write_tmp_data_to_disk": ["_path", "_file", "_new_shape"],
    "read_tmp_data": ["_path", "_new_shape"],
}
V02_EXPORTS = ["Fast4DReg_widget", "register_image", "register_image_from_file", "fast4dreg",
               "register", "set_gpu_acceleration", "get_gpu_info"]


def test_v02_exports_exist():
    for name in V02_EXPORTS:
        assert hasattr(nf, name), name
    assert nf.fast4dreg is nf.register_image and nf.register is nf.register_image
    assert callable(nf.correct_drift) and callable(nf.correct_drift_from_file)


@pytest.mark.parametrize("name", list(V02_API))
def test_v02_signature_prefix_unchanged(name):
    params = list(inspect.signature(getattr(nf, name)).parameters.values())
    old = V02_API[name]
    assert [p.name for p in params[:len(old)]] == old            # same names, same order
    for p in params[len(old):]:                                  # anything new is optional
        assert p.default is not inspect.Parameter.empty or p.kind is p.VAR_KEYWORD
    if name == "register_image":
        defaults = {p.name: p.default for p in params}
        for k, v in V02_DEFAULTS.items():
            assert defaults[k] == v, k
        assert defaults["output_format"] == "legacy" and defaults["export_data"] is False


def test_new_api_has_same_parameters_with_new_defaults():
    new = inspect.signature(correct_drift).parameters
    assert list(new)[:len(V02_API["register_image"])] == V02_API["register_image"]
    assert new["correct_rotation"].default is False
    assert new["output_format"].default == "ome-zarr"
    assert new["export_data"].default is True


@pytest.mark.parametrize("name", list(V02_FUNCTIONS))
def test_v02_helpers_keep_their_signature(name):
    params = list(inspect.signature(getattr(legacy, name)).parameters)
    assert params[:len(V02_FUNCTIONS[name])] == V02_FUNCTIONS[name]


# ---------------------------------------------------------------------------
# register_image (0.2 API): the 0.2 output file and result
# ---------------------------------------------------------------------------

def _stack():
    ref = blobs((6, 48, 64), n=60, sigma=1.5, seed=3)
    frames = [ref, nd_shift(ref, (0, 1.5, -2.0), order=1), nd_shift(ref, (1, 3.0, -4.0), order=1)]
    tzyx = np.stack(frames).astype(np.float32)
    return np.stack([tzyx, 0.5 * tzyx], axis=2)                 # T, Z, C, Y, X


def _assert_v02_file(path, shape, axis_order):
    stored = zarr.open_array(str(path), mode="r")
    assert stored.metadata.zarr_format == 2                      # readable by zarr 2
    assert (path / ".zarray").is_file()
    assert stored.shape == shape
    assert stored.attrs["_ARRAY_DIMENSIONS"] == list(axis_order.lower())
    assert "fast4dreg" in stored.attrs
    return np.asarray(stored[...])


@pytest.mark.parametrize("axis_order,take", [
    ("TZCYX", lambda a: a),
    ("CTZYX", lambda a: a.transpose(2, 0, 1, 3, 4)),
    ("TZYX", lambda a: a[:, :, 0]),
    ("ZYX", lambda a: a[0, :, 0]),
    ("TCYX", lambda a: a[:, 2]),
])
@pytest.mark.parametrize("max_tile_mb", [None, 0.01])
def test_register_image_writes_v02_file(tmp_path, axis_order, take, max_tile_mb):
    img = np.ascontiguousarray(take(_stack()))
    kw = {"axis_order": axis_order, "device": DEVICE, "max_tile_mb": max_tile_mb,
          "correct_xy": "T" in axis_order, "correct_rotation": False,
          "correct_z": "Z" in axis_order and "T" in axis_order}
    leg = register_image(img, output_dir=tmp_path / "legacy", **kw)
    new = correct_drift(img, output_dir=tmp_path / "ome", export_data=False, **kw)
    assert leg["output_path"] == tmp_path / "legacy" / "registered.zarr"
    a = _assert_v02_file(leg["output_path"], img.shape, axis_order)
    assert a.dtype == img.dtype
    np.testing.assert_array_equal(a, np.asarray(leg["registered_image"]))
    np.testing.assert_allclose(a, np.asarray(new["registered_image"]), atol=1e-5)
    assert isinstance(zarr.open(str(new["output_path"]), mode="r"), zarr.Group)  # OME-Zarr


def test_register_image_result_and_files_match_v02(tmp_path):
    img = _stack()
    out = tmp_path / "out"
    res = register_image(img, axis_order="TZCYX", output_dir=out, correct_z=False,
                         correct_rotation=False, device=DEVICE)
    # 0.2 returned drift keys only for the corrections that ran
    assert "xy_drift" in res and res["xy_drift"].shape == (3, 2)
    for key in ("z_drift", "rotation_xy", "rotation_zx", "rotation_zy"):
        assert key not in res
    # 0.2 wrote only registered.zarr (no drift table / plot); temp files removed
    assert sorted(p.name for p in out.iterdir()) == ["registered.zarr"]

    res = register_image(img, axis_order="TZCYX", output_dir=tmp_path / "r", device=DEVICE)
    for key, shape in (("xy_drift", (3, 2)), ("z_drift", (3, 2)), ("rotation_xy", (3,)),
                       ("rotation_zx", (3,)), ("rotation_zy", (3,))):
        assert np.asarray(res[key]).shape == shape               # rotation on by default

    res = register_image(img, axis_order="TZCYX", output_dir=tmp_path / "n", device=DEVICE,
                         correct_rotation=False, return_drifts=False)
    assert {"registered_image", "output_path"} <= set(res) and "xy_drift" not in res


def test_register_image_crops_only_with_xy_and_z(tmp_path):
    # 0.2 cropped only when both XY and Z correction were on
    img = _stack()
    kw = {"axis_order": "TZCYX", "device": DEVICE, "correct_rotation": False,
          "crop_output": True}
    xy_only = register_image(img, output_dir=tmp_path / "a", correct_z=False, **kw)
    assert xy_only["registered_image"].shape == img.shape
    both = register_image(img, output_dir=tmp_path / "b", **kw)
    assert both["registered_image"].shape[3] < img.shape[3]       # Y cropped


def test_register_image_from_file_uses_v02_defaults(tmp_path):
    img = _stack()
    src = tmp_path / "in.npy"
    np.save(src, img)
    res = register_image_from_file(src, output_dir=tmp_path / "o", device=DEVICE,
                                   correct_rotation=False)
    _assert_v02_file(res["output_path"], img.shape, "TZCYX")
    assert "z_drift" in res and "rotation_xy" not in res


def test_register_image_accepts_new_options(tmp_path):
    res = register_image(_stack(), axis_order="TZCYX", output_dir=tmp_path, device=DEVICE,
                         correct_rotation=False, output_format="ome-zarr",
                         voxel_size=(2.0, 0.5, 0.5), export_data=True)
    assert isinstance(zarr.open(str(res["output_path"]), mode="r"), zarr.Group)
    assert any(p.suffix == ".csv" for p in tmp_path.iterdir())
    with pytest.raises(TypeError):
        register_image(_stack(), axis_order="TZCYX", output_dir=tmp_path, no_such_option=1)


def test_legacy_output_with_swapped_channels_and_time(tmp_path):
    # Widget option: the C axis holds time. The pipeline then swaps T and C
    # internally; the legacy file must still be in the input's order.
    from napari_fast4dreg._pipeline import run_registration

    img = np.ascontiguousarray(_stack()[:, 0].transpose(1, 0, 2, 3))   # C(=time), T, Y, X
    gen = run_registration(img, axis_order="CTYX", output_dir=tmp_path / "l",
                           output_format="legacy", device=DEVICE, export_data=False,
                           correct_z=False, swap_channels_and_time=True)
    while True:
        try:
            next(gen)
        except StopIteration as stop:
            res = stop.value
            break
    a = _assert_v02_file(res["output_path"], img.shape, "CTYX")
    np.testing.assert_array_equal(a, np.asarray(res["registered_image"]))


def test_unknown_output_format(tmp_path):
    with pytest.raises(ValueError, match="Unknown output_format"):
        correct_drift(_stack(), axis_order="TZCYX", output_dir=tmp_path,
                       output_format="tiff", device=DEVICE)


# ---------------------------------------------------------------------------
# translate_z_stack (restored 0.2 helper)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind,shift,apply", [
    ("xy", [2.5, -1.25], lambda d, s: legacy.apply_xy_drift(d, [s])),
    ("z", [1.5, 0.0], lambda d, s: legacy.apply_z_drift(d, [s])),
    ("alpha", 4.0, lambda d, s: legacy.apply_alpha_drift(d, [s])),
    ("beta", 3.0, lambda d, s: legacy.apply_beta_drift(d, [s])),
    ("gamma", -3.0, lambda d, s: legacy.apply_gamma_drift(d, [s])),
])
def test_translate_z_stack_matches_apply_functions(kind, shift, apply):
    vol = blobs((24, 40, 48), n=40, sigma=1.5, seed=9).astype(np.float32)
    one = legacy.translate_z_stack(vol, np.asarray(shift), kind)
    assert isinstance(one, np.ndarray) and one.shape == vol.shape   # numpy in, numpy out
    ref = np.asarray(apply(vol[None, None], shift))[0, 0]
    np.testing.assert_allclose(one, ref, atol=1e-5)
    many = legacy.translate_z_stack(np.stack([vol, 2 * vol]), np.asarray(shift), kind)
    assert many.shape == (2, *vol.shape) and hasattr(many, "compute")  # (C,Z,Y,X) -> dask
    np.testing.assert_allclose(np.asarray(many)[1], 2 * one, atol=1e-4)


def test_translate_z_stack_moves_content_by_shift():
    vol = np.zeros((8, 32, 32), np.float32)
    vol[4, 10, 12] = 1.0
    out = legacy.translate_z_stack(vol, np.array([3.0, -2.0]), "xy")
    assert np.unravel_index(np.argmax(out), out.shape) == (4, 13, 10)
    out = legacy.translate_z_stack(vol, np.array([2.0, 5.0]), "z")   # z and x
    assert np.unravel_index(np.argmax(out), out.shape) == (6, 10, 17)
    with pytest.raises(ValueError, match="Unknown transform_type"):
        legacy.translate_z_stack(vol, 1.0, "w")
