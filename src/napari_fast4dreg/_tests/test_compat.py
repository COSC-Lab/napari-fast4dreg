"""Backward compatibility with napari-fast4dreg 0.2: signatures, legacy
output layout and the old helper functions."""

from __future__ import annotations

import inspect
import os

import numpy as np
import pytest
import zarr
from scipy.ndimage import shift as nd_shift

import napari_fast4dreg as nf
from napari_fast4dreg import _fast4Dreg_functions as legacy
from napari_fast4dreg import register_image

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
                "correct_xy": True, "correct_z": True, "crop_output": False,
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
        assert defaults["correct_rotation"] is False             # documented change


@pytest.mark.parametrize("name", list(V02_FUNCTIONS))
def test_v02_helpers_keep_their_signature(name):
    params = list(inspect.signature(getattr(legacy, name)).parameters)
    assert params[:len(V02_FUNCTIONS[name])] == V02_FUNCTIONS[name]


# ---------------------------------------------------------------------------
# output_format="legacy": the 0.2 layout
# ---------------------------------------------------------------------------

def _stack():
    ref = blobs((6, 48, 64), n=60, sigma=1.5, seed=3)
    frames = [ref, nd_shift(ref, (0, 1.5, -2.0), order=1), nd_shift(ref, (1, 3.0, -4.0), order=1)]
    tzyx = np.stack(frames).astype(np.float32)
    return np.stack([tzyx, 0.5 * tzyx], axis=2)                 # T, Z, C, Y, X


@pytest.mark.parametrize("axis_order,take", [
    ("TZCYX", lambda a: a),
    ("CTZYX", lambda a: a.transpose(2, 0, 1, 3, 4)),
    ("TZYX", lambda a: a[:, :, 0]),
    ("ZYX", lambda a: a[0, :, 0]),
    ("TCYX", lambda a: a[:, 2]),
])
@pytest.mark.parametrize("max_tile_mb", [None, 0.01])
def test_legacy_output_is_plain_array_in_input_order(tmp_path, axis_order, take,
                                                     max_tile_mb):
    img = np.ascontiguousarray(take(_stack()))
    kw = {"axis_order": axis_order, "device": DEVICE, "export_data": False,
          "max_tile_mb": max_tile_mb, "correct_xy": "T" in axis_order,
          "correct_z": "Z" in axis_order and "T" in axis_order}
    leg = register_image(img, output_dir=tmp_path / "legacy", output_format="legacy", **kw)
    ome = register_image(img, output_dir=tmp_path / "ome", **kw)
    stored = zarr.open(str(leg["output_path"]), mode="r")
    assert isinstance(stored, zarr.Array)                        # not an OME-Zarr group
    assert stored.shape == img.shape
    assert list(stored.metadata.dimension_names) == list(axis_order.lower())
    a = np.asarray(stored[...])
    np.testing.assert_array_equal(a, np.asarray(leg["registered_image"]))
    np.testing.assert_allclose(a, np.asarray(ome["registered_image"]), atol=1e-5)
    assert "fast4dreg" in stored.attrs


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
    stored = zarr.open(str(res["output_path"]), mode="r")
    assert stored.shape == img.shape
    np.testing.assert_array_equal(np.asarray(stored[...]), np.asarray(res["registered_image"]))


def test_unknown_output_format(tmp_path):
    with pytest.raises(ValueError, match="Unknown output_format"):
        register_image(_stack(), axis_order="TZCYX", output_dir=tmp_path,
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
