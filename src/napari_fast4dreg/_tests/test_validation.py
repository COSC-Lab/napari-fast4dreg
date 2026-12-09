"""User-facing errors and warnings: each must say what is wrong and what to do."""

import numpy as np
import pytest

from napari_fast4dreg import Fast4DRegWarning, register_image
from napari_fast4dreg._axis_utils import convert_to_ctzyx
from napari_fast4dreg._io import parse_voxel_size, read_image
from napari_fast4dreg._validation import (
    check_dtype,
    check_options,
    check_output_dir,
    parse_ref_channels,
    plan_corrections,
)

OPTS = {"projection_type": "average", "reference_mode": "relative",
        "rotation_planes": ("xy", "zx", "zy"), "correct_rotation": False,
        "max_rotation_deg": 10, "min_axial_planes": 16, "min_rotation_confidence": 6,
        "num_workers": None, "output_chunks": None, "tile_shape": None}


def _plan(shape_tczyx, axis_order, **kw):
    args = {"correct_xy": True, "correct_z": True, "rot_planes": [],
            "min_axial_planes": 16, "voxel_known": True, "normalize_channels": False,
            "n_refs": 1}
    args.update(kw)
    return plan_corrections(shape_tczyx=shape_tczyx, axis_order=axis_order, **args)


# ---- axis order ---------------------------------------------------------------

@pytest.mark.parametrize("order, fragment", [
    ("TZDC", "unknown letter(s) D"),
    ("TTYX", "T appears more than once"),
    ("TZY", "has no X"),
    ("", "empty"),
])
def test_axis_order_errors(order, fragment):
    with pytest.raises(ValueError, match="Invalid axis order") as exc:
        convert_to_ctzyx(np.zeros((2, 2, 4, 4)), order)
    assert fragment in str(exc.value)


def test_axis_order_length_mismatch_suggests_orders():
    with pytest.raises(ValueError) as exc:
        convert_to_ctzyx(np.zeros((3, 5, 16, 16)), "ZYX")
    msg = str(exc.value)
    assert "4 dimensions" in msg and "(3, 5, 16, 16)" in msg and "TZYX" in msg


# ---- reference channel --------------------------------------------------------

def test_ref_channel_out_of_range_lists_valid_range():
    with pytest.raises(ValueError, match=r"valid: 0-1"):
        parse_ref_channels(3, n_channels=2)


def test_ref_channel_single_channel_hints_missing_c_axis():
    with pytest.raises(ValueError) as exc:
        parse_ref_channels(1, n_channels=1, axis_order="TZYX")
    assert "no C" in str(exc.value) and "only valid reference channel is 0" in str(exc.value)


def test_ref_channel_unparsable():
    with pytest.raises(ValueError, match="is not valid"):
        parse_ref_channels("first", n_channels=2)
    with pytest.raises(ValueError, match="No reference channel"):
        parse_ref_channels("", n_channels=2)


def test_ref_channel_multichannel_mode_mentions_timepoints():
    with pytest.raises(ValueError, match="timepoint"):
        parse_ref_channels(5, n_channels=3, channels_are_time=True)


def test_ref_channel_formats():
    assert parse_ref_channels("0, 2", 3) == [0, 2]
    assert parse_ref_channels([1, 1], 3) == [1]
    assert parse_ref_channels("[0 1]", 3) == [0, 1]


# ---- options ------------------------------------------------------------------

def test_rotation_on_without_planes_is_an_error():
    with pytest.raises(ValueError, match="no rotation plane is selected"):
        check_options(**{**OPTS, "correct_rotation": True, "rotation_planes": ()})


@pytest.mark.parametrize("key, value, fragment", [
    ("projection_type", "sum", "Unknown projection type"),
    ("reference_mode", "previous", "Unknown reference mode"),
    ("rotation_planes", ("xz",), "Unknown rotation plane"),
    ("max_rotation_deg", 0, "max_rotation_deg"),
    ("min_axial_planes", 1, "min_axial_planes"),
    ("num_workers", 0, "num_workers"),
    ("output_chunks", (1, 2), "output_chunks"),
])
def test_option_errors(key, value, fragment):
    with pytest.raises(ValueError, match=fragment):
        check_options(**{**OPTS, key: value})


def test_options_normalised():
    proj, mode, planes = check_options(**{**OPTS, "projection_type": "Max",
                                          "reference_mode": "First Frame",
                                          "rotation_planes": "zy, xy"})
    assert (proj, mode, planes) == ("max", "first_frame", ["xy", "zy"])


def test_voxel_size_errors():
    with pytest.raises(ValueError, match="z, y, x order"):
        parse_voxel_size("a, b, c")
    with pytest.raises(ValueError, match="positive"):
        parse_voxel_size((0, 1, 1))
    assert parse_voxel_size("2, 0.5 0.5") == (2.0, 0.5, 0.5)


def test_dtype_errors():
    with pytest.raises(ValueError, match="boolean"):
        check_dtype(np.bool_)
    with pytest.raises(ValueError, match="Unsupported pixel type"):
        check_dtype(np.complex64)
    assert check_dtype(np.uint16) == np.uint16


def test_output_dir_is_a_file(tmp_path):
    f = tmp_path / "file.txt"
    f.write_text("x")
    with pytest.raises(ValueError, match="is a file, not a folder"):
        check_output_dir(f)


def test_read_image_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        read_image(tmp_path / "missing.tif")
    bad = tmp_path / "image.czi"
    bad.write_bytes(b"\0")
    with pytest.raises(ValueError, match="Unsupported file format"):
        read_image(bad)


# ---- skipped corrections --------------------------------------------------------

def test_z_correction_without_z_axis_explains_why():
    _, correct_z, _, notes = _plan((5, 1, 1, 32, 32), "TYX")
    assert correct_z is False
    assert any("Z drift correction skipped" in n and "no Z axis" in n and "'TYX'" in n
               for n in notes)


def test_z_correction_with_single_plane():
    _, correct_z, _, notes = _plan((5, 1, 1, 32, 32), "TZYX")
    assert correct_z is False
    assert any("only one plane" in n for n in notes)


def test_axial_rotation_thin_stack():
    _, _, planes, notes = _plan((5, 1, 5, 64, 64), "TZYX", rot_planes=["xy", "zx", "zy"])
    assert planes == ["xy"]
    assert any("ZX/ZY rotation skipped" in n and "5 z-planes" in n for n in notes)


def test_axial_rotation_no_z():
    _, _, planes, notes = _plan((5, 1, 1, 64, 64), "TYX", rot_planes=["zx"])
    assert planes == []
    assert any("ZX rotation skipped" in n and "no Z axis" in n for n in notes)


def test_axial_rotation_unknown_voxel_size():
    _, _, planes, notes = _plan((5, 1, 32, 64, 64), "TZYX", rot_planes=["zy"],
                                voxel_known=False)
    assert planes == ["zy"]
    assert any("No voxel size given" in n for n in notes)


def test_single_timepoint_suggests_time_axis():
    *_, notes = _plan((1, 1, 8, 32, 32), "ZYX")
    assert any("single timepoint" in n and "has no T" in n for n in notes)


def test_nothing_enabled():
    *_, notes = _plan((4, 1, 8, 32, 32), "TZYX", correct_xy=False, correct_z=False)
    assert any("No correction is enabled" in n for n in notes)


def test_normalize_single_reference():
    *_, notes = _plan((4, 2, 8, 32, 32), "TCZYX", normalize_channels=True, n_refs=1)
    assert any("Normalize channels" in n for n in notes)


def test_clean_request_has_no_notes():
    *_, notes = _plan((4, 2, 32, 32, 32), "TCZYX", rot_planes=["xy", "zx", "zy"])
    assert notes == []


# ---- end to end through the API ----------------------------------------------------

def test_api_raises_before_writing(tmp_path):
    img = np.random.default_rng(0).integers(0, 255, (3, 4, 32, 32), dtype=np.uint8)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="valid: 0-0|only valid reference channel is 0"):
        register_image(img, axis_order="TZYX", ref_channel=2, output_dir=out,
                       device="cpu")
    assert not out.exists()


def test_api_z_without_z_axis_warns_and_runs(tmp_path):
    img = np.random.default_rng(0).integers(0, 255, (3, 32, 32), dtype=np.uint8)
    messages = []
    with pytest.warns(Fast4DRegWarning, match="no Z axis"):
        result = register_image(img, axis_order="TYX", output_dir=tmp_path,
                                correct_z=True, device="cpu",
                                progress_callback=messages.append)
    assert result["registered_image"].shape == img.shape
    assert any(m.startswith("Warning: Z drift correction skipped") for m in messages)
    assert any("no Z axis" in n for n in result["notes"])


def test_api_empty_reference_frame_warns(tmp_path):
    rng = np.random.default_rng(1)
    img = rng.integers(1, 255, (3, 4, 32, 32)).astype(np.uint16)
    img[1] = 0
    with pytest.warns(Fast4DRegWarning, match="empty or uniform"):
        register_image(img, axis_order="TZYX", output_dir=tmp_path, device="cpu")


def test_api_unavailable_device(tmp_path):
    img = np.zeros((2, 4, 16, 16), np.uint8)
    with pytest.raises(ValueError, match="not available on this computer"):
        register_image(img, axis_order="TZYX", output_dir=tmp_path, device="cuda:99")


def test_unavailable_device_writes_nothing(tmp_path):
    img = np.zeros((2, 4, 16, 16), np.uint8)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="not available"):
        register_image(img, axis_order="TZYX", output_dir=out, device="cuda:99")
    assert not out.exists()
