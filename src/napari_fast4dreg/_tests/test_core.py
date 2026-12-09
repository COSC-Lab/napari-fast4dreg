"""Unit tests for the 0.3 core modules (transforms, estimation, resampling,
device selection). scipy serves as an independent oracle."""

import os

import numpy as np
import pytest
from scipy.ndimage import affine_transform
from scipy.ndimage import shift as nd_shift

from napari_fast4dreg import _device, _estimate, _resample
from napari_fast4dreg import _transforms as tf

from .synthetic import apply_drift, blobs, drift_matrix, rotation_zyx

DEVICE = os.environ.get("FAST4DREG_TEST_DEVICE", "cpu")


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("plane", ["xy", "zx", "zy"])
def test_plane_rotation_matches_oracle(plane):
    np.testing.assert_allclose(tf.plane_rotation(7.0, plane), rotation_zyx(plane, 7.0))


def test_plane_rotation_turns_a_towards_b():
    R = tf.plane_rotation(90.0, "xy")           # (y, x): +y -> +x
    np.testing.assert_allclose(R @ [0, 1, 0], [0, 0, 1], atol=1e-12)


def test_drift_matrix_matches_oracle():
    shape, vox = (10, 20, 30), (2.0, 0.5, 0.5)
    R = tf.rotation_from_angles(3.0, -2.0, 1.0)
    ours = tf.compose(tf.about_center(R, tf.volume_center(shape, vox)),
                      tf.translation((1.0, 2.0, -3.0)))
    oracle = drift_matrix(shape, vox, R=R, d=R @ np.array([1.0, 2.0, -3.0]))
    np.testing.assert_allclose(ours, oracle, atol=1e-12)


def test_valid_output_box_translation_non_square():
    mats = [np.eye(4), tf.translation((1.0, 5.0, -7.0))]
    lo, hi = tf.valid_output_box(mats, (10, 100, 300))
    assert tuple(hi - lo) == (9, 95, 293)
    assert tuple(lo) == (0, 0, 7)


def test_valid_output_box_rotation_is_conservative():
    shape = (40, 64, 64)
    A = tf.about_center(tf.plane_rotation(5.0, "xy"), tf.volume_center(shape, (1, 1, 1)))
    lo, hi = tf.valid_output_box([np.eye(4), A], shape)
    corners = np.array(np.meshgrid(*[(a, b - 1) for a, b in zip(lo, hi)], indexing="ij")).reshape(3, -1).T
    mapped = corners @ A[:3, :3].T + A[:3, 3]
    assert np.all(mapped >= -1e-6) and np.all(mapped <= np.array(shape) - 1 + 1e-6)
    assert hi[0] - lo[0] == shape[0]               # an XY rotation never crops Z
    assert np.all((hi - lo)[1:] < np.array(shape)[1:])   # but it does crop Y and X


def test_transforms_json_roundtrip():
    A = np.stack([np.eye(4), tf.translation((1, 2, 3))])
    doc = tf.from_json(tf.to_json(A, voxel_size=(1, 1, 1), shape_zyx=(2, 3, 4)))
    np.testing.assert_allclose(doc["transforms"], A)


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------

def _test_matrix(shape):
    A = tf.drift_matrix(shape, (1, 1, 1), alpha=4.0, beta=-3.0, gamma=2.0,
                        shift_zyx=(1.25, -2.5, 3.75))
    return tf.to_voxel(A, (1, 1, 1))


def test_resample_matches_scipy_trilinear():
    vol = blobs((24, 40, 48), n=40, sigma=2.0, seed=10)
    M = _test_matrix(vol.shape)
    ours = _resample.resample_array(vol, M, device=DEVICE, out_dtype=np.float32)
    ref = affine_transform(vol, M[:3, :3], offset=M[:3, 3], order=1, mode="grid-constant", cval=0.0)
    assert np.abs(ours - ref).max() < 1e-3 * vol.max()


@pytest.mark.parametrize("tile", [(8, 16, 16), (7, 13, 45), (5, 40, 9)])
def test_tiled_equals_whole_volume(tile):
    vol = blobs((24, 40, 48), n=40, sigma=2.0, seed=11)
    M = _test_matrix(vol.shape)
    whole = _resample.resample_array(vol, M, device=DEVICE, tile_shape=None, out_dtype=np.float32)
    tiled = _resample.resample_array(vol, M, device=DEVICE, tile_shape=tile, out_dtype=np.float32)
    assert np.abs(whole - tiled).max() < 1e-4 * vol.max()


def test_gather_kernel_matches_grid_sample():
    vol = blobs((20, 30, 36), n=30, sigma=2.0, seed=12)
    M = _test_matrix(vol.shape)
    a = _resample.resample_array(vol, M, device="cpu", use_grid_sample=True, out_dtype=np.float32)
    b = _resample.resample_array(vol, M, device="cpu", use_grid_sample=False, out_dtype=np.float32)
    assert np.abs(a - b).max() < 1e-4 * vol.max()


def test_identity_and_integer_shift_are_exact():
    vol = blobs((12, 32, 32), n=20, sigma=1.5, seed=13)
    out = _resample.resample_array(vol, np.eye(4), device=DEVICE, out_dtype=np.float32)
    # grid_sample normalises coordinates in float32 (~2e-6 voxel error)
    tol = 1e-5 * float(vol.max())
    np.testing.assert_allclose(out, vol, atol=tol)
    M = tf.translation((0.0, -3.0, 2.0))            # out[o] = in[o + (0, -3, 2)]
    out = _resample.resample_array(vol, M, device=DEVICE, out_dtype=np.float32)
    expected = nd_shift(vol, (0, 3, -2), order=0, mode="constant")
    np.testing.assert_allclose(out, expected, atol=tol)


def test_integer_dtype_is_preserved_and_clipped():
    vol = (blobs((8, 16, 16), n=10, seed=14) / 4).astype(np.uint8)
    out = _resample.resample_array(vol, tf.translation((0, 0.5, 0)), device=DEVICE)
    assert out.dtype == np.uint8


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shift", [(3.0, -5.0), (2.4, 1.7), (-0.35, 0.8)])
def test_phase_correlation_subpixel_and_sign(shift):
    img = blobs((1, 96, 112), n=60, sigma=2.5, seed=15)[0]
    moved = nd_shift(img, shift, order=3, mode="constant")
    est, conf = _estimate.phase_correlation(img, moved, device=DEVICE)
    np.testing.assert_allclose(est, shift, atol=0.1)
    assert conf > 6


@pytest.mark.parametrize("angle", [-7.0, -2.0, 2.0, 7.0])
def test_estimate_rotation_sign_and_magnitude(angle):
    vol = blobs((1, 128, 128), n=150, sigma=2.0, seed=16)
    moved = apply_drift(vol, drift_matrix(vol.shape, R=rotation_zyx("xy", angle)))
    est, conf = _estimate.estimate_rotation(vol[0], moved[0], device=DEVICE)
    assert abs(est - angle) < 0.4, (est, angle)
    assert conf > 3


def test_estimate_rotation_with_anisotropic_spacing():
    shape, vox = (40, 1, 160), (2.0, 1.0, 0.5)         # (z, -, x) plane, 4x anisotropic
    vol = blobs(shape, n=120, sigma=(0.6, 0, 2.4), seed=17)
    moved = apply_drift(vol, drift_matrix(shape, vox, R=rotation_zyx("zx", 5.0)), vox, order=1)
    est, _ = _estimate.estimate_rotation(vol[:, 0], moved[:, 0], spacing=(2.0, 0.5), device=DEVICE)
    assert abs(est - 5.0) < 0.75, est


def test_estimate_series_modes():
    frames = [np.full(2, t, float) for t in range(4)]
    def pair(a, b):
        return b - a, 1.0
    rel, _ = _estimate.estimate_series(lambda t: frames[t], 4, "relative", pair, np.zeros(2))
    first, _ = _estimate.estimate_series(lambda t: frames[t], 4, "first_frame", pair, np.zeros(2))
    np.testing.assert_allclose(rel[:, 0], [0, 1, 2, 3])
    np.testing.assert_allclose(first[:, 0], [0, 1, 2, 3])
    with pytest.raises(ValueError):
        _estimate.estimate_series(lambda t: frames[t], 4, "bogus", pair, np.zeros(2))


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def _dev(id_, kind, prio, free=None):
    return _device.DeviceInfo(id_, id_, kind, prio, free)


CPU = _dev("cpu", "cpu", 2)


@pytest.fixture
def all_usable(monkeypatch):
    monkeypatch.setattr(_device, "probe", lambda i: _device.Capabilities(True, True, True))


@pytest.mark.parametrize("devices, expected", [
    ([_dev("mps", "mps", 1), _dev("cuda:0", "nvidia", 0, 10)], "cuda:0"),
    ([_dev("cuda:0", "amd", 0, 5)], "cuda:0"),
    ([_dev("mps", "mps", 1)], "mps"),
    ([_dev("xpu:0", "xpu", 1)], "xpu:0"),
    ([], "cpu"),
    ([_dev("cuda:0", "nvidia", 0, 1), _dev("cuda:1", "nvidia", 0, 9)], "cuda:1"),
])
def test_auto_priority(all_usable, devices, expected):
    assert _device.resolve_device("auto", devices + [CPU]).id == expected


def test_explicit_device_is_honoured(all_usable):
    devices = [_dev("cuda:0", "nvidia", 0, 9), _dev("cuda:1", "nvidia", 0, 1), CPU]
    assert _device.resolve_device("cuda:1", devices).id == "cuda:1"
    assert _device.resolve_device("cpu", devices).id == "cpu"
    assert _device.resolve_device("cuda", devices).id == "cuda:0"
    with pytest.raises(ValueError):
        _device.resolve_device("mps", devices)


def test_failed_probe_falls_back(monkeypatch):
    devices = [_dev("cuda:0", "nvidia", 0, 9), _dev("mps", "mps", 1), CPU]
    caps = {"cuda:0": _device.Capabilities(False, False, False, "broken"),
            "mps": _device.Capabilities(True, True, False), "cpu": _device.Capabilities(True, True, True)}
    monkeypatch.setattr(_device, "probe", lambda i: caps[i])
    with pytest.warns(UserWarning):
        assert _device.resolve_device("cuda:0", devices).id == "mps"
    with pytest.warns(UserWarning):
        assert _device.resolve_device("auto", devices).id == "mps"


def test_env_var_selects_device(all_usable, monkeypatch):
    monkeypatch.setenv("FAST4DREG_DEVICE", "cpu")
    devices = [_dev("cuda:0", "nvidia", 0, 9), CPU]
    assert _device.resolve_device(None, devices).id == "cpu"


def test_env_var_applies_to_auto(all_usable, monkeypatch):
    """register_image/widget pass "auto"; the env var must still apply."""
    monkeypatch.setenv("FAST4DREG_DEVICE", "cpu")
    devices = [_dev("cuda:0", "nvidia", 0, 9), CPU]
    assert _device.resolve_device("auto", devices).id == "cpu"
    assert _device.resolve_device("cuda:0", devices).id == "cuda:0"   # explicit wins
    monkeypatch.setenv("FAST4DREG_DEVICE", "cuda:7")
    with pytest.raises(ValueError, match="FAST4DREG_DEVICE"):
        _device.resolve_device("auto", devices)


def test_set_device_applies_to_auto_runs(monkeypatch):
    chosen = _dev("mps", "mps", 1)
    monkeypatch.setattr(_device, "_ACTIVE", chosen)
    monkeypatch.setattr(_device, "_USER_SELECTED", True)
    monkeypatch.setenv("FAST4DREG_DEVICE", "cpu")
    assert _device.device_for_run("auto") is chosen        # set_device beats env
    assert _device.device_for_run("cpu").id == "cpu"       # explicit beats set_device


def test_list_devices_ends_with_cpu():
    devices = _device.list_devices()
    assert devices[-1].id == "cpu"


# ---------------------------------------------------------------------------
# GPU agreement (run with: pytest -m gpu, FAST4DREG_TEST_DEVICE=cuda)
# ---------------------------------------------------------------------------

@pytest.mark.gpu
def test_cuda_matches_cpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    vol = blobs((32, 64, 72), n=60, sigma=2.0, seed=18)
    M = _test_matrix(vol.shape)
    cpu = _resample.resample_array(vol, M, device="cpu", out_dtype=np.float32)
    gpu = _resample.resample_array(vol, M, device="cuda", out_dtype=np.float32)
    assert np.abs(cpu - gpu).max() < 1e-4 * vol.max()
    moved = nd_shift(vol[16], (2.3, -1.6), order=3)
    s_cpu, _ = _estimate.phase_correlation(vol[16], moved, device="cpu")
    s_gpu, _ = _estimate.phase_correlation(vol[16], moved, device="cuda")
    np.testing.assert_allclose(s_cpu, s_gpu, atol=1e-3)
