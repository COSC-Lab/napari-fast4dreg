"""Chunk-wise processing: planning, block reductions, tile sinks and bounded
memory. numpy on the whole array serves as the oracle."""

import os

import dask
import dask.array as da
import numpy as np
import pytest
import zarr
from dask.callbacks import Callback
from scipy.ndimage import shift as nd_shift

from napari_fast4dreg import _chunked, _estimate, _resample, register_image
from napari_fast4dreg import _transforms as tf

from .synthetic import blobs

DEVICE = os.environ.get("FAST4DREG_TEST_DEVICE", "cpu")
MiB = _chunked.MiB


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(5, 16384, 16384), (512, 2048, 2048), (40, 96, 128),
                                   (1, 300, 70000)])
def test_tile_plan_within_budget_and_aligned(shape):
    budget = 64 * MiB
    tile, inner = _chunked.tile_plan(shape, budget)
    eff = np.prod([min(t, s) for t, s in zip(tile, shape)]) * 4
    assert eff <= budget
    assert all(t % c == 0 for t, c in zip(tile, inner))
    if shape[0] <= 32:
        assert tile[0] >= shape[0]            # thin stacks: flat tiles over all z


def test_tile_plan_thin_stack_is_flat():
    tile, _ = _chunked.tile_plan((5, 16384, 16384), 64 * MiB)
    assert tile[0] == 5 and tile[1] >= 1024 and tile[2] >= 1024


@pytest.mark.parametrize("native, shape", [
    ((1, 16384, 16384), (6, 16384, 16384)),      # whole-plane TIFF pages: split
    ((1, 16, 4096), (300, 4096, 4096)),          # TIFF strips: merged
    ((512, 64, 64), (512, 2048, 2048)),          # zarr columns: kept, bounded
])
def test_block_plan_bounded(native, shape):
    budget = 64 * MiB
    block, inner = _chunked.block_plan(native, shape, budget)
    assert np.prod(block) * 4 <= budget
    assert np.prod(block) * 4 >= budget / 16 or tuple(block) == tuple(shape)
    for b, c, s in zip(block, inner, shape):
        assert b == s or b % c == 0


def test_block_plan_respects_proxy_factors():
    block, _ = _chunked.block_plan((64, 256, 256), (300, 1000, 1000), 4 * MiB,
                                   multiple_of=(1, 4, 8))
    assert block[1] % 4 == 0 or block[1] == 1000
    assert block[2] % 8 == 0 or block[2] == 1000


def test_inner_chunks_shrink_to_budget():
    c = _chunked.inner_chunks((64, 512, 512), budget_bytes=256 * 1024)
    assert np.prod(c) * 4 <= 256 * 1024


# ---------------------------------------------------------------------------
# Resampling into a sink
# ---------------------------------------------------------------------------

def _matrix(shape):
    A = tf.drift_matrix(shape, (1, 1, 1), alpha=4.0, beta=-3.0, gamma=2.0,
                        shift_zyx=(1.25, -2.5, 3.75))
    return tf.to_voxel(A, (1, 1, 1))


@pytest.mark.parametrize("tile", [(7, 13, 45), (24, 40, 48), (5, 64, 9)])
def test_sink_equals_whole_and_sees_the_tile_grid(tile):
    vol = blobs((24, 40, 48), n=40, sigma=2.0, seed=31)
    M = _matrix(vol.shape)
    whole = _resample.resample_array(vol, M, device=DEVICE, tile_shape=None,
                                     out_dtype=np.float32)
    out = np.full(vol.shape, np.nan, np.float32)
    seen = []

    def sink(o0, o1, block):
        seen.append((o0, o1))
        out[tuple(slice(a, b) for a, b in zip(o0, o1))] = block

    dev = _resample.resolve_device(DEVICE)
    ret = _resample.resample_volume(lambda sl: vol[sl], vol.shape, M, vol.shape, device=dev,
                                    tile_shape=tile, out_dtype=np.float32, sink=sink)
    assert ret is None
    assert sorted(seen) == sorted(_resample.tile_grid(vol.shape, tile))
    assert np.abs(out - whole).max() < 1e-4 * vol.max()


def test_region_matches_whole():
    vol = blobs((24, 40, 48), n=40, sigma=2.0, seed=32)
    M = _matrix(vol.shape)
    dev = _resample.resolve_device(DEVICE)
    whole = _resample.resample_volume(lambda sl: vol[sl], vol.shape, M, vol.shape,
                                      device=dev, tile_shape=None)
    region = ((3, 10, 5), (17, 31, 44))
    part = _resample.resample_volume(lambda sl: vol[sl], vol.shape, M, vol.shape,
                                     device=dev, tile_shape=(4, 8, 16), region=region)
    sl = tuple(slice(a, b) for a, b in zip(*region))
    assert np.abs(part - whole[sl]).max() < 1e-4 * vol.max()


def test_reads_are_bounded_by_one_tile():
    vol = blobs((32, 64, 64), n=60, sigma=2.0, seed=33)
    M = _matrix(vol.shape)
    tile = (8, 16, 16)
    biggest = []

    def read(sl):
        part = vol[sl]
        biggest.append(part.size)
        return part

    dev = _resample.resolve_device(DEVICE)
    _resample.resample_volume(read, vol.shape, M, vol.shape, device=dev, tile_shape=tile,
                              sink=lambda *a: None)
    # bbox of a tile under a few degrees of rotation + 1-voxel halo
    assert max(biggest) < 3 * np.prod(np.asarray(tile) + 4)


# ---------------------------------------------------------------------------
# Block reductions
# ---------------------------------------------------------------------------

CHUNKINGS = [(1, 3, 7, 11), (2, 24, 16, 16), (1, 1, 40, 48), (1, 24, 40, 5)]


@pytest.mark.parametrize("chunks", CHUNKINGS)
@pytest.mark.parametrize("kind", ["average", "max", "min"])
def test_block_projections_equal_whole(chunks, kind):
    vol = np.stack([blobs((24, 40, 48), n=30, sigma=2.0, seed=s) for s in (40, 41)])
    ref = da.from_array(vol, chunks=chunks)
    for axis in (1, 2):
        got = _chunked.reduce_projection(ref, axis, kind).compute()
        want = np.stack([_resample.project(v, axis - 1, kind) for v in vol])
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-4)


def test_median_columns_equal_whole():
    vol = blobs((24, 40, 48), n=30, sigma=2.0, seed=42)
    xy = np.zeros((40, 48), np.float32)
    zx = np.zeros((24, 48), np.float32)
    for which, (a0, a1, b0, b1), arr in _chunked.median_columns(
            lambda sl: vol[sl].astype(np.float32), vol.shape, (7, 11), (5, 13)):
        (xy if which == "xy" else zx)[a0:a1, b0:b1] = arr
    np.testing.assert_allclose(xy, np.median(vol, axis=0), rtol=1e-6)
    np.testing.assert_allclose(zx, np.median(vol, axis=1), rtol=1e-6)


@pytest.mark.parametrize("chunks", [(1, 8, 16, 16), (1, 24, 40, 48), (1, 4, 8, 24)])
def test_block_proxy_equals_whole_volume_block_mean(chunks):
    vol = blobs((24, 42, 50), n=30, sigma=2.0, seed=43)[None]
    factors, pshape = (2, 4, 8), (12, 10, 6)
    got = _chunked.block_proxy(da.from_array(vol, chunks=chunks), factors, pshape).compute()
    v = vol[0][:24, :40, :48].reshape(12, 2, 10, 4, 6, 8)
    np.testing.assert_allclose(got[0], v.mean(axis=(1, 3, 5)), rtol=1e-5)


def test_preview_is_block_mean_in_bands():
    img = np.random.default_rng(0).random((101, 77)).astype(np.float32)
    got = _chunked.preview(lambda r0, r1: img[r0:r1], img.shape, (4, 3), band_rows=8)
    want = img[:100, :75].reshape(25, 4, 25, 3).mean(axis=(1, 3))
    np.testing.assert_allclose(got, want, rtol=1e-6)


# ---------------------------------------------------------------------------
# Coarse-to-fine translation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shift", [(13.4, -27.7), (-3.25, 5.5)])
def test_coarse_to_fine_recovers_shift_with_bounded_reads(shift):
    img = blobs((1, 1024, 1024), n=2500, sigma=2.5, seed=44)[0]
    mov = nd_shift(img, shift, order=3, mode="constant")
    g = (4, 4)
    prev = [_chunked.preview(lambda a, b, x=x: x[a:b], x.shape, g) for x in (img, mov)]
    reads = []

    def reader(x):
        def read(sl):
            reads.append(x[sl].size)
            return x[sl]
        return read

    est, conf = _estimate.coarse_to_fine_shift(prev[0], prev[1], g, reader(img), reader(mov),
                                               img.shape, device=DEVICE, patch=128)
    np.testing.assert_allclose(est, shift, atol=0.15)
    assert max(reads) <= 128 * 128
    assert conf > 0


# ---------------------------------------------------------------------------
# Whole pipeline: bounded task results, tile shards, same result
# ---------------------------------------------------------------------------

class _MaxResult(Callback):
    def __init__(self):
        super().__init__()
        self.max = 0
        self.key = None

    def _posttask(self, key, result, dsk, state, worker_id):
        n = getattr(result, "nbytes", 0)
        if isinstance(n, int) and n > self.max:
            self.max, self.key = n, key


def _drifting_stack():
    ref = blobs((8, 256, 320), n=400, sigma=2.0, seed=45)
    frames = [ref, nd_shift(ref, (0, 2.5, -3.0), order=1), nd_shift(ref, (1, 5.0, -6.0), order=1)]
    return np.stack(frames)[None].astype(np.float32)       # CTZYX


def test_pipeline_tasks_stay_within_budget(tmp_path):
    img = _drifting_stack()
    budget_mb = 0.25                                         # one volume is 2.5 MiB
    with _MaxResult() as cb:
        small = register_image(img, axis_order="CTZYX", output_dir=tmp_path / "a",
                               device=DEVICE, export_data=False, max_tile_mb=budget_mb)
    assert cb.max <= 2 * budget_mb * MiB, (cb.max, cb.key)

    shards = zarr.open_group(str(small["output_path"]), mode="r")["0"].shards
    assert np.prod(shards[2:]) * 4 <= budget_mb * MiB

    big = register_image(img, axis_order="CTZYX", output_dir=tmp_path / "b",
                         device=DEVICE, export_data=False)
    np.testing.assert_allclose(small["xy_drift"], big["xy_drift"], atol=0.1)
    np.testing.assert_allclose(small["z_drift"], big["z_drift"], atol=0.1)
    a = np.asarray(small["registered_image"])
    b = np.asarray(big["registered_image"])
    assert np.abs(a - b).max() < 0.02 * img.max()


def test_registered_image_chunks_are_tiles(tmp_path):
    img = _drifting_stack()
    res = register_image(img, axis_order="CTZYX", output_dir=tmp_path, device=DEVICE,
                         export_data=False, max_tile_mb=0.25)
    reg = res["registered_image"]
    assert max(int(np.prod(c)) for c in
               [tuple(ch[0] for ch in reg.chunks)]) * 4 <= 0.25 * MiB
    with dask.config.set(scheduler="threads"):
        assert np.isfinite(reg[0, 1, 0].compute()).all()


def test_volume_workers_budget_free_memory(monkeypatch):
    from napari_fast4dreg import _pipeline

    GiB = 1024 * MiB
    monkeypatch.setattr(_pipeline, "release_memory", lambda: None)
    # a 4 GiB job whose process already holds 1.3 GiB
    monkeypatch.setattr(_pipeline, "free_memory_bytes", lambda: int(2.7 * GiB))
    per_task = _pipeline._tile_task_bytes((256, 256, 256))       # one 64 MiB tile
    assert 512 * MiB <= per_task <= 640 * MiB                     # measured ~550 MiB
    n = _pipeline._volume_workers(per_task, 8)
    assert n >= 1 and 1.3 * GiB + n * per_task <= 4 * GiB          # fits the limit
    monkeypatch.setattr(_pipeline, "free_memory_bytes", lambda: 0)
    assert _pipeline._volume_workers(per_task, 8) == 1            # never zero


def test_process_rss_and_release_memory():
    from napari_fast4dreg import _device

    _device.release_memory()                                      # never raises
    assert _device.process_rss_bytes() >= 0
    assert 0 <= _device.free_memory_bytes() <= _device.available_memory_bytes()


# ---------------------------------------------------------------------------
# memory_mode: whole volumes when they fit, chunk-wise otherwise / after OOM
# ---------------------------------------------------------------------------

def _register(img, tmp_path, name, **kw):
    return register_image(img, axis_order="CTZYX", output_dir=tmp_path / name,
                          device=DEVICE, export_data=False, **kw)


def test_auto_uses_whole_volumes_when_they_fit(tmp_path):
    img = _drifting_stack()
    res = _register(img, tmp_path, "auto", memory_mode="auto")
    assert res["memory_mode"] == "whole"
    shards = zarr.open_group(str(res["output_path"]), mode="r")["0"].shards
    assert all(s >= n for s, n in zip(shards[2:], img.shape[2:]))   # one shard / volume


def test_auto_goes_chunked_when_memory_is_short(tmp_path, monkeypatch):
    from napari_fast4dreg import _pipeline

    img = _drifting_stack()
    whole = _register(img, tmp_path, "whole", memory_mode="whole")
    monkeypatch.setattr(_pipeline, "free_memory_bytes", lambda: 4 * MiB)
    low = _register(img, tmp_path, "low", memory_mode="auto")
    assert whole["memory_mode"] == "whole" and low["memory_mode"] == "chunked"
    np.testing.assert_allclose(low["xy_drift"], whole["xy_drift"], atol=0.1)
    np.testing.assert_allclose(low["z_drift"], whole["z_drift"], atol=0.1)
    diff = np.abs(np.asarray(low["registered_image"]) - np.asarray(whole["registered_image"]))
    assert diff.max() < 0.02 * img.max()


def test_explicit_modes_and_tile_budget(tmp_path):
    img = _drifting_stack()
    assert _register(img, tmp_path, "c", memory_mode="chunked")["memory_mode"] == "chunked"
    assert _register(img, tmp_path, "d")["memory_mode"] == "chunked"        # default
    assert _register(img, tmp_path, "t", max_tile_mb=0.25,
                     memory_mode="auto")["memory_mode"] == "chunked"
    assert _register(img, tmp_path, "w", memory_mode="whole",
                     max_tile_mb=0.25)["memory_mode"] == "whole"
    with pytest.raises(ValueError, match="Unknown memory_mode"):
        _register(img, tmp_path, "x", memory_mode="sometimes")


def test_out_of_memory_in_whole_mode_restarts_chunked(tmp_path, monkeypatch):
    from napari_fast4dreg import Fast4DRegWarning, _pipeline

    real = _pipeline.resample_volume
    calls = {"n": 0}

    def failing_once(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise MemoryError("simulated: cannot allocate the output volume")
        return real(*args, **kwargs)

    monkeypatch.setattr(_pipeline, "resample_volume", failing_once)
    img = _drifting_stack()
    with pytest.warns(Fast4DRegWarning, match="ran out of memory"):
        res = _register(img, tmp_path, "oom", memory_mode="auto")
    assert res["memory_mode"] == "chunked"
    assert any("restarted chunk-wise" in n for n in res["notes"])
    assert np.isfinite(np.asarray(res["registered_image"])).all()

    calls["n"] = 0                                     # forced whole: no fallback
    with pytest.raises(MemoryError):
        _register(img, tmp_path, "oom2", memory_mode="whole")


def test_auto_tile_size_follows_free_memory(monkeypatch):
    from napari_fast4dreg import _pipeline

    GiB = 1024 * MiB
    monkeypatch.setattr(_pipeline, "release_memory", lambda: None)
    for free, expect in [(64 * GiB, 512), (int(0.5 * GiB), 32)]:
        monkeypatch.setattr(_pipeline, "free_memory_bytes", lambda f=free: f)
        assert _pipeline._auto_tile_mb(16) == expect
    # 4 GiB job holding 1.3 GiB: a smaller tile that still leaves 2 tasks room
    monkeypatch.setattr(_pipeline, "free_memory_bytes", lambda: int(2.7 * GiB))
    mb = _pipeline._auto_tile_mb(8)
    assert 32 <= mb < 512
    assert 2 * _pipeline._tile_task_bytes((int(mb * MiB) // 4,)) <= 0.7 * 2.7 * GiB + MiB
    assert _pipeline._auto_tile_mb(1) >= mb                       # one worker: room for more
