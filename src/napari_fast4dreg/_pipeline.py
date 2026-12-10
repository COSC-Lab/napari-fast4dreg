"""Registration pipeline shared by the programmatic API and the napari widget.

``run_registration`` is a generator: it yields ``(step, total, message)``
progress events and returns the result dict (``StopIteration.value``).

Passes over the data:

1. Read the input once: stage it to a sharded zarr v3 store and, from the
   same reads, compute the XY / ZX projections of the reference channel(s)
   and (for ZX/ZY rotation) a small downsampled proxy volume per timepoint.
2. Rotation (optional): alpha from the full-resolution XY projections, beta
   and gamma from projections of the proxy after undoing the earlier angles.
   If any rotation was found, the projections are recomputed from the
   rotation-corrected data (one extra read pass) for the translation step.
3. Translation from the projections (sub-pixel phase correlation).
4. Compose one drift matrix per timepoint and resample every (t, c) volume
   once, tile by tile, straight into the OME-Zarr output.
"""

from __future__ import annotations

import json
import queue
import shutil
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import dask
import dask.array as da
import numpy as np
import torch
from dask.callbacks import Callback

from . import _transforms as tf
from ._axis_utils import (
    convert_to_ctzyx,
    parse_axis_order,
    revert_to_original_axis_order,
)
from ._chunked import (
    INNER,
    MiB,
    block_plan,
    block_proxy,
    median_column_tiles,
    median_columns,
    preview,
    preview_factors,
    reduce_projection,
    shard_for,
    tile_plan,
)
from ._device import (
    available_cpus,
    default_num_workers,
    device_for_run,
    free_memory_bytes,
    probe,
    release_memory,
)
from ._estimate import (
    coarse_to_fine_shift,
    estimate_rotation,
    estimate_series,
    phase_correlation,
)
from ._io import (
    LegacyOutput,
    _plane_tiles,
    create_ome_zarr,
    create_plain_array,
    create_volume_array,
    imagej_dtype,
    parse_voxel_size,
    write_imagej_tiff,
)
from ._resample import SAMPLE_VOXELS, project, resample_volume, tile_grid
from ._validation import (
    Fast4DRegWarning,
    check_dtype,
    check_options,
    check_output_dir,
    parse_ref_channels,
    plan_corrections,
)

__all__ = ["run_registration", "parse_ref_channels", "Fast4DRegWarning"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def proxy_factors(shape_zyx, voxel, budget, min_samples=64):
    """Integer block-mean factors so the proxy has <= ``budget`` voxels.

    Greedily coarsens the axis with the finest (proxy) spacing, but keeps at
    least ``min_samples`` samples along every axis that has them, so a thin
    axis (usually Z) keeps its full resolution. Factors are powers of two, so
    the chunk-wise input blocks can be aligned to them.
    """
    shape = np.asarray(shape_zyx, int)
    voxel = np.asarray(voxel, float)
    f = np.ones(3, int)
    while np.prod(shape // f) > budget:
        candidates = [i for i in range(3)
                      if shape[i] // (f[i] * 2) >= min(min_samples, shape[i])
                      and shape[i] // (f[i] * 2) >= 1]
        if not candidates:
            candidates = [int(np.argmax(shape // f))]
            if shape[candidates[0]] // (f[candidates[0]] * 2) < 1:
                break
        i = min(candidates, key=lambda k: voxel[k] * f[k])
        f[i] *= 2
    return tuple(int(x) for x in f)


class _QueueProgress(Callback):
    """dask callback that reports the finished fraction to a queue."""

    def __init__(self, q):
        super().__init__()
        self._q = q

    def _report(self, state):
        done = len(state["finished"])
        total = done + sum(len(state[k]) for k in ("ready", "waiting", "running"))
        self._q.put(done / max(total, 1))

    def _start_state(self, dsk, state):
        self._report(state)

    def _posttask(self, key, result, dsk, state, worker_id):
        self._report(state)


class _Progress:
    def __init__(self, n_stages):
        self.n = max(1, n_stages)
        self.i = 0

    def event(self, frac, message):
        step = min(self.i * 100 + int(max(0.0, min(1.0, frac)) * 100), self.n * 100)
        return (step, self.n * 100, message)

    def next(self):
        self.i = min(self.i + 1, self.n)


def _run_dask(progress, label, fn, num_workers):
    """Run ``fn`` (which calls dask.compute) in a thread, yielding progress.

    While it runs, torch's intra-op thread pool is shrunk so that dask
    workers x torch threads stays within the available cores; estimation
    between passes gets all cores back.
    """
    q = queue.Queue()

    def target():
        previous = torch.get_num_threads()
        torch.set_num_threads(max(1, available_cpus() // max(1, num_workers)))
        try:
            with dask.config.set(scheduler="threads", num_workers=num_workers), \
                    _QueueProgress(q):
                return fn()
        finally:
            torch.set_num_threads(previous)

    return (yield from _follow_thread(progress, label, target, q))


def _follow_thread(progress, label, target, q):
    """Run ``target`` in a thread; yield progress from the fractions in ``q``."""
    last = -1
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(target)
        while not fut.done():
            frac = None
            try:
                frac = q.get(timeout=0.25)
                while True:
                    frac = q.get_nowait()
            except queue.Empty:
                pass
            if frac is not None and int(frac * 100) != last:
                last = int(frac * 100)
                yield progress.event(frac, f"{label} ({last}%)")
        result = fut.result()
    yield progress.event(1.0, f"{label} (done)")
    progress.next()
    return result


def _as_dask(image):
    """Lazy view of the input without whole-array chunks or hashing.

    Arrays with their own chunking (zarr, h5py) keep it; in-memory arrays
    are cut into plane tiles (the block plan merges them as needed).
    """
    if isinstance(image, da.Array):
        return image
    if not hasattr(image, "shape") or not hasattr(image, "dtype"):
        image = np.asarray(image)
    native = getattr(image, "chunks", None)
    if not (isinstance(native, tuple) and len(native) == len(image.shape)
            and all(isinstance(c, (int, np.integer)) for c in native)):
        native = _plane_tiles(image.shape)
    return da.from_array(image, chunks=native, name=False)


def _axis_chunks(n, t):
    n, t = int(n), max(1, int(t))
    return tuple(min(t, n - s) for s in range(0, n, t)) or (0,)


def _largest_divisor_le(n, cap):
    for d in range(max(1, min(int(n), int(cap))), 0, -1):
        if int(n) % d == 0:
            return d
    return 1


def _output_tiles(out_shape, budget, tile_shape, output_chunks):
    """Output tile (= shard) and inner chunk."""
    if tile_shape is None:
        return tile_plan(out_shape, budget, 4, inner=output_chunks)
    tile = tuple(int(v) for v in tile_shape)
    if output_chunks:
        inner = tuple(int(v) for v in output_chunks)
    else:
        inner = tuple(_largest_divisor_le(t, c) for t, c in zip(tile, INNER))
    if any(t % c for t, c in zip(tile, inner)):
        raise ValueError(
            f"tile_shape {tile} must be a multiple of output_chunks {inner} on every axis.")
    return tile, inner


def _projection_stores(ref, kind, tmp, tag, n_t, shape_zyx, budget):
    """Zarr targets for the XY / ZX projections of ``ref`` (T, Z, Y, X).

    For mean / max / min the projections are block reductions of ``ref`` and
    the arrays get the same chunk grid as the dask result, so the stores
    never touch a chunk from two tasks. For median the arrays get the column
    tiling of ``_median_pass`` and no dask sources are returned.
    """
    n_z, n_y, n_x = (int(s) for s in shape_zyx)
    if kind == "median":
        xy_t, zx_t = median_column_tiles(shape_zyx, budget)
        pxy = create_plain_array(tmp / f"{tag}_xy.zarr", (n_t, n_y, n_x), np.float32, (1, *xy_t))
        pzx = create_plain_array(tmp / f"{tag}_zx.zarr", (n_t, n_z, n_x), np.float32, (1, *zx_t))
        return pxy, pzx, [], []
    xy = reduce_projection(ref, 1, kind)
    zx = reduce_projection(ref, 2, kind)
    pxy = create_plain_array(tmp / f"{tag}_xy.zarr", (n_t, n_y, n_x), np.float32,
                             (1, xy.chunks[1][0], xy.chunks[2][0]))
    pzx = create_plain_array(tmp / f"{tag}_zx.zarr", (n_t, n_z, n_x), np.float32,
                             (1, zx.chunks[1][0], zx.chunks[2][0]))
    return pxy, pzx, [xy, zx], [pxy, pzx]


def _median_pass(reader_for, n_t, shape_zyx, budget, pxy, pzx):
    """Exact median projections from column reads (no whole volume)."""
    xy_t, zx_t = median_column_tiles(shape_zyx, budget)

    def task(t):
        for which, (a0, a1, b0, b1), arr in median_columns(reader_for(t), shape_zyx,
                                                            xy_t, zx_t):
            (pxy if which == "xy" else pzx)[t, a0:a1, b0:b1] = arr

    return lambda: dask.compute(*[dask.delayed(task)(t) for t in range(n_t)])


def _previews(progress, tmp, tag, pxy, pzx, n_t, shape_zyx, gxy, gzx, workers):
    """Block-mean previews (<= 2048 px a side) of the stored projections,
    read in row bands. Generator: yields progress, returns the arrays."""
    n_z, n_y, n_x = (int(s) for s in shape_zyx)
    sxy = (n_y // gxy[0], n_x // gxy[1])
    szx = (n_z // gzx[0], n_x // gzx[1])
    vxy = create_plain_array(tmp / f"{tag}_xy_preview.zarr", (n_t, *sxy), np.float32,
                             (1, *[max(1, v) for v in sxy]))
    vzx = create_plain_array(tmp / f"{tag}_zx_preview.zarr", (n_t, *szx), np.float32,
                             (1, *[max(1, v) for v in szx]))

    def task(t):
        vxy[t] = preview(lambda r0, r1: pxy[t, r0:r1], (n_y, n_x), gxy)
        vzx[t] = preview(lambda r0, r1: pzx[t, r0:r1], (n_z, n_x), gzx)

    yield from _run_dask(progress, "Projection previews",
                         lambda: dask.compute(*[dask.delayed(task)(t) for t in range(n_t)]),
                         workers)
    return vxy, vzx


def _volume_workers(bytes_per_task, num_workers):
    """Workers whose tasks fit in the memory still free.

    Frees what the previous stage left behind first, then shares 70% of
    (limit - current resident memory) out at ``bytes_per_task`` each. The
    resident baseline (torch, zarr, the allocator) is often over 1 GiB, so
    budgeting from the whole limit would over-commit small jobs.
    """
    release_memory()
    budget = free_memory_bytes() * 0.7
    return int(max(1, min(num_workers, budget // max(int(bytes_per_task), 1))))


def _tile_task_bytes(tile):
    """Measured workspace of one resampling task (VSC memory check): the
    output tile, its input bounding box as float32, the interpolation
    coordinates of one ``SAMPLE_VOXELS`` piece and torch temporaries."""
    n = int(np.prod(tile))
    return 5 * n * 4 + min(n, SAMPLE_VOXELS) * 4 * 12 + 64 * MiB


GiB = 1024 * MiB
MIN_TILE_MB, MAX_TILE_MB = 32, 512     # automatic chunk-wise tile size range
PARALLEL_TILES = 2                      # tasks the automatic tile size leaves room for
MEMORY_MODES = {"auto": "auto", "whole": "whole", "whole_volume": "whole",
                "in_memory": "whole", "chunked": "chunked", "chunkwise": "chunked",
                "chunk_wise": "chunked"}


def _parse_memory_mode(memory_mode):
    key = str(memory_mode).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in MEMORY_MODES:
        raise ValueError(
            f"Unknown memory_mode {memory_mode!r}. Use 'auto' (whole volumes when they "
            "fit in memory, otherwise chunk-wise), 'whole' (fastest, needs several "
            "volumes of memory) or 'chunked' (about one tile of memory per worker).")
    return MEMORY_MODES[key]


def _whole_volume_plan(in_shape, n_refs, dev):
    """Can one task hold whole volumes? Returns ``(fits, need, free, where)``.

    One whole-volume task needs the largest of: pass 1 (the volume per
    reference channel plus projections and the staged copy) and resampling
    (input and output volume, coordinates, torch temporaries). On a CUDA /
    ROCm GPU the volume, its output and the interpolation pieces must also
    fit in free device memory.
    """
    vol = int(np.prod(in_shape)) * 4
    need = max(vol * (n_refs + 4), _tile_task_bytes(in_shape))
    release_memory()
    free = int(free_memory_bytes() * 0.7)
    if need > free:
        return False, need, free, "RAM"
    if dev.torch_device.type == "cuda":
        try:
            gpu_free, _ = torch.cuda.mem_get_info(dev.torch_device)
        except Exception:  # noqa: BLE001  (no query: rely on the OOM fallback)
            gpu_free = None
        gpu_need = 3 * vol + SAMPLE_VOXELS * 4 * 12 + 256 * MiB
        if gpu_free is not None and gpu_need > 0.9 * gpu_free:
            return False, gpu_need, int(0.9 * gpu_free), "GPU memory"
    return True, need, free, "RAM"


def _auto_tile_mb(workers):
    """Default chunk-wise tile budget: the largest tile (32-512 MiB) whose
    resampling workspace (``_tile_task_bytes``) still lets up to
    ``PARALLEL_TILES`` tasks run at once in the free memory. Large tiles keep
    the task count, shard writes and re-read tile margins low; torch
    parallelises within a tile, so a few large tasks use all cores."""
    release_memory()
    per_task = free_memory_bytes() * 0.7 / max(1, min(int(workers), PARALLEL_TILES))
    tile = (per_task - SAMPLE_VOXELS * 4 * 12 - 64 * MiB) / 5
    return float(np.floor(np.clip(tile / MiB, MIN_TILE_MB, MAX_TILE_MB)))


def _is_out_of_memory(exc):
    kinds = tuple({MemoryError, getattr(torch, "OutOfMemoryError", MemoryError),
                   getattr(torch.cuda, "OutOfMemoryError", MemoryError)})
    if isinstance(exc, kinds):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def run_registration(image, **kwargs):
    """Generator behind :func:`napari_fast4dreg.correct_drift`, :func:`~napari_fast4dreg.register_image` and the widget.

    Yields progress events and returns the result dict. Chunk-wise by
    default (``memory_mode="chunked"``). With ``memory_mode="auto"`` whole
    volumes are processed when they fit in the free memory, otherwise
    chunk-wise; if such a whole-volume run still runs out of memory (a
    catchable MemoryError or GPU out-of-memory error), it is restarted
    chunk-wise with a warning.
    """
    state = {}
    try:
        return (yield from _run_registration(image, _state=state, **kwargs))
    except Exception as exc:  # noqa: BLE001  (re-raised unless out of memory)
        key = str(kwargs.get("memory_mode", "chunked")).strip().lower()
        if not (_is_out_of_memory(exc) and MEMORY_MODES.get(key) == "auto"
                and state.get("mode") == "whole"):
            raise
        reason = f"{type(exc).__name__}: {str(exc).splitlines()[0][:160] if str(exc) else ''}"
    release_memory()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    message = (
        f"Processing whole volumes ran out of memory ({reason}); restarted chunk-wise, "
        "in tiles sized to the free memory. This "
        "is slower but needs only about one tile of memory per worker. Pass "
        "memory_mode='chunked' to start chunk-wise directly.")
    retry = dict(kwargs, memory_mode="chunked")
    return (yield from _run_registration(image, _state={}, _carry_notes=(message,), **retry))


def _ref_reader(arr, t, refs, norm):
    """read(slices) -> summed (optionally normalised) reference channels."""
    def read(sl):
        out = None
        for c in refs:
            v = np.asarray(arr[(t, c, *sl)], dtype=np.float32)
            if norm is not None:
                lo, hi = norm[c]
                v = (v - lo) / (hi - lo + 1e-10)
            out = v if out is None else out + v
        return out
    return read


class _EstimationDevice:
    """Runs estimators on the chosen device, falling back to CPU once."""

    def __init__(self, device, note):
        self.device = device
        self._note = note

    def __call__(self, fn, *args, **kwargs):
        try:
            return fn(*args, device=self.device, **kwargs)
        except (RuntimeError, NotImplementedError) as exc:
            if self.device.type == "cpu":
                raise
            self._note(f"Drift estimation on {self.device} failed ({exc}); "
                       "continuing on the CPU (slower, same result).")
            self.device = torch.device("cpu")
            return fn(*args, device=self.device, **kwargs)


def _plot(path, df, title):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    fig.suptitle(title, fontsize=14)
    panels = [
        (axes[0, 0], [("x-drift", "X"), ("y-drift", "Y")], "XY correction", "pixels"),
        (axes[0, 1], [("z-drift", "Z")], "Z correction", "pixels"),
        (axes[1, 0], [("rotation-xy", "XY plane")], "Rotation correction XY", "degrees"),
        (axes[1, 1], [("rotation-zx", "ZX plane"), ("rotation-zy", "ZY plane")],
         "Rotation correction ZX / ZY", "degrees"),
    ]
    for ax, series, name, unit in panels:
        for col, label in series:
            ax.plot(df["frame"], df[col], marker="o", ms=3, label=label)
        ax.set_title(name)
        ax.set_xlabel("Frame")
        ax.set_ylabel(unit)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(str(path), dpi=150)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def _run_registration(
    image,
    *,
    axis_order="CTZYX",
    ref_channel=0,
    output_dir="./fast4dreg_output",
    output_name="registered",
    correct_xy=True,
    correct_z=True,
    correct_rotation=False,
    rotation_planes=("xy", "zx", "zy"),
    crop_output=False,
    projection_type="average",
    reference_mode="relative",
    normalize_channels=False,
    voxel_size=None,
    unit=None,
    device="auto",
    num_workers=None,
    max_rotation_deg=10.0,
    min_axial_planes=16,
    min_rotation_confidence=3.0,
    proxy_voxels=4_000_000,
    output_chunks=None,
    tile_shape=None,
    max_tile_mb=None,
    memory_mode="chunked",
    output_format="ome-zarr",
    keep_temp_files=False,
    export_data=True,
    export_tiff=False,
    swap_channels_and_time=False,
    _state=None,
    _carry_notes=(),
):
    t_start = time.time()
    notes = []
    pending = []

    def note(message):
        notes.append(message)
        pending.append(message)
        warnings.warn(message, Fast4DRegWarning, stacklevel=3)

    def flush_notes(event):
        # Warnings are also sent as progress messages so the widget status and
        # progress_callback show them while the run continues.
        while pending:
            step, total, _ = event
            yield (step, total, f"Warning: {pending.pop(0)}")

    for message in _carry_notes:
        note(message)

    # ---- validate everything before touching the data --------------------------
    projection_type, reference_mode, planes = check_options(
        projection_type=projection_type, reference_mode=reference_mode,
        rotation_planes=rotation_planes, correct_rotation=correct_rotation,
        max_rotation_deg=max_rotation_deg, min_axial_planes=min_axial_planes,
        min_rotation_confidence=min_rotation_confidence, num_workers=num_workers,
        output_chunks=output_chunks, tile_shape=tile_shape)
    if not str(output_name).strip() or any(ch in str(output_name) for ch in "/\\:"):
        raise ValueError(
            f"Output name {output_name!r} must be a plain name without folders, e.g. "
            "'registered' (set the folder with output_dir).")

    if image is None:
        raise ValueError("No image given. Select an image layer or pass an array.")
    image = _as_dask(image)
    input_shape = tuple(image.shape)
    if image.ndim < 2 or image.ndim > 5:
        raise ValueError(
            f"The image has {image.ndim} dimension(s) (shape {input_shape}); Fast4DReg "
            "needs 2 to 5 dimensions (YX up to TZCYX).")
    if any(s == 0 for s in input_shape):
        raise ValueError(f"The image is empty (shape {input_shape}).")
    dtype = check_dtype(image.dtype)

    data_ctzyx, _, _ = convert_to_ctzyx(image, axis_order)
    if swap_channels_and_time:
        data_ctzyx = da.swapaxes(data_ctzyx, 0, 1)
    data = da.swapaxes(data_ctzyx, 0, 1)              # TCZYX
    n_t, n_c, n_z, n_y, n_x = (int(s) for s in data.shape)
    in_shape = (n_z, n_y, n_x)
    refs = parse_ref_channels(ref_channel, n_c, axis_order=axis_order,
                              channels_are_time=swap_channels_and_time)

    voxel = parse_voxel_size(voxel_size)
    voxel_known = voxel is not None
    voxel = voxel or (1.0, 1.0, 1.0)

    correct_xy, correct_z, rot_planes, plan_notes = plan_corrections(
        shape_tczyx=data.shape, axis_order=str(axis_order), correct_xy=correct_xy,
        correct_z=correct_z, rot_planes=planes if correct_rotation else [],
        min_axial_planes=int(min_axial_planes), voxel_known=voxel_known,
        normalize_channels=normalize_channels, n_refs=len(refs),
        channels_are_time=swap_channels_and_time)
    for message in plan_notes:
        note(message)
    axial = [p for p in rot_planes if p in ("zx", "zy")]

    with warnings.catch_warnings(record=True) as device_warnings:
        warnings.simplefilter("always")
        dev = device_for_run(device)
    for w in device_warnings:
        note(f"{w.message} Choose another device in the dropdown / device=... "
             "to avoid this.")
    caps = probe(dev.id)
    if not caps.fft and not dev.is_cpu:
        note(f"{dev.label} has no usable FFT: drift estimation runs on the CPU, "
             "resampling on the GPU.")
    est = _EstimationDevice(dev.torch_device if caps.fft else torch.device("cpu"), note)
    workers = int(num_workers or default_num_workers())
    torch.set_num_threads(max(1, available_cpus()))
    mode = _parse_memory_mode(memory_mode)
    output_format = str(output_format).strip().lower().replace("_", "-")
    if output_format in ("ome", "omezarr", "ome-zarr", "ngff"):
        output_format = "ome-zarr"
    elif output_format not in ("legacy",):
        raise ValueError(
            f"Unknown output_format {output_format!r}. Use 'ome-zarr' (OME-Zarr 0.5, "
            "TCZYX, with voxel size) or 'legacy' (the 0.2 layout: one plain zarr v2 "
            "array in the input's axis order).")
    if max_tile_mb is not None and not float(max_tile_mb) > 0:
        raise ValueError(f"max_tile_mb must be positive, got {max_tile_mb}.")
    vol_bytes = int(np.prod(in_shape)) * 4
    why = f"memory_mode='{mode}'"
    if mode == "auto" and max_tile_mb is not None:
        mode, why = "chunked", "max_tile_mb given"
    elif mode == "auto":
        fits, need, free, where = _whole_volume_plan(in_shape, len(refs), dev)
        mode = "whole" if fits else "chunked"
        why = (f"{vol_bytes / GiB:.2f} GiB per float32 volume, {free / GiB:.1f} GiB "
               f"{where} usable" if fits else
               f"whole volumes need about {need / GiB:.1f} GiB per task, only "
               f"{free / GiB:.1f} GiB {where} usable")
    tile_mb = (float(max_tile_mb) if max_tile_mb is not None else _auto_tile_mb(workers))
    memory_text = ("whole volumes" if mode == "whole" else
                   f"chunk-wise in tiles of <= {tile_mb:g} MiB") + f" ({why})"
    if _state is not None:
        _state["mode"] = mode
    # Whole volumes are the chunk-wise code with a budget of two volumes:
    # one block, one tile and one shard per volume, exact projections.
    budget = 2 * vol_bytes + MiB if mode == "whole" else int(tile_mb * MiB)

    output_dir = check_output_dir(output_dir)
    tmp = output_dir / f"{output_name}_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    norm_pass = normalize_channels and len(refs) > 1
    median = projection_type == "median"
    n_stages = (5 + int(norm_pass) + int(median) + int(bool(rot_planes)) * 3
                + int(bool(rot_planes) and median) + int(bool(export_tiff)))
    progress = _Progress(n_stages)

    # ---- chunk plan: every task is bounded by ~one block / tile ---------------
    factors = proxy_factors(in_shape, voxel, proxy_voxels) if axial else (1, 1, 1)
    native = tuple(max(data.chunks[k]) for k in (2, 3, 4))
    native_bytes = (max(data.chunks[0]) * max(data.chunks[1]) * int(np.prod(native))
                    * dtype.itemsize)
    if native_bytes > 8 * budget:
        note(f"The input is stored in chunks of about {native_bytes / MiB:.0f} MiB "
             f"(shape {tuple(max(c) for c in data.chunks)}); each is read whole once, "
             f"which needs that much memory per worker. For lower memory use, store "
             f"the data in smaller chunks (zarr, tiled TIFF) or pass a dask array "
             f"with smaller chunks.")
    block, in_inner = block_plan(native, in_shape, budget, 4, multiple_of=factors)
    # Cap dask's intermediate rechunk blocks at the budget (its default,
    # array.chunk-size, would merge whole volumes on the way).
    data = data.rechunk((1, 1, *block), block_size_limit=max(
        budget, native_bytes, int(np.prod(block)) * dtype.itemsize))

    start = progress.event(0, (
        f"Converting to dask array: {axis_order} {input_shape} -> TCZYX {data.shape}; "
        f"blocks {block}; device {dev.label}; {workers} worker(s); "
        f"memory: {memory_text}"))
    yield start
    yield from flush_notes(start)

    block_bytes = int(np.prod(block)) * 4
    io_workers = _volume_workers(block_bytes * (len(refs) + 4), workers)

    # ---- optional: channel ranges for normalisation ---------------------------
    norm = None
    if norm_pass:
        tasks = []
        for c in refs:
            tasks += [data[:, c].min(), data[:, c].max()]
        vals = yield from _run_dask(progress, "Measuring channel ranges",
                                    lambda: dask.compute(*tasks), io_workers)
        norm = {c: (float(vals[2 * i]), float(vals[2 * i + 1])) for i, c in enumerate(refs)}

    # ---- pass 1: stage input, projections, proxy (block by block) -------------
    ref = None
    for c in refs:
        v = data[:, c].astype(np.float32)
        if norm is not None:
            lo_, hi_ = norm[c]
            v = (v - lo_) / (hi_ - lo_ + 1e-10)
        ref = v if ref is None else ref + v                 # (T, Z, Y, X)

    src_arr = create_volume_array(tmp / "input.zarr", data.shape, dtype, inner=in_inner,
                                  shard_zyx=shard_for(block, in_shape, in_inner))
    sources, targets = [data], [src_arr]
    pxy_arr, pzx_arr, more_src, more_tgt = _projection_stores(
        ref, projection_type, tmp, "proj", n_t, in_shape, budget)
    sources += more_src
    targets += more_tgt

    if axial:
        pshape = tuple(s // f for s, f in zip(in_shape, factors))
        pvox = tuple(v * f for v, f in zip(voxel, factors))
        proxy = block_proxy(ref, factors, pshape)
        proxy_arr = create_plain_array(
            tmp / "proxy.zarr", (n_t, *pshape), np.float32,
            (1, *[max(1, c[0]) for c in proxy.chunks[1:]]))
        sources.append(proxy)
        targets.append(proxy_arr)

    yield from _run_dask(progress, "Reading input and computing projections",
                         lambda: da.store(sources, targets, lock=False), io_workers)
    if median:
        yield from _run_dask(
            progress, "Median projections",
            _median_pass(lambda t: _ref_reader(src_arr, t, refs, norm), n_t, in_shape,
                         budget, pxy_arr, pzx_arr),
            _volume_workers(budget * 2, workers))

    gxy = preview_factors((n_y, n_x))
    gzx = preview_factors((n_z, n_x))
    pv_xy, pv_zx = yield from _previews(progress, tmp, "proj", pxy_arr, pzx_arr, n_t,
                                        in_shape, gxy, gzx, workers)

    if n_t > 1 and (correct_xy or correct_z or rot_planes):
        flat = [t for t in range(n_t) if not np.ptp(np.asarray(pv_xy[t])) > 0]
        if flat:
            what = "timepoint(s)" if not swap_channels_and_time else "channel(s)"
            shown = flat if len(flat) <= 10 else [*flat[:10], "..."]
            note(f"The reference channel {refs} is empty or uniform in {what} {shown}: "
                 "their drift cannot be measured and is treated as 0. Check that "
                 "ref_channel and the axis order are correct.")
            yield from flush_notes(progress.event(0, "Checked reference signal"))

    # Large projections are never loaded whole: rotation (alpha) uses the
    # preview, translation goes coarse (preview) to fine (full-res patches).
    big_xy = n_y * n_x * 4 > budget
    big_zx = n_z * n_x * 4 > budget

    # ---- pass 2: rotation -----------------------------------------------------
    alpha = np.zeros(n_t)
    beta = np.zeros(n_t)
    gamma = np.zeros(n_t)
    conf = {}
    center = tf.volume_center(in_shape, voxel)
    rejected = []

    def rot_pair(plane, spacing):
        def fn(a, b):
            theta, c = est(estimate_rotation, a, b, spacing=spacing)
            if abs(theta) > max_rotation_deg or c < min_rotation_confidence:
                rejected.append((plane, round(theta, 3), round(c, 2)))
                return 0.0, c
            return theta, c
        return fn

    if rot_planes:
        yield progress.event(0.0, "Estimating rotation...")
        if "xy" in rot_planes:
            if big_xy:
                frame_xy, spacing_xy = (lambda t: np.asarray(pv_xy[t])), (
                    voxel[1] * gxy[0], voxel[2] * gxy[1])
            else:
                frame_xy, spacing_xy = (lambda t: np.asarray(pxy_arr[t])), (voxel[1], voxel[2])
            alpha, conf["rotation_xy"] = estimate_series(
                frame_xy, n_t, reference_mode, rot_pair("xy", spacing_xy), 0.0)
            yield progress.event(0.33, "Estimated XY plane rotation (alpha)")

        if axial:
            # Proxy voxel i covers full-res voxels [i*f, (i+1)*f): its centre
            # sits at i*pvox + (f-1)/2*voxel. Rotate about the same physical
            # centre as the full volume.
            offset = (np.asarray(factors) - 1) / 2.0 * np.asarray(voxel)
            pcenter = center - offset

            def corrected_proxy(t, a=0.0, b=0.0):
                vol = np.asarray(proxy_arr[t])
                A = tf.about_center(tf.rotation_from_angles(a, b, 0.0), pcenter)
                return resample_volume(lambda sl: vol[sl], pshape, tf.to_voxel(A, pvox),
                                       pshape, device=dev, tile_shape=None,
                                       out_dtype=np.float32)

            if "zx" in rot_planes:
                frames = [project(corrected_proxy(t, alpha[t]), 1, projection_type)
                          for t in range(n_t)]
                beta, conf["rotation_zx"] = estimate_series(
                    lambda t: frames[t], n_t, reference_mode,
                    rot_pair("zx", (pvox[0], pvox[2])), 0.0)
                yield progress.event(0.66, "Estimated ZX plane rotation (beta)")
            if "zy" in rot_planes:
                frames = [project(corrected_proxy(t, alpha[t], beta[t]), 2, projection_type)
                          for t in range(n_t)]
                gamma, conf["rotation_zy"] = estimate_series(
                    lambda t: frames[t], n_t, reference_mode,
                    rot_pair("zy", (pvox[0], pvox[1])), 0.0)
                yield progress.event(0.9, "Estimated ZY plane rotation (gamma)")
        if rejected:
            note(f"{len(rejected)} rotation estimate(s) were implausible and set to 0 "
                 f"(|angle| > {max_rotation_deg} deg per frame or confidence < "
                 f"{min_rotation_confidence}); (plane, angle, confidence): {rejected}. "
                 "Large angles usually mean the sample does not rotate and the "
                 "estimate is noise; raise max_rotation_deg only if the sample "
                 "really turns that much between frames.")
        done = progress.event(1.0, "Rotation estimated")
        yield done
        yield from flush_notes(done)
        progress.next()

    rotated = bool(np.any(alpha) or np.any(beta) or np.any(gamma))
    if rotated and (correct_xy or correct_z):
        # Rotation-corrected reference, tile by tile; projected by the same
        # block reductions as pass 1, so no task holds more than one tile.
        rtile, _ = tile_plan(in_shape, budget, 4)
        rot_chunks = ((1,) * n_t, *[_axis_chunks(n, t) for n, t in zip(in_shape, rtile)])

        def rot_block(_template, block_info=None):
            loc = block_info[None]["array-location"]
            t = loc[0][0]
            o0 = tuple(int(r[0]) for r in loc[1:])
            o1 = tuple(int(r[1]) for r in loc[1:])
            A = tf.about_center(tf.rotation_from_angles(alpha[t], beta[t], gamma[t]), center)
            vol = resample_volume(_ref_reader(src_arr, t, refs, norm), in_shape,
                                  tf.to_voxel(A, voxel), in_shape, device=dev,
                                  tile_shape=None, region=(o0, o1), out_dtype=np.float32)
            return vol[None]

        rot_ref = da.empty((n_t, *in_shape), chunks=rot_chunks, dtype=np.float32).map_blocks(
            rot_block, dtype=np.float32)
        rworkers = _volume_workers(_tile_task_bytes(np.minimum(rtile, in_shape)), workers)
        if median:
            rot_arr = create_plain_array(tmp / "rotated_ref.zarr", (n_t, *in_shape),
                                         np.float32, (1, *rtile))
            yield from _run_dask(progress, "Rotating reference channel",
                                 lambda: da.store(rot_ref, rot_arr, lock=False), rworkers)
            pxy_arr, pzx_arr, _, _ = _projection_stores(
                None, "median", tmp, "proj_rot", n_t, in_shape, budget)
            yield from _run_dask(
                progress, "Median projections (rotation-corrected)",
                _median_pass(lambda t: (lambda sl: np.asarray(rot_arr[(t, *sl)])), n_t,
                             in_shape, budget, pxy_arr, pzx_arr),
                _volume_workers(budget * 2, workers))
        else:
            pxy_arr, pzx_arr, rsrc, rtgt = _projection_stores(
                rot_ref, projection_type, tmp, "proj_rot", n_t, in_shape, budget)
            yield from _run_dask(progress, "Projecting rotation-corrected data",
                                 lambda: da.store(rsrc, rtgt, lock=False), rworkers)
        pv_xy, pv_zx = yield from _previews(progress, tmp, "proj_rot", pxy_arr, pzx_arr,
                                            n_t, in_shape, gxy, gzx, workers)
    elif rot_planes:
        progress.next()

    # ---- translation ----------------------------------------------------------
    yield progress.event(0.0, "Estimating XY / Z drift...")
    shift = np.zeros((n_t, 3))

    def trans_pair(a, b):
        return est(phase_correlation, a, b)

    def series(arr, pv, g, shape2d, big):
        if not big:
            return estimate_series(lambda t: np.asarray(arr[t]), n_t, reference_mode,
                                   trans_pair, np.zeros(2))

        def pair(ta, tb):
            return est(coarse_to_fine_shift, np.asarray(pv[ta]), np.asarray(pv[tb]), g,
                       lambda sl: np.asarray(arr[(ta, *sl)]),
                       lambda sl: np.asarray(arr[(tb, *sl)]), shape2d)

        return estimate_series(lambda t: t, n_t, reference_mode, pair, np.zeros(2))

    if correct_xy:
        vals, conf["xy"] = series(pxy_arr, pv_xy, gxy, (n_y, n_x), big_xy)
        shift[:, 1] = vals[:, 0] * voxel[1]
        shift[:, 2] = vals[:, 1] * voxel[2]
    if correct_z:
        vals, conf["z"] = series(pzx_arr, pv_zx, gzx, (n_z, n_x), big_zx)
        shift[:, 0] = vals[:, 0] * voxel[0]
    yield progress.event(1.0, "Drift estimated")
    progress.next()

    transforms = np.stack([
        tf.drift_matrix(in_shape, voxel, alpha=alpha[t], beta=beta[t], gamma=gamma[t],
                        shift_zyx=shift[t])
        for t in range(n_t)
    ])
    mats_full = [tf.to_voxel(A, voxel) for A in transforms]
    if crop_output:
        try:
            lo, hi = tf.valid_output_box(mats_full, in_shape)
        except ValueError as exc:
            max_shift = np.abs(shift / np.asarray(voxel)).max(axis=0).round(1)
            raise ValueError(
                f"{exc} Largest estimated drift (z, y, x): {max_shift.tolist()} "
                f"pixels for an image of {list(in_shape)}. Run without crop_output "
                "and inspect the drift table.") from None
    else:
        lo, hi = np.zeros(3, int), np.asarray(in_shape, int)
    out_shape = tuple(int(b - a) for a, b in zip(lo, hi))

    # legacy outputs: corrections (negative drift) in pixels / degrees
    xy_drift = np.stack([-shift[:, 1] / voxel[1], -shift[:, 2] / voxel[2]], axis=1)
    z_drift = np.stack([-shift[:, 0] / voxel[0], np.zeros(n_t)], axis=1)
    rotation_xy, rotation_zx, rotation_zy = -alpha, -beta, -gamma

    tile, out_inner = _output_tiles(out_shape, budget, tile_shape, output_chunks)
    meta = {
        "version": _package_version(),
        "transforms": transforms.tolist(),
        "voxel_size_zyx": list(voxel),
        "crop_box_zyx": [lo.tolist(), hi.tolist()],
        "parameters": {
            "ref_channel": refs, "projection_type": projection_type,
            "reference_mode": reference_mode, "correct_xy": bool(correct_xy),
            "correct_z": bool(correct_z), "rotation_planes": rot_planes,
            "crop_output": bool(crop_output), "normalize_channels": bool(normalize_channels),
            "max_rotation_deg": max_rotation_deg, "min_axial_planes": min_axial_planes,
            "min_rotation_confidence": min_rotation_confidence,
            "tile_shape": list(tile), "memory_mode": mode,
            "max_tile_mb": tile_mb if mode == "chunked" else None,
        },
        "notes": notes,
    }

    # ---- pass 3: resample once, one task per output tile (= shard) ------------
    out_path = output_dir / f"{output_name}.zarr"
    if output_format == "legacy":
        # v0.2 layout: one plain array in the user's axis order. The pipeline's
        # T axis holds the user's C axis when channels and time are swapped.
        pipeline_axes = ({"C": 0, "T": 1} if swap_channels_and_time else {"T": 0, "C": 1})
        pipeline_axes.update(Z=2, Y=3, X=4)
        out_arr = LegacyOutput(out_path, parse_axis_order(axis_order)[0],
                               (n_t, n_c, *out_shape), dtype, pipeline_axes=pipeline_axes,
                               shard_zyx=tile,
                               attributes={"fast4dreg": meta})
    else:
        out_arr = create_ome_zarr(out_path, (n_t, n_c, *out_shape), dtype,
                                  voxel_size=voxel, unit=unit if voxel_known else None,
                                  name=output_name, inner=out_inner, shard_zyx=tile,
                                  attributes={"fast4dreg": meta})

    def resample_task(t, c, o0, o1):
        M = tf.to_voxel(transforms[t], voxel, out_offset=lo)
        dst = (t, c, *[slice(a, b) for a, b in zip(o0, o1)])
        if out_shape == in_shape and np.allclose(M, np.eye(4), atol=1e-9):
            out_arr[dst] = np.asarray(src_arr[dst])
            return

        def sink(a0, a1, block):
            out_arr[(t, c, *[slice(x, y) for x, y in zip(a0, a1)])] = block

        resample_volume(lambda sl: np.asarray(src_arr[(t, c, *sl)]), in_shape, M, out_shape,
                        device=dev, tile_shape=None, region=(o0, o1), out_dtype=dtype,
                        sink=sink)

    tiles = list(tile_grid(out_shape, tile))
    yield from _run_dask(
        progress, f"Resampling ({len(tiles) * n_t * n_c} tiles of {tile})",
        lambda: dask.compute(*[dask.delayed(resample_task)(t, c, o0, o1)
                               for t in range(n_t) for c in range(n_c)
                               for o0, o1 in tiles]),
        _volume_workers(_tile_task_bytes(np.minimum(tile, out_shape)), workers))

    # ---- exports ------------------------------------------------------------------
    def _conf(key):
        vals = np.asarray(conf.get(key, np.full(n_t, np.nan)), float)
        return np.where(np.isfinite(vals), vals, np.nan)

    files = {}
    if export_data:
        import pandas as pd

        df = pd.DataFrame({
            "frame": np.arange(n_t),
            "x-drift": xy_drift[:, 1], "y-drift": xy_drift[:, 0], "z-drift": z_drift[:, 0],
            "rotation-xy": rotation_xy, "rotation-zx": rotation_zx, "rotation-zy": rotation_zy,
            "confidence-xy": _conf("xy"), "confidence-z": _conf("z"),
            "confidence-rotation-xy": _conf("rotation_xy"),
            "confidence-rotation-zx": _conf("rotation_zx"),
            "confidence-rotation-zy": _conf("rotation_zy"),
        })
        files["csv"] = output_dir / f"{output_name}_drifts.csv"
        df.to_csv(files["csv"], index=False)
        files["transforms"] = output_dir / f"{output_name}_transforms.json"
        files["transforms"].write_text(tf.to_json(
            transforms, voxel_size=voxel, shape_zyx=in_shape,
            extra={k: v for k, v in meta.items() if k != "transforms"}))
        try:
            files["plot"] = output_dir / f"{output_name}_drift_analysis.png"
            _plot(files["plot"], df, f"Fast4DReg drift: {output_name}")
        except Exception as exc:  # noqa: BLE001
            note(f"Could not draw drift plot: {exc}")
        exported = progress.event(0.5, "Exported drift table, transforms and plot")
        yield exported
        yield from flush_notes(exported)

    if export_tiff:
        # ImageJ hyperstack (TZCYX), one page per plane and channel, read from
        # the output store one z-slab at a time (aligned to its z chunks).
        files["tiff"] = output_dir / f"{output_name}.tif"
        tiff_t, tiff_c = (n_c, n_t) if swap_channels_and_time else (n_t, n_c)
        tiff_dtype = imagej_dtype(dtype)
        if tiff_dtype != dtype:
            note(f"ImageJ TIFF cannot store {dtype} data; {files['tiff'].name} is saved "
                 f"as {tiff_dtype} (the zarr output keeps {dtype}).")
        chunk_z = out_inner[0] if output_format == "ome-zarr" else tile[0]
        slab_plane = tiff_c * out_shape[1] * out_shape[2] * dtype.itemsize
        slab_limit = max(256 * MiB, free_memory_bytes() * 0.25)
        z_step = int(max(1, min(chunk_z, out_shape[0], slab_limit // slab_plane)))

        def read_slab(t, z0, z1):
            return out_arr[:, t, z0:z1] if swap_channels_and_time else out_arr[t, :, z0:z1]

        q = queue.Queue()
        yield from _follow_thread(
            progress, f"Writing multipage TIFF {files['tiff'].name}",
            lambda: write_imagej_tiff(
                files["tiff"], read_slab, (tiff_t, tiff_c, *out_shape), dtype,
                z_step=z_step, voxel_size=voxel if voxel_known else None,
                unit=unit if voxel_known else None,
                on_timepoint=lambda n: q.put(n / tiff_t)), q)
        yield from flush_notes(progress.event(0.0, ""))

    if not keep_temp_files:
        shutil.rmtree(tmp, ignore_errors=True)
    progress.next()

    if output_format == "legacy":                             # already user order
        reg = da.from_zarr(out_arr.arr, chunks=out_arr.chunks)
    else:
        reg = da.from_zarr(out_arr, chunks=(1, 1, *[min(t_, s_) for t_, s_ in
                                                    zip(tile, out_shape)]))   # TCZYX
        reg = da.swapaxes(reg, 0, 1)                          # CTZYX
        if swap_channels_and_time:
            reg = da.swapaxes(reg, 0, 1)
        reg = revert_to_original_axis_order(reg, axis_order)

    elapsed = time.time() - t_start
    final = (progress.n * 100, progress.n * 100, "")
    yield from flush_notes(final)
    suffix = f" with {len(notes)} warning(s)" if notes else ""
    yield (progress.n * 100, progress.n * 100,
           f"Registration complete in {elapsed:.1f} s{suffix}")

    return {
        "registered_image": reg,
        "output_path": out_path,
        "xy_drift": xy_drift,
        "z_drift": z_drift,
        "rotation_xy": rotation_xy,
        "rotation_zx": rotation_zx,
        "rotation_zy": rotation_zy,
        "transforms": transforms,
        "voxel_size": voxel,
        "confidence": {k: _conf(k) for k in ("xy", "z", "rotation_xy", "rotation_zx", "rotation_zy")},
        "crop_box": (lo, hi),
        "files": files,
        "notes": notes,
        "device": dev.label,
        "memory_mode": mode,
        "elapsed_s": elapsed,
    }


def _package_version():
    try:
        from . import __version__
        return __version__
    except ImportError:
        return "unknown"


def drift_summary_json(result) -> str:
    """Compact JSON of the drift values in a result dict (for logs)."""
    keys = ("xy_drift", "z_drift", "rotation_xy", "rotation_zx", "rotation_zy")
    return json.dumps({k: np.asarray(result[k]).round(4).tolist() for k in keys if k in result})
