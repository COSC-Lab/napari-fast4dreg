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
from pathlib import Path

import dask
import dask.array as da
import numpy as np
import torch
from dask.callbacks import Callback

from . import _transforms as tf
from ._axis_utils import convert_to_ctzyx, revert_to_original_axis_order
from ._device import (
    available_cpus,
    available_memory_bytes,
    default_num_workers,
    probe,
    resolve_device,
)
from ._estimate import estimate_rotation, estimate_series, phase_correlation
from ._io import (
    create_ome_zarr,
    create_plain_array,
    create_volume_array,
    parse_voxel_size,
)
from ._resample import DEFAULT_TILE, project, resample_volume

__all__ = ["run_registration", "parse_ref_channels"]

PROJECTIONS = ("average", "max", "median", "min")
MODES = ("relative", "first_frame")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_ref_channels(ref_channel, n_channels=None):
    """0, [0, 2], (0, 2), "0,2" or "0 2" -> [0, 2]."""
    if isinstance(ref_channel, str):
        text = ref_channel.strip().strip("[]()")
        parts = [p for p in text.replace(",", " ").split() if p]
        chans = [int(p) for p in parts]
    elif isinstance(ref_channel, (list, tuple, np.ndarray)):
        chans = [int(c) for c in ref_channel]
    else:
        chans = [int(ref_channel)]
    if not chans:
        raise ValueError("ref_channel is empty")
    if n_channels is not None:
        bad = [c for c in chans if c < 0 or c >= n_channels]
        if bad:
            raise ValueError(f"Reference channel(s) {bad} out of range for {n_channels} channel(s)")
    return chans


def proxy_factors(shape_zyx, voxel, budget, min_samples=64):
    """Integer block-mean factors so the proxy has <= ``budget`` voxels.

    Greedily coarsens the axis with the finest (proxy) spacing, but keeps at
    least ``min_samples`` samples along every axis that has them, so a thin
    axis (usually Z) keeps its full resolution.
    """
    shape = np.asarray(shape_zyx, int)
    voxel = np.asarray(voxel, float)
    f = np.ones(3, int)
    while np.prod(shape // f) > budget:
        candidates = [i for i in range(3)
                      if shape[i] // (f[i] + 1) >= min(min_samples, shape[i])
                      and shape[i] // (f[i] + 1) >= 1]
        if not candidates:
            candidates = [int(np.argmax(shape // f))]
            if shape[candidates[0]] // (f[candidates[0]] + 1) < 1:
                break
        i = min(candidates, key=lambda k: voxel[k] * f[k])
        f[i] += 1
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


def _volume_workers(bytes_per_task, num_workers):
    budget = available_memory_bytes() * 0.5
    return int(max(1, min(num_workers, budget // max(int(bytes_per_task), 1))))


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
            self._note(f"Estimation on {self.device} failed ({exc}); continuing on CPU.")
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

def run_registration(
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
    min_rotation_confidence=6.0,
    proxy_voxels=4_000_000,
    output_chunks=None,
    tile_shape=None,
    keep_temp_files=False,
    export_data=True,
    swap_channels_and_time=False,
):
    t_start = time.time()
    notes = []

    def note(message):
        notes.append(message)
        warnings.warn(message, stacklevel=3)

    # ---- validate parameters -------------------------------------------------
    projection_type = str(projection_type).lower()
    if projection_type not in PROJECTIONS:
        raise ValueError(f"Unknown projection type: {projection_type!r} (use one of {PROJECTIONS})")
    reference_mode = str(reference_mode).lower().replace(" ", "_")
    if reference_mode not in MODES:
        raise ValueError(f"Unknown reference mode: {reference_mode!r} (use one of {MODES})")
    planes = [p.lower() for p in (rotation_planes or ())]
    unknown = set(planes) - set(tf.PLANE_AXES)
    if unknown:
        raise ValueError(f"Unknown rotation plane(s) {sorted(unknown)}; use 'xy', 'zx', 'zy'")

    data_ctzyx, _, _ = convert_to_ctzyx(da.asarray(image), axis_order)
    input_shape = tuple(da.asarray(image).shape)
    if swap_channels_and_time:
        data_ctzyx = da.swapaxes(data_ctzyx, 0, 1)
    data = da.swapaxes(data_ctzyx, 0, 1)              # TCZYX
    n_t, n_c, n_z, n_y, n_x = (int(s) for s in data.shape)
    in_shape = (n_z, n_y, n_x)
    dtype = np.dtype(data.dtype)
    refs = parse_ref_channels(ref_channel, n_c)

    voxel = parse_voxel_size(voxel_size)
    voxel_known = voxel is not None
    voxel = voxel or (1.0, 1.0, 1.0)

    dev = resolve_device(device)
    caps = probe(dev.id)
    est = _EstimationDevice(dev.torch_device if caps.fft else torch.device("cpu"), note)
    workers = int(num_workers or default_num_workers())
    torch.set_num_threads(max(1, available_cpus()))
    tile = tuple(tile_shape) if tile_shape else DEFAULT_TILE

    if correct_z and n_z < 2:
        correct_z = False
    rot_planes = list(planes) if correct_rotation else []
    if any(p in ("zx", "zy") for p in rot_planes):
        if n_z < min_axial_planes:
            note(f"Skipping ZX/ZY rotation: the stack has {n_z} z-plane(s), "
                 f"fewer than min_axial_planes={min_axial_planes}.")
            rot_planes = [p for p in rot_planes if p == "xy"]
        elif not voxel_known:
            note("voxel_size not given: assuming isotropic voxels for ZX/ZY rotation.")
    axial = [p for p in rot_planes if p in ("zx", "zy")]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp = output_dir / f"{output_name}_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    norm_pass = normalize_channels and len(refs) > 1
    n_stages = 4 + int(norm_pass) + int(bool(rot_planes)) * 2
    progress = _Progress(n_stages)
    yield progress.event(0, (
        f"Converting to dask array: {axis_order} {input_shape} -> TCZYX {data.shape}; "
        f"device {dev.label}; {workers} worker(s)"))

    vol_f32 = n_z * n_y * n_x * 4
    io_workers = _volume_workers(vol_f32 * (len(refs) + 3), workers)
    data = data.rechunk((1, 1, n_z, n_y, n_x))

    # ---- optional: channel ranges for normalisation ---------------------------
    norm = None
    if norm_pass:
        tasks = []
        for c in refs:
            tasks += [data[:, c].min(), data[:, c].max()]
        vals = yield from _run_dask(progress, "Measuring channel ranges",
                                    lambda: dask.compute(*tasks), io_workers)
        norm = {c: (float(vals[2 * i]), float(vals[2 * i + 1])) for i, c in enumerate(refs)}

    # ---- pass 1: stage input, projections, proxy ------------------------------
    ref = None
    for c in refs:
        v = data[:, c].astype(np.float32)
        if norm is not None:
            lo, hi = norm[c]
            v = (v - lo) / (hi - lo + 1e-10)
        ref = v if ref is None else ref + v                 # (T, Z, Y, X)

    def _proj(block, axis, kind):
        return project(block[0], axis, kind)[None]

    proj_xy = ref.map_blocks(_proj, axis=0, kind=projection_type, drop_axis=1,
                             chunks=((1,) * n_t, (n_y,), (n_x,)), dtype=np.float32)
    proj_zx = ref.map_blocks(_proj, axis=1, kind=projection_type, drop_axis=2,
                             chunks=((1,) * n_t, (n_z,), (n_x,)), dtype=np.float32)

    src_arr = create_volume_array(tmp / "input.zarr", data.shape, dtype)
    pxy_arr = create_plain_array(tmp / "proj_xy.zarr", (n_t, n_y, n_x), np.float32, (1, n_y, n_x))
    pzx_arr = create_plain_array(tmp / "proj_zx.zarr", (n_t, n_z, n_x), np.float32, (1, n_z, n_x))
    sources, targets = [data, proj_xy, proj_zx], [src_arr, pxy_arr, pzx_arr]

    if axial:
        factors = proxy_factors(in_shape, voxel, proxy_voxels)
        pshape = tuple(s // f for s, f in zip(in_shape, factors))
        pvox = tuple(v * f for v, f in zip(voxel, factors))

        def _coarsen(block):
            v = block[0][:pshape[0] * factors[0], :pshape[1] * factors[1], :pshape[2] * factors[2]]
            v = v.reshape(pshape[0], factors[0], pshape[1], factors[1], pshape[2], factors[2])
            return v.mean(axis=(1, 3, 5), dtype=np.float32)[None]

        proxy = ref.map_blocks(_coarsen, chunks=((1,) * n_t, *[(p,) for p in pshape]),
                               dtype=np.float32)
        proxy_arr = create_plain_array(tmp / "proxy.zarr", (n_t, *pshape), np.float32, (1, *pshape))
        sources.append(proxy)
        targets.append(proxy_arr)

    yield from _run_dask(progress, "Reading input and computing projections",
                         lambda: da.store(sources, targets, lock=False), io_workers)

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
            alpha, conf["rotation_xy"] = estimate_series(
                lambda t: np.asarray(pxy_arr[t]), n_t, reference_mode,
                rot_pair("xy", (voxel[1], voxel[2])), 0.0)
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
            note(f"{len(rejected)} rotation estimate(s) rejected and set to 0 "
                 f"(|angle| > {max_rotation_deg} deg or confidence < "
                 f"{min_rotation_confidence}): {rejected}")
        yield progress.event(1.0, "Rotation estimated")
        progress.next()

    rotated = bool(np.any(alpha) or np.any(beta) or np.any(gamma))
    if rotated and (correct_xy or correct_z):
        def reproject(t):
            A = tf.about_center(tf.rotation_from_angles(alpha[t], beta[t], gamma[t]), center)
            vol = resample_volume(_ref_reader(src_arr, t, refs, norm), in_shape,
                                  tf.to_voxel(A, voxel), in_shape, device=dev,
                                  tile_shape=tile, out_dtype=np.float32)
            pxy_arr[t] = project(vol, 0, projection_type)
            pzx_arr[t] = project(vol, 1, projection_type)

        yield from _run_dask(
            progress, "Projecting rotation-corrected data",
            lambda: dask.compute(*[dask.delayed(reproject)(t) for t in range(n_t)]),
            _volume_workers(vol_f32 * 3, workers))
    elif rot_planes:
        progress.next()

    # ---- translation ----------------------------------------------------------
    yield progress.event(0.0, "Estimating XY / Z drift...")
    shift = np.zeros((n_t, 3))

    def trans_pair(a, b):
        return est(phase_correlation, a, b)

    if correct_xy:
        vals, conf["xy"] = estimate_series(lambda t: np.asarray(pxy_arr[t]), n_t,
                                           reference_mode, trans_pair, np.zeros(2))
        shift[:, 1] = vals[:, 0] * voxel[1]
        shift[:, 2] = vals[:, 1] * voxel[2]
    if correct_z:
        vals, conf["z"] = estimate_series(lambda t: np.asarray(pzx_arr[t]), n_t,
                                          reference_mode, trans_pair, np.zeros(2))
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
        lo, hi = tf.valid_output_box(mats_full, in_shape)
    else:
        lo, hi = np.zeros(3, int), np.asarray(in_shape, int)
    out_shape = tuple(int(b - a) for a, b in zip(lo, hi))

    # legacy outputs: corrections (negative drift) in pixels / degrees
    xy_drift = np.stack([-shift[:, 1] / voxel[1], -shift[:, 2] / voxel[2]], axis=1)
    z_drift = np.stack([-shift[:, 0] / voxel[0], np.zeros(n_t)], axis=1)
    rotation_xy, rotation_zx, rotation_zy = -alpha, -beta, -gamma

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
        },
        "notes": notes,
    }

    # ---- pass 3: resample once --------------------------------------------------
    out_path = output_dir / f"{output_name}.zarr"
    out_arr = create_ome_zarr(out_path, (n_t, n_c, *out_shape), dtype, voxel_size=voxel,
                              unit=unit if voxel_known else None, name=output_name,
                              inner=output_chunks, attributes={"fast4dreg": meta})

    def resample_task(t, c):
        M = tf.to_voxel(transforms[t], voxel, out_offset=lo)
        if out_shape == in_shape and np.allclose(M, np.eye(4), atol=1e-9):
            out_arr[t, c] = np.asarray(src_arr[t, c])
            return
        out_arr[t, c] = resample_volume(
            lambda sl: np.asarray(src_arr[(t, c, *sl)]), in_shape, M, out_shape,
            device=dev, tile_shape=tile, out_dtype=dtype)

    yield from _run_dask(
        progress, "Resampling",
        lambda: dask.compute(*[dask.delayed(resample_task)(t, c)
                               for t in range(n_t) for c in range(n_c)]),
        _volume_workers(vol_f32 * 3, workers))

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
        yield progress.event(0.5, "Exported drift table, transforms and plot")

    if not keep_temp_files:
        shutil.rmtree(tmp, ignore_errors=True)
    progress.next()

    reg = da.from_zarr(out_arr, chunks=(1, 1, *out_shape))   # TCZYX
    reg = da.swapaxes(reg, 0, 1)                              # CTZYX
    if swap_channels_and_time:
        reg = da.swapaxes(reg, 0, 1)
    reg = revert_to_original_axis_order(reg, axis_order)

    elapsed = time.time() - t_start
    yield (progress.n * 100, progress.n * 100, f"Registration complete in {elapsed:.1f} s")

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
