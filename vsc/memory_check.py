"""Out-of-memory check: register stacks far larger than the memory limit.

Two synthetic cases, written chunk by chunk to zarr (never whole in memory):

* wide: 3 x 6 x 16384 x 16384 uint16 (3 GiB per volume, 6 GiB as float32),
  XY drift only. Exercises flat tiles and coarse-to-fine estimation on a
  projection too large to load (1 GiB).
* deep: 3 x 256 x 2048 x 2048 uint16 (2 GiB per volume, 4 GiB as float32),
  XY/Z drift plus a ZY rotation. Exercises the proxy and tile-wise
  re-projection.

Each case is registered in a child process; its peak RSS (ru_maxrss) is
compared with the size of one float32 volume and with the Slurm limit.

    python vsc/memory_check.py all --out DIR [--cases wide deep]
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CASES = {
    "wide": {"shape": (3, 6, 16384, 16384), "chunks": (1, 6, 512, 512),
             "shifts": [(0, 0, 0), (0, 7.25, -4.5), (0, 14.5, -9.0)],
             "gamma": [0.0, 0.0, 0.0]},
    "deep": {"shape": (3, 256, 2048, 2048), "chunks": (1, 8, 256, 512),
             "shifts": [(0, 0, 0), (1.5, 6.25, -3.5), (3.0, 12.5, -7.0)],
             "gamma": [0.0, 1.5, 3.0]},
}
LATTICE = 8            # texture feature size (px)


def _matrices(case):
    from napari_fast4dreg import _transforms as tf

    shape = case["shape"][1:]
    return [tf.drift_matrix(shape, (1, 1, 1), gamma=g, shift_zyx=s)
            for g, s in zip(case["gamma"], case["shifts"])]


def generate(name, out):
    """Frame t: raw_t(q) = B(A_t^-1 q), B a smooth random texture."""
    import dask
    import dask.array as da
    import zarr
    from scipy.ndimage import map_coordinates

    case = CASES[name]
    n_t, n_z, n_y, n_x = case["shape"]
    rng = np.random.default_rng(7)
    lat = rng.random((n_z // LATTICE + 4, n_y // LATTICE + 4, n_x // LATTICE + 4),
                     dtype=np.float32) ** 3 * 4000
    inv = [np.linalg.inv(A) for A in _matrices(case)]
    path = Path(out) / f"{name}_input.zarr"
    arr = zarr.create_array(str(path), shape=case["shape"], dtype="uint16",
                            chunks=case["chunks"], zarr_format=3, overwrite=True)

    def block(_tmpl, block_info=None):
        loc = block_info[None]["array-location"]
        t = loc[0][0]
        zz, yy, xx = np.meshgrid(*[np.arange(a, b, dtype=np.float64) for a, b in loc[1:]],
                                 indexing="ij")
        q = np.stack([zz.ravel(), yy.ravel(), xx.ravel(), np.ones(zz.size)])
        p = (inv[t] @ q)[:3] / LATTICE + 2
        v = map_coordinates(lat, p, order=1, mode="nearest")
        return v.reshape(zz.shape).astype(np.uint16)[None]

    tmpl = da.empty(case["shape"], chunks=case["chunks"], dtype=np.uint16)
    with dask.config.set(scheduler="threads", num_workers=4):
        da.store(tmpl.map_blocks(block, dtype=np.uint16), arr, lock=False)
    return path


def run(name, out, max_tile_mb):
    from napari_fast4dreg import register_image_from_file

    case = CASES[name]
    t0 = time.time()
    res = register_image_from_file(
        str(Path(out) / f"{name}_input.zarr"), axis_order="TZYX",
        output_dir=str(Path(out) / f"{name}_out"), correct_xy=True,
        correct_z=name == "deep", correct_rotation=name == "deep",
        rotation_planes=("zy",), max_tile_mb=max_tile_mb, export_data=True,
        device=os.environ.get("FAST4DREG_TEST_DEVICE", "auto"))
    elapsed = time.time() - t0
    true = _matrices(case)
    shape = np.asarray(case["shape"][1:], float)
    pts = np.stack(np.meshgrid(*[np.linspace(0.2, 0.8, 5) * s for s in shape],
                               indexing="ij")).reshape(3, -1)
    pts = np.vstack([pts, np.ones(pts.shape[1])])
    err = [float(np.abs((res["transforms"][t] - true[t]) @ pts)[:3].max())
           for t in range(len(true))]
    return {
        "case": name, "elapsed_s": elapsed, "device": res["device"],
        "max_point_error_px": err, "xy_drift": np.asarray(res["xy_drift"]).tolist(),
        "z_drift": np.asarray(res["z_drift"]).tolist(),
        "rotation_zy": np.asarray(res["rotation_zy"]).tolist(),
        "true_shifts": case["shifts"], "true_gamma": case["gamma"], "notes": res["notes"],
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }


def _child(args):
    """Run one step in a child process and return its JSON result."""
    proc = subprocess.run([sys.executable, __file__, *args], capture_output=True, text=True)
    sys.stderr.write(proc.stderr[-4000:])
    if proc.returncode:
        raise RuntimeError(f"{args} failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    return json.loads(line[-1]) if line else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["all", "generate", "run"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--max-tile-mb", type=float, default=64)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)

    if a.step == "generate":
        for c in a.cases:
            print(json.dumps({"generated": str(generate(c, a.out))}))
        return
    if a.step == "run":
        print(json.dumps(run(a.cases[0], a.out, a.max_tile_mb)))
        return

    limit = None
    if os.environ.get("SLURM_MEM_PER_NODE"):
        limit = int(os.environ["SLURM_MEM_PER_NODE"]) * 2**20
    elif os.environ.get("SLURM_MEM_PER_CPU") and os.environ.get("SLURM_CPUS_PER_TASK"):
        limit = (int(os.environ["SLURM_MEM_PER_CPU"]) * int(os.environ["SLURM_CPUS_PER_TASK"])
                 * 2**20)
    summary, ok = [], True
    for c in a.cases:
        _child(["generate", "--out", a.out, "--cases", c])
        # The registration child reports its own peak RSS (ru_maxrss of self).
        result = _child(["run", "--out", a.out, "--cases", c,
                         "--max-tile-mb", str(a.max_tile_mb)])
        peak = result["peak_rss_bytes"]
        vol_f32 = int(np.prod(CASES[c]["shape"][1:])) * 4
        result.update(peak_rss_bytes=peak, float32_volume_bytes=vol_f32, mem_limit_bytes=limit,
                      peak_below_one_volume=peak < vol_f32,
                      drift_recovered=max(result["max_point_error_px"]) < 2.0)
        ok &= result["peak_below_one_volume"] and result["drift_recovered"]
        summary.append(result)
        print(f"{c}: peak RSS {peak / 2**30:.2f} GiB (one float32 volume "
              f"{vol_f32 / 2**30:.2f} GiB), max point error "
              f"{max(result['max_point_error_px']):.2f} px, {result['elapsed_s']:.0f} s")
    (Path(a.out) / "memory_summary.json").write_text(json.dumps(summary, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
