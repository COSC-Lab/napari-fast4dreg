"""Speed comparison of two checkouts of napari-fast4dreg on the same data.

Each run happens in a child process that imports the package from
``<repo>/src`` (so two versions can share one environment); runs of the two
versions alternate and are repeated, and the best wall time is reported.

    python vsc/benchmark.py gen --data DIR [--cases ...]
    python vsc/benchmark.py all --data DIR --repo old=/path/a --repo new=/path/b \\
        [--cases organoid mid deep wide] [--reps 2] [--device cpu]

Cases:
* organoid: the real example TIFF (21 x 64 x 2 x 128 x 128), small data,
  where any per-chunk overhead shows most.
* mid: 20 x 64 x 1024 x 1024 uint16 with XY/Z drift, a typical stack.
* deep / wide: the large synthetic stacks of memory_check.py.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import memory_check as mc  # noqa: E402

mc.CASES["mid"] = {
    "shape": (20, 64, 1024, 1024), "chunks": (1, 16, 512, 512),
    "shifts": [(0.07 * t, 0.9 * t, -0.6 * t) for t in range(20)],
    "gamma": [0.0] * 20,
}
# Smaller variants for a workstation (same drift, a quarter of the data).
mc.CASES["deep_s"] = dict(mc.CASES["deep"], shape=(3, 128, 2048, 2048))
mc.CASES["wide_s"] = dict(mc.CASES["wide"], shape=(3, 6, 8192, 8192))
ORGANOID = "xtitched_organoid_timelapse_ch0_cytosol_ch1_nuclei.tif"


def _kwargs(case):
    if case == "organoid":
        return {"axis_order": "TZCYX", "ref_channel": 1, "correct_xy": True,
                "correct_z": True, "correct_rotation": False}
    return {"axis_order": "TZYX", "correct_xy": True,
            "correct_z": not case.startswith("wide"),
            "correct_rotation": case.startswith("deep"), "rotation_planes": ("zy",)}


def run_one(case, data, out, device, extra=None):
    """Register one case with whatever napari_fast4dreg is importable."""
    import napari_fast4dreg

    # 0.3 API (OME-Zarr output) when present, else the 0.2 function
    register_image_from_file = (getattr(napari_fast4dreg, "correct_drift_from_file", None)
                                or napari_fast4dreg.register_image_from_file)

    src = (Path(__file__).resolve().parents[1] / "example_files" / ORGANOID
           if case == "organoid" else Path(data) / f"{case}_input.zarr")
    marks = []

    def progress(msg):
        stage = re.sub(r" \((\d+%|done)\)$", "", str(msg))[:70]
        if not marks or marks[-1][0] != stage:
            marks.append([stage, time.time()])

    t0 = time.time()
    res = register_image_from_file(str(src), output_dir=str(out), device=device,
                                   progress_callback=progress, export_data=False,
                                   **{**_kwargs(case), **(extra or {})})
    wall = time.time() - t0
    stages = []
    for i, (stage, t) in enumerate(marks):
        t_end = marks[i + 1][1] if i + 1 < len(marks) else t0 + wall
        stages.append([stage, round(t_end - t, 2)])
    return {"wall_s": round(wall, 2), "stages": stages,
            "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                  / 2**20, 2),
            "transforms": np.asarray(res["transforms"]).tolist(),
            "device": res.get("device"), "memory_mode": res.get("memory_mode"),
            "module": napari_fast4dreg.__file__}


def _child(repo, case, data, out, device, extra=None):
    env = dict(os.environ, PYTHONPATH=str(Path(repo) / "src"))
    proc = subprocess.run([sys.executable, __file__, "one", "--case", case, "--data", data,
                           "--out", str(out), "--device", device,
                           "--extra", json.dumps(extra or {})],
                          stdout=subprocess.PIPE, text=True, env=env)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    if proc.returncode or not lines:
        return {"error": f"exit status {proc.returncode}", "tail": proc.stdout[-1500:]}
    return json.loads(lines[-1])


def _point_error(Ta, Tb, shape):
    pts = np.stack(np.meshgrid(*[np.linspace(0.2, 0.8, 5) * s for s in shape],
                               indexing="ij")).reshape(3, -1)
    pts = np.vstack([pts, np.ones(pts.shape[1])])
    return float(max(np.abs((np.asarray(a) - np.asarray(b)) @ pts)[:3].max()
                     for a, b in zip(Ta, Tb)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["gen", "all", "one"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--cases", nargs="+", default=["organoid", "mid", "deep", "wide"])
    ap.add_argument("--case")
    ap.add_argument("--out")
    ap.add_argument("--repo", action="append", default=[], help="label=path")
    ap.add_argument("--kw", action="append", default=[],
                    help="label=JSON extra keyword arguments for that label's runs, "
                         "e.g. whole='{\"memory_mode\": \"whole\"}'")
    ap.add_argument("--extra", default="{}", help=argparse.SUPPRESS)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--device", default=os.environ.get("FAST4DREG_TEST_DEVICE", "cpu"))
    a = ap.parse_args()
    Path(a.data).mkdir(parents=True, exist_ok=True)

    if a.step == "gen":
        for c in a.cases:
            if c != "organoid" and not (Path(a.data) / f"{c}_input.zarr").exists():
                t = time.time()
                mc.generate(c, a.data)
                print(f"generated {c} in {time.time() - t:.0f} s", flush=True)
        return
    if a.step == "one":
        print(json.dumps(run_one(a.case, a.data, a.out, a.device, json.loads(a.extra))))
        return

    repos = dict(r.split("=", 1) for r in a.repo)
    extras = {k: json.loads(v) for k, v in (r.split("=", 1) for r in a.kw)}
    results = []
    for c in a.cases:
        runs = {k: [] for k in repos}
        for rep in range(a.reps):
            order = list(repos) if rep % 2 == 0 else list(repos)[::-1]
            for label in order:
                out = Path(a.data) / f"out_{label}_{c}_{rep}"
                r = _child(repos[label], c, a.data, out, a.device, extras.get(label))
                shutil.rmtree(out, ignore_errors=True)
                runs[label].append(r)
                print(f"{c:9s} {label:4s} rep {rep}: "
                      + (f"{r['wall_s']:7.1f} s, peak {r['peak_rss_gib']:.2f} GiB, "
                         f"{r.get('memory_mode')}"
                         if "wall_s" in r else r["error"]), flush=True)
        row = {"case": c}
        for label, rs in runs.items():
            ok = [r for r in rs if "wall_s" in r]
            row[label] = (min(ok, key=lambda r: r["wall_s"]) if ok else rs[-1])
        labels = list(repos)
        shape = mc.CASES[c]["shape"][1:] if c in mc.CASES else (64, 128, 128)
        base = row[labels[0]]
        for k in labels[1:]:                      # every version against the first
            if "wall_s" in base and "wall_s" in row[k]:
                row[f"time_{k}_over_{labels[0]}"] = round(row[k]["wall_s"] / base["wall_s"], 2)
                row[f"diff_{k}_vs_{labels[0]}_px"] = _point_error(
                    base["transforms"], row[k]["transforms"], shape)
        if c in mc.CASES:
            truth = mc._matrices(mc.CASES[c])
            for k in labels:
                if "transforms" in row[k]:
                    row[f"{k}_error_px"] = _point_error(row[k]["transforms"], truth, shape)
        for k in labels:
            row[f"{k}_wall_s"] = row[k].get("wall_s")
            row[f"{k}_peak_gib"] = row[k].get("peak_rss_gib")
        results.append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in labels}), flush=True)
        for k in labels:
            if "stages" in row[k]:
                print(f"  {k} stages: " + "; ".join(f"{s} {t:.1f}s" for s, t in row[k]["stages"]),
                      flush=True)
            elif "error" in row[k]:
                print(f"  {k} failed: {row[k]['error']}\n{row[k].get('tail', '')}", flush=True)
    (Path(a.data) / f"benchmark_{a.device}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
