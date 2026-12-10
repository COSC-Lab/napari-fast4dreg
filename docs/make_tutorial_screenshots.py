"""Regenerate the TUTORIAL.md screenshots in docs/tutorial/.

Drives napari and the Fast4DReg widget on the example organoid, the same
steps as the tutorial. Needs a display (napari opens a window for about a
minute) and napari-fast4dreg with the napari extra:

    python docs/make_tutorial_screenshots.py <scratch folder for the run>
"""
import os
import shutil
import sys
import time
from pathlib import Path

import matplotlib
import napari
import numpy as np
import tifffile
import zarr
from qtpy.QtWidgets import QApplication

from napari_fast4dreg._io import read_image
from napari_fast4dreg._widget import Fast4DRegWidget

REPO = Path(__file__).resolve().parents[1]
SHOTS = REPO / "docs" / "tutorial"
SHOTS.mkdir(parents=True, exist_ok=True)
for old in SHOTS.glob("*.png"):
    old.unlink()
WORK = Path(sys.argv[1])           # scratch folder; the widget shows a relative path
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
OUT = WORK / "fast4dreg_output"
if OUT.exists():
    shutil.rmtree(OUT)
TIF = REPO / "example_files" / "xtitched_organoid_timelapse_ch0_cytosol_ch1_nuclei.tif"
LAYER = "organoid"
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)

app = QApplication.instance() or QApplication([])


def pump(seconds=0.3):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def shot_window(name):
    pump(0.5)
    viewer.screenshot(path=str(SHOTS / name), canvas_only=False, flash=False)
    print("saved", name, flush=True)


def shot_widget(name):
    pump(0.5)
    widget.native.grab().save(str(SHOTS / name))
    print("saved", name, flush=True)


viewer = napari.Viewer(title="napari: Fast4DReg tutorial")
viewer.window._qt_window.resize(1500, 950)
data, voxel, _ = read_image(TIF)
viewer.add_image(data, name=LAYER, colormap="gray")
viewer.dims.current_step = (20, 32, 1, 64, 64)       # last timepoint, middle z, nuclei
pump(1)
shot_window("01_image_loaded.png")

widget = Fast4DRegWidget(viewer)
widget.output_path.value = "fast4dreg_output"
viewer.window.add_dock_widget(widget, name="Fast4DReg", area="right")
pump(1)
shot_window("02_widget_opened.png")

# A deliberately wrong axis order: the status line explains it before running.
widget.axes.value = "TZYX"
pump(0.5)
widget.status_label.native.setCursorPosition(0)
shot_widget("03_status_wrong_axes.png")

# Settings for this data set.
widget.axes.value = "TZCYX"
widget.ref_channel.value = "1"            # nuclei
widget.export_data.value = True
widget.export_tiff.value = True
pump(0.5)
shot_widget("04_settings.png")

# Run and grab the widget while it works.
widget._on_run_clicked()
grabbed = False
t0 = time.time()
while time.time() - t0 < 600:
    pump(0.05)
    if not grabbed and 35 <= widget.progress_bar.value <= 90:
        shot_widget("05_running.png")
        grabbed = True
    if widget.run_btn.enabled and time.time() - t0 > 1:
        break
pump(1)
print("status:", widget.status_label.value, flush=True)
shot_window("06_done.png")

# Before / after: maximum over all timepoints of the middle plane (nuclei).
raw = np.asarray(data[:, 32, 1])                                     # T, Y, X
reg = np.asarray(zarr.open_group(str(OUT / f"{LAYER}_registered.zarr"), mode="r")["0"][:, 1, 32])
fig, axes = plt.subplots(1, 2, figsize=(8, 4.3), dpi=110)
for ax, img, title in zip(axes, (raw, reg), ("Original", "Registered")):
    ax.imshow(img.max(axis=0), cmap="gray")
    ax.set_title(f"{title}: maximum over all {len(img)} timepoints", fontsize=10)
    ax.axis("off")
fig.tight_layout()
fig.savefig(SHOTS / "07_before_after.png")
print("saved 07_before_after.png", flush=True)

png = next(OUT.glob("*_drift_analysis.png"), None)
if png is not None:
    shutil.copy(png, SHOTS / "08_drift_plot.png")
    print("saved 08_drift_plot.png", flush=True)

with tifffile.TiffFile(str(OUT / f"{LAYER}_registered.tif")) as t:
    print("tiff:", t.series[0].shape, t.series[0].axes, len(t.pages), "pages", flush=True)

print("files:", sorted(p.name for p in OUT.iterdir()), flush=True)
viewer.close()
