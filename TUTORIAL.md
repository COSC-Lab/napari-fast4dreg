# Fast4DReg tutorial: register a drifting 3D time-lapse

This tutorial corrects the drift in the example organoid recording that ships with this repository, step by step. It covers the napari plugin first and the same run from a Python script after that.

What you need:
- napari-fast4dreg installed with the GUI: `pip install "napari-fast4dreg[napari]"` (see [README → Installation](README.md#installation); on a GPU machine install torch for your GPU first).
- The example file `example_files/xtitched_organoid_timelapse_ch0_cytosol_ch1_nuclei.tif`, an ImageJ hyperstack with:
  - 21 timepoints;
  - 64 z-planes;
  - 2 channels (0 = cytosol, 1 = nuclei);
  - 128 × 128 pixels.

The run takes a few seconds on a laptop.

**Contents**
- [Part 1: napari plugin](#part-1-napari-plugin)
  1. [Load the image](#1-load-the-image)
  2. [Open the plugin](#2-open-the-plugin)
  3. [Tell Fast4DReg how the image is ordered](#3-tell-fast4dreg-how-the-image-is-ordered)
  4. [Choose the settings](#4-choose-the-settings)
  5. [Run](#5-run)
  6. [Look at the result](#6-look-at-the-result)
  7. [Check the measured drift](#7-check-the-measured-drift)
  8. [Use the output files](#8-use-the-output-files)
- [Part 2: the same run from Python](#part-2-the-same-run-from-python)
- [Tips and common problems](#tips-and-common-problems)

---

## Part 1: napari plugin

### 1. Load the image

Start napari (type `napari` in a terminal with the environment activated) and drag the `.tif` file onto the window.

![The example organoid loaded in napari](docs/tutorial/01_image_loaded.png)

The three sliders under the image are the axes in front of Y and X. For an ImageJ hyperstack they are:
- **T** (time, slider 0);
- **Z** (depth, slider 1);
- **C** (channel, slider 2).

Here the last timepoint (20), the middle plane (32) and the nuclei channel (1) are shown.

Large files are fine: napari and Fast4DReg read the data lazily, piece by piece, so the image does not have to fit in memory.

### 2. Open the plugin

Open the **Plugins** menu and choose **Fast4DReg**. Depending on the napari version, the entry is shown as *Fast4DReg (Fast4DReg)* or under *napari-fast4dreg*. The panel opens on the right.

![The Fast4DReg panel next to the image](docs/tutorial/02_widget_opened.png)

Every entry has a tooltip: hover over it for an explanation.

### 3. Tell Fast4DReg how the image is ordered

**Axis order (T, C, Z, Y, X)** gives one letter per dimension of the layer, in the order napari shows them:
- `T` = time;
- `C` = channel;
- `Z` = depth;
- `Y`, `X` = image plane.

Common orders:

| Data | Axis order |
|---|---|
| ImageJ / Fiji hyperstack (like this example) | `TZCYX` |
| Time-lapse of 3D stacks, one channel | `TZYX` |
| 2D time-lapse | `TYX` |
| 3D stack with several channels, one timepoint | `CZYX` (or `ZCYX`) |
| Default of the plugin | `CTZYX` |

The **Status** line checks your settings against the selected layer before you run anything. With a wrong order, for example `TZYX` for this 5D image, it says what is wrong:

![The status line explains a wrong axis order before running](docs/tutorial/03_status_wrong_axes.png)

The full message reads: *Cannot run: Invalid axis order 'TZYX' for this image: the image has 5 dimensions (shape (21, 64, 2, 128, 128)) but the axis order has 4 letters. Give one letter per dimension, e.g. 'TZCYX' (ImageJ hyperstack) or 'CTZYX'.* Hover over the status line to read it all.

For the example, enter **`TZCYX`**. The status line then says *Ready*.

### 4. Choose the settings

These are the settings used for the example:

![Settings for the example](docs/tutorial/04_settings.png)

| Entry | Example | What it does |
|---|---|---|
| **Image Layer** | `organoid` | The layer to register. |
| **Axis order** | `TZCYX` | See step 3. |
| **Voxel size: z-step, pixel y, pixel x** | `1, 1, 1` | Physical size of one voxel, all in the same unit (e.g. `2, 0.5, 0.5` µm). It is prefilled from the layer scale or the file metadata. It only matters for tilt correction (ZX/ZY rotation) when the z-step differs from the pixel size. |
| **Reference Channel(s)** | `1` | The channel(s) the drift is measured on. Pick the most stable, structured signal, here the nuclei. `0,1` sums both channels. |
| **Balance brightness of reference channels** | off | With several reference channels, scale each one to 0–1 before summing, so a bright channel does not dominate. |
| **Projection for drift** | Average | Drift is measured on 2D projections of each stack: a top view for X/Y and a side view for Z. *Max* suits sparse bright objects; *Median* suits noisy data (slower). |
| **Compare each frame with** | Previous frame | *Previous frame (drift adds up)* follows a sample that changes over time. *First frame* compares every frame with frame 0, which suits samples that look the same throughout. |
| **Output Directory** | `fast4dreg_output` | Where the results are written. It is created if needed. |
| **Compute device (GPU / CPU)** | Auto | *Auto* uses a GPU if there is one (NVIDIA/AMD, Apple, Intel), otherwise the CPU. The line below it says what was found. |
| **Processing** | In tiles | *In tiles* is fastest and works for data larger than memory. Keep it unless you have a reason not to. |
| **Align channels instead of timepoints** | off | For channels that are offset from each other (e.g. two cameras): aligns the channels to the reference channel, instead of aligning the timepoints to each other. Leave it off for normal time-lapse registration. |
| **XY / Z Drift Correction** | on | Lateral and axial translation. |
| **Rotation Correction** | off | Turns on rotation correction. Below it, tick the planes: *XY* (turning in the image plane), *ZX* / *ZY* (tilt). Tilt needs at least *Min z-slices for tilt* planes (default 16). Angles above *Max rotation between frames* are rejected as implausible. |
| **Crop Output** | off | Cuts away the empty borders the correction shifts in, keeping only the region with data in every frame. |
| **Export drift table and plot** | on | Saves the drift per frame (CSV), the transforms (JSON) and a plot (PNG). |
| **Also save as multipage TIFF (Fiji)** | on | Also saves the result as a `.tif` that opens directly in Fiji/ImageJ (see step 8). |

### 5. Run

Click **Run Registration**. The progress bar and the status line show the current step and the estimated time left. napari stays usable while it runs.

![Registration in progress](docs/tutorial/05_running.png)

Fast4DReg works in three passes over the data:
1. It reads the reference channel once to build projections.
2. It measures all drift and rotation on those projections.
3. It resamples every timepoint and channel once, tile by tile, writing each finished tile straight to disk.

### 6. Look at the result

When it is done, the registered image is added as a new layer, `organoid_registered`. A notification shows where the files were written.

![Finished: the registered layer is added to the viewer](docs/tutorial/06_done.png)

Play the time slider on both layers to compare them. In the original the organoid jumps at frame 3; the registered layer stays in place.

The image below sums up the whole recording: the brightest value of every pixel over all 21 timepoints, for the middle plane of the nuclei channel. Drift smears the original. In the registered recording the nuclei stay sharp, because every frame lines up with frame 0.

![Maximum over time, before and after registration](docs/tutorial/07_before_after.png)

If the status line says *Done … with N warning(s)*, hover over it. It lists what was skipped or changed, for example a correction that does not apply to the data.

### 7. Check the measured drift

With *Export drift table and plot* on, `organoid_registered_drift_analysis.png` shows the correction applied to every frame:

![Drift plot of the example](docs/tutorial/08_drift_plot.png)

For the example:
- **Frames 0–2:** almost no drift.
- **Frame 3:** the sample jumps. The correction is about −5.5 px in X, +11.8 px in Y and −3.9 planes in Z.
- **Later frames:** the position creeps slowly, reaching −5.7 px / +11.3 px / −3.5 planes at frame 20.

The rotation panels are flat because rotation correction was off.

The values are **corrections**, the negative of the measured movement. The same numbers, with a confidence score per estimate, are in `organoid_registered_drifts.csv`:

```text
frame,x-drift,y-drift,z-drift,rotation-xy,...
0,-0.0,-0.0,-0.0,-0.0,...
1,0.1,-0.15,-0.0,-0.0,...
3,-5.45,11.8,-3.9,-0.0,...
20,-5.7,11.3,-3.5,-0.0,...
```

If the curves show sudden jumps that did not happen in the sample, try:
- a different **Reference Channel**;
- **Projection: Max** for sparse signals;
- **Compare each frame with: First frame**.

### 8. Use the output files

The output directory now contains:

| File | Content |
|---|---|
| `organoid_registered.zarr/` | The registered image as OME-Zarr 0.5 (T, C, Z, Y, X; image in array `0`), compressed and stored in tiles. This is the main output. |
| `organoid_registered.tif` | The same image as a multipage ImageJ TIFF (only with *Also save as multipage TIFF*). |
| `organoid_registered_drifts.csv` | Corrections and confidence per frame. |
| `organoid_registered_transforms.json` | One 4×4 transform per frame (physical units), for reuse in other tools. |
| `organoid_registered_drift_analysis.png` | The drift plot above. |

**Open the TIFF in Fiji/ImageJ.** Drag `organoid_registered.tif` into Fiji. It opens as a hyperstack with 2 channels, 64 slices and 21 frames, in the same TZCYX order as the input. The voxel size is stored as the ImageJ calibration.
- Each page of the file is one z-plane of one channel (2688 pages here).
- The file is written from the zarr output one slab of planes at a time, so it works for data larger than memory.
- It needs as much disk space as the uncompressed image: 43 MB here, against 13 MB for the compressed zarr.
- ImageJ only stores 8- and 16-bit integers and 32-bit floats. Other data types are saved as 32-bit float, and the status line says so.

**Open the OME-Zarr:**
- **napari:** drag the `.zarr` folder in (needs the `napari-ome-zarr` plugin).
- **Fiji:** OME-Zarr 0.5 support in Fiji is still limited, so use the TIFF there.
- **Python:**

```python
import dask.array as da
img = da.from_zarr("fast4dreg_output/organoid_registered.zarr", component="0")  # T, C, Z, Y, X
```

---

## Part 2: the same run from Python

The plugin and the Python API run the same code. This script reproduces Part 1:

```python
from napari_fast4dreg import correct_drift_from_file

result = correct_drift_from_file(
    "example_files/xtitched_organoid_timelapse_ch0_cytosol_ch1_nuclei.tif",
    axis_order="TZCYX",          # ImageJ hyperstack
    ref_channel=1,               # nuclei
    output_dir="fast4dreg_output",
    output_name="organoid_registered",
    correct_xy=True,
    correct_z=True,
    correct_rotation=False,
    export_tiff=True,            # also write organoid_registered.tif
    progress_callback=print,     # print progress messages
)

print(result["xy_drift"][3])     # [y, x] correction of frame 3, e.g. [11.8, -5.45]
print(result["z_drift"][3])      # [z, 0]
print(result["files"])           # paths of the csv, transforms, plot and tiff
registered = result["registered_image"]   # dask array, same axis order as the input (TZCYX)
for note in result["notes"]:              # warnings, if any
    print("note:", note)
```

For an array that is already in memory (NumPy or dask), use `correct_drift(image, axis_order=..., ...)`. Problems with the settings (wrong axis order, a reference channel that does not exist, …) raise a `ValueError` before any data is read, with the same message as the status line.

**Scripts written for napari-fast4dreg 0.2** keep working unchanged. `register_image` and `register_image_from_file` keep the 0.2 defaults and the 0.2 output file: one plain zarr array in your axis order, with rotation correction on by default. All new options, `export_tiff` included, work there too:

```python
from napari_fast4dreg import register_image_from_file

result = register_image_from_file("my_image.tif", axis_order="TZCYX", ref_channel=1,
                                  output_dir="results", export_tiff=True)
```

**Batch processing** of a folder:

```python
from pathlib import Path
from napari_fast4dreg import correct_drift_from_file

for tif in sorted(Path("raw_data").glob("*.tif")):
    res = correct_drift_from_file(tif, axis_order="TZCYX", ref_channel=1,
                                  output_dir="registered", output_name=tif.stem,
                                  export_tiff=True)
    print(tif.name, "->", res["output_path"], "notes:", res["notes"])
```

On an HPC cluster, the scripts in [`vsc/`](vsc/README.md) show how to run Fast4DReg as a Slurm job. [API_REFERENCE.md](API_REFERENCE.md) lists every parameter.

---

## Tips and common problems

- **Rotation correction:** tick only the planes in which the sample really rotates.
  - *XY* (turning in the image plane) works on any stack.
  - Tilt (*ZX*, *ZY*) needs at least 16 z-planes (*Min z-slices for tilt*) and a correct **voxel size** when the z-step differs from the pixel size.
  - Implausible angles (above *Max rotation between frames*) are set to 0, with a warning.
- **2D time-lapse (`TYX`):** Z correction and tilt are skipped automatically; the status line tells you.
- **Large data:** keep *Processing: In tiles*. Memory use depends on the tile size, not on the image size, so stacks larger than RAM work. Put the output directory on a fast disk (SSD, or scratch on a cluster).
- **GPU:** *Compute device* shows which GPU was found. Choose *CPU* to keep the GPU free for something else. After installing a driver or plugging in an external GPU, click *Refresh devices*.
- **Channels offset from each other** (e.g. two cameras): tick *Align channels instead of timepoints*.
- **Messages:** every warning appears in the status line (hover for details), in a napari notification, and in `result["notes"]` in Python. [README → Messages and Troubleshooting](README.md#messages-and-troubleshooting) lists them all.

---

*The screenshots were made with napari-fast4dreg 0.3.0 on the example data, by [`docs/make_tutorial_screenshots.py`](docs/make_tutorial_screenshots.py). Rerun it after changing the widget.*
