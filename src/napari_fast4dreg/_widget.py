"""
napari-fast4dreg widget: runs the shared registration pipeline in a worker
thread with a progress bar.
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

import dask.array as da
import napari.layers
from magicgui.widgets import (
    Container,
    Label,
    ProgressBar,
    PushButton,
    create_widget,
)
from napari.qt.threading import thread_worker
from napari.utils.notifications import show_error, show_info, show_warning

from ._axis_utils import convert_to_ctzyx
from ._device import describe, device_for_run, list_devices
from ._io import parse_voxel_size
from ._pipeline import run_registration
from ._validation import (
    check_dtype,
    check_options,
    parse_ref_channels,
    plan_corrections,
)

if TYPE_CHECKING:
    import napari

_DEFAULT_OUTPUT_PATH = str(Path.home() / "fast4dreg_output")


@thread_worker
def _registration_worker(image, params):
    result = yield from run_registration(image, **params)
    return result


def _layer_array(layer):
    """The full-resolution data of a layer, with a clear error for RGB."""
    if getattr(layer, "rgb", False):
        raise ValueError(
            f"Layer '{layer.name}' is an RGB image. Split it into channels first "
            "(right-click the layer > Split RGB) and register the resulting stack.")
    data = layer.data
    if getattr(layer, "multiscale", False):
        data = data[0]
    return data


def _safe_name(name):
    return re.sub(r"[^\w.-]+", "_", str(name)).strip("_") or "image"


def _fmt_duration(seconds):
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}min"
    return f"{seconds / 3600:.1f}h"


class Fast4DRegWidget(Container):
    """Fast4DReg registration widget."""

    def __init__(self, napari_viewer: napari.Viewer = None):
        super().__init__(labels=True)
        self.viewer = napari_viewer

        self.image_layer = create_widget(
            annotation=napari.layers.Image, label="Image Layer", name="image_layer")
        self.image_layer.tooltip = "The image (time-lapse stack) to register"

        self.axes = create_widget(
            annotation=str, label="Axis order (T, C, Z, Y, X)", name="axes", value="CTZYX")
        self.axes.tooltip = (
            "One letter per image dimension, in the order napari shows them: "
            "T = time, C = channel, Z = depth (slices), Y, X = image plane. "
            "Examples: TZCYX (ImageJ hyperstack), CTZYX, TZYX (one channel), "
            "TYX (2D time-lapse).")

        self.voxel_size = create_widget(
            annotation=str, label="Voxel size: z-step, pixel y, pixel x", name="voxel_size",
            value="1, 1, 1")
        self.voxel_size.tooltip = (
            "Physical size of one voxel, same unit for all three (e.g. µm): the "
            "distance between z-slices, then the pixel height and width, e.g. "
            "'2, 0.5, 0.5'. Filled in from the layer scale when available. Only "
            "needed for correct tilt (ZX/ZY) rotation when the z-step differs from "
            "the pixel size; XY and Z drift correction work without it. Also saved "
            "in the output file.")

        self.ref_channel = create_widget(
            annotation=str, label="Reference Channel(s)", name="ref_channel", value="0")
        self.ref_channel.tooltip = (
            "Channel(s) used to measure the drift, counted from 0; all channels are "
            "corrected. Pick a channel with stable, structured signal (e.g. nuclei). "
            "Several channels: '0,1' (they are summed).")

        self.normalize_channels = create_widget(
            annotation=bool, label="Balance brightness of reference channels",
            name="normalize_channels", value=False)
        self.normalize_channels.tooltip = (
            "Only with several reference channels: scale each to 0-1 before summing, "
            "so a bright channel does not dominate a dim one.")

        self.projection_type = create_widget(
            annotation=str, label="Projection for drift", name="projection_type",
            widget_type="ComboBox", options={"choices": [
                ("Average (default, robust)", "Average"),
                ("Max (sparse bright objects)", "Max"),
                ("Median (noisy data, slower)", "Median"),
                ("Min", "Min")]})
        self.projection_type.value = "Average"
        self.projection_type.tooltip = (
            "Drift is measured on 2D projections of each 3D stack (top view for X/Y, "
            "side view for Z). This sets how the stack is flattened. Average suits "
            "most data; Max helps for sparse bright spots; Median resists noise.")

        self.reference_mode = create_widget(
            annotation=str, label="Compare each frame with", name="reference_mode",
            widget_type="ComboBox", options={"choices": [
                ("Previous frame (drift adds up)", "Relative"),
                ("First frame", "First Frame")]})
        self.reference_mode.value = "Relative"
        self.reference_mode.tooltip = (
            "What each frame is compared with. Previous frame: best when the sample "
            "changes over time; small errors add up over long series. First frame: "
            "no accumulation; best when the sample looks the same throughout.")

        self.output_path = create_widget(
            annotation=str, label="Output Directory", name="output_path",
            value=_DEFAULT_OUTPUT_PATH)
        self.output_path.tooltip = (
            "Folder for the registered image (<layer>_registered.zarr, OME-Zarr) and, "
            "if exported, the drift table (CSV), transforms (JSON) and drift plot. "
            "Files of the same name are overwritten.")

        self.multichannel_mode = create_widget(
            annotation=bool, label="Align channels instead of timepoints",
            name="multichannel_mode", value=False)
        self.multichannel_mode.tooltip = (
            "For channels that are offset from each other (e.g. two cameras): treats "
            "the channels as the frames to align and aligns them to the reference "
            "channel. Leave off for normal time-lapse registration.")

        self.correct_xy = create_widget(
            annotation=bool, label="XY Drift Correction", name="correct_xy", value=True)
        self.correct_xy.tooltip = "Correct sideways drift (in the image plane)"
        self.correct_z = create_widget(
            annotation=bool, label="Z Drift Correction", name="correct_z", value=True)
        self.correct_z.tooltip = "Correct focus drift (along the z-axis); needs a Z axis"

        self.correct_rotation = create_widget(
            annotation=bool, label="Rotation Correction", name="correct_rotation", value=False)
        self.correct_rotation.tooltip = (
            "Also correct rotation of the sample, in the planes ticked below. Slower; "
            "only use it if the sample visibly rotates.")
        self.rotate_xy = create_widget(
            annotation=bool, label="  XY: turning in the image plane", name="rotate_xy",
            value=True)
        self.rotate_xy.tooltip = "Rotation around the optical (z) axis"
        self.rotate_zx = create_widget(
            annotation=bool, label="  ZX: tilt left/right", name="rotate_zx", value=True)
        self.rotate_zx.tooltip = (
            "Tilt around the y-axis. Needs at least 'Min z-slices for tilt' slices and "
            "a correct voxel size.")
        self.rotate_zy = create_widget(
            annotation=bool, label="  ZY: tilt forward/back", name="rotate_zy", value=True)
        self.rotate_zy.tooltip = (
            "Tilt around the x-axis. Needs at least 'Min z-slices for tilt' slices and "
            "a correct voxel size.")
        self.max_rotation = create_widget(
            annotation=float, label="Max rotation between frames (°)", name="max_rotation",
            value=10.0, options={"min": 0.1, "max": 90.0, "step": 0.5})
        self.max_rotation.tooltip = (
            "Angle estimates larger than this are treated as errors: ignored (set to "
            "0) with a warning.")
        self.min_axial_planes = create_widget(
            annotation=int, label="Min z-slices for tilt (ZX/ZY)",
            name="min_axial_planes", value=16, options={"min": 2, "max": 4096})
        self.min_axial_planes.tooltip = (
            "Tilt cannot be measured reliably on thin stacks; ZX/ZY rotation is skipped "
            "(with a message) for stacks with fewer z-slices.")

        self.crop_output = create_widget(
            annotation=bool, label="Crop Output", name="crop_output", value=False)
        self.crop_output.tooltip = (
            "Cut away the empty borders that the correction shifts in: keep only the "
            "region with data in every timepoint.")
        self.export_data = create_widget(
            annotation=bool, label="Export drift table and plot", name="export_data", value=True)
        self.export_data.tooltip = (
            "Also save the measured drift per frame (CSV), the transforms (JSON) and "
            "a drift plot (PNG) to the output folder.")
        self.export_tiff = create_widget(
            annotation=bool, label="Also save as multipage TIFF (Fiji)", name="export_tiff",
            value=False)
        self.export_tiff.tooltip = (
            "Also save the registered image as <layer>_registered.tif: an ImageJ "
            "hyperstack with one page per z-plane and channel (T, Z, C order) and the "
            "voxel size, which opens directly in Fiji/ImageJ. Written plane by plane, so "
            "it also works for data larger than memory; needs as much disk space again "
            "as the uncompressed image.")

        self.device = create_widget(
            annotation=str, label="Compute device (GPU / CPU)", name="device",
            widget_type="ComboBox", options={"choices": self._device_choices()})
        self.device.value = "auto"
        self.device.tooltip = (
            "Where registration runs. Auto picks an NVIDIA/AMD GPU, then Apple / Intel "
            "GPU, then the CPU. Choose a specific GPU, or CPU to keep the GPU free.")
        self.device_info = Label(value="")
        self.refresh_devices_btn = PushButton(text="Refresh devices")
        self.refresh_devices_btn.tooltip = "Search again for GPUs (e.g. after a driver update)"
        self.memory_mode = create_widget(
            annotation=str, label="Processing", name="memory_mode",
            widget_type="ComboBox", options={"choices": [
                ("In tiles (fastest, low memory)", "chunked"),
                ("Whole 3D stacks", "whole"),
                ("Auto: whole stacks if they fit in memory", "auto")]})
        self.memory_mode.value = "chunked"
        self.memory_mode.tooltip = (
            "In tiles: the data is processed in small blocks in parallel; fastest, and "
            "works for data larger than the computer's memory (recommended). Whole 3D "
            "stacks: one complete stack per step; needs several times the stack size "
            "in memory. Auto: whole stacks when they fit, otherwise tiles.")
        self.refresh_devices_btn.changed.connect(self._refresh_devices)
        self.device.changed.connect(self._on_device_changed)

        self.status_label = create_widget(
            annotation=str, label="Status", name="status", value="Ready",
            options={"enabled": False})
        self.progress_bar = ProgressBar(label="Progress")
        self.progress_bar.min = 0
        self.progress_bar.max = 100
        self.progress_bar.value = 0

        self.run_btn = PushButton(text="Run Registration")
        self.run_btn.changed.connect(self._on_run_clicked)

        self.image_layer.changed.connect(self._on_layer_changed)
        self.axes.changed.connect(self._on_layer_changed)
        for w in (self.correct_z, self.correct_rotation, self.rotate_xy, self.rotate_zx,
                  self.rotate_zy, self.min_axial_planes, self.ref_channel,
                  self.multichannel_mode):
            w.changed.connect(self._update_hint)
        self.correct_rotation.changed.connect(self._sync_rotation_widgets)

        self.extend([
            self.image_layer, self.axes, self.voxel_size, self.ref_channel,
            self.normalize_channels, self.projection_type, self.reference_mode,
            self.output_path, self.device, self.device_info, self.refresh_devices_btn,
            self.memory_mode, self.multichannel_mode, self.correct_xy, self.correct_z,
            self.correct_rotation, self.rotate_xy, self.rotate_zx, self.rotate_zy,
            self.max_rotation, self.min_axial_planes, self.crop_output, self.export_data,
            self.export_tiff, self.status_label, self.progress_bar, self.run_btn,
        ])
        self._on_device_changed()
        self._sync_rotation_widgets()
        self._on_layer_changed()

    # ---- devices -------------------------------------------------------------

    @staticmethod
    def _device_choices():
        """[("Auto -> <device>", "auto"), (label, id) for every GPU, ..., CPU]."""
        devices = list_devices()
        try:
            auto_label = f"Auto -> {device_for_run('auto').label}"
        except Exception as exc:  # noqa: BLE001  (e.g. a bad $FAST4DREG_DEVICE)
            auto_label = f"Auto (unavailable: {exc})"
        return [(auto_label, "auto")] + [(d.label, d.id) for d in devices]

    def _refresh_devices(self):
        current = self.device.value
        choices = self._device_choices()
        self.device.choices = choices
        values = [v for _, v in choices]
        self.device.value = current if current in values else "auto"
        n_gpu = sum(1 for v in values if v not in ("auto", "cpu"))
        self.status_label.value = (
            f"Found {n_gpu} GPU(s)" if n_gpu else
            "No GPU found: running on the CPU. Install a GPU build of PyTorch to use "
            "a GPU (see README).")
        self._on_device_changed()

    def _on_device_changed(self, *_):
        """Self-test the chosen device and say what it will do."""
        choice = self.device.value
        try:
            dev_id = device_for_run(choice).id if choice == "auto" else choice
            text = describe(dev_id)
        except Exception as exc:  # noqa: BLE001
            text = f"Cannot use this device: {exc}"
        self.device_info.value = text
        self.device_info.tooltip = text

    # ---- layer metadata ------------------------------------------------------

    def _on_layer_changed(self, *_):
        layer = self.image_layer.value
        if layer is not None:
            axes = str(self.axes.value).upper().strip()
            scale = list(getattr(layer, "scale", []))
            if len(axes) == len(scale):
                vox = [float(scale[axes.index(a)]) if a in axes else 1.0 for a in "ZYX"]
                self.voxel_size.value = ", ".join(f"{v:g}" for v in vox)
        self._update_hint()

    def _sync_rotation_widgets(self, *_):
        on = bool(self.correct_rotation.value)
        for w in (self.rotate_xy, self.rotate_zx, self.rotate_zy, self.max_rotation,
                  self.min_axial_planes):
            w.enabled = on

    def _check(self):
        """Validate the settings against the selected layer without reading data.

        Returns (params, warnings); raises ValueError with a user-facing message.
        """
        layer = self.image_layer.value
        if layer is None:
            raise ValueError("No image layer selected. Open an image and pick it "
                             "under 'Image Layer'.")
        arr = _layer_array(layer)
        # A lazy placeholder: same shape/dtype, no hashing or reading of the data.
        data = da.empty(tuple(arr.shape), dtype=arr.dtype, chunks=-1)
        params = self._params()
        _, _, planes = check_options(
            projection_type=params["projection_type"],
            reference_mode=params["reference_mode"],
            rotation_planes=params["rotation_planes"],
            correct_rotation=params["correct_rotation"],
            max_rotation_deg=params["max_rotation_deg"],
            min_axial_planes=params["min_axial_planes"],
            min_rotation_confidence=3.0, num_workers=None, output_chunks=None,
            tile_shape=None)
        check_dtype(data.dtype)
        ctzyx, _, _ = convert_to_ctzyx(data, params["axis_order"])
        if params["swap_channels_and_time"]:
            ctzyx = da.swapaxes(ctzyx, 0, 1)
        n_c, n_t, n_z, n_y, n_x = ctzyx.shape
        refs = parse_ref_channels(params["ref_channel"], n_c, axis_order=params["axis_order"],
                                  channels_are_time=params["swap_channels_and_time"])
        parse_voxel_size(params["voxel_size"])
        *_, notes = plan_corrections(
            shape_tczyx=(n_t, n_c, n_z, n_y, n_x), axis_order=params["axis_order"],
            correct_xy=params["correct_xy"], correct_z=params["correct_z"],
            rot_planes=planes if params["correct_rotation"] else [],
            min_axial_planes=params["min_axial_planes"], voxel_known=True,
            normalize_channels=params["normalize_channels"], n_refs=len(refs),
            channels_are_time=params["swap_channels_and_time"])
        return params, notes

    def _update_hint(self, *_):
        """Show in the status line what is wrong or will be skipped, before running."""
        if getattr(self, "_worker", None) is not None:
            return
        if self.image_layer.value is None:
            self.status_label.value = "Ready: select an image layer"
            return
        try:
            _, notes = self._check()
        except Exception as exc:  # noqa: BLE001
            self.status_label.value = f"Cannot run: {exc}"
            self.status_label.tooltip = str(exc)
            return
        if notes:
            self.status_label.value = f"Note: {notes[0]}"
            self.status_label.tooltip = "\n\n".join(notes)
        else:
            self.status_label.value = "Ready"
            self.status_label.tooltip = ""

    # ---- run -------------------------------------------------------------------

    def _params(self):
        planes = tuple(p for p, w in (("xy", self.rotate_xy), ("zx", self.rotate_zx),
                                      ("zy", self.rotate_zy)) if w.value)
        return {
            "axis_order": str(self.axes.value).upper().strip(),
            "ref_channel": self.ref_channel.value,
            "output_dir": self.output_path.value,
            "output_name": f"{_safe_name(self.image_layer.value.name)}_registered",
            "correct_xy": self.correct_xy.value,
            "correct_z": self.correct_z.value,
            "correct_rotation": bool(self.correct_rotation.value),
            "rotation_planes": planes,
            "crop_output": self.crop_output.value,
            "projection_type": self.projection_type.value.lower(),
            "reference_mode": self.reference_mode.value.lower().replace(" ", "_"),
            "normalize_channels": self.normalize_channels.value,
            "voxel_size": self.voxel_size.value,
            "device": self.device.value,
            "memory_mode": self.memory_mode.value,
            "max_rotation_deg": float(self.max_rotation.value),
            "min_axial_planes": int(self.min_axial_planes.value),
            "export_data": self.export_data.value,
            "export_tiff": self.export_tiff.value,
            "swap_channels_and_time": self.multichannel_mode.value,
        }

    def _on_run_clicked(self):
        try:
            params, _ = self._check()
        except Exception as exc:  # noqa: BLE001
            self._report_error(exc)
            return
        layer = self.image_layer.value

        self.run_btn.enabled = False
        self.status_label.value = "Starting registration..."
        self.progress_bar.value = 0
        self.start_time = time.time()
        self._layer_name = layer.name
        self._layer_scale = tuple(layer.scale)
        self._warnings = []

        worker = _registration_worker(_layer_array(layer), params)
        worker.yielded.connect(self._on_progress)
        worker.returned.connect(self._on_complete)
        worker.errored.connect(self._on_error)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        worker.start()

    def _on_progress(self, event):
        step, total, message = event
        if message.startswith("Warning: "):
            text = message[len("Warning: "):]
            self._warnings.append(text)
            print(f"[fast4dreg] Warning: {text}")
            show_warning(f"Fast4DReg: {text}")
            return
        frac = step / total if total else 0.0
        self.progress_bar.value = int(frac * 100)
        elapsed = time.time() - self.start_time
        if 0.02 < frac < 1.0:
            eta = elapsed / frac * (1.0 - frac)
            self.status_label.value = f"{message} [ETA: {_fmt_duration(eta)}]"
        else:
            self.status_label.value = message

    def _on_complete(self, result):
        self.progress_bar.value = 100
        total = _fmt_duration(time.time() - self.start_time)
        notes = result.get("notes") or []
        if notes:
            self.status_label.value = (
                f"Done ({total}) with {len(notes)} warning(s): hover for details")
            self.status_label.tooltip = "\n\n".join(notes)
        else:
            self.status_label.value = f"Registration complete ({total})"
            self.status_label.tooltip = ""
        tiff = (result.get("files") or {}).get("tiff")
        show_info(f"Fast4DReg: registered image written to {result['output_path']}"
                  + (f" and {tiff}" if tiff else ""))
        if self.viewer is not None:
            self.viewer.add_image(
                result["registered_image"], name=f"{self._layer_name}_registered",
                scale=self._layer_scale)

    def _on_error(self, error):
        self.progress_bar.value = 0
        self._report_error(error)

    def _on_finished(self):
        self.run_btn.enabled = True
        self._worker = None

    def _report_error(self, error):
        if isinstance(error, (ValueError, FileNotFoundError)):
            text = str(error)               # user-facing message from validation
        elif isinstance(error, MemoryError):
            text = ("Out of memory. Close other programs, choose a smaller dataset, or "
                    "run with fewer workers (API: num_workers=...).")
        else:
            text = (f"Unexpected error ({type(error).__name__}: {error}). See the "
                    "console for details and report it on GitHub with the traceback.")
        self.status_label.value = f"Error: {text}"
        self.status_label.tooltip = text
        print(f"[fast4dreg] Registration failed: {error!r}")
        show_error(f"Fast4DReg: {text}")


def Fast4DReg_widget(napari_viewer=None):
    """Factory for the napari widget."""
    if napari_viewer is None:
        import napari

        napari_viewer = napari.current_viewer()
    return Fast4DRegWidget(napari_viewer)
