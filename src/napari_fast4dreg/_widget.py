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
        super().__init__(labels=False)
        self.viewer = napari_viewer

        self.image_layer = create_widget(
            annotation=napari.layers.Image, label="Image Layer", name="image_layer")

        self.axes = create_widget(
            annotation=str, label="Axis Order", name="axes", value="CTZYX")
        self.axes.tooltip = "Axis order of the layer data, e.g. CTZYX, TZCYX (ImageJ), TZYX, ZYX"

        self.voxel_size = create_widget(
            annotation=str, label="Voxel size (z, y, x)", name="voxel_size", value="1, 1, 1")
        self.voxel_size.tooltip = (
            "Physical voxel size, filled from the layer scale. Needed for correct "
            "ZX/ZY rotation of anisotropic data; written to the OME-Zarr output.")

        self.ref_channel = create_widget(
            annotation=str, label="Reference Channel(s)", name="ref_channel", value="0")
        self.ref_channel.tooltip = "Channel(s) used to measure drift: 0, '0,1' or '0 1' (summed)"

        self.normalize_channels = create_widget(
            annotation=bool, label="Normalize Channels (for multi-channel ref)",
            name="normalize_channels", value=False)
        self.normalize_channels.tooltip = "Scale each reference channel to 0-1 before summing"

        self.projection_type = create_widget(
            annotation=str, label="Projection Type", name="projection_type",
            widget_type="ComboBox", options={"choices": ["Average", "Max", "Median", "Min"]})
        self.projection_type.value = "Average"
        self.projection_type.tooltip = "Projection used for drift estimation"

        self.reference_mode = create_widget(
            annotation=str, label="Reference Mode", name="reference_mode",
            widget_type="ComboBox", options={"choices": ["Relative", "First Frame"]})
        self.reference_mode.value = "Relative"
        self.reference_mode.tooltip = (
            "Relative: consecutive frames, accumulated. First Frame: every frame vs frame 0")

        self.output_path = create_widget(
            annotation=str, label="Output Directory", name="output_path",
            value=_DEFAULT_OUTPUT_PATH)
        self.output_path.tooltip = "Registered OME-Zarr, drift table (CSV), transforms (JSON) and plot"

        self.multichannel_mode = create_widget(
            annotation=bool, label="Multichannel Registration Mode",
            name="multichannel_mode", value=False)
        self.multichannel_mode.tooltip = (
            "Swap channels and time: register the channels to each other instead of "
            "the timepoints")

        self.correct_xy = create_widget(
            annotation=bool, label="XY Drift Correction", name="correct_xy", value=True)
        self.correct_z = create_widget(
            annotation=bool, label="Z Drift Correction", name="correct_z", value=True)

        self.correct_rotation = create_widget(
            annotation=bool, label="Rotation Correction", name="correct_rotation", value=False)
        self.correct_rotation.tooltip = (
            "Estimate and correct rotation in the planes ticked below. ZX/ZY are "
            "skipped for stacks with fewer z-planes than 'Min z-planes'.")
        self.rotate_xy = create_widget(
            annotation=bool, label="  rotate in XY", name="rotate_xy", value=True)
        self.rotate_zx = create_widget(
            annotation=bool, label="  rotate in ZX", name="rotate_zx", value=True)
        self.rotate_zy = create_widget(
            annotation=bool, label="  rotate in ZY", name="rotate_zy", value=True)
        self.max_rotation = create_widget(
            annotation=float, label="Max rotation per step (deg)", name="max_rotation",
            value=10.0, options={"min": 0.1, "max": 90.0, "step": 0.5})
        self.max_rotation.tooltip = "Larger angle estimates are rejected (set to 0) with a warning"
        self.min_axial_planes = create_widget(
            annotation=int, label="Min z-planes for ZX/ZY rotation",
            name="min_axial_planes", value=16, options={"min": 2, "max": 4096})

        self.crop_output = create_widget(
            annotation=bool, label="Crop Output", name="crop_output", value=False)
        self.crop_output.tooltip = "Crop to the region that contains data in every timepoint"
        self.export_data = create_widget(
            annotation=bool, label="Export CSV & Plots", name="export_data", value=True)

        self.device = create_widget(
            annotation=str, label="Compute device (GPU / CPU)", name="device",
            widget_type="ComboBox", options={"choices": self._device_choices()})
        self.device.value = "auto"
        self.device.tooltip = (
            "Where registration runs. Auto picks an NVIDIA/AMD GPU, then Apple / Intel "
            "GPU, then the CPU. Choose a specific GPU, or CPU to keep the GPU free.")
        self.device_info = Label(value="")
        self.refresh_devices_btn = PushButton(text="Refresh devices")
        self.memory_mode = create_widget(
            annotation=str, label="Memory use", name="memory_mode",
            widget_type="ComboBox", options={"choices": [
                ("Chunk-wise (fastest, low memory)", "chunked"),
                ("Whole volumes", "whole"),
                ("Auto: whole volumes if they fit", "auto")]})
        self.memory_mode.value = "chunked"
        self.memory_mode.tooltip = (
            "Chunk-wise processes tiles in parallel: fastest in benchmarks and works "
            "for stacks larger than RAM. Whole volumes process one volume per task. "
            "Auto uses whole volumes when they fit in the free memory, else chunk-wise.")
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
            self.status_label, self.progress_bar, self.run_btn,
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
        show_info(f"Fast4DReg: registered image written to {result['output_path']}")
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
