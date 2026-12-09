"""
napari-fast4dreg widget: runs the shared registration pipeline in a worker
thread with a progress bar.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import napari.layers
from magicgui.widgets import Container, ProgressBar, PushButton, create_widget
from napari.qt.threading import thread_worker

from ._device import list_devices, resolve_device
from ._pipeline import run_registration

if TYPE_CHECKING:
    import napari

_DEFAULT_OUTPUT_PATH = str(Path.home() / "fast4dreg_output")


@thread_worker
def _registration_worker(image, params):
    result = yield from run_registration(image, **params)
    return result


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
            annotation=str, label="Compute device", name="device", widget_type="ComboBox",
            options={"choices": self._device_choices()})
        self.device.value = "auto"
        self.device.tooltip = (
            "Auto picks an NVIDIA/AMD GPU, then Apple MPS / Intel XPU, then CPU. "
            "Pick a specific GPU here.")
        self.refresh_devices_btn = PushButton(text="Refresh devices")
        self.refresh_devices_btn.changed.connect(self._refresh_devices)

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

        self.extend([
            self.image_layer, self.axes, self.voxel_size, self.ref_channel,
            self.normalize_channels, self.projection_type, self.reference_mode,
            self.output_path, self.multichannel_mode, self.correct_xy, self.correct_z,
            self.correct_rotation, self.rotate_xy, self.rotate_zx, self.rotate_zy,
            self.max_rotation, self.min_axial_planes, self.crop_output, self.export_data,
            self.device, self.refresh_devices_btn, self.status_label, self.progress_bar,
            self.run_btn,
        ])
        self._on_layer_changed()

    # ---- devices -------------------------------------------------------------

    @staticmethod
    def _device_choices():
        devices = list_devices()
        try:
            best = resolve_device("auto", devices)
            auto_label = f"Auto ({best.label})"
        except Exception:  # noqa: BLE001
            auto_label = "Auto"
        return [(auto_label, "auto")] + [(d.label, d.id) for d in devices]

    def _refresh_devices(self):
        current = self.device.value
        choices = self._device_choices()
        self.device.choices = choices
        values = [v for _, v in choices]
        self.device.value = current if current in values else "auto"
        self.status_label.value = f"Found {len(values) - 1} device(s)"

    # ---- layer metadata ------------------------------------------------------

    def _on_layer_changed(self, *_):
        layer = self.image_layer.value
        if layer is None:
            return
        axes = str(self.axes.value).upper().strip()
        scale = list(getattr(layer, "scale", []))
        if len(axes) != len(scale):
            return
        vox = [float(scale[axes.index(a)]) if a in axes else 1.0 for a in "ZYX"]
        self.voxel_size.value = ", ".join(f"{v:g}" for v in vox)

    # ---- run -------------------------------------------------------------------

    def _params(self):
        planes = tuple(p for p, w in (("xy", self.rotate_xy), ("zx", self.rotate_zx),
                                      ("zy", self.rotate_zy)) if w.value)
        return {
            "axis_order": str(self.axes.value).upper().strip(),
            "ref_channel": self.ref_channel.value,
            "output_dir": self.output_path.value,
            "output_name": f"{self.image_layer.value.name}_registered",
            "correct_xy": self.correct_xy.value,
            "correct_z": self.correct_z.value,
            "correct_rotation": self.correct_rotation.value and bool(planes),
            "rotation_planes": planes,
            "crop_output": self.crop_output.value,
            "projection_type": self.projection_type.value.lower(),
            "reference_mode": self.reference_mode.value.lower().replace(" ", "_"),
            "normalize_channels": self.normalize_channels.value,
            "voxel_size": self.voxel_size.value,
            "device": self.device.value,
            "max_rotation_deg": float(self.max_rotation.value),
            "min_axial_planes": int(self.min_axial_planes.value),
            "export_data": self.export_data.value,
            "swap_channels_and_time": self.multichannel_mode.value,
        }

    def _on_run_clicked(self):
        layer = self.image_layer.value
        if layer is None:
            self.status_label.value = "Error: no image layer selected"
            return
        try:
            params = self._params()
        except Exception as exc:  # noqa: BLE001
            self.status_label.value = f"Error: {exc}"
            return

        self.run_btn.enabled = False
        self.status_label.value = "Starting registration..."
        self.progress_bar.value = 0
        self.start_time = time.time()
        self._layer_name = layer.name
        self._layer_scale = tuple(layer.scale)

        worker = _registration_worker(layer.data, params)
        worker.yielded.connect(self._on_progress)
        worker.returned.connect(self._on_complete)
        worker.errored.connect(self._on_error)
        worker.start()
        self._worker = worker

    def _on_progress(self, event):
        step, total, message = event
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
        self.run_btn.enabled = True
        total = _fmt_duration(time.time() - self.start_time)
        notes = result.get("notes") or []
        suffix = f" | {len(notes)} warning(s), see console" if notes else ""
        self.status_label.value = f"Registration complete ({total}){suffix}"
        for n in notes:
            print(f"[fast4dreg] {n}")
        if self.viewer is not None:
            self.viewer.add_image(
                result["registered_image"], name=f"{self._layer_name}_registered",
                scale=self._layer_scale)

    def _on_error(self, error):
        self.status_label.value = f"Error: {error}"
        self.run_btn.enabled = True
        self.progress_bar.value = 0
        print(f"[fast4dreg] Registration failed: {error!r}")


def Fast4DReg_widget(napari_viewer=None):
    """Factory for the napari widget."""
    if napari_viewer is None:
        import napari

        napari_viewer = napari.current_viewer()
    return Fast4DRegWidget(napari_viewer)
