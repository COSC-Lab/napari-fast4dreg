
import napari

from napari_fast4dreg._widget import Fast4DReg_widget


def test_Fast4DReg_widget():
    """Test that the Fast4DReg widget can be instantiated."""
    # Create viewer (required for napari widgets)
    viewer = napari.Viewer()

    # Create widget
    widget = Fast4DReg_widget()

    # Check that widget has expected attributes
    assert hasattr(widget, 'image_layer')
    assert hasattr(widget, 'axes')
    assert hasattr(widget, 'ref_channel')
    assert hasattr(widget, 'normalize_channels')
    assert hasattr(widget, 'projection_type')
    assert hasattr(widget, 'reference_mode')
    assert hasattr(widget, 'output_path')
    assert hasattr(widget, 'multichannel_mode')
    assert hasattr(widget, 'correct_xy')
    assert hasattr(widget, 'correct_z')
    assert hasattr(widget, 'correct_rotation')
    assert hasattr(widget, 'crop_output')
    assert hasattr(widget, 'export_data')
    assert hasattr(widget, 'export_tiff') and widget.export_tiff.value is False
    assert hasattr(widget, 'progress_bar')
    assert hasattr(widget, 'run_btn')
    assert hasattr(widget, 'device')
    assert hasattr(widget, 'voxel_size')
    assert widget.device.value == "auto"

    # Check default values
    assert widget.correct_xy.value == True
    assert widget.correct_z.value == True
    assert widget.correct_rotation.value == False  # off by default since 0.3
    assert widget.crop_output.value == False  # Updated default
    assert widget.projection_type.value == "Average"
    assert widget.reference_mode.value == "Relative"

    # Close viewer
    viewer.close()


def test_widget_explains_problems_before_running(tmp_path):
    """The status line says why a setting will not work, without running."""
    import numpy as np

    viewer = napari.Viewer(show=False)
    widget = Fast4DReg_widget(viewer)
    viewer.window.add_dock_widget(widget)
    layer = viewer.add_image(np.zeros((4, 32, 32), np.uint8), name="tyx")
    widget.reset_choices()
    widget.image_layer.value = layer
    widget.output_path.value = str(tmp_path)

    # Z correction on data without a Z axis -> explained, not silent
    widget.axes.value = "TYX"
    widget.correct_z.value = True
    assert "no Z axis" in widget.status_label.value

    # Axis order that does not match the data
    widget.axes.value = "TZYX"
    assert widget.status_label.value.startswith("Cannot run:")
    assert "3 dimensions" in widget.status_label.value

    # Rotation switched on without any plane -> error instead of silently off
    widget.axes.value = "TYX"
    widget.correct_rotation.value = True
    for w in (widget.rotate_xy, widget.rotate_zx, widget.rotate_zy):
        w.value = False
    assert "no rotation plane is selected" in widget.status_label.value
    widget._on_run_clicked()
    assert widget.status_label.value.startswith("Error:")
    assert widget.run_btn.enabled

    viewer.close()
