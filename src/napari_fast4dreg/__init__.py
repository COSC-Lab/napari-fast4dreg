__version__ = "0.3.0"
__tag__ = "v0.3.0"

from ._device import get_device, list_devices, set_device
from ._fast4Dreg_functions import get_gpu_info, set_gpu_acceleration
from ._validation import Fast4DRegWarning
from .api import (
    correct_drift,
    correct_drift_from_file,
    fast4dreg,
    register,
    register_image,
    register_image_from_file,
)

try:
    from ._widget import Fast4DReg_widget
except Exception:  # noqa: BLE001  # pragma: no cover - optional napari dependency
    def Fast4DReg_widget(*args, **kwargs):
        raise ImportError(
            "Fast4DReg_widget requires napari and Qt dependencies. "
            "Install with 'pip install napari-fast4dreg[napari]'."
        )

__all__ = (
    "Fast4DReg_widget",
    "correct_drift",
    "correct_drift_from_file",
    "register_image",
    "register_image_from_file",
    "fast4dreg",
    "register",
    "list_devices",
    "set_device",
    "get_device",
    "set_gpu_acceleration",
    "get_gpu_info",
    "Fast4DRegWarning",
)
