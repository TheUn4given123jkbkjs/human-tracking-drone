"""
Gói hạt nhân UAV Human Tracking (Kiến trúc MVC 3 tầng: models / controllers / views).
Sử dụng PEP 562 lazy `__getattr__` để không nạp cưỡng bức PyTorch / Ultralytics / PyAV
khi người dùng chỉ import các module nhẹ (config, geometry, c2, http).
"""

from importlib import import_module
from typing import Any

_LAZY_EXPORTS = {
    "TRACKER_REGISTRY": ("src.config", "TRACKER_REGISTRY"),
    "DEFAULT_MODEL": ("src.config", "DEFAULT_MODEL"),
    "MODELS_DIR": ("src.config", "MODELS_DIR"),
    "TrackingMetrics": ("src.models.telemetry", "TrackingMetrics"),
    "UAVDetector": ("src.models.detector", "UAVDetector"),
    "AppearanceFeatureExtractor": ("src.models.reid.features", "AppearanceFeatureExtractor"),
    "TrackMemory": ("src.models.reid.prototype_gallery", "TrackMemory"),
    "AppearanceMemoryBank": ("src.models.reid.memory_bank", "AppearanceMemoryBank"),
    "UAVTracker": ("src.models.tracker", "UAVTracker"),
    "TrackingVisualizer": ("src.views.overlay_view", "TrackingVisualizer"),
    "UAVTrackingPipeline": ("src.controllers.cli_controller", "UAVTrackingPipeline"),
    "WorkflowConfig": ("src.controllers.tracking_workflow", "WorkflowConfig"),
    "TrackingStepResult": ("src.controllers.tracking_workflow", "TrackingStepResult"),
    "TrackingWorkflow": ("src.controllers.tracking_workflow", "TrackingWorkflow"),
    "GCSSessionController": ("src.controllers.session_controller", "GCSSessionController"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'src' has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(import_module(mod_name), attr_name)
    globals()[name] = val
    return val
