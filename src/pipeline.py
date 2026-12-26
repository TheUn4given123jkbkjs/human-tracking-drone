"""Facade tương thích ngược cho `src.controllers.cli_controller` & `src.models.stream.recorder`."""

from typing import Any, Callable, Optional

from src.controllers.cli_controller import UAVTrackingPipeline as _ControllerUAVTrackingPipeline
from src.models.detector import UAVDetector
from src.models.stream.recorder import H264VideoWriter
from src.models.tracker import UAVTracker
from src.views.overlay_view import LiveOpenCVPreview, TrackingVisualizer


class UAVTrackingPipeline(_ControllerUAVTrackingPipeline):
    """Bản nối tương thích ngược tự gắn `TrackingVisualizer` & `LiveOpenCVPreview` mặc định."""

    def __init__(
        self,
        detector: UAVDetector,
        tracker: UAVTracker,
        visualizer: Optional[Any] = None,
        frame_step: int = 1,
        preview_factory: Optional[Callable[[], Any]] = None,
    ):
        super().__init__(
            detector=detector,
            tracker=tracker,
            visualizer=visualizer if visualizer is not None else TrackingVisualizer(),
            frame_step=frame_step,
            preview_factory=preview_factory if preview_factory is not None else LiveOpenCVPreview,
        )


__all__ = ["H264VideoWriter", "UAVTrackingPipeline"]
