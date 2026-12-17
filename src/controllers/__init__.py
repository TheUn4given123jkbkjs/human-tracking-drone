"""
Tầng Controller (100% Web-Agnostic Business Workflow).
Mọi thành phần tại đây chạy hoàn toàn độc lập không cần Web UI, HTTP Server hay Matplotlib.
"""

from src.controllers.cli_controller import UAVTrackingPipeline
from src.controllers.session_controller import GCSSessionController
from src.controllers.tracking_workflow import (
    TrackingStepResult,
    TrackingWorkflow,
    WorkflowConfig,
    list_sample_videos,
)

GCSPipelineWorker = GCSSessionController

__all__ = [
    "WorkflowConfig",
    "TrackingStepResult",
    "TrackingWorkflow",
    "GCSSessionController",
    "GCSPipelineWorker",
    "UAVTrackingPipeline",
    "list_sample_videos",
]
