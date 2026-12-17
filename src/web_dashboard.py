"""Facade tương thích ngược cho `src.views.web_view`."""

from src.controllers.tracking_workflow import list_sample_videos
from src.models.stream.recorder import AsyncVideoRecorder as _AsyncVideoRecorder
from src.views.mjpeg_encoder import AsyncJpegEncoder as _AsyncJpegEncoder
from src.views.web_view import (
    GCSPipelineWorker,
    GCSRequestHandler,
    RUNTIME_DIR,
    WEB_DIR,
    _close_when_idle,
    create_dashboard_server,
    main,
    open_app_window,
)

__all__ = [
    "GCSPipelineWorker",
    "GCSRequestHandler",
    "RUNTIME_DIR",
    "WEB_DIR",
    "_AsyncJpegEncoder",
    "_AsyncVideoRecorder",
    "_close_when_idle",
    "create_dashboard_server",
    "list_sample_videos",
    "open_app_window",
    "main",
]

if __name__ == "__main__":
    main()
