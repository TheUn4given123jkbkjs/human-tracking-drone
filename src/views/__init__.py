"""
Tầng View (Presentation Adapters — OpenCV Overlays, MJPEG Encoder, HTTP Servers, Matplotlib Charts).
"""

from src.views.debug_view import (
    BBoxTelemetryStore,
    DebugRequestHandler,
    create_debug_server,
    open_debug_window,
    start_debug_dashboard_background,
)
from src.views.http_utils import (
    DIRECT_OPENER,
    JsonHTTPRequestHandler,
    configure_runtime_logging,
    open_edge_app_window,
    probe_running_app,
    serve_static_asset,
)
from src.views.mjpeg_encoder import AsyncJpegEncoder
from src.views.overlay_view import (
    HoldBannerRenderer,
    LiveOpenCVPreview,
    OverlayFrameRenderer,
    TrackingVisualizer,
)
from src.views.telemetry_charts import compute_rms_accel, plot_bbox_flagging_chart
from src.views.web_view import (
    GCSPipelineWorker,
    GCSRequestHandler,
    RUNTIME_DIR,
    WEB_DIR,
    _close_when_idle,
    create_dashboard_server,
    open_app_window,
)

__all__ = [
    "TrackingVisualizer",
    "OverlayFrameRenderer",
    "HoldBannerRenderer",
    "LiveOpenCVPreview",
    "AsyncJpegEncoder",
    "DIRECT_OPENER",
    "JsonHTTPRequestHandler",
    "serve_static_asset",
    "open_edge_app_window",
    "probe_running_app",
    "configure_runtime_logging",
    "compute_rms_accel",
    "plot_bbox_flagging_chart",
    "BBoxTelemetryStore",
    "DebugRequestHandler",
    "create_debug_server",
    "open_debug_window",
    "start_debug_dashboard_background",
    "GCSPipelineWorker",
    "GCSRequestHandler",
    "RUNTIME_DIR",
    "WEB_DIR",
    "_close_when_idle",
    "create_dashboard_server",
    "open_app_window",
]
