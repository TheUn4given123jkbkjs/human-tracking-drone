"""Facade tương thích ngược cho `src.views.debug_view`."""

from src.views.debug_view import (
    BBoxTelemetryStore,
    DebugRequestHandler,
    WEB_DIR,
    create_debug_server,
    main,
    open_debug_window,
    start_debug_dashboard_background,
)

__all__ = [
    "BBoxTelemetryStore",
    "DebugRequestHandler",
    "WEB_DIR",
    "create_debug_server",
    "open_debug_window",
    "start_debug_dashboard_background",
    "main",
]

if __name__ == "__main__":
    main()
