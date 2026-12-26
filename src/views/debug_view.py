"""
Tầng View — HTTP Server & Cửa sổ Biểu đồ Thời Gian Thực (`DebugRequestHandler`, `create_debug_server`).
"""

from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlsplit

from src.config import DEFAULT_TELEMETRY_DIR, PROJECT_ROOT
from src.models.telemetry import BBoxTelemetryStore as _ModelBBoxTelemetryStore
from src.views.http_utils import (
    JsonHTTPRequestHandler,
    open_edge_app_window,
    probe_running_app,
    serve_static_asset,
)
from src.views.telemetry_charts import plot_bbox_flagging_chart

WEB_DIR = PROJECT_ROOT / "web"


class BBoxTelemetryStore(_ModelBBoxTelemetryStore):
    """Kho Telemetry BBox đã gắn sẵn bộ vẽ biểu đồ PNG 3 tầng của tầng View (`plot_bbox_flagging_chart`)."""

    def __init__(
        self,
        maxlen: int = 1200,
        png_renderer: Optional[Callable[..., Any]] = plot_bbox_flagging_chart,
    ):
        super().__init__(maxlen=maxlen, png_renderer=png_renderer)


class DebugRequestHandler(JsonHTTPRequestHandler):
    """HTTP Handler độc lập cho Debug Dashboard (`http://127.0.0.1:8767`)."""

    def do_GET(self) -> None:
        if not self.check_host():
            return
        path = self.path.split("?", 1)[0]
        store: BBoxTelemetryStore = self.server.store  # type: ignore[attr-defined]

        if path == "/api/identity":
            self.reply_json(200, {"app": "debug-dashboard", "version": "1.2"})
        elif path == "/api/pulse":
            self.server.last_client = time.monotonic()  # type: ignore[attr-defined]
            self.reply(204)
        elif path == "/api/telemetry":
            qs = parse_qs(urlsplit(self.path).query)
            try:
                lim = int(qs.get("limit", ["300"])[0]) if "limit" in qs else 300
                ev_lim = int(qs.get("event_limit", ["200"])[0]) if "event_limit" in qs else 200
            except (ValueError, TypeError):
                self.reply_json(400, {"error": "invalid_query_params"})
                return
            ev_flt = qs.get("event_filter", ["ALL"])[0] if "event_filter" in qs else "ALL"
            self.reply_json(200, store.get_snapshot(limit=lim, event_limit=ev_lim, event_filter=ev_flt))
        else:
            serve_static_asset(self, WEB_DIR, path, default_file="telemetry.html")

    def do_POST(self) -> None:
        if not self.check_origin():
            return
        body = self._read_json_body()
        path = self.path.split("?", 1)[0]
        store: BBoxTelemetryStore = self.server.store  # type: ignore[attr-defined]

        if path == "/api/telemetry/clear":
            self.reply_json(200, store.clear())
        elif path == "/api/telemetry/export":
            self.reply_json(200, store.export(save_png=bool(body.get("save_png", True))))
        else:
            self.reply(404)


def open_debug_window(url: str) -> None:
    """Mở cửa sổ Debug BBOX Monitor độc lập bằng Edge `--app`."""
    open_edge_app_window(url, window_size="1120,760")


def create_debug_server(store: Optional[BBoxTelemetryStore] = None, port: int = 8767) -> ThreadingHTTPServer:
    """Khởi tạo server Debug Dashboard độc lập (hỗ trợ `port=0` cho unit test)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), DebugRequestHandler)
    actual_port = server.server_address[1]
    server.host = f"127.0.0.1:{actual_port}"  # type: ignore[attr-defined]
    server.url = f"http://{server.host}"  # type: ignore[attr-defined]
    server.store = store if store is not None else BBoxTelemetryStore()  # type: ignore[attr-defined]
    server.last_client = time.monotonic()  # type: ignore[attr-defined]
    return server


def start_debug_dashboard_background(
    store: BBoxTelemetryStore, port: int = 8767, open_browser: bool = True
) -> Optional[ThreadingHTTPServer]:
    """Khởi chạy Debug Dashboard trên luồng nền song song với Web GCS chính."""
    (PROJECT_ROOT / DEFAULT_TELEMETRY_DIR).mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{port}"
    try:
        server = create_debug_server(store=store, port=port)
    except OSError:
        if probe_running_app(url, "debug-dashboard") and open_browser:
            open_debug_window(url)
        return None

    threading.Thread(target=server.serve_forever, daemon=True).start()
    if open_browser:
        threading.Timer(0.55, open_debug_window, args=(server.url,)).start()  # type: ignore[attr-defined]
    return server


def main() -> None:
    cli = argparse.ArgumentParser(description="Debug Dashboard — Real-Time BBOX Flagging Monitor")
    cli.add_argument("--port", type=int, default=8767, help="Cổng Debug Dashboard (mặc định: 8767)")
    cli.add_argument("--no-browser", action="store_true", help="Không tự mở cửa sổ")
    args = cli.parse_args()

    (PROJECT_ROOT / DEFAULT_TELEMETRY_DIR).mkdir(parents=True, exist_ok=True)
    server = create_debug_server(port=args.port)
    if not args.no_browser:
        threading.Timer(0.25, open_debug_window, args=(server.url,)).start()  # type: ignore[attr-defined]
    print(f"[*] Debug BBOX Dashboard đang chạy tại: {server.url}", flush=True)  # type: ignore[attr-defined]
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
