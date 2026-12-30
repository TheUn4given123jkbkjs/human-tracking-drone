"""
Tầng View — HTTP Server, MJPEG Stream & REST Adapter cho Web GCS Dashboard (`http://127.0.0.1:8766`).
"""

from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import threading
import time
from typing import Any, Dict
from urllib.parse import parse_qs, urlsplit

from src.config import (
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_REID_ARCH,
    PROJECT_ROOT,
    REID_WEIGHTS_REGISTRY,
)
from src.controllers.session_controller import GCSSessionController
from src.controllers.tracking_workflow import list_sample_videos
from src.models.c2 import connect_wifi_ssid, scan_drones_and_wifi
from src.models.detector import UAVDetector
from src.models.stream import probe_stream_url
from src.views.http_utils import (
    JsonHTTPRequestHandler,
    configure_runtime_logging,
    open_edge_app_window,
    probe_running_app,
    serve_static_asset,
)
from src.views.mjpeg_encoder import AsyncJpegEncoder
from src.views.overlay_view import HoldBannerRenderer, OverlayFrameRenderer

WEB_DIR = PROJECT_ROOT / "web"
RUNTIME_DIR = PROJECT_ROOT / "runtime"


class GCSPipelineWorker(GCSSessionController):
    """Bộ điều phối phiên Web GCS đã tiêm sẵn Overlay + HoldBanner + AsyncJpegEncoder của tầng View."""

    def __init__(self):
        super().__init__(
            frame_renderer_factory=lambda: OverlayFrameRenderer(show_trail=False),
            hold_renderer_factory=HoldBannerRenderer,
            jpeg_encoder_factory=lambda pub_fn: AsyncJpegEncoder(pub_fn, max_dim=1280, quality=82),
        )

    @staticmethod
    def _encode_jpeg(frame: Any, max_dim: int = 1280, quality: int = 82) -> bytes:
        return AsyncJpegEncoder.encode_frame(frame, max_dim=max_dim, quality=quality)


class GCSRequestHandler(JsonHTTPRequestHandler):
    """HTTP Request Handler phục vụ Web UI, REST API và luồng MJPEG real-time."""

    csp_policy = (
        "default-src 'self'; img-src 'self' blob: https://tile.openstreetmap.org https://tiles.maps.eox.at; "
        "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
    )
    extra_headers = {
        "Permissions-Policy": "geolocation=(self)",
        "Referrer-Policy": "strict-origin-when-cross-origin",
    }

    def _handle_mjpeg_stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self._send_security_headers()
        self.end_headers()
        worker: GCSPipelineWorker = self.server.worker  # type: ignore[attr-defined]
        worker.mjpeg_enter()
        last_seq = -1
        try:
            while not self.server.shutdown_flag.is_set():  # type: ignore[attr-defined]
                self.server.last_client = time.monotonic()  # type: ignore[attr-defined]
                seq, jpeg = worker.wait_next_frame(last_seq, timeout=1.0)
                if jpeg is None:
                    if worker.get_camera_status()["state"] in ("idle", "error", "dependencies"):
                        break
                    continue
                if seq == last_seq:
                    continue
                last_seq = seq
                header = (
                    b"--frame\r\nContent-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                )
                self.wfile.write(header)
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            worker.mjpeg_exit()

    def do_GET(self) -> None:
        if not self.check_host():
            return
        path = self.path.split("?", 1)[0]
        worker: GCSPipelineWorker = self.server.worker  # type: ignore[attr-defined]

        if path == "/api/identity":
            self.reply_json(200, {"app": "drone-dashboard", "version": "1.2-unified"})
        elif path == "/api/pulse":
            self.server.last_client = time.monotonic()  # type: ignore[attr-defined]
            self.reply(204)
        elif path == "/api/models":
            all_mdls = list(UAVDetector.list_models().keys())
            ui_mdls = [m for m in all_mdls if m != "yolo26n_coco"]
            if DEFAULT_MODEL in ui_mdls:
                ui_mdls.remove(DEFAULT_MODEL)
                ui_mdls.insert(0, DEFAULT_MODEL)
            self.reply_json(200, {
                "models": ui_mdls or all_mdls,
                "default": DEFAULT_MODEL,
                "reid_arches": list(REID_WEIGHTS_REGISTRY.keys()),
                "default_reid_arch": DEFAULT_REID_ARCH,
            })
        elif path == "/api/videos":
            self.reply_json(200, {"videos": list_sample_videos()})
        elif path == "/api/camera":
            self.server.last_client = time.monotonic()  # type: ignore[attr-defined]
            cam_st = worker.get_camera_status()
            cam_st["drone"] = worker.get_drone_status()
            self.reply_json(200, cam_st)
        elif path == "/api/frame":
            self.server.last_client = time.monotonic()  # type: ignore[attr-defined]
            photo = worker.get_latest_frame()
            self.reply(200, photo, "image/jpeg") if photo else self.reply(204)
        elif path == "/api/stream":
            self._handle_mjpeg_stream()
        elif path == "/api/drone/status":
            qs = parse_qs(urlsplit(self.path).query)
            if "lat" in qs and "lon" in qs:
                try:
                    worker.set_drone_home_anchor(float(qs["lat"][0]), float(qs["lon"][0]))
                except ValueError:
                    pass
            self.reply_json(200, worker.get_drone_status())
        else:
            serve_static_asset(self, WEB_DIR, path, default_file="index.html")

    def do_POST(self) -> None:
        if not self.check_origin():
            return
        body: Dict[str, Any] = self._read_json_body()
        self.server.last_client = time.monotonic()  # type: ignore[attr-defined]
        path = self.path.split("?", 1)[0]
        worker: GCSPipelineWorker = self.server.worker  # type: ignore[attr-defined]

        if path == "/api/camera/start":
            self.reply_json(200, worker.start_camera(body))
        elif path == "/api/camera/stop":
            worker.stop_camera()
            self.reply(204)
        elif path == "/api/drone/connect":
            try:
                port_val = int(body.get("port", 14555))
            except (ValueError, TypeError):
                self.reply_json(400, {"error": "invalid_port"})
                return
            self.reply_json(200, worker.connect_drone(
                mode=str(body.get("mode", "mock")),
                host=str(body.get("host", "192.168.4.1")),
                port=port_val,
            ))
        elif path == "/api/drone/disconnect":
            self.reply_json(200, worker.disconnect_drone())
        elif path == "/api/drone/ping":
            self.reply_json(200, worker.ping_drone())
        elif path == "/api/drone/scan":
            try:
                port = int(body.get("port", 14555))
                timeout_sec = min(3.0, max(0.3, float(body.get("timeout", 1.2))))
            except (ValueError, TypeError):
                self.reply_json(400, {"error": "invalid_scan_params"})
                return
            self.reply_json(
                200,
                scan_drones_and_wifi(port=port, timeout_sec=timeout_sec, include_wifi=bool(body.get("include_wifi", True))),
            )
        elif path == "/api/drone/wifi/connect":
            self.reply_json(200, connect_wifi_ssid(
                ssid=str(body.get("ssid", "")),
                password=body.get("password"),
                auth=body.get("auth"),
            ))
        elif path == "/api/target/click":
            self.reply_json(200, worker.lock_target_by_click(
                norm_x=body.get("norm_x"),
                norm_y=body.get("norm_y"),
                target_id=body.get("target_id"),
            ))
        elif path == "/api/target/unlock":
            self.reply_json(200, worker.unlock_target(reason=str(body.get("reason", "USER_UNLOCK"))))
        elif path == "/api/stream/probe":
            raw_to = body.get("timeout")
            try:
                timeout_sec = 1.5 if raw_to is None else float(raw_to)
            except (ValueError, TypeError):
                self.reply_json(400, {"error": "invalid_probe_params"})
                return
            self.reply_json(200, probe_stream_url(str(body.get("url", "")), timeout_sec=timeout_sec))
        else:
            self.reply(404)


def open_app_window(url: str) -> None:
    """Mở Web GCS chính dưới dạng Desktop App bằng Microsoft Edge `--app`."""
    open_edge_app_window(url)


def create_dashboard_server(port: int = 8766) -> ThreadingHTTPServer:
    """Khởi tạo đối tượng `ThreadingHTTPServer` (hỗ trợ `port=0` cho unit test)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), GCSRequestHandler)
    actual_port = server.server_address[1]
    server.host = f"127.0.0.1:{actual_port}"  # type: ignore[attr-defined]
    server.url = f"http://{server.host}"  # type: ignore[attr-defined]
    server.worker = GCSPipelineWorker()  # type: ignore[attr-defined]
    server.last_client = time.monotonic()  # type: ignore[attr-defined]
    server.shutdown_flag = threading.Event()  # type: ignore[attr-defined]
    return server


def _close_when_idle(server: ThreadingHTTPServer, idle_timeout_sec: float = 90.0) -> None:
    while not server.shutdown_flag.is_set():  # type: ignore[attr-defined]
        if server.worker.is_live_or_busy():  # type: ignore[attr-defined]
            server.last_client = time.monotonic()  # type: ignore[attr-defined]
        elif (time.monotonic() - server.last_client) >= idle_timeout_sec:  # type: ignore[attr-defined]
            break
        server.shutdown_flag.wait(10.0)  # type: ignore[attr-defined]
    if not server.shutdown_flag.is_set():  # type: ignore[attr-defined]
        server.shutdown_flag.set()  # type: ignore[attr-defined]
        server.shutdown()


def main() -> None:
    cli = argparse.ArgumentParser(description="UAV Human Tracking — Unified Web GCS Dashboard")
    cli.add_argument("--port", type=int, default=8766, help="Cổng HTTP cục bộ (mặc định: 8766)")
    cli.add_argument("--no-browser", action="store_true", help="Không tự mở cửa sổ ứng dụng trình duyệt")
    cli.add_argument("--no-idle-exit", action="store_true", help="Không tự thoát server khi trình duyệt đóng")
    args = cli.parse_args()

    configure_runtime_logging(RUNTIME_DIR)
    (PROJECT_ROOT / DEFAULT_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}"
    try:
        server = create_dashboard_server(args.port)
    except OSError as error:
        if not probe_running_app(url, "drone-dashboard"):
            raise RuntimeError(f"Cổng {args.port} đang được ứng dụng khác sử dụng.") from error
        if not args.no_browser:
            open_app_window(url)
        return

    if not args.no_browser:
        threading.Timer(0.25, open_app_window, args=(server.url,)).start()  # type: ignore[attr-defined]
        if not args.no_idle_exit:
            threading.Thread(target=_close_when_idle, args=(server,), daemon=True).start()

    print(f"[*] UAV GCS Dashboard đang chạy tại: {server.url}", flush=True)  # type: ignore[attr-defined]
    print(f"[*] Thư mục lưu Video:                {PROJECT_ROOT / DEFAULT_OUTPUT_DIR}", flush=True)
    print("    (Nhấn Ctrl+C để dừng server)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown_flag.set()  # type: ignore[attr-defined]
        server.worker.shutdown()  # type: ignore[attr-defined]
        server.server_close()


if __name__ == "__main__":
    main()
