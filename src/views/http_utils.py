"""
Tầng View — Tiện ích HTTP Bảo mật, Router Tệp Tĩnh chống Path-Traversal & Khởi chạy Cửa sổ Edge App.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, Optional
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener
import webbrowser

DIRECT_OPENER = build_opener(ProxyHandler({}))

STATIC_MIME_TYPES: Dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


class JsonHTTPRequestHandler(BaseHTTPRequestHandler):
    """Lớp cơ sở HTTP Handler cho Web GCS & Debug Monitor (chặn Host/Origin lạ, giới hạn body 64KB)."""

    timeout = 5.0
    csp_policy = "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
    extra_headers: Dict[str, str] = {}

    def _send_security_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for hdr, val in self.extra_headers.items():
            self.send_header(hdr, val)
        self.send_header("Content-Security-Policy", self.csp_policy)

    def reply(self, code: int, content: bytes = b"", mime: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self._send_security_headers()
        self.end_headers()
        if content:
            self.wfile.write(content)

    def reply_json(self, code: int, payload: Dict[str, Any]) -> None:
        self.reply(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _read_json_body(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except (ValueError, TypeError):
            return {}
        if length <= 0 or length > 65536:
            return {}
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def check_host(self) -> bool:
        if self.headers.get("Host") != getattr(self.server, "host", None):
            self.reply(403)
            return False
        return True

    def _drain_small_body(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if 0 < length <= 65536:
                self.rfile.read(length)
        except Exception:
            pass

    def check_origin(self) -> bool:
        if (
            self.headers.get("Host") != getattr(self.server, "host", None)
            or self.headers.get("Origin") != getattr(self.server, "url", None)
        ):
            self._drain_small_body()
            self.reply(403)
            return False
        return True

    def log_message(self, _format: str, *_arguments: Any) -> None:
        pass


def serve_static_asset(
    handler: JsonHTTPRequestHandler,
    web_dir: Path,
    req_path: str,
    default_file: str = "index.html",
) -> bool:
    """Phục vụ an toàn các tệp tĩnh trong `web/` (chặn tuyệt đối path traversal `..`)."""
    rel = default_file if req_path in ("", "/") else req_path.lstrip("/")
    if not rel or "\\" in rel or ".." in Path(rel).parts:
        handler.reply(404)
        return False
    root_resolved = web_dir.resolve()
    try:
        candidate = (root_resolved / rel).resolve()
    except OSError:
        handler.reply(404)
        return False
    if root_resolved not in candidate.parents or not candidate.is_file():
        handler.reply(404)
        return False
    mime = STATIC_MIME_TYPES.get(candidate.suffix.lower())
    if mime is None:
        handler.reply(404)
        return False
    handler.reply(200, candidate.read_bytes(), mime)
    return True


def open_edge_app_window(url: str, window_size: Optional[str] = None) -> None:
    """Mở URL dưới dạng Desktop App bằng Microsoft Edge `--app` (fallback trình duyệt mặc định)."""
    for folder in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if folder:
            edge = Path(folder) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if edge.is_file():
                cmd = [str(edge), f"--app={url}"]
                if window_size:
                    cmd.append(f"--window-size={window_size}")
                subprocess.Popen(cmd)
                return
    webbrowser.open(url)


def probe_running_app(url: str, expected_app: str) -> bool:
    """Kiểm tra nhanh xem cổng cục bộ đã có đúng instance ứng dụng đang chạy hay chưa."""
    try:
        with DIRECT_OPENER.open(url.rstrip("/") + "/api/identity", timeout=1) as resp:
            return json.load(resp).get("app") == expected_app
    except (URLError, ValueError, OSError):
        return False


def configure_runtime_logging(runtime_dir: Path) -> None:
    """Khởi tạo `RotatingFileHandler` giới hạn dung lượng log cho phiên chạy dài 8h+."""
    runtime_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        handlers=[
            RotatingFileHandler(
                runtime_dir / "dashboard.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
            )
        ],
        level=logging.WARNING,
    )
