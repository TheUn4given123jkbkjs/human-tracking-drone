"""
Tầng Model — Bộ kiểm chứng nhanh (Pre-flight Probe) địa chỉ luồng video RTSP / HTTP / UDP.
Đảm bảo thời gian thực thi bị chặn cứng bởi T_max <= 2 * clamp(timeout_sec, 0.3, 3.0) <= 6.0 s.
"""

from __future__ import annotations

import socket
import time
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

ALLOWED_SCHEMES = frozenset({"rtsp", "rtsps", "http", "https", "udp"})
DEFAULT_PORTS: Dict[str, int] = {"rtsp": 554, "rtsps": 322, "http": 80, "https": 443}


def _make_probe_result(
    ok: bool,
    status: str,
    url: str,
    host: str = "",
    port: Optional[int] = None,
    latency_ms: Optional[float] = None,
    rtsp_status: str = "",
    message: str = "",
) -> Dict[str, Any]:
    return {
        "ok": ok,
        "status": status,
        "url": url,
        "host": host,
        "port": port,
        "latency_ms": latency_ms,
        "rtsp_status": rtsp_status,
        "message": message,
    }


def _probe_rtsp_options(sock: socket.socket, url: str, timeout_sec: float) -> str:
    """Gửi 1 lệnh RTSP OPTIONS tối giản (timeout <= tau, đọc tối đa 512 byte)."""
    sock.settimeout(timeout_sec)
    request = f"OPTIONS {url} RTSP/1.0\r\nCSeq: 1\r\n\r\n".encode("ascii", errors="ignore")
    try:
        sock.sendall(request)
        raw = sock.recv(512)
    except (socket.timeout, TimeoutError, OSError):
        return "tcp_open"
    lines = raw.decode("latin-1", errors="ignore").splitlines() if raw else []
    first_line = lines[0].strip() if lines else ""
    return first_line[:96] if first_line.upper().startswith("RTSP/") else "tcp_open"


def probe_stream_url(url: str, timeout_sec: float = 1.5) -> Dict[str, Any]:
    """Kiểm tra nhanh khả năng kết nối tới URL luồng video (RTSP/RTSPS/HTTP/HTTPS/UDP)."""
    raw_url = str(url or "").strip()
    try:
        tau = min(3.0, max(0.3, float(timeout_sec)))
    except (TypeError, ValueError):
        tau = 1.5

    if not raw_url or any(ch in raw_url for ch in ("\r", "\n")):
        return _make_probe_result(False, "invalid_url", raw_url, message="URL luồng video trống hoặc chứa ký tự không hợp lệ.")

    parsed = urlsplit(raw_url)
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        return _make_probe_result(
            False, "invalid_url", raw_url,
            message=f"Giao thức '{scheme or 'none'}' không được hỗ trợ (chỉ nhận rtsp/rtsps/http/https/udp).",
        )

    host = (parsed.hostname or "").strip()
    try:
        port = parsed.port
    except ValueError:
        return _make_probe_result(False, "invalid_url", raw_url, host=host, message="Cổng kết nối trong URL không hợp lệ.")

    if port is None:
        port = DEFAULT_PORTS.get(scheme)
    if port is None or not (1 <= port <= 65535):
        return _make_probe_result(False, "invalid_url", raw_url, host=host, message="URL thiếu cổng hoặc cổng ngoài miền [1, 65535].")
    if any(ch.isspace() for ch in host) or (not host and not (scheme == "udp" and "@" in parsed.netloc)):
        return _make_probe_result(False, "invalid_url", raw_url, host=host, port=port, message="Địa chỉ host trong URL không hợp lệ.")

    if scheme == "udp":
        return _make_probe_result(
            False, "udp_unverified", raw_url, host=host, port=port,
            message="Giao thức UDP không bắt tay TCP — không thể kiểm chứng trước trạng thái luồng.",
        )

    t0 = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=tau) as sock:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rtsp_status = _probe_rtsp_options(sock, raw_url, tau) if scheme == "rtsp" else ""
            detail = f" ({rtsp_status})" if rtsp_status else ""
            return _make_probe_result(
                True, "ok", raw_url, host=host, port=port, latency_ms=latency_ms, rtsp_status=rtsp_status,
                message=f"Kết nối TCP tới {host}:{port} thành công trong {latency_ms} ms{detail}.",
            )
    except socket.gaierror:
        return _make_probe_result(False, "dns_error", raw_url, host=host, port=port, message=f"Không thể phân giải tên miền '{host}'.")
    except (socket.timeout, TimeoutError):
        return _make_probe_result(False, "timeout", raw_url, host=host, port=port, message=f"Hết thời gian chờ ({tau:.1f}s) khi nối tới {host}:{port}.")
    except OSError as exc:
        return _make_probe_result(False, "port_closed", raw_url, host=host, port=port, message=f"Cổng {host}:{port} đóng hoặc bị từ chối ({exc.strerror or exc}).")
