"""
Điểm khởi chạy chính cho Ứng dụng Web GCS Dashboard & Debug BBOX Monitor.
Gọi qua `./run` (PowerShell / Bash), `run.cmd` (CMD), hoặc `python launch_dashboard.py`.

Tách biệt rõ 2 cửa sổ & 2 thư mục kết quả trong `outputs/`:
  - Window 1 (Web GCS chính, `127.0.0.1:8766`): Video AI + Bản đồ + Drone C2 -> lưu video vào `outputs/videos/`
  - Window 2 (Debug Dashboard, `127.0.0.1:8767`): Biểu đồ BBox thời gian thực -> lưu PNG + JSON vào `outputs/telemetry/`
"""

import argparse
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    from src.config import DEFAULT_OUTPUT_DIR, DEFAULT_TELEMETRY_DIR
    from src.views.debug_view import BBoxTelemetryStore, open_debug_window, start_debug_dashboard_background
    from src.views.http_utils import configure_runtime_logging, probe_running_app
    from src.views.web_view import RUNTIME_DIR, _close_when_idle, create_dashboard_server, open_app_window

    cli = argparse.ArgumentParser(description="UAV Human Tracking — Unified Web GCS & Debug BBOX Monitor")
    cli.add_argument("--port", type=int, default=8766, help="Cổng Web GCS chính (mặc định: 8766)")
    cli.add_argument("--debug-port", type=int, default=8767, help="Cổng Debug BBOX Monitor (mặc định: 8767)")
    cli.add_argument("--no-browser", action="store_true", help="Không tự mở cửa sổ ứng dụng")
    cli.add_argument("--no-debug", action="store_true", help="Chỉ chạy Web GCS chính, không mở cửa sổ Debug biểu đồ")
    cli.add_argument("--no-idle-exit", action="store_true", help="Không tự thoát server khi đóng trình duyệt")
    args = cli.parse_args()

    configure_runtime_logging(RUNTIME_DIR)
    (ROOT / DEFAULT_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    (ROOT / DEFAULT_TELEMETRY_DIR).mkdir(parents=True, exist_ok=True)

    url = f"http://127.0.0.1:{args.port}"
    debug_url = f"http://127.0.0.1:{args.debug_port}"
    try:
        server = create_dashboard_server(args.port)
    except OSError as err:
        if not probe_running_app(url, "drone-dashboard"):
            raise RuntimeError(f"Cổng {args.port} đang được ứng dụng khác sử dụng.") from err
        if not args.no_browser:
            open_app_window(url)
            if not args.no_debug:
                open_debug_window(debug_url)
        return

    debug_server = None
    if not args.no_debug:
        telemetry_store = BBoxTelemetryStore()
        server.worker.attach_telemetry_sink(telemetry_store)  # type: ignore[attr-defined]
        debug_server = start_debug_dashboard_background(
            store=telemetry_store, port=args.debug_port, open_browser=not args.no_browser
        )

    if not args.no_browser:
        threading.Timer(0.25, open_app_window, args=(server.url,)).start()  # type: ignore[attr-defined]
        if not args.no_idle_exit:
            threading.Thread(target=_close_when_idle, args=(server,), daemon=True).start()

    print(f"[*] Web GCS chính đang chạy tại:        {server.url}", flush=True)  # type: ignore[attr-defined]
    if debug_server is not None:
        print(f"[*] Debug BBOX Monitor đang chạy tại:   {debug_server.url}", flush=True)  # type: ignore[attr-defined]
    print(f"[*] Thư mục lưu Video:                  {ROOT / DEFAULT_OUTPUT_DIR}", flush=True)
    print(f"[*] Thư mục lưu Biểu đồ Telemetry:      {ROOT / DEFAULT_TELEMETRY_DIR}", flush=True)
    print("    (Nhấn Ctrl+C để dừng)", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown_flag.set()  # type: ignore[attr-defined]
        server.worker.shutdown()  # type: ignore[attr-defined]
        server.server_close()
        if debug_server is not None:
            debug_server.shutdown()
            debug_server.server_close()


if __name__ == "__main__":
    main()
