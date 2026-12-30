"""Kiểm thử vòng kín Pha 5 (WP69–WP72): Pi 5 Agent <-> UDP C2 (TARGET_OFFSET), Stream Probe & Bundle LF."""

from __future__ import annotations

import ast
import http.client
import importlib.util
import json
from pathlib import Path
import socket
import threading
import time

import yaml

from src.config import PROJECT_ROOT
from src.models.c2 import UDPJsonDroneLink, discover_udp_drones
from src.models.stream import probe_stream_url
from src.views.web_view import create_dashboard_server


def _load_pi5_agent_module():
    agent_path = PROJECT_ROOT / "scripts" / "pi5" / "pi5_uav_agent.py"
    spec = importlib.util.spec_from_file_location("pi5_uav_agent", agent_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _start_mock_rtsp_server() -> tuple[socket.socket, int, threading.Event, threading.Thread]:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    srv.settimeout(0.2)
    port = srv.getsockname()[1]
    stop_ev = threading.Event()

    def _serve() -> None:
        while not stop_ev.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(0.5)
                try:
                    data = conn.recv(512)
                    if b"OPTIONS" in data:
                        conn.sendall(b"RTSP/1.0 200 OK\r\nCSeq: 1\r\nPublic: OPTIONS, DESCRIBE\r\n\r\n")
                except OSError:
                    pass

    th = threading.Thread(target=_serve, daemon=True)
    th.start()
    return srv, port, stop_ev, th


def test_pi5_agent_and_udp_closed_loop_with_rate_limit_and_bibo_clamp() -> None:
    """Chứng thực vòng kín DISCOVER/PING/LOCK/TARGET_OFFSET/UNLOCK và cận trên rate-limit <= 20 Hz."""
    mod = _load_pi5_agent_module()
    agent = mod.Pi5UAVAgent(host="127.0.0.1", port=0, name="Pi5-UAV-Test", role="drone")
    agent.start()
    link = UDPJsonDroneLink(host="127.0.0.1", port=agent.local_port, offset_send_hz=20.0)
    try:
        found = discover_udp_drones(port=agent.local_port, timeout_sec=0.6, targets=["127.0.0.1"])
        assert any(d["name"] == "Pi5-UAV-Test" and d["port"] == agent.local_port for d in found)

        conn_res = link.connect()
        assert conn_res["connected"] is True

        # Từ chối ID âm -> bảo toàn bất biến FSM (SEARCH_ALL_IDS <=> locked_target_id is None)
        bad_ack = link.send_lock_target(-3, timeout_sec=0.8, retries=0)
        assert bad_ack.status == "ACK_REJECTED"
        st0 = agent.get_state()
        assert st0["fsm_state"] == "SEARCH_ALL_IDS" and st0["locked_target_id"] is None

        # Khóa ID hợp lệ -> TARGET_LOCKED
        ok_ack = link.send_lock_target(7, timeout_sec=0.8, retries=1)
        assert ok_ack.status == "ACK_OK" and ok_ack.locked_target_id == 7
        st1 = agent.get_state()
        assert st1["fsm_state"] == "TARGET_LOCKED" and st1["locked_target_id"] == 7

        # Kiểm chứng cận trên rate-limit N(Δ) <= floor(20*Δ) + 1 và kẹp biên BIBO [-1, 1]
        t0 = time.monotonic()
        for idx in range(50):
            link.update_fsm([7], idx, locked_bbox=(900, -100, 1100, -20), frame_shape=(480, 640))
            time.sleep(0.003)
        elapsed = time.monotonic() - t0
        time.sleep(0.05)

        st2 = agent.get_state()
        rx_cnt = st2["offset_rx_count"]
        max_allowed = int(20.0 * elapsed) + 2
        assert 1 <= rx_cnt <= max_allowed
        assert st2["last_offset"] is not None
        assert st2["last_offset"]["dx"] == 1.0 and st2["last_offset"]["dy"] == -1.0

        # Hủy khóa -> SEARCH_ALL_IDS
        un_ack = link.send_unlock_target(timeout_sec=0.8, retries=1)
        assert un_ack.status == "ACK_OK"
        st3 = agent.get_state()
        assert st3["fsm_state"] == "SEARCH_ALL_IDS" and st3["locked_target_id"] is None
    finally:
        link.disconnect()
        agent.stop()


def test_stream_probe_model_and_web_api_endpoints() -> None:
    """Kiểm chứng probe_stream_url (6 trạng thái phân hoạch) và HTTP POST /api/stream/probe."""
    assert probe_stream_url("ftp://127.0.0.1:21/live")["status"] == "invalid_url"
    assert probe_stream_url("rtsp://127.0.0.1:8554/live\r\nEvil: 1")["status"] == "invalid_url"
    assert probe_stream_url("udp://127.0.0.1:5000")["status"] == "udp_unverified"

    tmp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tmp.bind(("127.0.0.1", 0))
    closed_port = tmp.getsockname()[1]
    tmp.close()

    closed_res = probe_stream_url(f"rtsp://127.0.0.1:{closed_port}/live", timeout_sec=0.5)
    assert closed_res["ok"] is False and closed_res["status"] in ("port_closed", "timeout")

    srv, rtsp_port, stop_ev, th = _start_mock_rtsp_server()
    dashboard = create_dashboard_server(port=0)
    web_port = dashboard.server_address[1]
    web_th = threading.Thread(target=dashboard.serve_forever, daemon=True)
    web_th.start()
    try:
        ok_res = probe_stream_url(f"rtsp://127.0.0.1:{rtsp_port}/live", timeout_sec=1.0)
        assert ok_res["ok"] is True and ok_res["status"] == "ok"
        assert ok_res["rtsp_status"] == "RTSP/1.0 200 OK"

        conn = http.client.HTTPConnection("127.0.0.1", web_port, timeout=3.0)
        headers = {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{web_port}"}
        conn.request("POST", "/api/stream/probe", json.dumps({"url": f"rtsp://127.0.0.1:{rtsp_port}/live"}), headers)
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200 and body["ok"] is True and body["status"] == "ok"

        conn.request("POST", "/api/stream/probe", json.dumps({"url": f"rtsp://127.0.0.1:{closed_port}/live", "timeout": 0.5}), headers)
        resp2 = conn.getresponse()
        body2 = json.loads(resp2.read().decode("utf-8"))
        assert resp2.status == 200 and body2["ok"] is False and body2["status"] in ("port_closed", "timeout")
        conn.close()
    finally:
        stop_ev.set()
        srv.close()
        th.join(timeout=1.0)
        dashboard.shutdown()
        dashboard.server_close()
        web_th.join(timeout=2.0)


def test_pi5_deployment_bundle_lf_yaml_and_sloc_limits() -> None:
    """Đảm bảo gói scripts/pi5/ dùng thuần LF (0 byte CR), YAML hợp lệ và đạt trần SLOC/hàm."""
    pi5_dir = PROJECT_ROOT / "scripts" / "pi5"
    expected = ("mediamtx.yml", "pi5_uav_agent.py", "setup_pi5.sh", "README.md")
    for fname in expected:
        raw = (pi5_dir / fname).read_bytes()
        assert b"\r" not in raw, f"Phát hiện ký tự CRLF trong {fname}"

    cfg = yaml.safe_load((pi5_dir / "mediamtx.yml").read_text(encoding="utf-8"))
    assert cfg["rtspAddress"] == ":8554"
    assert cfg["rtspTransports"] == ["tcp", "udp"]
    live = cfg["paths"]["live"]
    assert live["source"] == "rpiCamera"
    assert (live["rpiCameraWidth"], live["rpiCameraHeight"], live["rpiCameraFPS"]) == (1280, 720, 30)

    agent_src = (pi5_dir / "pi5_uav_agent.py").read_text(encoding="utf-8")
    sloc = sum(1 for ln in agent_src.splitlines() if ln.strip() and not ln.strip().startswith("#"))
    max_fn = max(
        (n.end_lineno - n.lineno + 1 for n in ast.walk(ast.parse(agent_src)) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
        default=0,
    )
    assert sloc <= 450 and max_fn <= 75
