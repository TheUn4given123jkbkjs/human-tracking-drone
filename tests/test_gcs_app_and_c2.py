"""
Bộ kiểm thử tích hợp toàn diện cho:
  1. G3WindowStreamReceiver (mock Win32 + Frame Hold bảo toàn luồng).
  2. UDPJsonDroneLink qua loopback UDP thật (Handshake PING/PONG, RTT, LOCK/UNLOCK ACK, Timeout Retry).
  3. LocalMockDroneLink & FSM 4 trạng thái (SEARCH -> LOCKED -> SPIN_SEARCH -> HOVER -> UNLOCK).
  4. Web GCS Dashboard End-to-End (/api/models, /api/stream MJPEG, /api/drone/connect,
     /api/target/click, /api/target/unlock, và chặn 403 sai Origin).
  5. Kiểm tra đầy đủ i18n 3 ngôn ngữ (VI / EN / CS) trong web/index.html & web/dashboard.js.
  6. Kiểm tra đóng gói Portable ZIP (scripts/package_handoff.py + testzip).
"""

import json
import os
import re
import socket
import sys
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from zipfile import ZipFile

_DIRECT_OPENER = build_opener(ProxyHandler({}))

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.drone_link import (
    DroneLinkFactory,
    LocalMockDroneLink,
    UDPJsonDroneLink,
    _build_wlan_profile_xml,
    connect_wifi_ssid,
    discover_udp_drones,
    parse_netsh_wlan_networks,
)
from src.memory import AppearanceMemoryBank
from src.stream_receiver import G3WindowStreamReceiver, StreamReceiverFactory
from src.target_protocol import DroneFlightState
from src.web_dashboard import create_dashboard_server


def test_g3_receiver_mock_lifecycle():
    """Kiểm chứng G3WindowStreamReceiver: missing, minimized (Frame Hold), live BGRA->BGR, closed."""
    assert "g3" in StreamReceiverFactory.list_registered()

    # 1. Không tìm thấy cửa sổ -> status = 'missing'
    rx_missing = StreamReceiverFactory.create(
        "g3", stream_type="g3", window_finder=lambda: None
    )
    assert rx_missing.open() is False
    assert rx_missing.status == "missing"

    # 2. Mô phỏng cửa sổ hoạt động -> thu nhỏ -> khôi phục -> đóng
    state = {"open": True, "min": False, "ended": False}
    bgra = np.zeros((180, 320, 4), dtype=np.uint8)
    bgra[:, :, 1] = 200  # Kênh G

    class FakeAdapter:
        def __init__(self, hwnd):
            self.hwnd = hwnd
            self.latest = (time.monotonic(), bgra)

        def ended(self):
            return state["ended"]

        def close(self):
            state["ended"] = True

    rx = G3WindowStreamReceiver(
        source="g3",
        window_finder=lambda: 12345,
        minimized_checker=lambda hwnd: state["min"],
        open_checker=lambda hwnd: state["open"],
        capture_factory=FakeAdapter,
    )
    assert rx.open() is True
    assert rx.width == 320 and rx.height == 180 and rx.is_live is True

    # Đọc frame mới hợp lệ (BGRA -> BGR 3 kênh)
    rx._adapter.latest = (time.monotonic() + 0.05, bgra)
    ok, frame = rx.read()
    assert ok is True and frame is not None and frame.shape == (180, 320, 3)
    assert rx.status == "live"

    # Thu nhỏ cửa sổ -> Frame Hold (read trả False nhưng is_opened vẫn True!)
    state["min"] = True
    ok, frame = rx.read()
    assert ok is False and frame is None
    assert rx.status == "minimized"
    assert rx.is_opened() is True

    # Đóng cửa sổ -> status = 'closed'
    state["min"] = False
    state["ended"] = True
    ok, _ = rx.read()
    assert ok is False and rx.status == "closed"
    rx.release()
    print("  --> PASS: test_g3_receiver_mock_lifecycle")


def test_udp_drone_link_loopback():
    """Kiểm chứng kênh UDP JSON 2 chiều thật qua loopback 127.0.0.1 (Handshake + ACK + Timeout)."""
    stop_srv = threading.Event()
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))
    srv.settimeout(0.2)
    srv_port = srv.getsockname()[1]

    def responder():
        locked = None
        while not stop_srv.is_set():
            try:
                raw, addr = srv.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            msg = json.loads(raw.decode("utf-8"))
            mtype = str(msg.get("type", "")).upper()
            if mtype == "PING":
                reply = {
                    "type": "PONG",
                    "seq": msg.get("seq"),
                    "ts": msg.get("ts"),
                    "fsm_state": "TARGET_LOCKED" if locked is not None else "SEARCH_ALL_IDS",
                    "locked_target_id": locked if locked is not None else -1,
                    "lat": 10.7775,
                    "lon": 106.7015,
                    "alt": 32.0,
                    "heading": 45.0,
                }
            elif mtype == "LOCK_TARGET":
                locked = int(msg["target_id"])
                reply = {
                    "type": "LOCK_ACK",
                    "command_id": msg["command_id"],
                    "status": "ACK_OK",
                    "locked_target_id": locked,
                    "message": f"Drone UDP locked #{locked}",
                    "timestamp": time.time(),
                }
            elif mtype == "UNLOCK_TARGET":
                locked = None
                reply = {
                    "type": "UNLOCK_ACK",
                    "command_id": msg["command_id"],
                    "status": "ACK_OK",
                    "locked_target_id": -1,
                    "message": "Drone UDP unlocked",
                    "timestamp": time.time(),
                }
            else:
                continue
            srv.sendto(json.dumps(reply).encode("utf-8"), addr)

    t = threading.Thread(target=responder, daemon=True)
    t.start()

    link = DroneLinkFactory.create(
        "udp", host="127.0.0.1", port=srv_port, heartbeat_interval=0.4, lost_timeout_sec=1.2
    )
    try:
        res = link.connect()
        assert res["connected"] is True and res["rtt_ms"] is not None
        assert link.link_state == "CONNECTED"
        assert link.drone_gps is not None and abs(link.drone_gps["lat"] - 10.7775) < 1e-6

        ack_lock = link.send_lock_target(7)
        assert ack_lock.status == "ACK_OK" and ack_lock.locked_target_id == 7
        assert link.locked_target_id == 7 and link.fsm_state == DroneFlightState.TARGET_LOCKED.value

        ack_unlock = link.send_unlock_target()
        assert ack_unlock.status == "ACK_OK" and link.locked_target_id is None
        assert link.fsm_state == DroneFlightState.SEARCH_ALL_IDS.value

        # Ngắt responder để kiểm chứng Timeout Retry an toàn
        stop_srv.set()
        srv.close()
        t.join(timeout=1.0)

        ack_timeout = link.send_lock_target(9, timeout_sec=0.2, retries=1)
        assert ack_timeout.status == "ACK_TIMEOUT"
    finally:
        link.disconnect()
        stop_srv.set()
        try:
            srv.close()
        except Exception:
            pass
    print("  --> PASS: test_udp_drone_link_loopback")


def test_mock_drone_link_fsm_transitions():
    """Kiểm chứng LocalMockDroneLink + MemoryBank chuyển đủ 4 trạng thái FSM."""
    bank = AppearanceMemoryBank()
    dummy_frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    bank.process_frame(dummy_frame, 1, [{"raw_id": 1, "bbox": (100, 100, 160, 220), "conf": 0.9}])

    link = LocalMockDroneLink(memory_bank=bank, search_timeout_seconds=0.25)
    link.set_home_anchor(10.80, 106.65)
    assert link.connect()["connected"] is True
    st_mock = link.get_status()
    assert st_mock["drone_gps"] is not None and abs(st_mock["drone_gps"]["lat"] - 10.80) < 0.01

    ack = link.send_lock_target(1)
    assert ack.status == "ACK_OK" and link.fsm_state == DroneFlightState.TARGET_LOCKED.value

    # Mục tiêu mất dấu -> SPIN_SEARCH
    info1 = link.update_fsm(active_track_ids=[], frame_idx=2)
    assert info1["state"] == DroneFlightState.TARGET_LOST_SPIN_SEARCH.value

    # Chờ hết timeout xoay 360 -> STANDBY_HOVER
    time.sleep(0.30)
    info2 = link.update_fsm(active_track_ids=[], frame_idx=3)
    assert info2["state"] == DroneFlightState.STANDBY_HOVER.value

    # Xuất hiện lại -> TARGET_LOCKED + tính sai lệch tâm
    info3 = link.update_fsm(
        active_track_ids=[1], frame_idx=4, locked_bbox=(420, 180, 480, 300), frame_shape=(360, 640)
    )
    assert info3["state"] == DroneFlightState.TARGET_LOCKED.value
    assert info3["center_offset"] is not None and info3["center_offset"]["dx"] > 0

    # Hủy khóa -> SEARCH_ALL_IDS
    uack = link.send_unlock_target()
    assert uack.status == "ACK_OK" and link.fsm_state == DroneFlightState.SEARCH_ALL_IDS.value
    link.disconnect()
    print("  --> PASS: test_mock_drone_link_fsm_transitions")


def test_web_dashboard_end_to_end_mjpeg_and_click_to_lock():
    """Kiểm chứng Web GCS Server + MJPEG stream + Mock C2 + Click-to-Lock + bảo mật 403."""
    server = create_dashboard_server(port=0)
    base_url = server.url
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    def get_json(path):
        with _DIRECT_OPENER.open(base_url + path, timeout=5) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    def post_json(path, payload=None, origin=None):
        data = json.dumps(payload or {}).encode("utf-8")
        req = Request(
            base_url + path,
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Origin": origin if origin is not None else base_url,
            },
        )
        with _DIRECT_OPENER.open(req, timeout=10) as r:
            raw = r.read()
            return r.status, (json.loads(raw.decode("utf-8")) if raw else None)

    try:
        # 1. Identity, Models, Videos & Static HTML
        code, ident = get_json("/api/identity")
        assert code == 200 and ident["app"] == "drone-dashboard"
        code, models = get_json("/api/models")
        assert code == 200 and "yolo26n_merged" in models["models"]
        code, videos = get_json("/api/videos")
        assert code == 200 and len(videos["videos"]) >= 1
        with _DIRECT_OPENER.open(base_url + "/", timeout=5) as r:
            html = r.read().decode("utf-8")
            assert "Drone Dashboard" in html

        # 2. Bảo mật: chặn 403 với Origin lạ
        blocked = False
        try:
            post_json("/api/drone/connect", {"mode": "mock"}, origin="http://evil.example")
        except HTTPError as he:
            blocked = (he.code == 403)
        assert blocked, "Server phải trả 403 khi Origin không khớp!"

        # 3. Khởi động luồng AI trên video mẫu thực tế
        code, st = post_json("/api/camera/start", {
            "source_type": "file",
            "source": "data/gettyimages-2281108543-640_adpp.mp4",
            "model": "yolo26n_merged",
            "use_memory": True,
            "record": False,
        })
        assert code == 200

        # Chờ có frame live & phát hiện người
        deadline = time.monotonic() + 20.0
        cam = {}
        while time.monotonic() < deadline:
            _, cam = get_json("/api/camera")
            if cam.get("state") == "live" and cam.get("people", 0) > 0:
                break
            time.sleep(0.25)
        assert cam.get("state") == "live" and cam.get("people", 0) > 0, f"Không nhận được frame live: {cam}"
        assert cam.get("fps", 0) > 0

        # 4. Đọc thực tế 1 chunk JPEG từ luồng MJPEG /api/stream
        with _DIRECT_OPENER.open(base_url + "/api/stream", timeout=5) as resp:
            ctype = resp.headers.get("Content-Type", "")
            assert "multipart/x-mixed-replace" in ctype
            chunk = resp.read(4096)
            assert b"--frame" in chunk and b"\xff\xd8" in chunk, "MJPEG stream thiếu JPEG SOI!"

        # 5. Kết nối C2 Local Mock Drone -> Click-to-Lock lên 1 mục tiêu đang active -> Unlock
        code, dconn = post_json("/api/drone/connect", {"mode": "mock"})
        assert code == 200 and dconn["connected"] is True

        dets = list(server.worker._last_detections)
        fw, fh = server.worker._frame_size
        assert dets and fw > 0 and fh > 0
        x1, y1, x2, y2 = dets[0]["bbox"]
        norm_x = ((x1 + x2) / 2.0) / fw
        norm_y = ((y1 + y2) / 2.0) / fh

        code, lock_res = post_json("/api/target/click", {"norm_x": norm_x, "norm_y": norm_y})
        assert code == 200 and lock_res["ok"] is True
        assert lock_res["ack"]["status"] == "ACK_OK"
        assert lock_res["drone"]["fsm_state"] == DroneFlightState.TARGET_LOCKED.value
        assert lock_res["drone"]["locked_target_id"] == dets[0]["track_id"]

        code, unlock_res = post_json("/api/target/unlock", {"reason": "TEST_DONE"})
        assert code == 200 and unlock_res["ok"] is True
        assert unlock_res["drone"]["fsm_state"] == DroneFlightState.SEARCH_ALL_IDS.value
        assert unlock_res["drone"]["locked_target_id"] is None

        post_json("/api/camera/stop")
    finally:
        server.shutdown_flag.set()
        server.worker.shutdown()
        server.shutdown()
        server.server_close()
    print("  --> PASS: test_web_dashboard_end_to_end_mjpeg_and_click_to_lock")


def test_web_i18n_keys_complete():
    """Kiểm tra 100% key data-i trong web/index.html có đủ bản dịch VI, EN, CS."""
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "dashboard.js").read_text(encoding="utf-8")
    keys = set(re.findall(r'data-i="([^"]+)"', html))
    assert len(keys) >= 25

    for lang_block in ("  vi: {", "  en: {", "  cs: {"):
        start = js.index(lang_block)
        end = js.index("\n  }", start)
        section = js[start:end]
        missing = [k for k in sorted(keys) if f"{k}:" not in section]
        assert not missing, f"Ngôn ngữ {lang_block} thiếu key i18n: {missing}"
    print(f"  --> PASS: test_web_i18n_keys_complete ({len(keys)} keys đủ trên cả VI/EN/CS)")


def test_package_handoff_zip_integrity():
    """Kiểm chứng scripts/package_handoff.py xuất ZIP hợp lệ và vượt qua testzip()."""
    from scripts.package_handoff import build_handoff_zip

    tmp_zip = ROOT / "local" / "test_handoff_verify.zip"
    if tmp_zip.exists():
        tmp_zip.unlink()
    try:
        out = build_handoff_zip(tmp_zip, include_viewer=False)
        assert out.is_file() and out.stat().st_size > 100_000
        with ZipFile(out, "r") as zf:
            assert zf.testzip() is None
            names = set(zf.namelist())
            for req in (
                "UAV_GCS_Dashboard/run.cmd",
                "UAV_GCS_Dashboard/launch_dashboard.py",
                "UAV_GCS_Dashboard/src/web_dashboard.py",
                "UAV_GCS_Dashboard/src/drone_link.py",
                "UAV_GCS_Dashboard/web/index.html",
                "UAV_GCS_Dashboard/models/yolo26n_merged/weights/best.pt",
            ):
                assert req in names, f"ZIP bàn giao thiếu tệp: {req}"
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()
    print("  --> PASS: test_package_handoff_zip_integrity")


def test_drone_discovery_udp_and_wifi():
    """Kiểm chứng Cơ chế A (UDP Broadcast Discovery) + Cơ chế B (Phân tích & kết nối Wi-Fi SSID)."""
    stop_srv = threading.Event()
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))
    srv.settimeout(0.15)
    srv_port = srv.getsockname()[1]

    def announcer():
        while not stop_srv.is_set():
            try:
                raw, addr = srv.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            msg = json.loads(raw.decode("utf-8"))
            if str(msg.get("type", "")).upper() == "DISCOVER_UAV":
                reply = {
                    "type": "UAV_ANNOUNCE",
                    "name": "UAV-SAR-ESP32-01",
                    "role": "ESP32-S3",
                    "port": srv_port,
                    "firmware": "v1.2",
                }
                srv.sendto(json.dumps(reply).encode("utf-8"), addr)

    t = threading.Thread(target=announcer, daemon=True)
    t.start()
    try:
        found = discover_udp_drones(port=srv_port, timeout_sec=0.5, targets=["127.0.0.1"])
        assert len(found) == 1
        assert found[0]["name"] == "UAV-SAR-ESP32-01"
        assert found[0]["host"] == "127.0.0.1" and found[0]["port"] == srv_port
    finally:
        stop_srv.set()
        srv.close()
        t.join(timeout=1.0)

    # Kiểm chứng parser Wi-Fi SSID (ưu tiên Drone AP lên đầu)
    sample_netsh = """
SSID 1 : Office_WiFi
    Authentication          : WPA2-Personal
    BSSID 1                 : aa:bb:cc:dd:ee:01
         Signal             : 92%

SSID 2 : UAV_ESP32_SAR_01
    Authentication          : Open
    BSSID 1                 : aa:bb:cc:dd:ee:02
         Signal             : 68%
"""
    nets = parse_netsh_wlan_networks(sample_netsh)
    assert len(nets) == 2
    assert nets[0]["ssid"] == "UAV_ESP32_SAR_01" and nets[0]["is_drone_ap"] is True
    assert nets[1]["ssid"] == "Office_WiFi" and nets[1]["signal"] == 92

    # Kiểm chứng chặn SSID độc hại, kiểm tra mật khẩu WPA2 & mock kết nối có mật khẩu
    bad = connect_wifi_ssid("evil\nssid")
    assert bad["ok"] is False

    short_pw = connect_wifi_ssid("UAV_ESP32_SAR_01", password="123")
    assert short_pw["ok"] is False and short_pw.get("needs_password") is True

    xml_wpa2 = _build_wlan_profile_xml("UAV_ESP32_SAR_01", password="drone&pass<123>")
    assert "<authentication>WPA2PSK</authentication>" in xml_wpa2
    assert "<keyMaterial>drone&amp;pass&lt;123&gt;</keyMaterial>" in xml_wpa2

    calls = []

    class _FakeRes:
        returncode = 0
        stdout = "Connection request was completed successfully."
        stderr = ""

    def _fake_runner(cmd, **kw):
        calls.append(cmd)
        return _FakeRes()

    ok = connect_wifi_ssid("UAV_ESP32_SAR_01", password="uav_password_123", command_runner=_fake_runner)
    assert ok["ok"] is True and ok["suggested_host"] == "192.168.4.1"
    assert len(calls) == 2 and calls[0][:4] == ["netsh", "wlan", "add", "profile"] and calls[1][:3] == ["netsh", "wlan", "connect"]
    print("  --> PASS: test_drone_discovery_udp_and_wifi")


def test_debug_dashboard_separate_server_and_outputs():
    """Kiểm chứng src/debug_dashboard.py chạy độc lập và tách outputs/videos vs outputs/telemetry."""
    from src.config import DEFAULT_OUTPUT_DIR, DEFAULT_TELEMETRY_DIR
    from src.debug_dashboard import BBoxTelemetryStore, create_debug_server

    assert str(DEFAULT_OUTPUT_DIR).replace("\\", "/") == "outputs/videos"
    assert str(DEFAULT_TELEMETRY_DIR).replace("\\", "/") == "outputs/telemetry"

    store = BBoxTelemetryStore()
    store.start_session("unit_test_dbg", model="yolo26n_merged", source_type="file")
    for fi in range(1, 16):
        raw = [{"track_id": 1, "bbox": (100.0 + fi * 2, 120.0, 140.0 + fi * 2, 200.0)}] if fi % 4 != 0 else []
        stab = [{
            "track_id": 1,
            "bbox": (100.0 + fi * 2, 120.0, 140.0 + fi * 2, 200.0),
            "raw_bbox": raw[0]["bbox"] if raw else None,
            "is_forward_fill": not bool(raw),
            "flagged_spike": (fi == 7),
        }]
        store.record_frame(
            fi, raw, stab,
            {"state": "live", "fps": 25.0, "locked_id": 1},
            layer_metrics={"step_dt_ms": 40.0, "cam_dx": 2.0, "cam_dy": -1.0, "pan_mag": 2.2, "inf_ms": 14.0, "track_ms": 0.4, "encode_ms": 2.1, "mem_active": 1, "mem_lost": 0, "proto_total": 2},
            layer4_events=[{"type": "REMAP_CHANGE", "f": fi, "detail": "raw#2 đổi #1→#3"}] if fi == 10 else [],
            prototype_bank={"1": {"status": "active", "count": 2, "prototypes": [{"idx": 0, "anchor_frame": 1, "count": 5, "mode": "vertical"}, {"idx": 1, "anchor_frame": 8, "count": 2, "mode": "vertical"}]}},
        )

    dbg = create_debug_server(store=store, port=0)
    t = threading.Thread(target=dbg.serve_forever, daemon=True)
    t.start()
    exported_files = []
    try:
        with _DIRECT_OPENER.open(dbg.url + "/api/identity", timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["app"] == "debug-dashboard"
        with _DIRECT_OPENER.open(dbg.url + "/", timeout=5) as r:
            assert "BBOX Flagging Monitor" in r.read().decode("utf-8")
        with _DIRECT_OPENER.open(dbg.url + "/api/telemetry?limit=50&event_filter=REMAP", timeout=5) as r:
            snap = json.loads(r.read().decode("utf-8"))
            assert snap["total_frames"] == 15
            assert snap["ff_events"] == 3 and snap["spike_events"] == 1
            assert snap["selected_ids"] == [1]
            assert snap["layers_latest"]["l3_yolo"]["inf_ms"] == 14.0
            assert snap["session_event_total"] == 1 and len(snap["session_events"]) == 1
            assert snap["event_counts"]["REMAP_CHANGE"] == 1
            assert snap["prototype_bank"]["1"]["prototypes"][1]["anchor_frame"] == 8

        req = Request(
            dbg.url + "/api/telemetry/export",
            data=json.dumps({"save_png": True}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "Origin": dbg.url},
        )
        with _DIRECT_OPENER.open(req, timeout=15) as r:
            exp = json.loads(r.read().decode("utf-8"))
            assert exp["ok"] is True
            jp, pp = Path(exp["json_path"]), Path(exp["png_path"])
            assert jp.is_file() and "outputs" in str(jp) and "telemetry" in str(jp)
            assert pp.is_file() and pp.stat().st_size > 5000
            exported_files.extend([jp, pp])
    finally:
        dbg.shutdown()
        dbg.server_close()
        for f in exported_files:
            if f.exists():
                f.unlink()
    print("  --> PASS: test_debug_dashboard_separate_server_and_outputs")


def test_g3_autocrop_and_bbox_stabilizer_60fps_spike_gating():
    """Kiểm chứng WP08-WP12: G3 Auto-Crop 7.5%/11%, Time-Based Hold, Pan Compensation & Wall-Clock H.264."""
    import cv2
    from src.bbox_stabilizer import BBoxStabilizer, GlobalMotionEstimator, xyxy_to_cxcywh
    from src.pipeline import H264VideoWriter

    # 1. G3 Auto-Crop trên ảnh chuẩn 1474x900 -> cắt 7.5% trên (68px) + 11% dưới (99px) = 733px
    bgra_hd = np.zeros((900, 1474, 4), dtype=np.uint8)

    class _FakeHD:
        def __init__(self, hwnd):
            self.latest = (time.monotonic(), bgra_hd)

        def ended(self):
            return False

        def close(self):
            pass

    rx = G3WindowStreamReceiver(
        source="g3",
        window_finder=lambda: 999,
        minimized_checker=lambda _: False,
        open_checker=lambda _: True,
        capture_factory=_FakeHD,
    )
    assert rx.fps == 60.0 and rx.min_interval_sec == 0.015
    assert rx.open() is True
    assert rx.width == 1474 and rx.height == 733, f"Auto-crop sai kích thước: {(rx.width, rx.height)}"
    rx.release()

    # 2. Kiểm chứng backward-compat frame-based + Spike Gating + phanh vận tốc sớm
    stab = BBoxStabilizer(fps=60.0, max_hold_frames=60, hold_drift_frames=3)
    for f in range(1, 6):
        out = stab.update(
            f, [{"track_id": 16, "bbox": (372.0 + f * 2, 557.0, 547.0 + f * 2, 732.0), "conf": 0.9}],
            frame_shape=(733, 1474),
        )
        assert len(out) == 1 and out[0]["flagged_spike"] is False

    hold_boxes = []
    for f in range(6, 16):
        out = stab.update(f, [], frame_shape=(733, 1474))
        assert len(out) == 1 and out[0]["is_forward_fill"] is True
        hold_boxes.append(out[0]["bbox"])
    assert hold_boxes[3] == hold_boxes[4] == hold_boxes[-1], "Phanh vận tốc sớm thất bại!"

    out_sp = stab.update(
        16, [{"track_id": 16, "bbox": (400.0, 447.0, 525.0, 572.0), "conf": 0.8}],
        frame_shape=(733, 1474),
    )
    assert len(out_sp) == 1 and out_sp[0]["flagged_spike"] is True, "Ngưỡng Spike phải bắt được cú nhảy 135px!"

    # 3. Kiểm chứng WP12 Time-Based Hold (0.25s nền / 0.50s locked) ở FPS thực tế 26.3 FPS
    dt_real = 1.0 / 26.3
    stab_t = BBoxStabilizer(fps=26.3, max_hold_sec=0.25, locked_hold_sec=0.50, hold_drift_frames=2)
    stab_t.update(
        1,
        [
            {"track_id": 10, "bbox": (200.0, 200.0, 300.0, 400.0), "conf": 0.9},
            {"track_id": 20, "bbox": (700.0, 200.0, 800.0, 400.0), "conf": 0.9},
        ],
        dt=dt_real,
        frame_shape=(733, 1474),
        locked_id=20,
    )
    bg_held, lk_held = 0, 0
    for f in range(2, 25):
        out_t = stab_t.update(f, [], dt=dt_real, frame_shape=(733, 1474), locked_id=20)
        ids = {o["track_id"] for o in out_t}
        if 10 in ids:
            bg_held += 1
        if 20 in ids:
            lk_held += 1
    assert 6 <= bg_held <= 7, f"Track nền 0.25s @ 26.3 FPS phải giữ 6-7f, thực tế={bg_held}"
    assert 13 <= lk_held <= 14, f"Locked target 0.50s @ 26.3 FPS phải giữ 13-14f, thực tế={lk_held}"

    # 4. Kiểm chứng GlobalMotionEstimator + dịch chuyển [HOLD] theo pan + tự hủy khi lia gắt
    gme = GlobalMotionEstimator()
    rng = np.random.default_rng(7)
    f1 = cv2.GaussianBlur(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8), (7, 7), 2.0)
    M = np.float32([[1, 0, 24], [0, 1, 8]])
    f2 = cv2.warpAffine(f1, M, (640, 360), borderMode=cv2.BORDER_REFLECT)
    gme.estimate(f1)
    dx_est, dy_est, resp = gme.estimate(f2)
    assert resp > 0.3 and abs(dx_est - 24.0) < 3.0 and abs(dy_est - 8.0) < 3.0, f"PhaseCorrelate lệch: {(dx_est, dy_est, resp)}"

    stab_p = BBoxStabilizer(fps=26.3, max_hold_sec=0.25, locked_hold_sec=0.50)
    stab_p.update(1, [{"track_id": 5, "bbox": (500.0, 300.0, 600.0, 460.0), "conf": 0.9}], dt=dt_real, frame_shape=(733, 1474))
    # Pan nhẹ +15px -> [HOLD] dịch chuyển theo hướng pan
    out_pan = stab_p.update(2, [], dt=dt_real, frame_shape=(733, 1474), camera_shift=(15.0, 0.0))
    assert len(out_pan) == 1
    cx_after, _, _, _ = xyxy_to_cxcywh(out_pan[0]["bbox"])
    assert cx_after > 560.0, f"Box [HOLD] phải dịch theo camera pan +15px, thực tế cx={cx_after}"
    # Pan gắt +60px (> 4.5% chiều cao 733) -> tự hủy [HOLD] nền ngay lập tức
    out_whip = stab_p.update(3, [], dt=dt_real, frame_shape=(733, 1474), camera_shift=(60.0, 0.0))
    assert len(out_whip) == 0, "Pan gắt phải tự hủy [HOLD] nền ngay để tránh dính lên tường/TV!"

    # 5. Kiểm chứng H264VideoWriter(use_wall_clock=True) lưu đúng FPS thu nhận thực tế (~26 FPS)
    tmp_mp4 = ROOT / "local" / "tmp_test_true_fps.mp4"
    if tmp_mp4.exists():
        tmp_mp4.unlink()
    try:
        w = H264VideoWriter(str(tmp_mp4), fps=60.0, width=320, height=180, crf=20, use_wall_clock=True)
        dummy = np.zeros((180, 320, 3), dtype=np.uint8)
        t_sim = 100.0
        for _ in range(52):
            w.write(dummy, timestamp_sec=t_sim)
            t_sim += 1.0 / 26.0
        w.release()
        cap = cv2.VideoCapture(str(tmp_mp4))
        read_fps = cap.get(cv2.CAP_PROP_FPS)
        read_cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert read_cnt == 52 and abs(read_fps - 26.0) < 1.5, f"Video wall-clock sai FPS thực: fps={read_fps}, cnt={read_cnt}"
    finally:
        if tmp_mp4.exists():
            tmp_mp4.unlink()

    print("  --> PASS: test_g3_autocrop_and_bbox_stabilizer_60fps_spike_gating")


def test_memory_time_based_part_reid_and_occlusion_hold():
    """Kiểm chứng WP13-WP15: Lưu nhớ 10s/30s theo FPS thực, Part-Based Top-2 Re-ID, khóa EMA & Occlusion Hold."""
    from src.bbox_stabilizer import BBoxStabilizer

    # Tạo ảnh tổng hợp có 2 người có màu áo/quần khác hẳn nhau (3 vùng: đầu, áo, quần)
    frame = np.full((540, 960, 3), 220, dtype=np.uint8)
    # Người A (x=150..250, y=100..400): đầu nâu, áo xanh dương đậm, quần vàng
    frame[100:205, 150:250] = (40, 70, 120)
    frame[205:310, 150:250] = (200, 50, 20)
    frame[310:400, 150:250] = (30, 210, 220)
    # Người B (x=550..650, y=100..400): toàn thân đỏ tía khác biệt hoàn toàn
    frame[100:400, 550:650] = (60, 20, 200)

    # 1. Lưu nhớ theo giây thực (10s thường / 30s locked) ở 60 FPS (5s = 300 frames > 60 frames cũ!)
    bank = AppearanceMemoryBank(max_lost_sec=10.0, locked_lost_sec=30.0)
    out1 = bank.process_frame(
        frame, 1,
        [
            {"raw_id": 1, "bbox": (150, 100, 250, 400), "conf": 0.9},
            {"raw_id": 2, "bbox": (550, 100, 650, 400), "conf": 0.9},
        ],
        dt=1.0 / 60.0,
    )
    assert [r["track_id"] for r in out1] == [1, 2]
    bank.lock_target(2)
    feat_a_clean = bank.active_tracks[1].mean_feature.copy()

    # 2. Khóa EMA chống ô nhiễm khi B đi chồng lấn qua A (interacting=True)
    frame_cross = frame.copy()
    frame_cross[100:400, 150:250] = (15, 15, 15)  # A bị phủ đen bởi người đi ngang
    bank.process_frame(
        frame_cross, 2,
        [
            {"raw_id": 1, "bbox": (150, 100, 250, 400), "conf": 0.85},
            {"raw_id": 2, "bbox": (175, 100, 275, 400), "conf": 0.85},
        ],
        dt=1.0 / 60.0,
    )
    assert np.allclose(bank.active_tracks[1].mean_feature, feat_a_clean, atol=1e-6), \
        "EMA của track #1 bị ô nhiễm khi đang chồng lấn với track #2!"

    # 3. Mất dấu 5.0 giây ở 60 FPS (= 300 frame trống) -> cả #1 và #2 đều PHẢI còn trong lost_tracks
    for k in range(3, 303):
        bank.process_frame(frame, k, [], dt=1.0 / 60.0)
    assert 1 in bank.lost_tracks and 2 in bank.lost_tracks, \
        f"Sau 5.0s @ 60 FPS (300f), track phải còn trong bộ nhớ 10s/30s! lost={list(bank.lost_tracks.keys())}"

    # 4. Người A tái xuất hiện với raw_id mới (#99) nhưng ĐẦU/VAI bị che kín bởi mảng đen -> Part-Based Top-2 phải Re-ID lại #1!
    frame_head_occ = frame.copy()
    frame_head_occ[100:215, 150:250] = (10, 10, 10)
    out_reid = bank.process_frame(
        frame_head_occ, 303,
        [{"raw_id": 99, "bbox": (158, 100, 258, 400), "conf": 0.65}],
        dt=1.0 / 60.0,
    )
    assert len(out_reid) == 1 and out_reid[0]["track_id"] == 1 and out_reid[0]["reacquired"] is True, \
        f"Part-Based Re-ID thất bại khi che đầu sau 5s @ 60 FPS: {out_reid}"

    # 5. Sau thêm 11.0s nữa ở 15 FPS -> track thường (#1) hết hạn sau 10s, track khóa (#2, tổng 16s < 30s) VẪN CÒN!
    for step in range(165):
        bank.process_frame(frame, 304 + step, [], dt=1.0 / 15.0)
    assert 1 not in bank.lost_tracks, "Track thường quá 10s phải được giải phóng!"
    assert 2 in bank.lost_tracks, "Mục tiêu khóa 16s (< 30s) phải vẫn còn trong bộ nhớ!"

    # 6. Kiểm chứng Occlusion-Aware Hold (0.45s khi có người chồng lấn vs 0.25s ở vùng trống) @ 26.3 FPS
    dt_real = 1.0 / 26.3
    stab = BBoxStabilizer(fps=26.3, max_hold_sec=0.25, occluded_hold_sec=0.45, locked_hold_sec=0.50)
    stab.update(
        1,
        [
            {"track_id": 10, "bbox": (100.0, 200.0, 200.0, 400.0), "conf": 0.9},  # Vùng trống
            {"track_id": 20, "bbox": (500.0, 200.0, 600.0, 400.0), "conf": 0.9},  # Bị #30 cắt ngang
            {"track_id": 30, "bbox": (520.0, 200.0, 620.0, 400.0), "conf": 0.9},  # Người đi ngang
        ],
        dt=dt_real,
        frame_shape=(540, 960),
    )
    empty_held, occ_held = 0, 0
    for f in range(2, 22):
        # Chỉ còn #30 hiện diện (che khuất #20), còn #10 mất ở vùng trống
        out_h = stab.update(
            f,
            [{"track_id": 30, "bbox": (520.0, 200.0, 620.0, 400.0), "conf": 0.9}],
            dt=dt_real,
            frame_shape=(540, 960),
        )
        ids = {o["track_id"] for o in out_h}
        if 10 in ids:
            empty_held += 1
        if 20 in ids:
            occ_held += 1
    assert 6 <= empty_held <= 7, f"Vùng trống 0.25s phải giữ 6-7f, thực tế={empty_held}"
    assert 11 <= occ_held <= 12, f"Occlusion-Aware Hold 0.45s phải giữ 11-12f, thực tế={occ_held}"
    print("  --> PASS: test_memory_time_based_part_reid_and_occlusion_hold")


def test_multi_prototype_bank_and_anti_pingpong():
    """Kiểm chứng WP22-WP23: Add-Merge-Evict (K + anchor_frame), 4 chốt chống trôi/cướp ID & Scale-Aware Gate."""
    from src.memory import TrackMemory

    # 1. Tạo các vector đơn vị 864-D kiểm soát chính xác góc Cosine để kiểm thử 3 vùng ngưỡng & Evict-Merge
    def _unit(seed):
        v = np.zeros(864, dtype=np.float32)
        v[seed] = 1.0
        return v

    def _mix(a, b, alpha):
        v = (1.0 - alpha) * a + alpha * b
        return v / np.linalg.norm(v)

    v_front = _unit(0)                                # Góc chính diện (anchor f=1)
    v_front_dup = _mix(v_front, _unit(1), 0.15)       # cos ~ 0.985 >= 0.85 -> Merge vào proto #0
    v_side = _mix(v_front, _unit(2), 0.55)            # cos ~ 0.63 in [0.45, 0.85) -> Góc nghiêng mới
    v_back = _mix(v_front, _unit(3), 0.58)            # cos ~ 0.59 in [0.45, 0.85) -> Góc lưng mới
    v_crouch = _mix(v_side, _unit(4), 0.45)           # Góc thứ 4 khi đầy K=3 -> phải Evict-Merge cặp gần nhất
    v_outlier = _unit(50)                             # cos = 0.0 < 0.45 -> Ngoại lai bị chặn

    tr = TrackMemory(track_id=9, initial_feature=v_front, initial_bbox=(100, 100, 200, 300), frame_idx=1, max_history=3)
    assert len(tr.prototypes) == 1 and tr.prototypes[0].anchor_frame_idx == 1

    # 5 frame trùng góc nhìn -> chỉ chiếm đúng 1 slot, count tăng lên 6, giữ anchor f=1
    for f in range(2, 7):
        tr.update(v_front_dup, (100, 100, 200, 300), frame_idx=f)
    assert len(tr.prototypes) == 1 and tr.prototypes[0].count == 6 and tr.prototypes[0].anchor_frame_idx == 1

    # Góc nghiêng mới cần 2 frame sạch liên tiếp mới mở slot (frame 10 chờ, frame 11 mở anchor=f11!)
    ev1 = tr.update(v_side, (100, 100, 200, 300), frame_idx=10)
    assert len(tr.prototypes) == 1 and ev1 is None
    ev2 = tr.update(v_side, (100, 100, 200, 300), frame_idx=11)
    assert len(tr.prototypes) == 2 and ev2["type"] == "PROTO_ADD" and tr.prototypes[1].anchor_frame_idx == 11

    # Góc lưng mới (f20, f21) -> mở slot 3/3 anchor=f21
    tr.update(v_back, (100, 100, 200, 300), frame_idx=20)
    ev3 = tr.update(v_back, (100, 100, 200, 300), frame_idx=21)
    assert len(tr.prototypes) == 3 and ev3["type"] == "PROTO_ADD" and tr.prototypes[2].anchor_frame_idx == 21

    # Ngoại lai (< 0.45) -> bị từ chối
    ev_out = tr.update(v_outlier, (100, 100, 200, 300), frame_idx=25)
    assert ev_out["type"] == "PROTO_REJECT" and len(tr.prototypes) == 3

    # Inter-Track Margin: nếu giống track active khác hơn chính mình -> bị chặn
    ev_im = tr.update(v_crouch, (100, 100, 200, 300), frame_idx=28, other_active_max_sim=0.90)
    assert ev_im["type"] == "PROTO_REJECT" and len(tr.prototypes) == 3

    # Đầy K=3 thêm góc thứ 4 (f30, f31) -> Evict-Merge cặp gần nhất, vẫn giữ đủ 3 slot và lưu anchor=f31!
    tr.update(v_crouch, (100, 100, 200, 300), frame_idx=30)
    ev4 = tr.update(v_crouch, (100, 100, 200, 300), frame_idx=31)
    assert ev4["type"] == "PROTO_MERGE" and len(tr.prototypes) == 3
    anchors = [p.anchor_frame_idx for p in tr.prototypes]
    assert 1 in anchors and 31 in anchors, f"Evict-Merge phải giữ góc chính f1 và góc mới f31, thực tế={anchors}"

    # 2. Kiểm chứng Scale-Aware Spatial Gate chặn cướp ID từ xa (350px khi L=100px, lost=1s -> max_dist ~248px)
    frame = np.full((540, 1200, 3), 210, dtype=np.uint8)
    # 2 người mặc đồ giống hệt nhau nhưng đứng cách nhau 420px!
    for x0 in (150, 570):
        frame[150:250, x0 : x0 + 80] = (30, 30, 30)
        frame[250:320, x0 : x0 + 80] = (230, 230, 230)
    bank = AppearanceMemoryBank(max_lost_sec=10.0)
    bank.process_frame(frame, 1, [{"raw_id": 1, "bbox": (150, 150, 230, 320), "conf": 0.9}], dt=0.05)
    # Track #1 biến mất 1.0s (20 frame)
    for fi in range(2, 22):
        bank.process_frame(frame, fi, [], dt=0.05)
    # Người giống hệt xuất hiện cách 420px -> PHẢI tạo ID #2 mới, KHÔNG được cướp #1!
    out_far = bank.process_frame(frame, 22, [{"raw_id": 9, "bbox": (570, 150, 650, 320), "conf": 0.9}], dt=0.05)
    assert out_far[0]["track_id"] == 2 and out_far[0]["reacquired"] is False, \
        f"Scale-Aware Spatial Gate phải chặn cướp ID từ 420px: {out_far}"

    # Nếu đúng người #1 xuất hiện lại gần vị trí cũ (165, 150) -> Re-ID đúng #1 và báo matched_proto_frame=1!
    out_near = bank.process_frame(frame, 23, [{"raw_id": 10, "bbox": (165, 150, 245, 320), "conf": 0.9}], dt=0.05)
    assert out_near[0]["track_id"] == 1 and out_near[0]["reacquired"] is True
    assert out_near[0].get("matched_proto_frame") == 1, f"Thiếu matched_proto_frame=1: {out_near}"
    print("  --> PASS: test_multi_prototype_bank_and_anti_pingpong")


if __name__ == "__main__":
    print("=" * 72)
    print("🧪 CHẠY BỘ KIỂM THỬ TÍCH HỢP GCS WEB APP, G3 & C2 2 CHIỀU")
    print("=" * 72)
    test_g3_receiver_mock_lifecycle()
    test_udp_drone_link_loopback()
    test_mock_drone_link_fsm_transitions()
    test_web_dashboard_end_to_end_mjpeg_and_click_to_lock()
    test_web_i18n_keys_complete()
    test_package_handoff_zip_integrity()
    test_drone_discovery_udp_and_wifi()
    test_debug_dashboard_separate_server_and_outputs()
    test_g3_autocrop_and_bbox_stabilizer_60fps_spike_gating()
    test_memory_time_based_part_reid_and_occlusion_hold()
    test_multi_prototype_bank_and_anti_pingpong()
    print("=" * 72)
    print("[✓] TẤT CẢ 11/11 BÀI KIỂM THỬ TÍCH HỢP ĐỀU PASS 100%!")
    print("=" * 72)
