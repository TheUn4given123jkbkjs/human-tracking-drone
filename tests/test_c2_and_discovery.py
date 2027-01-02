"""
Kiểm thử miền Kênh Tín hiệu C2 2 Chiều & Dò tìm Thiết bị:
  1. `test_udp_drone_link_loopback` (Handshake PING/PONG, RTT, LOCK/UNLOCK ACK, Timeout Retry).
  2. `test_mock_drone_link_fsm_transitions` (FSM 4 trạng thái + sai lệch tâm).
  3. `test_drone_discovery_udp_and_wifi` (UDP Broadcast Discovery + phân tích/kết nối Wi-Fi WPA2).
"""

import json
import os
from pathlib import Path
import socket
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.models.c2 import (
    DroneLinkFactory,
    LocalMockDroneLink,
    _build_wlan_profile_xml,
    connect_wifi_ssid,
    discover_udp_drones,
    parse_netsh_wlan_networks,
)
from src.models.c2.protocol import DroneFlightState
from src.models.reid.memory_bank import AppearanceMemoryBank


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


def test_mock_drone_link_fsm_transitions():
    """Kiểm chứng LocalMockDroneLink + MemoryBank chuyển đủ 5 trạng thái FSM (có TARGET_COASTING)."""
    bank = AppearanceMemoryBank(new_track_init_frames=1)
    dummy_frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    bank.process_frame(dummy_frame, 1, [{"raw_id": 1, "bbox": (100, 100, 160, 220), "conf": 0.9}])

    link = LocalMockDroneLink(memory_bank=bank, search_timeout_seconds=0.25, coast_timeout_seconds=0.10)
    link.set_home_anchor(10.80, 106.65)
    assert link.connect()["connected"] is True
    st_mock = link.get_status()
    assert st_mock["drone_gps"] is not None and abs(st_mock["drone_gps"]["lat"] - 10.80) < 0.01

    ack = link.send_lock_target(1)
    assert ack.status == "ACK_OK" and link.fsm_state == DroneFlightState.TARGET_LOCKED.value

    info_coast = link.update_fsm(active_track_ids=[], frame_idx=2, dt=0.04)
    assert info_coast["state"] == DroneFlightState.TARGET_COASTING.value
    assert info_coast["center_offset"] is None

    info1 = link.update_fsm(active_track_ids=[], frame_idx=3, dt=0.08)
    assert info1["state"] == DroneFlightState.TARGET_LOST_SPIN_SEARCH.value

    info2 = link.update_fsm(active_track_ids=[], frame_idx=4, dt=0.30)
    assert info2["state"] == DroneFlightState.STANDBY_HOVER.value

    info3 = link.update_fsm(
        active_track_ids=[1], frame_idx=5, locked_bbox=(420, 180, 480, 300), frame_shape=(360, 640), dt=0.033
    )
    assert info3["state"] == DroneFlightState.TARGET_LOCKED.value
    assert info3["center_offset"] is not None and info3["center_offset"]["dx"] > 0

    uack = link.send_unlock_target()
    assert uack.status == "ACK_OK" and link.fsm_state == DroneFlightState.SEARCH_ALL_IDS.value
    link.disconnect()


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

    assert connect_wifi_ssid("evil\nssid")["ok"] is False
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
    assert len(calls) == 2 and calls[0][:4] == ["netsh", "wlan", "add", "profile"]
