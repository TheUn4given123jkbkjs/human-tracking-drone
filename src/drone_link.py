"""
Module Kênh Truyền Tín Hiệu 2 Chiều GCS <-> Drone (Two-Way C2 Transport Layer).

Tách biệt hoàn toàn với Kênh Video Downlink (1 chiều không ACK):
- BaseDroneLink       : Giao diện trừu tượng (mở sẵn khung cắm thêm MAVLink/Serial).
- LocalMockDroneLink  : ("mock") Giả lập phần cứng Drone cục bộ gắn TargetMissionController
                        để kiểm thử & triển lãm ngay không cần phần cứng thật.
- UDPJsonDroneLink    : ("udp") Giao tiếp thực tế qua UDP JSON (ESP32 / Raspberry Pi Wi-Fi)
                        hỗ trợ Handshake PING/PONG, Heartbeat định kỳ đo RTT (ms),
                        phát hiện mất kết nối (LOST) và Timeout Retry cho gói lệnh ACK.
"""

import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Type
from xml.sax.saxutils import escape as xml_escape

from src.target_protocol import (
    DroneFlightState,
    LockTargetAck,
    LockTargetCommand,
    TargetMissionController,
    UnlockTargetCommand,
    compute_center_offset,
)


class BaseDroneLink(ABC):
    """Giao diện chuẩn cho mọi driver kết nối tín hiệu 2 chiều GCS <-> Drone."""

    mode_name: str = "base"

    def __init__(self, memory_bank: Any = None, **kwargs):
        self.memory_bank = memory_bank
        self.connected: bool = False
        self.link_state: str = "DISCONNECTED"  # DISCONNECTED | CONNECTING | CONNECTED | LOST
        self.endpoint: str = ""
        self.rtt_ms: Optional[float] = None
        self.last_rx_time: float = 0.0
        self.tx_count: int = 0
        self.rx_count: int = 0
        self.last_ack: Optional[Dict[str, Any]] = None
        self.fsm_state: str = DroneFlightState.SEARCH_ALL_IDS.value
        self.locked_target_id: Optional[int] = None
        self.last_center_offset: Optional[Dict[str, float]] = None
        self.last_action: str = "MANUAL_PILOT_FLIGHT"
        self.drone_gps: Optional[Dict[str, Any]] = None

    def set_home_anchor(self, lat: float, lon: float) -> None:
        """Cập nhật tọa độ tâm trạm mặt đất (dùng làm mốc tham chiếu cho chế độ mô phỏng)."""
        pass

    def attach_memory_bank(self, memory_bank: Any):
        self.memory_bank = memory_bank

    @abstractmethod
    def connect(self) -> Dict[str, Any]: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def ping(self, timeout_sec: float = 1.5) -> Tuple[bool, Optional[float]]: ...

    @abstractmethod
    def send_lock_target(
        self, target_id: int, timeout_sec: float = 1.5, retries: int = 2
    ) -> LockTargetAck: ...

    @abstractmethod
    def send_unlock_target(
        self, reason: str = "USER_UNLOCK", timeout_sec: float = 1.5, retries: int = 2
    ) -> LockTargetAck: ...

    def update_fsm(
        self,
        active_track_ids: list,
        frame_idx: int,
        locked_bbox: Optional[Tuple[int, int, int, int]] = None,
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        if frame_shape is not None and locked_bbox is not None:
            self.last_center_offset = compute_center_offset(locked_bbox, frame_shape[1], frame_shape[0])
        elif self.locked_target_id is None:
            self.last_center_offset = None
        return {
            "state": self.fsm_state,
            "action": self.last_action,
            "locked_target_id": self.locked_target_id,
            "center_offset": self.last_center_offset,
        }

    def get_status(self) -> Dict[str, Any]:
        age = round(time.time() - self.last_rx_time, 1) if self.last_rx_time > 0 else None
        return {
            "connected": self.connected,
            "link_state": self.link_state,
            "mode": self.mode_name,
            "endpoint": self.endpoint,
            "rtt_ms": round(self.rtt_ms, 2) if self.rtt_ms is not None else None,
            "last_rx_age_sec": age,
            "tx_count": self.tx_count,
            "rx_count": self.rx_count,
            "fsm_state": self.fsm_state,
            "locked_target_id": self.locked_target_id,
            "center_offset": self.last_center_offset,
            "last_action": self.last_action,
            "last_ack": self.last_ack,
            "drone_gps": self.drone_gps,
        }


class DroneLinkFactory:
    """Registry khởi tạo driver C2 theo tên ('mock', 'udp', mở rộng 'mavlink'...)."""

    _REGISTRY: Dict[str, Type[BaseDroneLink]] = {}

    @classmethod
    def register(cls, mode_name: str):
        def decorator(subclass: Type[BaseDroneLink]):
            subclass.mode_name = mode_name.lower()
            cls._REGISTRY[mode_name.lower()] = subclass
            return subclass
        return decorator

    @classmethod
    def list_registered(cls) -> list:
        return sorted(cls._REGISTRY.keys())

    @classmethod
    def create(cls, mode: str = "mock", **kwargs) -> BaseDroneLink:
        key = (mode or "mock").strip().lower()
        if key not in cls._REGISTRY:
            raise ValueError(f"Giao thức C2 '{mode}' không hỗ trợ. Khả dụng: {', '.join(cls._REGISTRY)}")
        return cls._REGISTRY[key](**kwargs)


@DroneLinkFactory.register("mock")
class LocalMockDroneLink(BaseDroneLink):
    """
    Trình mô phỏng Drone cục bộ (Local Mock Drone):
    Thực thi toàn bộ tuần tự hóa JSON -> TargetMissionController -> ACK -> FSM 4 trạng thái
    phục vụ kiểm thử và trình diễn triển lãm khi chưa gắn phần cứng bay.
    """

    def __init__(self, memory_bank: Any = None, search_timeout_seconds: float = 12.0, **kwargs):
        super().__init__(memory_bank=memory_bank)
        self.endpoint = "local://mock-drone"
        self._search_timeout = search_timeout_seconds
        self._controller: Optional[TargetMissionController] = None
        self._lock = threading.RLock()
        self._home_lat = 10.7769
        self._home_lon = 106.7009
        self._start_ts = time.monotonic()
        if memory_bank is not None:
            self._controller = TargetMissionController(memory_bank, search_timeout_seconds=search_timeout_seconds)

    def set_home_anchor(self, lat: float, lon: float) -> None:
        if -85.0 <= lat <= 85.0 and -180.0 <= lon <= 180.0:
            self._home_lat = float(lat)
            self._home_lon = float(lon)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            if self.connected:
                elapsed = time.monotonic() - self._start_ts
                angle = elapsed * 0.22  # Bay tuần tra vòng tròn bán kính ~45m quanh trạm
                radius_m = 45.0
                dlat = (radius_m * math.cos(angle)) / 111320.0
                dlon = (radius_m * math.sin(angle)) / (111320.0 * max(0.2, math.cos(math.radians(self._home_lat))))
                heading_deg = (math.degrees(angle) + 90.0) % 360.0
                self.drone_gps = {
                    "lat": round(self._home_lat + dlat, 7),
                    "lon": round(self._home_lon + dlon, 7),
                    "alt": 28.0,
                    "heading": round(heading_deg, 1),
                    "speed": 6.5,
                    "ts": time.time(),
                    "simulated": True,
                }
            return super().get_status()

    def attach_memory_bank(self, memory_bank: Any):
        super().attach_memory_bank(memory_bank)
        with self._lock:
            if memory_bank is not None:
                self._controller = TargetMissionController(
                    memory_bank, search_timeout_seconds=self._search_timeout
                )
                self.fsm_state = self._controller.state.value
                self.locked_target_id = self._controller.locked_target_id
            else:
                self._controller = None
                self.locked_target_id = None
                self.fsm_state = DroneFlightState.SEARCH_ALL_IDS.value
                self.last_center_offset = None

    def connect(self) -> Dict[str, Any]:
        with self._lock:
            self.connected = True
            self.link_state = "CONNECTED"
            ok, rtt = self.ping()
            return {
                "connected": ok,
                "mode": self.mode_name,
                "endpoint": self.endpoint,
                "rtt_ms": rtt,
                "message": "Đã kết nối Local Mock Drone (Chế độ mô phỏng FSM + ACK).",
            }

    def disconnect(self) -> None:
        with self._lock:
            if self._controller is not None and self.locked_target_id is not None:
                cmd = UnlockTargetCommand(command_id=uuid.uuid4().hex[:8], timestamp=time.time(), reason="DISCONNECT")
                self._controller.handle_unlock_command(cmd.to_json())
            self.connected = False
            self.link_state = "DISCONNECTED"
            self.locked_target_id = None
            self.fsm_state = DroneFlightState.SEARCH_ALL_IDS.value
            self.last_center_offset = None
            self.rtt_ms = None

    def ping(self, timeout_sec: float = 1.5) -> Tuple[bool, Optional[float]]:
        with self._lock:
            if not self.connected:
                return False, None
            t0 = time.perf_counter()
            self.tx_count += 1
            # Mô phỏng độ trễ vòng lặp serialization JSON cục bộ
            _ = json.loads(json.dumps({"type": "PING", "ts": time.time()}))
            self.rx_count += 1
            self.last_rx_time = time.time()
            self.rtt_ms = max(0.3, (time.perf_counter() - t0) * 1000.0)
            self.link_state = "CONNECTED"
            return True, round(self.rtt_ms, 2)

    def send_lock_target(
        self, target_id: int, timeout_sec: float = 1.5, retries: int = 2
    ) -> LockTargetAck:
        cmd = LockTargetCommand(
            command_id=uuid.uuid4().hex[:8],
            target_id=int(target_id),
            timestamp=time.time(),
        )
        with self._lock:
            self.tx_count += 1
            if not self.connected:
                ack = LockTargetAck(
                    command_id=cmd.command_id,
                    status="ACK_REJECTED",
                    locked_target_id=-1,
                    message="Chưa kết nối kênh tín hiệu Drone (hãy bấm Kết nối trước).",
                    timestamp=time.time(),
                )
            elif self._controller is None:
                # Cho phép test khóa khi chưa có Memory Bank gắn kèm
                self.locked_target_id = int(target_id)
                self.fsm_state = DroneFlightState.TARGET_LOCKED.value
                ack = LockTargetAck(
                    command_id=cmd.command_id,
                    status="ACK_OK",
                    locked_target_id=int(target_id),
                    message=f"Mock Drone xác nhận khóa ID #{target_id}.",
                    timestamp=time.time(),
                )
            else:
                ack_json = self._controller.handle_lock_command(cmd.to_json())
                ack = LockTargetAck.from_json(ack_json)
                self.fsm_state = self._controller.state.value
                self.locked_target_id = self._controller.locked_target_id

            self.rx_count += 1
            self.last_rx_time = time.time()
            self.last_ack = json.loads(ack.to_json())
            return ack

    def send_unlock_target(
        self, reason: str = "USER_UNLOCK", timeout_sec: float = 1.5, retries: int = 2
    ) -> LockTargetAck:
        cmd = UnlockTargetCommand(
            command_id=uuid.uuid4().hex[:8],
            timestamp=time.time(),
            reason=reason,
        )
        with self._lock:
            self.tx_count += 1
            if self._controller is not None:
                ack = LockTargetAck.from_json(self._controller.handle_unlock_command(cmd.to_json()))
                self.fsm_state = self._controller.state.value
                self.locked_target_id = self._controller.locked_target_id
            else:
                self.locked_target_id = None
                self.fsm_state = DroneFlightState.SEARCH_ALL_IDS.value
                ack = LockTargetAck(
                    command_id=cmd.command_id,
                    status="ACK_OK",
                    locked_target_id=-1,
                    message="Đã hủy khóa mục tiêu.",
                    timestamp=time.time(),
                )
            self.last_center_offset = None
            self.rx_count += 1
            self.last_rx_time = time.time()
            self.last_ack = json.loads(ack.to_json())
            return ack

    def update_fsm(
        self,
        active_track_ids: list,
        frame_idx: int,
        locked_bbox: Optional[Tuple[int, int, int, int]] = None,
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._controller is not None and self.connected:
                info = self._controller.update_cycle(active_track_ids, frame_idx)
                self.fsm_state = info["state"]
                self.last_action = info["action"]
                self.locked_target_id = self._controller.locked_target_id
            return super().update_fsm(active_track_ids, frame_idx, locked_bbox, frame_shape)


@DroneLinkFactory.register("udp")
class UDPJsonDroneLink(BaseDroneLink):
    """
    Kênh C2 UDP JSON 2 chiều thực tế nối tới ESP32 / Raspberry Pi qua Wi-Fi:
    - Gói PING/PONG đo RTT (ms) & Heartbeat 1 Hz phát hiện mất kết nối (LOST > 3.5s).
    - Gói LOCK_TARGET / UNLOCK_TARGET có định danh command_id + Timeout Retry nhận ACK.
    """

    def __init__(
        self,
        host: str = "192.168.4.1",
        port: int = 14555,
        local_port: int = 0,
        heartbeat_interval: float = 1.0,
        lost_timeout_sec: float = 3.5,
        memory_bank: Any = None,
        **kwargs,
    ):
        super().__init__(memory_bank=memory_bank)
        self.remote_host = str(host).strip() or "192.168.4.1"
        self.remote_port = int(port)
        self.local_port = int(local_port)
        self.heartbeat_interval = max(0.2, float(heartbeat_interval))
        self.lost_timeout_sec = max(1.0, float(lost_timeout_sec))
        self.endpoint = f"udp://{self.remote_host}:{self.remote_port}"

        self._sock: Optional[socket.socket] = None
        self._stop_event = threading.Event()
        self._rx_thread: Optional[threading.Thread] = None
        self._hb_thread: Optional[threading.Thread] = None
        self._pending_lock = threading.Lock()
        self._pending_events: Dict[str, threading.Event] = {}
        self._pending_replies: Dict[str, Dict[str, Any]] = {}
        self._ping_seq = 0
        self._last_rx_mono: float = 0.0

    def _send_json(self, payload: Dict[str, Any]):
        sock = self._sock
        if sock is None:
            raise RuntimeError("Socket UDP chưa khởi tạo.")
        raw = json.dumps(payload).encode("utf-8")
        sock.sendto(raw, (self.remote_host, self.remote_port))
        self.tx_count += 1

    def _rx_loop(self):
        while not self._stop_event.is_set():
            sock = self._sock
            if sock is None:
                break
            try:
                data, _ = sock.recvfrom(65535)
            except socket.timeout:
                if self.connected and self._last_rx_mono > 0:
                    if (time.monotonic() - self._last_rx_mono) > self.lost_timeout_sec:
                        self.link_state = "LOST"
                continue
            except OSError:
                break

            try:
                msg = json.loads(data.decode("utf-8"))
            except Exception:
                continue

            now = time.time()
            self.rx_count += 1
            self.last_rx_time = now
            self._last_rx_mono = time.monotonic()
            self.link_state = "CONNECTED"

            msg_type = str(msg.get("type", "")).upper()
            if msg_type in ("PONG", "HEARTBEAT", "TELEMETRY"):
                sent_ts = msg.get("ts")
                if isinstance(sent_ts, (int, float)):
                    self.rtt_ms = max(0.0, (now - sent_ts) * 1000.0)
                if "fsm_state" in msg:
                    self.fsm_state = str(msg["fsm_state"])
                if "locked_target_id" in msg:
                    lid = msg["locked_target_id"]
                    self.locked_target_id = int(lid) if lid is not None and int(lid) >= 0 else None
                lat, lon = msg.get("lat"), msg.get("lon")
                if isinstance(lat, (int, float)) and isinstance(lon, (int, float)) and -85.0 <= lat <= 85.0 and -180.0 <= lon <= 180.0:
                    self.drone_gps = {
                        "lat": float(lat),
                        "lon": float(lon),
                        "alt": float(msg.get("alt", 0.0) or 0.0),
                        "heading": float(msg.get("heading", 0.0) or 0.0),
                        "speed": float(msg.get("speed", 0.0) or 0.0),
                        "ts": now,
                        "simulated": False,
                    }

            corr_id = str(msg.get("command_id") or msg.get("seq") or "")
            if corr_id:
                with self._pending_lock:
                    ev = self._pending_events.get(corr_id)
                    if ev is not None:
                        self._pending_replies[corr_id] = msg
                        ev.set()

    def _heartbeat_loop(self):
        while not self._stop_event.wait(self.heartbeat_interval):
            if self._sock is None:
                break
            try:
                self._ping_seq += 1
                self._send_json({"type": "PING", "seq": f"hb-{self._ping_seq}", "ts": time.time()})
            except (OSError, RuntimeError):
                self.link_state = "LOST"
            if self._last_rx_mono > 0 and (time.monotonic() - self._last_rx_mono) > self.lost_timeout_sec:
                self.link_state = "LOST"

    def _request_with_retry(
        self,
        corr_id: str,
        payload: Dict[str, Any],
        timeout_sec: float = 1.5,
        retries: int = 2,
    ) -> Optional[Dict[str, Any]]:
        for _ in range(max(1, retries + 1)):
            if self._stop_event.is_set() or self._sock is None:
                return None
            ev = threading.Event()
            with self._pending_lock:
                self._pending_events[corr_id] = ev
                self._pending_replies.pop(corr_id, None)
            try:
                self._send_json(payload)
            except (OSError, RuntimeError):
                with self._pending_lock:
                    self._pending_events.pop(corr_id, None)
                return None

            if ev.wait(timeout=timeout_sec):
                with self._pending_lock:
                    self._pending_events.pop(corr_id, None)
                    rep = self._pending_replies.pop(corr_id, None)
                if rep is not None:
                    return rep
                if self._stop_event.is_set():
                    return None

            with self._pending_lock:
                self._pending_events.pop(corr_id, None)
                self._pending_replies.pop(corr_id, None)
        return None

    def connect(self) -> Dict[str, Any]:
        self.disconnect()
        self.link_state = "CONNECTING"
        self._stop_event.clear()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(0.25)
        self._sock.bind(("0.0.0.0", self.local_port))

        self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self._rx_thread.start()

        ok, rtt = self.ping(timeout_sec=1.5)
        if ok:
            self.connected = True
            self.link_state = "CONNECTED"
            self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
            self._hb_thread.start()
            return {
                "connected": True,
                "mode": self.mode_name,
                "endpoint": self.endpoint,
                "rtt_ms": rtt,
                "message": f"Bắt tay UDP thành công tới {self.endpoint} (RTT {rtt} ms).",
            }

        self.disconnect()
        return {
            "connected": False,
            "mode": self.mode_name,
            "endpoint": self.endpoint,
            "rtt_ms": None,
            "message": f"Không nhận được phản hồi PONG từ {self.endpoint} (kiểm tra IP/Port & Wi-Fi Drone).",
        }

    def disconnect(self) -> None:
        self._stop_event.set()
        # Đánh thức toàn bộ lệnh đang chờ ACK để không bị treo HTTP tới 4.5s
        with self._pending_lock:
            for ev in self._pending_events.values():
                ev.set()
            self._pending_events.clear()
            self._pending_replies.clear()
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
        if self._rx_thread is not None:
            self._rx_thread.join(timeout=0.6)
            self._rx_thread = None
        if self._hb_thread is not None:
            self._hb_thread.join(timeout=0.6)
            self._hb_thread = None
        self.connected = False
        self.link_state = "DISCONNECTED"
        self.rtt_ms = None
        self._last_rx_mono = 0.0
        self.locked_target_id = None
        self.fsm_state = DroneFlightState.SEARCH_ALL_IDS.value
        self.last_center_offset = None

    def ping(self, timeout_sec: float = 1.5) -> Tuple[bool, Optional[float]]:
        if self._sock is None:
            return False, None
        self._ping_seq += 1
        seq = f"ping-{self._ping_seq}"
        t0 = time.perf_counter()
        reply = self._request_with_retry(
            corr_id=seq,
            payload={"type": "PING", "seq": seq, "ts": time.time()},
            timeout_sec=timeout_sec,
            retries=1,
        )
        if reply is None:
            return False, None
        self.rtt_ms = (time.perf_counter() - t0) * 1000.0
        return True, round(self.rtt_ms, 2)

    def send_lock_target(
        self, target_id: int, timeout_sec: float = 1.5, retries: int = 2
    ) -> LockTargetAck:
        cmd = LockTargetCommand(
            command_id=uuid.uuid4().hex[:8],
            target_id=int(target_id),
            timestamp=time.time(),
        )
        payload = json.loads(cmd.to_json())
        payload["type"] = "LOCK_TARGET"
        reply = self._request_with_retry(cmd.command_id, payload, timeout_sec=timeout_sec, retries=retries)
        if reply is None:
            ack = LockTargetAck(
                command_id=cmd.command_id,
                status="ACK_TIMEOUT",
                locked_target_id=-1,
                message=f"Hết thời gian chờ ACK từ {self.endpoint} sau {retries + 1} lần gửi.",
                timestamp=time.time(),
            )
            self.last_ack = json.loads(ack.to_json())
            return ack

        ack = LockTargetAck(
            command_id=str(reply.get("command_id", cmd.command_id)),
            status=str(reply.get("status", "ACK_OK")),
            locked_target_id=int(reply.get("locked_target_id", target_id)),
            message=str(reply.get("message", f"Drone xác nhận khóa ID #{target_id}.")),
            timestamp=float(reply.get("timestamp", time.time())),
        )
        if ack.status == "ACK_OK":
            self.locked_target_id = ack.locked_target_id
            self.fsm_state = DroneFlightState.TARGET_LOCKED.value
            if self.memory_bank is not None:
                self.memory_bank.lock_target(ack.locked_target_id)
                self.memory_bank.mode = "locked_only"
        self.last_ack = json.loads(ack.to_json())
        return ack

    def send_unlock_target(
        self, reason: str = "USER_UNLOCK", timeout_sec: float = 1.5, retries: int = 2
    ) -> LockTargetAck:
        cmd = UnlockTargetCommand(command_id=uuid.uuid4().hex[:8], timestamp=time.time(), reason=reason)
        payload = json.loads(cmd.to_json())
        payload["type"] = "UNLOCK_TARGET"
        reply = self._request_with_retry(cmd.command_id, payload, timeout_sec=timeout_sec, retries=retries)
        if self.memory_bank is not None:
            self.memory_bank.unlock_target()
            self.memory_bank.mode = "all"
        self.locked_target_id = None
        self.fsm_state = DroneFlightState.SEARCH_ALL_IDS.value
        self.last_center_offset = None

        if reply is None:
            ack = LockTargetAck(
                command_id=cmd.command_id,
                status="ACK_TIMEOUT",
                locked_target_id=-1,
                message="Đã hủy khóa cục bộ (không nhận được ACK từ Drone).",
                timestamp=time.time(),
            )
        else:
            ack = LockTargetAck(
                command_id=str(reply.get("command_id", cmd.command_id)),
                status=str(reply.get("status", "ACK_OK")),
                locked_target_id=-1,
                message=str(reply.get("message", "Drone xác nhận hủy khóa mục tiêu.")),
                timestamp=float(reply.get("timestamp", time.time())),
            )
        self.last_ack = json.loads(ack.to_json())
        return ack


# =============================================================================
# CƠ CHẾ A + B: TỰ ĐỘNG QUÉT THIẾT BỊ DRONE (UDP BROADCAST + WI-FI SSID)
# =============================================================================

_DRONE_SSID_PATTERN = re.compile(
    r"(uav|drone|esp32|esp[_-]|sar[_-]?|fpv|dji|tello|pixhawk|ardupilot|px4)",
    re.IGNORECASE,
)


def _collect_broadcast_targets() -> List[str]:
    """Thu thập danh sách địa chỉ đích UDP (localhost + global broadcast + subnet LAN/Radmin/AP)."""
    targets = ["127.0.0.1", "255.255.255.255", "192.168.4.255"]
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            parts = ip.split(".")
            if len(parts) == 4 and not ip.startswith("127."):
                subnet_bcast = f"{parts[0]}.{parts[1]}.{parts[2]}.255"
                if subnet_bcast not in targets:
                    targets.append(subnet_bcast)
    except OSError:
        pass
    return targets


def discover_udp_drones(
    port: int = 14555,
    timeout_sec: float = 1.2,
    targets: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Cơ chế A — Quét tự động các thiết bị Drone/ESP32/Pi/MATLAB trong mạng LAN, Radmin VPN và localhost.

    Phát gói JSON `DISCOVER_UAV` tới các địa chỉ broadcast và lắng nghe phản hồi
    `UAV_ANNOUNCE` (hoặc `PONG`) tự khai báo tên thiết bị, vai trò, IP và Port.
    """
    port = int(port)
    probe_targets = list(targets) if targets is not None else _collect_broadcast_targets()
    found: Dict[Tuple[str, int], Dict[str, Any]] = {}

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", 0))
        sock.settimeout(0.15)

        t_send = time.perf_counter()
        probe = json.dumps({"type": "DISCOVER_UAV", "ts": time.time(), "version": "1.2"}).encode("utf-8")
        for dst in probe_targets:
            try:
                sock.sendto(probe, (dst, port))
            except OSError:
                continue

        deadline = time.monotonic() + max(0.2, float(timeout_sec))
        while time.monotonic() < deadline:
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break

            try:
                msg = json.loads(data.decode("utf-8"))
            except Exception:
                continue

            mtype = str(msg.get("type", "")).upper()
            if mtype not in ("UAV_ANNOUNCE", "PONG"):
                continue

            host = str(msg.get("host") or addr[0])
            dev_port = int(msg.get("port") or addr[1])
            key = (host, dev_port)
            if key in found:
                continue

            rtt_ms = max(0.0, (time.perf_counter() - t_send) * 1000.0)
            found[key] = {
                "kind": "udp",
                "name": str(msg.get("name") or f"UAV-{host}"),
                "role": str(msg.get("role") or "drone"),
                "firmware": str(msg.get("firmware") or ""),
                "host": host,
                "port": dev_port,
                "rtt_ms": round(rtt_ms, 2),
                "fsm_state": str(msg.get("fsm_state") or "SEARCH_ALL_IDS"),
            }
    finally:
        sock.close()

    return sorted(found.values(), key=lambda d: (d["rtt_ms"], d["name"]))


def parse_netsh_wlan_networks(output: str) -> List[Dict[str, Any]]:
    """Phân tích đầu ra `netsh wlan show networks mode=bssid` thành danh sách Wi-Fi SSID sạch."""
    networks: Dict[str, Dict[str, Any]] = {}
    current_ssid: Optional[str] = None
    current_auth: str = ""

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_ssid = re.match(r"^SSID\s+\d+\s*:\s*(.*)$", line, re.IGNORECASE)
        if m_ssid:
            ssid = m_ssid.group(1).strip()
            current_ssid = ssid if ssid else None
            current_auth = ""
            if current_ssid and current_ssid not in networks:
                networks[current_ssid] = {
                    "ssid": current_ssid,
                    "signal": 0,
                    "auth": "",
                    "secured": True,
                    "saved": False,
                    "is_drone_ap": bool(_DRONE_SSID_PATTERN.search(current_ssid)),
                }
            continue
        if not current_ssid:
            continue

        m_auth = re.match(r"^(?:Authentication|Xác thực)\s*:\s*(.+)$", line, re.IGNORECASE)
        if m_auth:
            current_auth = m_auth.group(1).strip()
            networks[current_ssid]["auth"] = current_auth
            networks[current_ssid]["secured"] = not current_auth.lower().startswith("open")
            continue

        m_sig = re.match(r"^(?:Signal|Tín hiệu)\s*:\s*(\d+)\s*%", line, re.IGNORECASE)
        if m_sig:
            sig = int(m_sig.group(1))
            if sig > networks[current_ssid]["signal"]:
                networks[current_ssid]["signal"] = sig

    # Đưa các Wi-Fi mang tên Drone/ESP32 lên đầu, sau đó sắp theo cường độ sóng giảm dần
    return sorted(
        networks.values(),
        key=lambda n: (not n["is_drone_ap"], -n["signal"], n["ssid"].lower()),
    )


def _parse_current_ssid(output: str) -> str:
    for raw_line in output.splitlines():
        line = raw_line.strip()
        m = re.match(r"^SSID\s*:\s*(.+)$", line, re.IGNORECASE)
        if m and not line.upper().startswith("BSSID"):
            return m.group(1).strip()
    return ""


def _parse_saved_profiles(output: str) -> Set[str]:
    profiles: Set[str] = set()
    for raw_line in output.splitlines():
        line = raw_line.strip()
        m = re.match(r"^(?:All User Profile|Current User Profile|Hồ sơ người dùng.*)\s*:\s*(.+)$", line, re.IGNORECASE)
        if m:
            profiles.add(m.group(1).strip())
    return profiles


def _build_wlan_profile_xml(ssid: str, password: Optional[str] = None) -> str:
    """Tạo XML WLANProfile chuẩn Windows (WPA2-PSK AES khi có mật khẩu, hoặc Open khi không mật khẩu)."""
    safe_ssid = xml_escape(ssid)
    hex_ssid = ssid.encode("utf-8").hex().upper()
    if password:
        safe_key = xml_escape(password)
        security_xml = f"""        <security>
            <authEncryption>
                <authentication>WPA2PSK</authentication>
                <encryption>AES</encryption>
                <useOneX>false</useOneX>
            </authEncryption>
            <sharedKey>
                <keyType>passPhrase</keyType>
                <protected>false</protected>
                <keyMaterial>{safe_key}</keyMaterial>
            </sharedKey>
        </security>"""
    else:
        security_xml = """        <security>
            <authEncryption>
                <authentication>open</authentication>
                <encryption>none</encryption>
                <useOneX>false</useOneX>
            </authEncryption>
        </security>"""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<WLANProfile xmlns="http://www.microsoft.com/networking/WLAN/profile/v1">
    <name>{safe_ssid}</name>
    <SSIDConfig>
        <SSID>
            <hex>{hex_ssid}</hex>
            <name>{safe_ssid}</name>
        </SSID>
    </SSIDConfig>
    <connectionType>ESS</connectionType>
    <connectionMode>manual</connectionMode>
    <MSM>
{security_xml}
    </MSM>
</WLANProfile>
"""


def scan_wifi_networks(
    timeout_sec: float = 4.0,
    command_runner: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """
    Cơ chế B — Quét danh sách Wi-Fi SSID xung quanh trên Windows (hỗ trợ phát hiện Drone/ESP32 SoftAP,
    trạng thái đã lưu profile và trạng thái bảo mật WPA2/Open).
    """
    if command_runner is None and sys.platform != "win32":
        return {"supported": False, "current_ssid": "", "networks": [], "message": "Chỉ hỗ trợ quét Wi-Fi qua netsh trên Windows."}

    runner = command_runner or subprocess.run
    try:
        res_net = runner(
            ["netsh", "wlan", "show", "networks", "mode=bssid"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            shell=False,
        )
        res_cur = runner(
            ["netsh", "wlan", "show", "interfaces"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            shell=False,
        )
        res_prof = runner(
            ["netsh", "wlan", "show", "profiles"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            shell=False,
        )
        if res_net.returncode != 0:
            return {
                "supported": True,
                "current_ssid": "",
                "networks": [],
                "message": (res_net.stderr or res_net.stdout or "Không thể quét card Wi-Fi.").strip(),
            }
        networks = parse_netsh_wlan_networks(res_net.stdout or "")
        current_ssid = _parse_current_ssid(res_cur.stdout or "") if res_cur.returncode == 0 else ""
        saved_profiles = _parse_saved_profiles(res_prof.stdout or "") if res_prof.returncode == 0 else set()
        for item in networks:
            item["connected"] = bool(current_ssid and item["ssid"] == current_ssid)
            item["saved"] = item["ssid"] in saved_profiles
        return {
            "supported": True,
            "current_ssid": current_ssid,
            "networks": networks,
            "message": "",
        }
    except Exception as exc:
        return {"supported": False, "current_ssid": "", "networks": [], "message": str(exc)}


def connect_wifi_ssid(
    ssid: str,
    password: Optional[str] = None,
    auth: Optional[str] = None,
    timeout_sec: float = 8.0,
    command_runner: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """
    Cơ chế B — Kết nối laptop Windows vào một Wi-Fi SSID (hỗ trợ cả Wi-Fi có mật khẩu WPA2-PSK lẫn Open).
    File XML tạm chứa profile được xóa ngay lập tức sau khi nạp vào Windows WLAN Service.
    """
    clean_ssid = str(ssid or "").strip()
    if not clean_ssid or len(clean_ssid) > 64 or any(ch in clean_ssid for ch in ("\r", "\n", "\x00")):
        return {"ok": False, "message": "Tên Wi-Fi SSID không hợp lệ.", "suggested_host": "192.168.4.1"}

    clean_pw = str(password) if password is not None else ""
    if clean_pw and (len(clean_pw) < 8 or len(clean_pw) > 63):
        return {
            "ok": False,
            "needs_password": True,
            "ssid": clean_ssid,
            "suggested_host": "192.168.4.1",
            "message": "Mật khẩu Wi-Fi WPA2 cần từ 8 đến 63 ký tự.",
        }

    if command_runner is None and sys.platform != "win32":
        return {"ok": False, "message": "Chức năng bắt Wi-Fi trực tiếp chỉ hỗ trợ trên Windows.", "suggested_host": "192.168.4.1"}

    runner = command_runner or subprocess.run

    def _add_profile(pw: Optional[str]) -> Tuple[bool, str]:
        xml_text = _build_wlan_profile_xml(clean_ssid, password=pw)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", encoding="utf-8", delete=False) as tf:
                tf.write(xml_text)
                tmp_path = tf.name
            res_add = runner(
                ["netsh", "wlan", "add", "profile", f"filename={tmp_path}", "user=current"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                shell=False,
            )
            return (res_add.returncode == 0, (res_add.stdout or res_add.stderr or "").strip())
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    try:
        is_open = bool(auth and str(auth).strip().lower().startswith("open"))
        if clean_pw:
            ok_add, add_msg = _add_profile(clean_pw)
            if not ok_add:
                return {
                    "ok": False,
                    "needs_password": True,
                    "ssid": clean_ssid,
                    "suggested_host": "192.168.4.1",
                    "message": f"Không thể lưu hồ sơ Wi-Fi '{clean_ssid}': {add_msg}",
                }

        res = runner(
            ["netsh", "wlan", "connect", f"name={clean_ssid}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            shell=False,
        )
        out = (res.stdout or res.stderr or "").strip()

        # Nếu là Wi-Fi Open chưa có profile -> tự tạo profile Open rồi kết nối lại
        if res.returncode != 0 and not clean_pw and is_open:
            ok_add, _ = _add_profile(None)
            if ok_add:
                res = runner(
                    ["netsh", "wlan", "connect", f"name={clean_ssid}"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_sec,
                    shell=False,
                )
                out = (res.stdout or res.stderr or "").strip()

        if res.returncode == 0:
            return {
                "ok": True,
                "ssid": clean_ssid,
                "suggested_host": "192.168.4.1",
                "message": f"Đã kết nối Wi-Fi '{clean_ssid}'. Đang dò Drone UDP…",
            }
        return {
            "ok": False,
            "needs_password": not is_open,
            "ssid": clean_ssid,
            "suggested_host": "192.168.4.1",
            "message": f"Wi-Fi '{clean_ssid}' yêu cầu mật khẩu hoặc chưa lưu trên Windows.",
        }
    except Exception as exc:
        return {"ok": False, "ssid": clean_ssid, "suggested_host": "192.168.4.1", "message": str(exc)}

