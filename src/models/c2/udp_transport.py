"""
Tầng Model — Kênh C2 UDP JSON 2 chiều thực tế nối tới ESP32 / Raspberry Pi qua Wi-Fi (`UDPJsonDroneLink`).
Dùng bộ đếm nguyên tử `itertools.count(1)` và bảo vệ self-join an toàn đa luồng.
"""

from __future__ import annotations

import itertools
import json
import socket
import threading
import time
from typing import Any, Dict, Optional, Tuple
import uuid

from src.config import DEFAULT_COAST_TIMEOUT_SEC
from src.models.c2.protocol import (
    DroneFlightState,
    LockFSMCore,
    LockTargetAck,
    LockTargetCommand,
    UnlockTargetCommand,
)
from src.models.c2.transports import BaseDroneLink, DroneLinkFactory


@DroneLinkFactory.register("udp")
class UDPJsonDroneLink(BaseDroneLink):
    """Kênh C2 UDP JSON 2 chiều thực tế nối tới ESP32 / Raspberry Pi qua Wi-Fi."""

    def __init__(
        self,
        host: str = "192.168.4.1",
        port: int = 14555,
        local_port: int = 0,
        heartbeat_interval: float = 1.0,
        lost_timeout_sec: float = 3.5,
        memory_bank: Any = None,
        offset_send_hz: float = 20.0,
        coast_timeout_seconds: float = DEFAULT_COAST_TIMEOUT_SEC,
        search_timeout_seconds: float = 12.0,
        **kwargs,
    ):
        super().__init__(memory_bank=memory_bank)
        self.remote_host = str(host).strip() or "192.168.4.1"
        self.remote_port = int(port)
        self.local_port = int(local_port)
        self.heartbeat_interval = max(0.2, float(heartbeat_interval))
        self.lost_timeout_sec = max(1.0, float(lost_timeout_sec))
        self._offset_min_interval: float = 1.0 / max(1.0, float(offset_send_hz))
        self._fsm = LockFSMCore(
            coast_timeout_seconds=coast_timeout_seconds,
            search_timeout_seconds=search_timeout_seconds,
        )
        self.endpoint = f"udp://{self.remote_host}:{self.remote_port}"

        self._sock: Optional[socket.socket] = None
        self._stop_event = threading.Event()
        self._rx_thread: Optional[threading.Thread] = None
        self._hb_thread: Optional[threading.Thread] = None
        self._pending_lock = threading.Lock()
        self._pending_events: Dict[str, threading.Event] = {}
        self._pending_replies: Dict[str, Dict[str, Any]] = {}
        self._ping_counter = itertools.count(1)
        self._last_rx_mono: float = 0.0
        self._last_offset_tx_mono: float = 0.0

    def _send_json(self, payload: Dict[str, Any]) -> None:
        sock = self._sock
        if sock is None:
            raise RuntimeError("Socket UDP chưa khởi tạo.")
        sock.sendto(json.dumps(payload).encode("utf-8"), (self.remote_host, self.remote_port))
        self.tx_count += 1

    def _handle_rx_message(self, msg: Dict[str, Any], now: float) -> None:
        msg_type = str(msg.get("type", "")).upper()
        if msg_type in ("PONG", "HEARTBEAT", "TELEMETRY"):
            sent_ts = msg.get("ts")
            if isinstance(sent_ts, (int, float)):
                self.rtt_ms = max(0.0, (now - sent_ts) * 1000.0)
            if "fsm_state" in msg and self.locked_target_id is None:
                self.fsm_state = str(msg["fsm_state"])
            if "locked_target_id" in msg:
                lid = msg["locked_target_id"]
                self.locked_target_id = int(lid) if lid is not None and int(lid) >= 0 else None
                if self.locked_target_id is None:
                    self._fsm.on_unlock()
            lat, lon = msg.get("lat"), msg.get("lon")
            if (
                isinstance(lat, (int, float))
                and isinstance(lon, (int, float))
                and -85.0 <= lat <= 85.0
                and -180.0 <= lon <= 180.0
            ):
                self.drone_gps = {
                    "lat": float(lat), "lon": float(lon),
                    "alt": float(msg.get("alt", 0.0) or 0.0),
                    "heading": float(msg.get("heading", 0.0) or 0.0),
                    "speed": float(msg.get("speed", 0.0) or 0.0),
                    "ts": now, "simulated": False,
                }

        corr_id = str(msg.get("command_id") or msg.get("seq") or "")
        if corr_id:
            with self._pending_lock:
                ev = self._pending_events.get(corr_id)
                if ev is not None:
                    self._pending_replies[corr_id] = msg
                    ev.set()

    def _rx_loop(self) -> None:
        while not self._stop_event.is_set():
            sock = self._sock
            if sock is None:
                break
            try:
                data, _ = sock.recvfrom(65535)
            except socket.timeout:
                if self.connected and self._last_rx_mono > 0 and (time.monotonic() - self._last_rx_mono) > self.lost_timeout_sec:
                    self.link_state = "LOST"
                continue
            except ConnectionResetError:
                # Windows Winsock báo WinError 10054 khi nhận ICMP Port Unreachable thoáng qua trên UDP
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
            self._handle_rx_message(msg, now)

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(self.heartbeat_interval):
            if self._sock is None:
                break
            try:
                seq_num = next(self._ping_counter)
                self._send_json({"type": "PING", "seq": f"hb-{seq_num}", "ts": time.time()})
            except (OSError, RuntimeError):
                self.link_state = "LOST"
            if self._last_rx_mono > 0 and (time.monotonic() - self._last_rx_mono) > self.lost_timeout_sec:
                self.link_state = "LOST"

    def _request_with_retry(
        self, corr_id: str, payload: Dict[str, Any], timeout_sec: float = 1.5, retries: int = 2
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

        self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True, name="UDPDroneRx")
        self._rx_thread.start()

        ok, rtt = self.ping(timeout_sec=1.5)
        if ok:
            self.connected = True
            self.link_state = "CONNECTED"
            self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True, name="UDPDroneHB")
            self._hb_thread.start()
            return {
                "connected": True, "mode": self.mode_name, "endpoint": self.endpoint,
                "rtt_ms": rtt, "message": f"Bắt tay UDP thành công tới {self.endpoint} (RTT {rtt} ms).",
            }

        self.disconnect()
        return {
            "connected": False, "mode": self.mode_name, "endpoint": self.endpoint, "rtt_ms": None,
            "message": f"Không nhận được phản hồi PONG từ {self.endpoint} (kiểm tra IP/Port & Wi-Fi Drone).",
        }

    def disconnect(self) -> None:
        self._stop_event.set()
        with self._pending_lock:
            for ev in self._pending_events.values():
                ev.set()
            self._pending_events.clear()
            self._pending_replies.clear()
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
        cur_t = threading.current_thread()
        for attr in ("_rx_thread", "_hb_thread"):
            t = getattr(self, attr)
            setattr(self, attr, None)
            if t is not None and t is not cur_t:
                t.join(timeout=0.6)
        self.connected = False
        self.link_state = "DISCONNECTED"
        self.rtt_ms = None
        self._last_rx_mono = 0.0
        self._last_offset_tx_mono = 0.0
        self.locked_target_id = None
        self._fsm.on_unlock()
        self.fsm_state = DroneFlightState.SEARCH_ALL_IDS.value
        self.last_center_offset = None

    def ping(self, timeout_sec: float = 1.5) -> Tuple[bool, Optional[float]]:
        if self._sock is None:
            return False, None
        seq = f"ping-{next(self._ping_counter)}"
        t0 = time.perf_counter()
        reply = self._request_with_retry(seq, {"type": "PING", "seq": seq, "ts": time.time()}, timeout_sec=timeout_sec, retries=1)
        if reply is None:
            return False, None
        self.rtt_ms = (time.perf_counter() - t0) * 1000.0
        return True, round(self.rtt_ms, 2)

    def send_lock_target(self, target_id: int, timeout_sec: float = 1.5, retries: int = 2) -> LockTargetAck:
        cmd = LockTargetCommand(command_id=uuid.uuid4().hex[:8], target_id=int(target_id), timestamp=time.time())
        payload = cmd.to_dict()
        payload["type"] = "LOCK_TARGET"
        reply = self._request_with_retry(cmd.command_id, payload, timeout_sec=timeout_sec, retries=retries)
        if reply is None:
            ack = LockTargetAck(
                command_id=cmd.command_id, status="ACK_TIMEOUT", locked_target_id=-1,
                message=f"Hết thời gian chờ ACK từ {self.endpoint} sau {retries + 1} lần gửi.", timestamp=time.time(),
            )
            self.last_ack = ack.to_dict()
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
            self._fsm.on_lock()
            self.fsm_state = self._fsm.state.value
            if self.memory_bank is not None:
                self.memory_bank.lock_target(ack.locked_target_id)
                self.memory_bank.mode = "locked_only"
        self.last_ack = ack.to_dict()
        return ack

    def send_unlock_target(self, reason: str = "USER_UNLOCK", timeout_sec: float = 1.5, retries: int = 2) -> LockTargetAck:
        cmd = UnlockTargetCommand(command_id=uuid.uuid4().hex[:8], timestamp=time.time(), reason=reason)
        payload = cmd.to_dict()
        payload["type"] = "UNLOCK_TARGET"
        reply = self._request_with_retry(cmd.command_id, payload, timeout_sec=timeout_sec, retries=retries)
        if self.memory_bank is not None:
            self.memory_bank.unlock_target()
            self.memory_bank.mode = "all"
        self.locked_target_id = None
        self._fsm.on_unlock()
        self.fsm_state = DroneFlightState.SEARCH_ALL_IDS.value
        self.last_center_offset = None

        if reply is None:
            ack = LockTargetAck(
                command_id=cmd.command_id, status="ACK_TIMEOUT", locked_target_id=-1,
                message="Đã hủy khóa cục bộ (không nhận được ACK từ Drone).", timestamp=time.time(),
            )
        else:
            ack = LockTargetAck(
                command_id=str(reply.get("command_id", cmd.command_id)),
                status=str(reply.get("status", "ACK_OK")),
                locked_target_id=-1,
                message=str(reply.get("message", "Drone xác nhận hủy khóa mục tiêu.")),
                timestamp=float(reply.get("timestamp", time.time())),
            )
        self.last_ack = ack.to_dict()
        return ack

    def update_fsm(
        self,
        active_track_ids: list,
        frame_idx: int,
        locked_bbox: Optional[Tuple[int, int, int, int]] = None,
        frame_shape: Optional[Tuple[int, int]] = None,
        dt: Optional[float] = None,
    ) -> Dict[str, Any]:
        if self.connected and self.locked_target_id is not None:
            target_seen = self.locked_target_id in active_track_ids and locked_bbox is not None
            info = self._fsm.step(target_seen, dt=dt, target_id=self.locked_target_id)
            self.fsm_state = info["state"]
            self.last_action = info["action"]
        res = super().update_fsm(
            active_track_ids,
            frame_idx,
            locked_bbox=locked_bbox,
            frame_shape=frame_shape,
            dt=dt,
        )
        if (
            self.connected
            and self._sock is not None
            and self.locked_target_id is not None
            and self.fsm_state == DroneFlightState.TARGET_LOCKED.value
            and locked_bbox is not None
            and self.last_center_offset is not None
        ):
            now_mono = time.monotonic()
            if now_mono - self._last_offset_tx_mono >= self._offset_min_interval:
                self._last_offset_tx_mono = now_mono
                off = self.last_center_offset
                dx = max(-1.0, min(1.0, float(off.get("dx", 0.0))))
                dy = max(-1.0, min(1.0, float(off.get("dy", 0.0))))
                payload = {
                    "type": "TARGET_OFFSET",
                    "target_id": int(self.locked_target_id),
                    "dx": round(dx, 4),
                    "dy": round(dy, 4),
                    "dx_px": float(off.get("dx_px", 0.0)),
                    "dy_px": float(off.get("dy_px", 0.0)),
                    "fsm_state": self.fsm_state,
                    "frame_idx": int(frame_idx),
                    "ts": time.time(),
                }
                try:
                    self._send_json(payload)
                except (OSError, RuntimeError):
                    pass
        return res
