"""
Tầng Model — Giao diện Kênh Truyền Tín Hiệu 2 Chiều GCS <-> Drone (`BaseDroneLink`, `DroneLinkFactory`,
`LocalMockDroneLink`) và đăng ký `UDPJsonDroneLink`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Type
import uuid

from src.config import DEFAULT_COAST_TIMEOUT_SEC
from src.models.c2.protocol import (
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
        self.link_state: str = "DISCONNECTED"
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
        pass

    def attach_memory_bank(self, memory_bank: Any) -> None:
        self.memory_bank = memory_bank

    @abstractmethod
    def connect(self) -> Dict[str, Any]: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def ping(self, timeout_sec: float = 1.5) -> Tuple[bool, Optional[float]]: ...

    @abstractmethod
    def send_lock_target(self, target_id: int, timeout_sec: float = 1.5, retries: int = 2) -> LockTargetAck: ...

    @abstractmethod
    def send_unlock_target(self, reason: str = "USER_UNLOCK", timeout_sec: float = 1.5, retries: int = 2) -> LockTargetAck: ...

    def update_fsm(
        self,
        active_track_ids: list,
        frame_idx: int,
        locked_bbox: Optional[Tuple[int, int, int, int]] = None,
        frame_shape: Optional[Tuple[int, int]] = None,
        dt: Optional[float] = None,
    ) -> Dict[str, Any]:
        if (
            self.locked_target_id is not None
            and self.fsm_state == DroneFlightState.TARGET_LOCKED.value
            and frame_shape is not None
            and locked_bbox is not None
        ):
            self.last_center_offset = compute_center_offset(locked_bbox, frame_shape[1], frame_shape[0])
        else:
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
    """Registry khởi tạo driver C2 theo tên (`mock`, `udp`, mở rộng `mavlink`...)."""

    _REGISTRY: Dict[str, Type[BaseDroneLink]] = {}

    @classmethod
    def register(cls, mode_name: str):
        def decorator(subclass: Type[BaseDroneLink]):
            subclass.mode_name = mode_name.lower()
            cls._REGISTRY[mode_name.lower()] = subclass
            return subclass

        return decorator

    @classmethod
    def list_registered(cls) -> List[str]:
        return sorted(cls._REGISTRY.keys())

    @classmethod
    def create(cls, mode: str = "mock", **kwargs) -> BaseDroneLink:
        key = (mode or "mock").strip().lower()
        if key not in cls._REGISTRY:
            raise ValueError(f"Giao thức C2 '{mode}' không hỗ trợ. Khả dụng: {', '.join(cls._REGISTRY)}")
        return cls._REGISTRY[key](**kwargs)


@DroneLinkFactory.register("mock")
class LocalMockDroneLink(BaseDroneLink):
    """Trình mô phỏng Drone cục bộ gắn `TargetMissionController` + quỹ đạo GPS tuần tra vòng tròn."""

    def __init__(
        self,
        memory_bank: Any = None,
        search_timeout_seconds: float = 12.0,
        coast_timeout_seconds: float = DEFAULT_COAST_TIMEOUT_SEC,
        **kwargs,
    ):
        super().__init__(memory_bank=memory_bank)
        self.endpoint = "local://mock-drone"
        self._search_timeout = search_timeout_seconds
        self._coast_timeout = max(0.0, float(coast_timeout_seconds))
        self._controller: Optional[TargetMissionController] = (
            TargetMissionController(
                memory_bank,
                search_timeout_seconds=search_timeout_seconds,
                coast_timeout_seconds=self._coast_timeout,
            )
            if memory_bank is not None
            else None
        )
        self._lock = threading.RLock()
        self._home_lat = 10.7769
        self._home_lon = 106.7009
        self._start_ts = time.monotonic()

    def set_home_anchor(self, lat: float, lon: float) -> None:
        if -85.0 <= lat <= 85.0 and -180.0 <= lon <= 180.0:
            self._home_lat, self._home_lon = float(lat), float(lon)

    def _simulate_orbit_gps(self) -> Dict[str, Any]:
        angle = (time.monotonic() - self._start_ts) * 0.22
        radius_m = 45.0
        dlat = (radius_m * math.cos(angle)) / 111320.0
        dlon = (radius_m * math.sin(angle)) / (111320.0 * max(0.2, math.cos(math.radians(self._home_lat))))
        return {
            "lat": round(self._home_lat + dlat, 7),
            "lon": round(self._home_lon + dlon, 7),
            "alt": 28.0,
            "heading": round((math.degrees(angle) + 90.0) % 360.0, 1),
            "speed": 6.5,
            "ts": time.time(),
            "simulated": True,
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            if self.connected:
                self.drone_gps = self._simulate_orbit_gps()
            return super().get_status()

    def attach_memory_bank(self, memory_bank: Any) -> None:
        super().attach_memory_bank(memory_bank)
        with self._lock:
            if memory_bank is not None:
                self._controller = TargetMissionController(
                    memory_bank,
                    search_timeout_seconds=self._search_timeout,
                    coast_timeout_seconds=self._coast_timeout,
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
            _ = json.loads(json.dumps({"type": "PING", "ts": time.time()}))
            self.rx_count += 1
            self.last_rx_time = time.time()
            self.rtt_ms = max(0.3, (time.perf_counter() - t0) * 1000.0)
            self.link_state = "CONNECTED"
            return True, round(self.rtt_ms, 2)

    def send_lock_target(self, target_id: int, timeout_sec: float = 1.5, retries: int = 2) -> LockTargetAck:
        cmd = LockTargetCommand(command_id=uuid.uuid4().hex[:8], target_id=int(target_id), timestamp=time.time())
        with self._lock:
            self.tx_count += 1
            if not self.connected:
                ack = LockTargetAck(
                    command_id=cmd.command_id, status="ACK_REJECTED", locked_target_id=-1,
                    message="Chưa kết nối kênh tín hiệu Drone (hãy bấm Kết nối trước).", timestamp=time.time(),
                )
            elif self._controller is None:
                self.locked_target_id = int(target_id)
                self.fsm_state = DroneFlightState.TARGET_LOCKED.value
                ack = LockTargetAck(
                    command_id=cmd.command_id, status="ACK_OK", locked_target_id=int(target_id),
                    message=f"Mock Drone xác nhận khóa ID #{target_id}.", timestamp=time.time(),
                )
            else:
                ack = LockTargetAck.from_json(self._controller.handle_lock_command(cmd.to_json()))
                self.fsm_state = self._controller.state.value
                self.locked_target_id = self._controller.locked_target_id

            self.rx_count += 1
            self.last_rx_time = time.time()
            self.last_ack = ack.to_dict()
            return ack

    def send_unlock_target(self, reason: str = "USER_UNLOCK", timeout_sec: float = 1.5, retries: int = 2) -> LockTargetAck:
        cmd = UnlockTargetCommand(command_id=uuid.uuid4().hex[:8], timestamp=time.time(), reason=reason)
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
                    command_id=cmd.command_id, status="ACK_OK", locked_target_id=-1,
                    message="Đã hủy khóa mục tiêu.", timestamp=time.time(),
                )
            self.last_center_offset = None
            self.rx_count += 1
            self.last_rx_time = time.time()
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
        with self._lock:
            if self._controller is not None and self.connected:
                info = self._controller.update_cycle(active_track_ids, frame_idx, dt=dt)
                self.fsm_state = info["state"]
                self.last_action = info["action"]
                self.locked_target_id = self._controller.locked_target_id
            return super().update_fsm(active_track_ids, frame_idx, locked_bbox, frame_shape, dt=dt)


from src.models.c2.udp_transport import UDPJsonDroneLink  # noqa: E402

__all__ = ["BaseDroneLink", "DroneLinkFactory", "LocalMockDroneLink", "UDPJsonDroneLink"]
