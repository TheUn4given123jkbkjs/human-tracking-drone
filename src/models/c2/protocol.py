"""
Tầng Model — Giao thức Khóa Mục tiêu (`LockTargetCommand`, `UnlockTargetCommand`, `LockTargetAck`)
và Máy trạng thái Nhiệm vụ Bán tự hành 4 trạng thái (`DroneFlightState`, `TargetMissionController`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
import time
from typing import Any, Dict, List, Optional, Tuple


class DroneFlightState(str, Enum):
    """Trạng thái điều khiển của UAV trong nhiệm vụ bám vết."""

    SEARCH_ALL_IDS = "SEARCH_ALL_IDS"
    TARGET_LOCKED = "TARGET_LOCKED"
    TARGET_LOST_SPIN_SEARCH = "TARGET_LOST_SPIN_SEARCH"
    STANDBY_HOVER = "STANDBY_HOVER"


@dataclass
class LockTargetCommand:
    """Gói tin chỉ lệnh khóa mục tiêu từ Ground Station gửi tới Drone."""

    command_id: str
    target_id: int
    timestamp: float
    mode: str = "SEMI_AUTONOMOUS"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, json_str: str) -> "LockTargetCommand":
        return cls(**json.loads(json_str))


@dataclass
class UnlockTargetCommand:
    """Gói tin chỉ lệnh hủy khóa mục tiêu từ Ground Station gửi tới Drone."""

    command_id: str
    timestamp: float
    reason: str = "USER_UNLOCK"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, json_str: str) -> "UnlockTargetCommand":
        return cls(**json.loads(json_str))


@dataclass
class LockTargetAck:
    """Gói tin phản hồi (ACK) từ Drone xác nhận đã khóa / hủy khóa mục tiêu."""

    command_id: str
    status: str
    locked_target_id: int
    message: str
    timestamp: float
    initial_bbox: Optional[Tuple[int, int, int, int]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, json_str: str) -> "LockTargetAck":
        return cls(**json.loads(json_str))


def compute_center_offset(
    bbox: Optional[Tuple[int, int, int, int]],
    frame_width: int,
    frame_height: int,
) -> Optional[Dict[str, float]]:
    """Tính vector sai lệch tâm mục tiêu so với tâm khung hình `dx, dy ∈ [-1.0, 1.0]`."""
    if bbox is None or frame_width <= 0 or frame_height <= 0:
        return None
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half_w, half_h = frame_width / 2.0, frame_height / 2.0
    return {
        "dx": round(float((cx - half_w) / half_w), 4),
        "dy": round(float((cy - half_h) / half_h), 4),
        "dx_px": round(float(cx - half_w), 1),
        "dy_px": round(float(cy - half_h), 1),
    }


class TargetMissionController:
    """Bộ điều phối nhiệm vụ FSM 4 trạng thái mô phỏng trên Companion Computer (Pi 5 / ESP32)."""

    def __init__(
        self,
        memory_bank: Any,
        search_timeout_seconds: float = 12.0,
        yaw_rate_deg_per_sec: float = 30.0,
    ):
        self.memory_bank = memory_bank
        self.search_timeout_seconds = search_timeout_seconds
        self.yaw_rate_deg_per_sec = yaw_rate_deg_per_sec

        self.state: DroneFlightState = DroneFlightState.SEARCH_ALL_IDS
        self.locked_target_id: Optional[int] = None
        self.last_seen_target_time: float = time.monotonic()
        self.spin_search_start_time: Optional[float] = None
        print(f"[*] [TargetMissionController] Khởi tạo FSM: Trạng thái ban đầu = {self.state.value}")

    def handle_lock_command(self, cmd_json: str) -> str:
        cmd = LockTargetCommand.from_json(cmd_json)
        print(f"\n[GCS -> Pi5] NHẬN LỆNH KHÓA: ID #{cmd.target_id} (Cmd ID: {cmd.command_id})")

        if self.memory_bank.lock_target(cmd.target_id):
            self.locked_target_id = cmd.target_id
            self.state = DroneFlightState.TARGET_LOCKED
            self.memory_bank.mode = "locked_only"
            self.last_seen_target_time = time.monotonic()
            target_mem = self.memory_bank.active_tracks.get(cmd.target_id) or self.memory_bank.lost_tracks.get(cmd.target_id)
            ack = LockTargetAck(
                command_id=cmd.command_id,
                status="ACK_OK",
                locked_target_id=cmd.target_id,
                message=f"Xác nhận khóa mục tiêu ID #{cmd.target_id}. Khởi động chế độ Bán tự hành.",
                timestamp=time.time(),
                initial_bbox=target_mem.last_bbox if target_mem else None,
            )
            print(f"[Pi5 -> GCS] PHẢN HỒI ACK_OK: Đã khóa ID #{cmd.target_id} thành công!")
        else:
            ack = LockTargetAck(
                command_id=cmd.command_id,
                status="ACK_REJECTED",
                locked_target_id=cmd.target_id,
                message=f"Từ chối: Không tìm thấy ID #{cmd.target_id} trong bộ nhớ.",
                timestamp=time.time(),
            )
            print(f"[Pi5 -> GCS] PHẢN HỒI ACK_REJECTED: ID #{cmd.target_id} không tồn tại!")
        return ack.to_json()

    def handle_unlock_command(self, cmd_json: str) -> str:
        cmd = UnlockTargetCommand.from_json(cmd_json)
        prev_id = self.locked_target_id
        if self.memory_bank is not None:
            self.memory_bank.unlock_target()
            self.memory_bank.mode = "all"
        self.locked_target_id = None
        self.spin_search_start_time = None
        self.state = DroneFlightState.SEARCH_ALL_IDS
        msg = (
            f"Đã hủy khóa mục tiêu #{prev_id}. Trở về chế độ quét toàn cảnh."
            if prev_id
            else "Đã ở chế độ quét toàn cảnh."
        )
        ack = LockTargetAck(command_id=cmd.command_id, status="ACK_OK", locked_target_id=-1, message=msg, timestamp=time.time())
        print(f"[Pi5 -> GCS] PHẢN HỒI ACK_OK: Hủy khóa mục tiêu (#{prev_id}) thành công.")
        return ack.to_json()

    def update_cycle(self, active_track_ids: List[int], frame_idx: int) -> Dict[str, Any]:
        now = time.monotonic()
        action: Dict[str, Any] = {"action": "NONE", "state": self.state.value, "yaw_rate": 0.0}
        if self.state == DroneFlightState.SEARCH_ALL_IDS:
            action["action"] = "MANUAL_PILOT_FLIGHT"
            return action

        target_in_view = self.locked_target_id is not None and self.locked_target_id in active_track_ids
        if self.state == DroneFlightState.TARGET_LOCKED:
            if target_in_view:
                self.last_seen_target_time = now
                action["action"] = "SEMI_AUTONOMOUS_TRACKING"
                action["target_id"] = self.locked_target_id
            else:
                print(f"\n[!] [Pi5 FSM] MỤC TIÊU #{self.locked_target_id} MẤT DẤU! KÍCH HOẠT XOAY 360 ĐỘ TÌM KIẾM...")
                self.state = DroneFlightState.TARGET_LOST_SPIN_SEARCH
                self.spin_search_start_time = now
                action["action"] = "INITIATE_360_SPIN_SEARCH"
                action["yaw_rate"] = self.yaw_rate_deg_per_sec
        elif self.state == DroneFlightState.TARGET_LOST_SPIN_SEARCH:
            if target_in_view:
                print(f"\n[+] [Pi5 FSM] TÁI NHẬN DIỆN THÀNH CÔNG MỤC TIÊU #{self.locked_target_id}! TIẾP TỤC BÁM.")
                self.state = DroneFlightState.TARGET_LOCKED
                self.spin_search_start_time = None
                self.last_seen_target_time = now
                action["action"] = "TARGET_REACQUIRED_RESUME_TRACKING"
                action["target_id"] = self.locked_target_id
            else:
                elapsed = now - (self.spin_search_start_time or now)
                if elapsed >= self.search_timeout_seconds:
                    print(f"\n[!] [Pi5 FSM] HẾT GIỜ QUÉT ({self.search_timeout_seconds}s) -> STANDBY_HOVER.")
                    self.state = DroneFlightState.STANDBY_HOVER
                    action["action"] = "ENTER_STANDBY_HOVER"
                else:
                    action["action"] = "EXECUTING_360_SPIN_SEARCH"
                    action["yaw_rate"] = self.yaw_rate_deg_per_sec
                    action["search_elapsed"] = round(elapsed, 1)
        elif self.state == DroneFlightState.STANDBY_HOVER:
            if target_in_view:
                self.state = DroneFlightState.TARGET_LOCKED
                action["action"] = "SEMI_AUTONOMOUS_TRACKING"
            else:
                action["action"] = "HOLD_POSITION_HOVER"

        action["state"] = self.state.value
        return action
