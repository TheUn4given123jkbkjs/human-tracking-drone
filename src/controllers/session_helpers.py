"""
Tầng Controller — Pure Helpers cho `GCSSessionController`.

Tập hợp các hàm thuần xây dựng payload trạng thái camera/C2, chuẩn hóa cấu hình nguồn phát
và dựng `WorkflowConfig` cho phiên Web GCS / Headless Controller.
Tuyệt đối KHÔNG phụ thuộc `src.views.*`, `http`, `matplotlib` hay `webbrowser`.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from src.config import DEFAULT_MODEL, DEFAULT_REID_ARCH, DEFAULT_TRACKER
from src.controllers.tracking_workflow import (
    TrackingStepResult,
    WorkflowConfig,
    list_sample_videos,
)
from src.models.c2 import DroneFlightState

SESSION_CONFIG_KEYS = (
    "source_type",
    "source",
    "model",
    "tracker",
    "use_memory",
    "reid_arch",
    "record",
)
DEFAULT_FALLBACK_VIDEO = "data/gettyimages-2281108543-640_adpp.mp4"


def build_default_session_config() -> Dict[str, Any]:
    """Khởi tạo cấu hình nguồn/mô hình mặc định của phiên GCS."""
    return {
        "source_type": "g3",
        "source": "g3",
        "model": DEFAULT_MODEL,
        "tracker": DEFAULT_TRACKER,
        "use_memory": True,
        "reid_arch": DEFAULT_REID_ARCH,
        "record": False,
    }


def build_initial_camera_status() -> Dict[str, Any]:
    """Khởi tạo trạng thái camera mặc định ở pha `idle`."""
    return {
        "state": "idle",
        "people": 0,
        "fps": 0.0,
        "inf_ms": 0.0,
        "post_ms": 0.0,
        "reid_count": 0,
        "model": DEFAULT_MODEL,
        "backend": "",
        "source_type": "g3",
        "source": "g3",
        "frame_w": 0,
        "frame_h": 0,
        "locked_id": None,
        "fsm_state": DroneFlightState.SEARCH_ALL_IDS.value,
        "center_offset": None,
        "recording": False,
        "record_path": None,
        "message": "",
    }


def normalize_session_config(
    current_cfg: Dict[str, Any],
    override_cfg: Optional[Dict[str, Any]] = None,
    sample_videos_fn: Callable[[], List[str]] = list_sample_videos,
) -> Dict[str, Any]:
    """Hợp nhất và chuẩn hóa `source_type` / `source` trước khi mở luồng mới."""
    merged = dict(current_cfg)
    if override_cfg:
        for k in SESSION_CONFIG_KEYS:
            if k in override_cfg and override_cfg[k] is not None:
                merged[k] = override_cfg[k]
    st = str(merged.get("source_type", "g3")).strip().lower()
    src = str(merged.get("source", "")).strip()
    if st == "g3":
        src = "g3"
    elif st == "camera" and not src:
        src = "0"
    elif st == "file" and not src:
        vids = sample_videos_fn()
        src = vids[0] if vids else DEFAULT_FALLBACK_VIDEO
    merged["source_type"] = st
    merged["source"] = src
    return merged


def build_starting_status_update(merged_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Payload cập nhật `_status` khi chuyển sang trạng thái `starting`."""
    return {
        "state": "starting",
        "people": 0,
        "fps": 0.0,
        "inf_ms": 0.0,
        "post_ms": 0.0,
        "reid_count": 0,
        "model": merged_cfg["model"],
        "source_type": merged_cfg["source_type"],
        "source": merged_cfg["source"],
        "recording": bool(merged_cfg.get("record", False)),
        "record_path": None,
        "message": "",
    }


def build_idle_status_update() -> Dict[str, Any]:
    """Payload cập nhật `_status` khi dừng phiên về trạng thái `idle`."""
    return {
        "state": "idle",
        "people": 0,
        "fps": 0.0,
        "recording": False,
        "message": "",
    }


def build_live_status_update(step: TrackingStepResult) -> Tuple[Dict[str, Any], Tuple[int, int]]:
    """Chuyển `TrackingStepResult` sang dict cập nhật `_status` cùng kích thước khung `(fw, fh)`."""
    fw = step.frame.shape[1] if step.frame is not None else 0
    fh = step.frame.shape[0] if step.frame is not None else 0
    updates = {
        "people": len(step.active_ids),
        "fps": round(step.fps, 1),
        "ai_fps": round(step.ai_fps, 1),
        "source_fps": round(step.source_fps, 1),
        "ai_work_ms": round(step.timings.get("ai_work_ms", 0.0), 2),
        "inf_ms": round(step.timings.get("inf_ms", 0.0), 2),
        "post_ms": round(step.timings.get("post_ms", 0.0), 2),
        "reid_count": step.reid_total,
        "model": step.model_name,
        "backend": step.backend_label,
        "frame_w": fw,
        "frame_h": fh,
        "locked_id": step.locked_id,
        "fsm_state": step.fsm_state,
        "center_offset": step.center_offset,
        "recording": step.recording,
        "record_path": step.record_path,
        "message": "",
    }
    return updates, (fw, fh)


def build_workflow_config(cfg: Dict[str, Any]) -> WorkflowConfig:
    """Chuyển cấu hình phiên sang `WorkflowConfig` cho Web GCS (có lặp file & giữ nhịp FPS)."""
    return WorkflowConfig(
        source_type=cfg["source_type"],
        source=cfg["source"],
        model=cfg["model"],
        tracker=cfg.get("tracker", DEFAULT_TRACKER),
        use_memory=bool(cfg.get("use_memory", True)),
        reid_backend=str(cfg.get("reid_backend", "hybrid")),
        reid_arch=cfg.get("reid_arch", DEFAULT_REID_ARCH),
        record=bool(cfg.get("record", False)),
        loop_file=True,
        pace_file_fps=True,
    )


def build_disconnected_drone_status() -> Dict[str, Any]:
    """Payload trạng thái C2 mặc định khi chưa có `BaseDroneLink` hoạt động."""
    return {
        "connected": False,
        "link_state": "DISCONNECTED",
        "mode": None,
        "endpoint": "",
        "rtt_ms": None,
        "last_rx_age_sec": None,
        "tx_count": 0,
        "rx_count": 0,
        "fsm_state": DroneFlightState.SEARCH_ALL_IDS.value,
        "locked_target_id": None,
        "center_offset": None,
        "last_action": "MANUAL_PILOT_FLIGHT",
        "last_ack": None,
    }


def build_not_connected_lock_response() -> Dict[str, Any]:
    """Phản hồi khi người dùng bấm khóa mục tiêu nhưng chưa kết nối C2."""
    return {
        "ok": False,
        "status": "NOT_CONNECTED",
        "message": "Chưa kết nối kênh tín hiệu Drone C2. Hãy bấm 'Kết nối Drone' trước khi khóa mục tiêu.",
    }


def build_no_target_lock_response() -> Dict[str, Any]:
    """Phản hồi khi không tìm thấy đối tượng tại tọa độ click."""
    return {
        "ok": False,
        "status": "NO_TARGET_AT_POINT",
        "message": "Không có đối tượng nào tại vị trí vừa click.",
    }
