"""
Tầng Controller — Kiểu dữ liệu cấu hình/kết quả & tiện ích thuần dữ liệu cho `TrackingWorkflow`.
Tuyệt đối 0 phụ thuộc `http.server`, `webbrowser`, `matplotlib` hay `src.views.*`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import (
    DEFAULT_MODEL,
    DEFAULT_REID_ARCH,
    DEFAULT_TRACKER,
    PROJECT_ROOT,
)
from src.models.c2 import BaseDroneLink, DroneFlightState

DATA_DIR = PROJECT_ROOT / "data"


def classify_signal_loss_state(
    has_last_frame: bool, g3_status: str, elapsed_lost: float
) -> Tuple[str, str]:
    """Phân loại `(pub_state, hold_reason)` khi nguồn live tạm mất khung hình."""
    if not has_last_frame:
        pub = g3_status if g3_status in ("minimized", "missing", "closed") else "waiting"
        return pub, "WAITING_SIGNAL"
    if elapsed_lost < 1.5 and g3_status not in ("minimized", "closed", "missing"):
        return "live", ""
    if g3_status == "minimized":
        return "minimized", "G3 MINIMIZED"
    if g3_status in ("closed", "missing"):
        return "hold", "G3 RECONNECTING..."
    return "hold", "SIGNAL HOLD - RECONNECTING"


def list_sample_videos() -> List[str]:
    """Liệt kê tự động các video mẫu trong `data/`."""
    if not DATA_DIR.exists():
        return []
    return [f"data/{p.name}" for p in sorted(DATA_DIR.glob("*.mp4"))]


def normalize_workflow_source(config: "WorkflowConfig") -> Tuple[str, str]:
    """Chuẩn hóa `(source_type, source)` cho `TrackingWorkflow` (file/camera/g3/rtsp)."""
    st = str(config.source_type or "file").strip().lower()
    src = str(config.source or "").strip()
    if st == "g3":
        src = "g3"
    elif st == "camera" and not src:
        src = "0"
    elif st == "file":
        if not src:
            vids = list_sample_videos()
            src = vids[0] if vids else "data/gettyimages-2281108543-640_adpp.mp4"
        if not Path(src).is_absolute():
            src = str((PROJECT_ROOT / src).resolve())
    config.source_type, config.source = st, src
    return st, src


def collect_stabilized_meta(
    stabilized: List[Dict[str, Any]],
    mask_by_tid: Dict[int, Any],
    locked_id: Optional[int],
    unique_ids: set,
) -> Tuple[List[Dict[str, Any]], List[int], List[Tuple[float, float, float, float]], Optional[Tuple[int, int, int, int]]]:
    """Tổng hợp metadata hộp đã ổn định, danh sách foreground cho GMC và hộp mục tiêu đang khóa."""
    detections_meta: List[Dict[str, Any]] = []
    active_ids: List[int] = []
    fg_boxes: List[Tuple[float, float, float, float]] = []
    locked_bbox: Optional[Tuple[int, int, int, int]] = None
    for sd in stabilized:
        tid = int(sd["track_id"])
        if locked_id is not None and tid == locked_id and tid in mask_by_tid:
            sd["mask"] = mask_by_tid[tid]
        b = tuple(int(round(v)) for v in sd["bbox"])
        detections_meta.append({"track_id": tid, "bbox": b, "conf": float(sd["conf"])})
        if not sd.get("is_forward_fill", False):
            fg_boxes.append(tuple(float(v) for v in sd["bbox"]))
        active_ids.append(tid)
        if tid > 0:
            unique_ids.add(tid)
        if locked_id is not None and tid == locked_id:
            locked_bbox = b  # type: ignore[assignment]
    return detections_meta, active_ids, fg_boxes, locked_bbox


@dataclass
class WorkflowConfig:
    """Cấu hình đầu vào thuần dữ liệu cho một phiên `TrackingWorkflow`."""

    source_type: str = "file"
    source: str = ""
    model: str = DEFAULT_MODEL
    tracker: str = DEFAULT_TRACKER
    use_memory: bool = True
    reid_backend: str = "hybrid"
    reid_arch: str = DEFAULT_REID_ARCH
    use_fp16: bool = True
    record: bool = False
    record_path: Optional[str] = None
    loop_file: bool = False
    pace_file_fps: bool = False
    max_frames: Optional[int] = None
    edge_ram_budget_mb: float = 4096.0


@dataclass
class TrackingStepResult:
    """Kết quả định lượng từng bước của `TrackingWorkflow` (thuần dữ liệu, 0 phụ thuộc Web)."""

    frame_idx: int
    timestamp: float
    step_dt: float
    state: str
    frame: Optional[np.ndarray]
    rendered_frame: Optional[np.ndarray] = None
    raw_detections: List[Dict[str, Any]] = field(default_factory=list)
    stabilized: List[Dict[str, Any]] = field(default_factory=list)
    detections_meta: List[Dict[str, Any]] = field(default_factory=list)
    mask_by_tid: Dict[int, Any] = field(default_factory=dict)
    active_ids: List[int] = field(default_factory=list)
    reacquired_ids: List[int] = field(default_factory=list)
    unique_total: int = 0
    reid_total: int = 0
    locked_id: Optional[int] = None
    fsm_state: str = DroneFlightState.SEARCH_ALL_IDS.value
    center_offset: Optional[Dict[str, float]] = None
    fps: float = 0.0
    ai_fps: float = 0.0
    source_fps: float = 0.0
    model_name: str = ""
    backend_label: str = ""
    tracker_type: str = ""
    timings: Dict[str, float] = field(default_factory=dict)
    hold_elapsed_sec: float = 0.0
    hold_reason: str = ""
    receiver_status: str = "live"
    record_path: Optional[str] = None
    recording: bool = False
    edge_resources: Optional[Dict[str, Any]] = None


def find_target_in_detections(
    dets: List[Dict[str, Any]], frame_size: Tuple[int, int], norm_x: float, norm_y: float
) -> Optional[int]:
    """Xác định `track_id > 0` tại điểm chuẩn hóa `(norm_x, norm_y)` (ưu tiên BBox nhỏ nhất chứa điểm)."""
    w, h = frame_size
    if w <= 0 or h <= 0 or not dets:
        return None
    px, py = float(norm_x) * w, float(norm_y) * h

    containing: List[Tuple[float, int]] = []
    for d in dets:
        tid = int(d["track_id"])
        if tid <= 0:
            continue
        x1, y1, x2, y2 = d["bbox"]
        if x1 <= px <= x2 and y1 <= py <= y2:
            containing.append((max(1.0, float((x2 - x1) * (y2 - y1))), tid))
    if containing:
        containing.sort(key=lambda item: item[0])
        return containing[0][1]

    best_id: Optional[int] = None
    best_dist = 40.0
    for d in dets:
        tid = int(d["track_id"])
        if tid <= 0:
            continue
        x1, y1, x2, y2 = d["bbox"]
        dist = float(np.hypot(px - 0.5 * (x1 + x2), py - 0.5 * (y1 + y2)))
        if dist < best_dist:
            best_dist = dist
            best_id = tid
    return best_id


def extract_raw_detections_from_result(res: Any) -> Tuple[List[Dict[str, Any]], Dict[int, Any]]:
    """Trích xuất `raw_detections` & `mask_by_tid` không double-sync `.cpu()` khi có `memory_processed`."""
    raw_detections: List[Dict[str, Any]] = []
    mask_by_tid: Dict[int, Any] = {}
    mem_proc = getattr(res, "memory_processed", None)
    if mem_proc:
        for item in mem_proc:
            bx = item["bbox"]
            tid_i = int(item["track_id"])
            if item.get("mask") is not None:
                mask_by_tid[tid_i] = item["mask"]
            raw_detections.append({
                "track_id": tid_i,
                "bbox": (float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])),
                "conf": float(item.get("conf", 0.0)),
            })
    elif res.boxes is not None and res.boxes.id is not None and len(res.boxes.id) > 0:
        tids = res.boxes.id.int().cpu().tolist()
        xyxys = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else [0.0] * len(tids)
        for tid, xyxy, cf in zip(tids, xyxys, confs):
            raw_detections.append({
                "track_id": int(tid),
                "bbox": tuple(float(v) for v in xyxy),
                "conf": float(cf),
            })
    return raw_detections, mask_by_tid


def compute_c2_step_state(
    link: Optional[BaseDroneLink],
    frame_idx: int,
    active_ids: List[int],
    locked_id: Optional[int],
    locked_bbox: Optional[Tuple[int, int, int, int]],
    frame_hw: Tuple[int, int],
) -> Tuple[str, Optional[int], Optional[Dict[str, float]]]:
    """Cập nhật trạng thái FSM & vector sai lệch tâm cho kênh C2 (hoặc chế độ khóa standalone)."""
    if link is not None and link.connected:
        info = link.update_fsm(active_ids, frame_idx, locked_bbox=locked_bbox, frame_shape=frame_hw)
        return info["state"], info["locked_target_id"], info["center_offset"]
    if locked_id is not None:
        fsm = (
            DroneFlightState.TARGET_LOCKED.value
            if locked_id in active_ids
            else DroneFlightState.TARGET_LOST_SPIN_SEARCH.value
        )
        offset = None
        if locked_bbox is not None and frame_hw[0] > 0 and frame_hw[1] > 0:
            fh, fw = frame_hw
            cx, cy = 0.5 * (locked_bbox[0] + locked_bbox[2]), 0.5 * (locked_bbox[1] + locked_bbox[3])
            offset = {
                "dx": round(cx - fw * 0.5, 1),
                "dy": round(cy - fh * 0.5, 1),
                "norm_dx": round((cx - fw * 0.5) / (fw * 0.5), 3),
                "norm_dy": round((cy - fh * 0.5) / (fh * 0.5), 3),
            }
        return fsm, locked_id, offset
    return DroneFlightState.SEARCH_ALL_IDS.value, None, None


def record_step_telemetry(
    sink: Any,
    step: TrackingStepResult,
    res: Any,
    mb: Any,
    source_type: str,
    cam_dx: float,
    cam_dy: float,
    cam_resp: float,
    proto_cache: Dict[str, Any],
    h264_queue_size: int,
    edge_resources: Optional[Dict[str, Any]] = None,
) -> None:
    """Đẩy dữ liệu telemetry 8 tầng sang `BBoxTelemetryStore` (có cache snapshot Prototype mỗi 5f)."""
    if sink is None or step.frame is None:
        return
    mem_evs = getattr(res, "memory_events", None)
    if mb is not None and hasattr(mb, "get_prototype_bank_snapshot"):
        if (proto_cache.get("snap") is None) or bool(mem_evs) or (step.frame_idx % 5 == 0):
            snap = mb.get_prototype_bank_snapshot()
            proto_cache["snap"] = snap
            proto_cache["total"] = sum(v.get("count", 0) for v in snap.values()) if isinstance(snap, dict) else 0
    tm = step.timings
    status_meta = {
        "state": "live", "model": step.model_name, "source_type": source_type,
        "fps": round(step.fps, 1), "ai_fps": round(step.ai_fps, 1), "source_fps": round(step.source_fps, 1),
        "locked_id": step.locked_id, "frame_w": step.frame.shape[1], "frame_h": step.frame.shape[0],
        "record_path": step.record_path,
    }
    layer_metrics = {
        "step_dt_ms": step.step_dt * 1000.0, "ai_work_ms": tm.get("ai_work_ms", 0.0),
        "ai_fps": step.ai_fps, "source_fps": step.source_fps,
        "cam_dx": cam_dx, "cam_dy": cam_dy, "pan_mag": float(np.hypot(cam_dx, cam_dy)), "pan_resp": cam_resp,
        "gme_ms": tm.get("gme_ms", 0.0), "inf_ms": tm.get("inf_ms", 0.0), "post_ms": tm.get("post_ms", 0.0),
        "track_ms": tm.get("track_ms", 0.0), "reid_ms": tm.get("reid_ms", 0.0),
        "stab_ms": tm.get("stab_ms", 0.0), "encode_ms": tm.get("encode_ms", 0.0),
        "mem_active": len(mb.active_tracks) if mb is not None else len(step.raw_detections),
        "mem_dormant": len(getattr(mb, "dormant_tracks", {})) if mb is not None else 0,
        "mem_lost": len(mb.lost_tracks) if mb is not None else 0,
        "consolidated_people": int(getattr(mb, "consolidated_unique_people", len(step.raw_detections))) if mb is not None else 0,
        "proto_total": int(proto_cache.get("total", 0)),
        "ema_locked_this": int(getattr(mb, "ema_locked_this_frame", 0)) if mb is not None else 0,
        "reid_total": step.reid_total, "fsm_state": step.fsm_state, "center_offset": step.center_offset,
        "h264_q": h264_queue_size, "recording": step.recording,
    }
    kwargs = {
        "layer_metrics": layer_metrics,
        "layer4_events": mem_evs,
        "prototype_bank": proto_cache.get("snap"),
    }
    try:
        sink.record_frame(
            step.frame_idx, step.raw_detections, step.stabilized, status_meta,
            edge_resources=edge_resources, **kwargs,
        )
    except TypeError as exc:
        if "edge_resources" not in str(exc):
            raise
        sink.record_frame(step.frame_idx, step.raw_detections, step.stabilized, status_meta, **kwargs)
