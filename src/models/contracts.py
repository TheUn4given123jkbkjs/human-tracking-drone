"""Tầng Model — Domain Contracts chuẩn hóa đầu ra cho thư viện `uaveyes` (0 phụ thuộc UI/AI)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _clamp_unit(val: float) -> float:
    return max(-1.0, min(1.0, _safe_float(val)))


def _to_int_bbox(bbox: Any) -> Tuple[int, int, int, int]:
    vals = [int(round(_safe_float(v))) for v in list(bbox)[:4]]
    vals.extend([0] * (4 - len(vals)))
    return (vals[0], vals[1], vals[2], vals[3])


def _sanitize_json(obj: Any) -> Any:
    """Làm sạch đệ quy mọi kiểu dữ liệu để `json.dumps(..., allow_nan=False)` luôn thành công."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if _np is not None and isinstance(obj, (_np.generic, _np.ndarray)):
        return _sanitize_json(obj.item() if isinstance(obj, _np.generic) else obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Enum):
        return _sanitize_json(obj.value)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_json(v) for v in obj]
    for attr in ("tolist", "item", "to_dict"):
        if hasattr(obj, attr):
            return _sanitize_json(getattr(obj, attr)())
    return str(obj)


@dataclass
class TrackObject:
    """Đối tượng đang được bám vết trong khung hình."""

    track_id: int
    bbox: Tuple[int, int, int, int]
    conf: float
    is_locked: bool = False
    is_hold: bool = False
    is_occluded: bool = False
    reacquired: bool = False
    mask: Optional[Any] = None

    def to_dict(self, include_mask: bool = False) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "track_id": int(self.track_id), "bbox": [int(v) for v in self.bbox],
            "conf": _safe_float(self.conf), "is_locked": bool(self.is_locked),
            "is_hold": bool(self.is_hold), "is_occluded": bool(self.is_occluded),
            "reacquired": bool(self.reacquired),
        }
        if include_mask:
            data["mask"] = _sanitize_json(self.mask)
        return data


@dataclass
class AimOffset:
    """Vector sai lệch tâm mục tiêu chuẩn hóa `dx, dy ∈ [-1.0, 1.0]` kèm sai lệch pixel."""

    target_id: int
    dx: float
    dy: float
    dx_px: float
    dy_px: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_id": int(self.target_id), "dx": _clamp_unit(self.dx), "dy": _clamp_unit(self.dy),
            "dx_px": _safe_float(self.dx_px), "dy_px": _safe_float(self.dy_px),
        }

    @classmethod
    def from_bbox(
        cls, target_id: int, bbox: Optional[Tuple[int, int, int, int]], frame_w: int, frame_h: int
    ) -> Optional["AimOffset"]:
        """Tính sai lệch tâm mục tiêu theo công thức chuẩn `[-1.0, 1.0]` của `protocol.py`."""
        if bbox is None or frame_w <= 0 or frame_h <= 0:
            return None
        x1, y1, x2, y2 = (_safe_float(v) for v in bbox[:4])
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        hw, hh = float(frame_w) * 0.5, float(frame_h) * 0.5
        return cls(
            int(target_id), round(_clamp_unit((cx - hw) / hw), 4), round(_clamp_unit((cy - hh) / hh), 4),
            round(_safe_float(cx - hw), 1), round(_safe_float(cy - hh), 1),
        )

    @classmethod
    def from_raw_offset(
        cls, target_id: int, raw: Optional[Dict[str, Any]], frame_w: int = 0, frame_h: int = 0
    ) -> Optional["AimOffset"]:
        """Chuẩn hóa cả 2 định dạng offset từ `protocol.py` và `workflow_types.py` về 1 chuẩn duy nhất."""
        if raw is None:
            return None
        if isinstance(raw, cls):
            return cls(int(target_id), round(_clamp_unit(raw.dx), 4), round(_clamp_unit(raw.dy), 4),
                       round(_safe_float(raw.dx_px), 1), round(_safe_float(raw.dy_px), 1))
        if not isinstance(raw, dict) or not raw:
            return None
        hw, hh = (float(frame_w) * 0.5 if frame_w > 0 else 0.0), (float(frame_h) * 0.5 if frame_h > 0 else 0.0)
        if "norm_dx" in raw or "norm_dy" in raw:
            ndx, ndy = _safe_float(raw.get("norm_dx", 0.0)), _safe_float(raw.get("norm_dy", 0.0))
            dx_px = _safe_float(raw.get("dx_px", raw.get("dx", ndx * hw)))
            dy_px = _safe_float(raw.get("dy_px", raw.get("dy", ndy * hh)))
        elif "dx_px" in raw or "dy_px" in raw:
            dx_px, dy_px = _safe_float(raw.get("dx_px", 0.0)), _safe_float(raw.get("dy_px", 0.0))
            ndx = _safe_float(raw["dx"]) if "dx" in raw else (dx_px / hw if hw > 0.0 else 0.0)
            ndy = _safe_float(raw["dy"]) if "dy" in raw else (dy_px / hh if hh > 0.0 else 0.0)
        else:
            rdx, rdy = _safe_float(raw.get("dx", 0.0)), _safe_float(raw.get("dy", 0.0))
            if abs(rdx) <= 1.0 and abs(rdy) <= 1.0:
                ndx, ndy, dx_px, dy_px = rdx, rdy, rdx * hw, rdy * hh
            else:
                dx_px, dy_px = rdx, rdy
                ndx, ndy = (dx_px / hw if hw > 0.0 else 0.0), (dy_px / hh if hh > 0.0 else 0.0)
        return cls(int(target_id), round(_clamp_unit(ndx), 4), round(_clamp_unit(ndy), 4),
                   round(_safe_float(dx_px), 1), round(_safe_float(dy_px), 1))


@dataclass
class LockResult:
    """Kết quả chuẩn hóa của thao tác khóa / hủy khóa mục tiêu."""

    ok: bool
    locked_id: Optional[int]
    status: str
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok), "locked_id": None if self.locked_id is None else int(self.locked_id),
            "status": str(self.status), "message": str(self.message),
        }


@dataclass
class FrameResult:
    """Hợp đồng dữ liệu chuẩn hóa cho kết quả xử lý 1 khung hình của `uaveyes`."""

    frame_idx: int
    timestamp: float
    dt: float
    frame_size: Tuple[int, int]
    state: str
    tracks: List[TrackObject]
    active_ids: List[int]
    reacquired_ids: List[int]
    observed_ids: List[int] = field(default_factory=list)
    locked_id: Optional[int] = None
    locked_target: Optional[TrackObject] = None
    aim_offset: Optional[AimOffset] = None
    fsm_state: str = "SEARCH_ALL_IDS"
    fps: float = 0.0
    ai_fps: float = 0.0
    unique_total: int = 0
    reid_total: int = 0
    timings: Dict[str, float] = field(default_factory=dict)
    edge_resources: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_masks: bool = False) -> Dict[str, Any]:
        return {
            "frame_idx": int(self.frame_idx), "timestamp": _safe_float(self.timestamp),
            "dt": _safe_float(self.dt), "frame_size": [int(self.frame_size[0]), int(self.frame_size[1])],
            "state": str(self.state), "tracks": [t.to_dict(include_mask=include_masks) for t in self.tracks],
            "active_ids": [int(i) for i in self.active_ids], "observed_ids": [int(i) for i in self.observed_ids],
            "reacquired_ids": [int(i) for i in self.reacquired_ids],
            "locked_id": None if self.locked_id is None else int(self.locked_id),
            "locked_target": None if self.locked_target is None else self.locked_target.to_dict(include_mask=include_masks),
            "aim_offset": None if self.aim_offset is None else self.aim_offset.to_dict(),
            "fsm_state": str(self.fsm_state), "fps": _safe_float(self.fps), "ai_fps": _safe_float(self.ai_fps),
            "unique_total": int(self.unique_total), "reid_total": int(self.reid_total),
            "timings": {str(k): _safe_float(v) for k, v in self.timings.items()},
            "edge_resources": _sanitize_json(self.edge_resources),
        }

    def to_json(self, include_masks: bool = False) -> str:
        return json.dumps(_sanitize_json(self.to_dict(include_masks=include_masks)), allow_nan=False)


def _extract_frame_size(step: Any) -> Tuple[int, int]:
    for attr in ("frame", "rendered_frame"):
        shape = getattr(getattr(step, attr, None), "shape", None)
        if shape is not None and len(shape) >= 2:
            return (int(shape[1]), int(shape[0]))
    sz = getattr(step, "frame_size", None)
    return (int(sz[0]), int(sz[1])) if (sz is not None and len(sz) >= 2) else (0, 0)


def frame_result_from_step(step: Any, include_masks: bool = False) -> FrameResult:
    """Chuyển đổi trực tiếp `TrackingStepResult` sang `FrameResult` chuẩn hóa."""
    fw, fh = _extract_frame_size(step)
    state = str(getattr(step, "state", "live") or "live")
    locked_raw = getattr(step, "locked_id", None)
    locked_id = None if locked_raw is None else int(locked_raw)
    reacq_ids = [int(i) for i in (getattr(step, "reacquired_ids", None) or [])]
    reacq_set, mask_by_tid = set(reacq_ids), (getattr(step, "mask_by_tid", None) or {})
    src_items = (getattr(step, "stabilized", None) or []) or (getattr(step, "detections_meta", None) or [])
    tracks: List[TrackObject] = []
    locked_target: Optional[TrackObject] = None
    if state == "live" or src_items:
        for item in src_items:
            tid = int(item["track_id"])
            is_locked = locked_id is not None and tid == locked_id
            m_val = (item.get("mask") if item.get("mask") is not None else mask_by_tid.get(tid)) if include_masks else None
            trk = TrackObject(
                tid, _to_int_bbox(item["bbox"]), _safe_float(item.get("conf", 0.0)), is_locked=is_locked,
                is_hold=bool(item.get("is_hold", item.get("is_forward_fill", False))),
                is_occluded=bool(item.get("is_occluded", item.get("is_occluded_hold", False))),
                reacquired=bool(item.get("reacquired", False) or (tid in reacq_set)), mask=m_val,
            )
            tracks.append(trk)
            if is_locked and locked_target is None:
                locked_target = trk
    raw_active = getattr(step, "active_ids", None)
    active_ids = [int(i) for i in raw_active] if raw_active else [t.track_id for t in tracks]
    raw_obs = getattr(step, "observed_ids", None)
    observed_ids = [int(i) for i in raw_obs] if raw_obs else [t.track_id for t in tracks if not t.is_hold]
    fsm_state = str(getattr(step, "fsm_state", "SEARCH_ALL_IDS") or "SEARCH_ALL_IDS")
    aim_offset: Optional[AimOffset] = None
    locked_is_real = locked_target is not None and not locked_target.is_hold
    if locked_id is not None and fsm_state == "TARGET_LOCKED" and locked_is_real:
        raw_off = getattr(step, "center_offset", None)
        aim_offset = (
            AimOffset.from_raw_offset(locked_id, raw_off, fw, fh)
            if raw_off is not None
            else AimOffset.from_bbox(locked_id, locked_target.bbox, fw, fh)
        )
    raw_edge = getattr(step, "edge_resources", None)
    return FrameResult(
        frame_idx=int(getattr(step, "frame_idx", 0) or 0), timestamp=_safe_float(getattr(step, "timestamp", 0.0)),
        dt=_safe_float(getattr(step, "step_dt", getattr(step, "dt", 0.0))), frame_size=(fw, fh), state=state,
        tracks=tracks, active_ids=active_ids, reacquired_ids=reacq_ids, observed_ids=observed_ids,
        locked_id=locked_id, locked_target=locked_target, aim_offset=aim_offset, fsm_state=fsm_state,
        fps=_safe_float(getattr(step, "fps", 0.0)), ai_fps=_safe_float(getattr(step, "ai_fps", 0.0)),
        unique_total=int(getattr(step, "unique_total", 0) or 0), reid_total=int(getattr(step, "reid_total", 0) or 0),
        timings={str(k): _safe_float(v) for k, v in (getattr(step, "timings", None) or {}).items()},
        edge_resources=_sanitize_json(raw_edge) if isinstance(raw_edge, dict) else {},
    )


__all__ = ["TrackObject", "AimOffset", "LockResult", "FrameResult", "frame_result_from_step"]
