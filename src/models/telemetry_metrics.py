"""
Tầng Model — Chỉ số Hiệu năng Thời gian thực (`TrackingMetrics`), toán học giảm rung
(`compute_rms_accel`) và các hàm thuần tổng hợp chuỗi Telemetry 7+5.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.models.geometry import bbox_side_length, compute_iou, xyxy_to_cxcywh


def compute_rms_accel(
    vals: Sequence[Optional[float]],
    frame_nums: Optional[Sequence[int]] = None,
    max_gap: Optional[int] = 2,
) -> float:
    """Tính RMS gia tốc (sai phân bậc 2) trên chuỗi các điểm hợp lệ liên tiếp."""
    if frame_nums is None or max_gap is None:
        pts_v = [float(v) for v in vals if v is not None]
        if len(pts_v) < 3:
            return 0.0
        acc = [abs((pts_v[i + 1] - pts_v[i]) - (pts_v[i] - pts_v[i - 1])) for i in range(1, len(pts_v) - 1)]
        return math.sqrt(sum(a * a for a in acc) / len(acc)) if acc else 0.0

    pts = [(int(frame_nums[i]), float(vals[i])) for i in range(len(vals)) if vals[i] is not None]
    if len(pts) < 3:
        return 0.0
    acc = [
        abs((pts[i + 1][1] - pts[i][1]) - (pts[i][1] - pts[i - 1][1]))
        for i in range(1, len(pts) - 1)
        if (pts[i][0] - pts[i - 1][0]) <= max_gap and (pts[i + 1][0] - pts[i][0]) <= max_gap
    ]
    return math.sqrt(sum(a * a for a in acc) / len(acc)) if acc else 0.0


@dataclass
class TrackingMetrics:
    """Lưu trữ chỉ số hiệu năng thời gian thực bằng tổng chạy `O(1)` (không rò RAM qua 8h+ chạy live)."""

    total_frames: int = 0
    total_time_ms: float = 0.0
    unique_track_ids: Set[int] = field(default_factory=set)
    total_detections: int = 0
    _sum_inf_ms: float = 0.0
    _sum_post_ms: float = 0.0

    @property
    def average_fps(self) -> float:
        return (self.total_frames / (self.total_time_ms / 1000.0)) if self.total_time_ms > 0 else 0.0

    @property
    def avg_inference_ms(self) -> float:
        return (self._sum_inf_ms / self.total_frames) if self.total_frames > 0 else 0.0

    @property
    def avg_postprocess_ms(self) -> float:
        return (self._sum_post_ms / self.total_frames) if self.total_frames > 0 else 0.0

    @property
    def avg_active_targets(self) -> float:
        return (self.total_detections / self.total_frames) if self.total_frames > 0 else 0.0

    def record_frame(self, inf_ms: float, post_ms: float, active_count: int, ids: List[int]) -> None:
        self.total_frames += 1
        self._sum_inf_ms += float(inf_ms)
        self._sum_post_ms += float(post_ms)
        self.total_detections += int(active_count)
        for tid in ids:
            self.unique_track_ids.add(tid)


def extract_tracks_and_crossover(
    stabilized: List[Dict[str, Any]],
) -> Tuple[Dict[int, Dict[str, Any]], int, int, int, bool]:
    """Trích xuất bản ghi track gọn + đếm cờ HOLD/OCC-HOLD/SPIKE và phát hiện giao cắt khung bao."""
    tracks_snap: Dict[int, Dict[str, Any]] = {}
    ff_this = occ_ff_this = sp_this = 0
    stab_boxes = []
    for sd in stabilized:
        tid = int(sd["track_id"])
        scx, scy, _, _ = xyxy_to_cxcywh(sd["bbox"])
        sL = bbox_side_length(sd["bbox"])
        rb = sd.get("raw_bbox")
        rcx, rcy, rL = (*xyxy_to_cxcywh(rb)[:2], bbox_side_length(rb)) if rb is not None else (None, None, None)
        is_ff = bool(sd.get("is_forward_fill", False))
        is_occ = bool(sd.get("is_occluded_hold", False)) and is_ff
        is_sp = bool(sd.get("flagged_spike", False))
        ff_this += int(is_ff)
        occ_ff_this += int(is_occ)
        sp_this += int(is_sp)
        tracks_snap[tid] = {
            "rx": round(rcx, 1) if rcx is not None else None,
            "ry": round(rcy, 1) if rcy is not None else None,
            "rL": round(rL, 1) if rL is not None else None,
            "sx": round(scx, 1), "sy": round(scy, 1), "sL": round(sL, 1),
            "ff": is_ff, "occ_ff": is_occ, "sp": is_sp,
        }
        stab_boxes.append(sd["bbox"])

    cap_n = min(len(stab_boxes), 6)
    has_crossover = any(
        compute_iou(stab_boxes[i], stab_boxes[j]) > 0.0 for i in range(cap_n) for j in range(i + 1, cap_n)
    )
    return tracks_snap, ff_this, occ_ff_this, sp_this, has_crossover


def build_layers_latest(
    frame_idx: int,
    t_rel: float,
    n_raw: int,
    ff_this: int,
    occ_ff_this: int,
    sp_this: int,
    status_meta: Dict[str, Any],
    lm: Dict[str, Any],
) -> Dict[str, Any]:
    """Dựng từ điển trạng thái mới nhất cho 7 tầng kiến trúc theo đúng schema Telemetry JSON."""
    return {
        "frame": frame_idx,
        "t": t_rel,
        "l1_source": {
            "fps": status_meta.get("fps", 0.0),
            "ai_fps": round(float(lm.get("ai_fps", status_meta.get("ai_fps", 0.0))), 1),
            "source_fps": round(float(lm.get("source_fps", status_meta.get("source_fps", 0.0))), 1),
            "ai_work_ms": round(float(lm.get("ai_work_ms", 0.0)), 2),
            "dt_ms": round(float(lm.get("step_dt_ms", 0.0)), 1),
            "res": f"{status_meta.get('frame_w', 0)}x{status_meta.get('frame_h', 0)}",
        },
        "l2_pan": {
            "dx": round(float(lm.get("cam_dx", 0.0)), 1),
            "dy": round(float(lm.get("cam_dy", 0.0)), 1),
            "mag": round(float(lm.get("pan_mag", 0.0)), 1),
            "resp": round(float(lm.get("pan_resp", 0.0)), 2),
            "ms": round(float(lm.get("gme_ms", 0.0)), 2),
        },
        "l3_yolo": {
            "n_raw": n_raw,
            "inf_ms": round(float(lm.get("inf_ms", 0.0)), 2),
            "post_ms": round(float(lm.get("post_ms", 0.0)), 2),
        },
        "l4_memory": {
            "active": int(lm.get("mem_active", 0)),
            "dormant": int(lm.get("mem_dormant", 0)),
            "lost": int(lm.get("mem_lost", 0)),
            "consolidated_people": int(lm.get("consolidated_people", 0)),
            "proto_total": int(lm.get("proto_total", 0)),
            "ema_locked": int(lm.get("ema_locked_this", 0)),
            "reid_total": int(lm.get("reid_total", 0)),
            "ms": round(float(lm.get("track_ms", 0.0)), 2),
            "reid_ms": round(float(lm.get("reid_ms", 0.0)), 2),
        },
        "l5_stabilizer": {
            "hold": ff_this - occ_ff_this,
            "occ_hold": occ_ff_this,
            "spikes": sp_this,
            "ms": round(float(lm.get("stab_ms", 0.0)), 2),
        },
        "l6_c2": {
            "fsm": str(lm.get("fsm_state", "SEARCH_ALL_IDS")),
            "locked_id": status_meta.get("locked_id"),
            "offset": lm.get("center_offset"),
        },
        "l7_output": {
            "encode_ms": round(float(lm.get("encode_ms", 0.0)), 2),
            "h264_q": int(lm.get("h264_q", 0)),
            "recording": bool(lm.get("recording", False)),
        },
    }


def filter_telemetry_events(raw_evs: List[Dict[str, Any]], ef: str, ev_lim: int) -> List[Dict[str, Any]]:
    """Lọc danh sách sự kiện phiên theo nhóm (`ALL`, `REID`, `REMAP`, `PROTO`, hoặc mã sự kiện)."""
    if ef == "ALL":
        return raw_evs
    if ef == "REID":
        match_fn = lambda e: e.get("type") in ("REID_OK", "REMAP_CHANGE", "NEW_ID", "TENTATIVE_WAIT", "REID_AMBIGUOUS")
    elif ef == "REMAP":
        match_fn = lambda e: e.get("type") in ("REMAP_CHANGE", "ID_PINGPONG", "REID_REJECT", "REID_AMBIGUOUS")
    elif ef == "PROTO":
        match_fn = lambda e: str(e.get("type", "")).startswith("PROTO_") or e.get("type") == "BORDER_CLIP_SKIP"
    else:
        match_fn = lambda e: e.get("type") == ef
    if ev_lim <= 0:
        return [e for e in raw_evs if match_fn(e)]
    out: List[Dict[str, Any]] = []
    for ev in reversed(raw_evs):
        if match_fn(ev):
            out.append(ev)
            if len(out) >= ev_lim:
                break
    out.reverse()
    return out


def compute_selected_series(
    hist: List[Dict[str, Any]], locked: Optional[int]
) -> Tuple[List[int], List[int], List[bool], Dict[str, Dict[str, Any]], float]:
    """Chọn tối đa 2 ID tiêu biểu (ưu tiên `locked`), tổng hợp chuỗi tọa độ và % giảm rung RMS."""
    win_hits: Dict[int, int] = {}
    for item in hist:
        for tid in item["tracks"]:
            win_hits[tid] = win_hits.get(tid, 0) + 1
    ordered = [tid for tid, _ in sorted(win_hits.items(), key=lambda kv: (-kv[1], kv[0]))]
    if locked is not None and locked in win_hits:
        ordered = [locked] + [t for t in ordered if t != locked]
    selected_ids = ordered[:2]

    frames = [item["f"] for item in hist]
    crossovers = [item["crossover"] for item in hist]
    raw_j_list, stb_j_list = [], []
    series: Dict[str, Dict[str, Any]] = {}
    for tid in selected_ids:
        rx, ry, rL, sx, sy, sL, ff, occ_ff, sp = [], [], [], [], [], [], [], [], []
        for item in hist:
            td = item["tracks"].get(tid)
            rx.append(td["rx"] if td else None); ry.append(td["ry"] if td else None); rL.append(td["rL"] if td else None)
            sx.append(td["sx"] if td else None); sy.append(td["sy"] if td else None); sL.append(td["sL"] if td else None)
            ff.append(td["ff"] if td else False); occ_ff.append(td.get("occ_ff", False) if td else False); sp.append(td["sp"] if td else False)
        rj = math.hypot(compute_rms_accel(rx, frames), compute_rms_accel(ry, frames))
        sj = math.hypot(
            compute_rms_accel([sx[i] if rx[i] is not None else None for i in range(len(rx))], frames),
            compute_rms_accel([sy[i] if ry[i] is not None else None for i in range(len(ry))], frames),
        )
        if rj > 1e-6:
            raw_j_list.append(rj)
            stb_j_list.append(sj)
        series[str(tid)] = {
            "rx": rx, "ry": ry, "rL": rL, "sx": sx, "sy": sy, "sL": sL, "ff": ff, "occ_ff": occ_ff, "sp": sp,
            "ff_count": sum(1 for v in ff if v), "occ_ff_count": sum(1 for v in occ_ff if v), "sp_count": sum(1 for v in sp if v),
        }
    jitter_red = 0.0
    if raw_j_list:
        avg_r = sum(raw_j_list) / len(raw_j_list)
        avg_s = sum(stb_j_list) / len(stb_j_list)
        jitter_red = round(100.0 * (avg_r - avg_s) / max(avg_r, 1e-6), 1)
    return selected_ids, frames, crossovers, series, jitter_red


def build_layer_series(hist: List[Dict[str, Any]]) -> Dict[str, List[Any]]:
    """Tách chuỗi thời gian hiệu năng các tầng từ danh sách lịch sử khung hình."""
    return {
        k: [item["m"].get(mk, 0.0) for item in hist]
        for k, mk in (
            ("inf_ms", "inf"), ("gme_ms", "gme"), ("track_ms", "trk"), ("reid_ms", "reid"), ("ai_work_ms", "ai"),
            ("stab_ms", "stb"), ("encode_ms", "enc"), ("pan_mag", "pan"), ("active_cnt", "act"), ("lost_cnt", "lst"),
        )
    }


__all__ = [
    "TrackingMetrics",
    "build_layer_series",
    "build_layers_latest",
    "compute_rms_accel",
    "compute_selected_series",
    "extract_tracks_and_crossover",
    "filter_telemetry_events",
]
