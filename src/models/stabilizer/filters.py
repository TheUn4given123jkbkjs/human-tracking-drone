"""
Tầng Model — Bộ lọc 1€ Filter 1D (Casiez et al. CHI 2012), trạng thái quỹ đạo
(`_TrackFilterState`) và các hàm thuần tính toán hộp / nested-box / spike gating / overlap.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Set, Tuple

from src.models.geometry import compute_iomin, compute_iou, xyxy_to_cxcywh


class OneEuroFilter1D:
    """Bộ lọc 1€ Filter 1 chiều chuẩn Casiez et al. (CHI 2012)."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.015, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def filter(self, x: float, dt: float) -> float:
        x = float(x)
        if self._x_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            return x
        dt = max(float(dt), 1e-4)
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a_x = self._alpha(cutoff, dt)
        x_hat = a_x * x + (1.0 - a_x) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat

    def shift(self, delta: float) -> None:
        """Dịch chuyển trạng thái bộ lọc theo ego-motion camera để giảm trễ pha khi lia máy."""
        if self._x_prev is not None:
            self._x_prev += float(delta)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0


@dataclass
class _TrackFilterState:
    cx_f: OneEuroFilter1D
    cy_f: OneEuroFilter1D
    w_f: OneEuroFilter1D
    h_f: OneEuroFilter1D
    last_bbox: Tuple[float, float, float, float]
    last_conf: float
    last_seen_frame: int
    hold_streak: int = 0
    hold_elapsed_sec: float = 0.0
    hold_pan_cum_px: float = 0.0
    occluded_hold: bool = False
    spike_streak: int = 0
    vel_cx: float = 0.0
    vel_cy: float = 0.0
    independent_hits: int = 0


def dedup_keyframe_detections(
    detections: List[Dict[str, Any]],
    tracks: Dict[int, _TrackFilterState],
    cam_dx: float,
    cam_dy: float,
) -> Dict[int, Dict[str, Any]]:
    """Khử trùng lặp detection cùng `track_id` trong một keyframe theo khoảng cách dự đoán hoặc độ tin cậy."""
    dedup_dets: Dict[int, Dict[str, Any]] = {}
    for det in detections:
        tid = int(det["track_id"])
        if tid not in dedup_dets:
            dedup_dets[tid] = det
            continue
        st_prev = tracks.get(tid)
        if st_prev is not None:
            pcx, pcy, _, _ = xyxy_to_cxcywh(st_prev.last_bbox)
            pcx += cam_dx
            pcy += cam_dy
            c_old = xyxy_to_cxcywh(dedup_dets[tid]["bbox"])
            c_new = xyxy_to_cxcywh(det["bbox"])
            if math.hypot(c_new[0] - pcx, c_new[1] - pcy) < math.hypot(c_old[0] - pcx, c_old[1] - pcy):
                dedup_dets[tid] = det
        elif float(det.get("conf", 0.0)) > float(dedup_dets[tid].get("conf", 0.0)):
            dedup_dets[tid] = det
    return dedup_dets


def filter_nested_detections(
    dedup_dets: Dict[int, Dict[str, Any]],
    tracks: Dict[int, _TrackFilterState],
    locked_id: Optional[int],
    suppress_nested: bool,
    nested_iomin_thresh: float,
    nested_dup_iou: float,
    nested_part_area_ratio: float,
    nested_min_independent_hits: int,
) -> Tuple[Dict[int, Dict[str, Any]], Set[int], int]:
    """Track-Aware Nested-Box Suppression ở Tầng 5 (giữ nguyên 100% YOLO26 Native NMS-Free ở Tầng 3)."""
    if not suppress_nested or len(dedup_dets) <= 1:
        return dedup_dets, set(), 0

    tids = list(dedup_dets.keys())
    boxes = {tid: tuple(float(v) for v in dedup_dets[tid]["bbox"]) for tid in tids}
    areas = {tid: max(1.0, (boxes[tid][2] - boxes[tid][0]) * (boxes[tid][3] - boxes[tid][1])) for tid in tids}
    confs = {tid: float(dedup_dets[tid].get("conf", 0.0)) for tid in tids}
    indeps = {tid: (tracks[tid].independent_hits if tid in tracks else 0) for tid in tids}

    suppressed: Set[int] = set()
    contained_ids: Set[int] = set()
    for i, ti in enumerate(tids):
        if ti in suppressed:
            continue
        for tj in tids[i + 1 :]:
            if tj in suppressed or ti in suppressed:
                continue
            iou = compute_iou(boxes[ti], boxes[tj])
            iomin = compute_iomin(boxes[ti], boxes[tj])
            if iomin < nested_iomin_thresh and iou < nested_dup_iou:
                continue
            if iou >= nested_dup_iou:
                key_i = (1 if (locked_id is not None and ti == locked_id) else 0, indeps[ti], confs[ti], areas[ti])
                key_j = (1 if (locked_id is not None and tj == locked_id) else 0, indeps[tj], confs[tj], areas[tj])
                loser = tj if key_i >= key_j else ti
                if locked_id is None or loser != locked_id:
                    suppressed.add(loser)
                continue

            small, big = (ti, tj) if areas[ti] <= areas[tj] else (tj, ti)
            contained_ids.add(small)
            if locked_id is not None and small == locked_id:
                continue
            b_s, b_b = boxes[small], boxes[big]
            w_s, w_b = max(1.0, b_s[2] - b_s[0]), max(1.0, b_b[2] - b_b[0])
            h_b = max(1.0, b_b[3] - b_b[1])
            is_same_span = (w_s >= 0.45 * w_b) and (abs(0.5 * (b_s[0] + b_s[2] - b_b[0] - b_b[2])) <= 0.30 * w_b)
            is_upper = (
                is_same_span
                and areas[small] <= nested_part_area_ratio * areas[big]
                and confs[small] <= confs[big] + 0.10
                and b_s[3] <= b_b[3] - 0.08 * h_b
            )
            if (is_same_span and indeps[small] < nested_min_independent_hits) or is_upper:
                suppressed.add(small)

    if suppressed:
        filtered = {tid: det for tid, det in dedup_dets.items() if tid not in suppressed}
        return filtered, contained_ids - suppressed, len(suppressed)
    return dedup_dets, contained_ids, 0


def evaluate_bbox_spike(
    cx: float,
    cy: float,
    w: float,
    h: float,
    pred_cx: float,
    pred_cy: float,
    prev_w: float,
    prev_h: float,
    frame_gap: int,
    step_dt: float,
    fps: float,
    frame_shape: Optional[Tuple[int, int]],
    spike_center_px: float,
    spike_center_rel: float,
    spike_frame_rel: float,
    spike_gap_cap: float,
    spike_size_ratio: float,
) -> List[str]:
    """Đánh giá nhảy tâm hoặc nhảy kích thước bất thường (Spike Gating) và trả về danh sách lý do."""
    prev_L, cur_L = math.sqrt(max(1.0, prev_w * prev_h)), math.sqrt(max(1.0, w * h))
    dist_c = math.hypot(cx - pred_cx, cy - pred_cy)
    base_dist = max(spike_center_px, spike_center_rel * prev_L)
    if frame_shape is not None and min(frame_shape) > 0:
        base_dist = min(base_dist, max(spike_center_px, spike_frame_rel * min(frame_shape)))
    eff_gap = min(6.0, max(float(frame_gap), step_dt * fps))
    max_dist = base_dist * max(min(6.0, step_dt * fps), min(spike_gap_cap, 1.0 + 0.12 * (eff_gap - 1.0)))
    size_rel = abs(cur_L - prev_L) / max(prev_L, 1.0)

    reasons: List[str] = []
    if dist_c > max_dist:
        reasons.append(f"center_jump({dist_c:.1f}px>{max_dist:.1f}px)")
    if size_rel > spike_size_ratio:
        reasons.append(f"size_jump({size_rel*100:.0f}%)")
    return reasons


def check_active_overlap_on_hold(
    st: _TrackFilterState,
    active_det_boxes: List[Tuple[float, float, float, float]],
    is_locked: bool,
) -> bool:
    """Trả về True nếu hộp [HOLD] đã bị hộp thật mới phủ đè và cần hủy ngay lập tức."""
    if not active_det_boxes:
        return False
    hcx, hcy, hw, hh = xyxy_to_cxcywh(st.last_bbox)
    hL = math.sqrt(max(1.0, hw * hh))
    for ab in active_det_boxes:
        iou_ab = compute_iou(st.last_bbox, ab)
        iomin_ab = compute_iomin(st.last_bbox, ab)
        if (not is_locked) and (iou_ab > 0.55 or iomin_ab > 0.80):
            return True
        if (0.05 <= iou_ab <= 0.45) and (iomin_ab < 0.75):
            st.occluded_hold = True
        elif iou_ab <= 0.45 and iomin_ab < 0.75:
            acx, acy, aw, ah = xyxy_to_cxcywh(ab)
            aL = math.sqrt(max(1.0, aw * ah))
            d_ab = math.hypot(hcx - acx, hcy - acy)
            if (0.35 * 0.5 * (hL + aL)) <= d_ab < (0.75 * 0.5 * (hL + aL)):
                st.occluded_hold = True
    return False
