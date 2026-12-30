"""
Tầng Model — Ổn định hóa Khung bao theo Thời gian (1€ Filter, Casiez et al. CHI 2012),
Bộ xử lý lồng hộp nhận thức quỹ đạo (Track-Aware Nested-Box Handler), Spike Gating
và Giữ khung phân cấp theo thời gian thực (`HOLD` / `OCC-HOLD` / `LOCK-HOLD`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Set, Tuple

from src.models.geometry import compute_iomin, compute_iou, cxcywh_to_xyxy, xyxy_to_cxcywh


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


class BBoxStabilizer:
    """Bộ ổn định hóa đa mục tiêu (Multi-Track BBox Stabilizer) dành cho chuỗi Planning UAV."""

    def __init__(
        self,
        fps: float = 30.0,
        min_cutoff: float = 1.2,
        beta: float = 0.012,
        d_cutoff: float = 1.0,
        max_hold_frames: Optional[int] = None,
        max_hold_sec: Optional[float] = None,
        occluded_hold_sec: Optional[float] = None,
        locked_hold_sec: Optional[float] = None,
        hold_drift_frames: int = 2,
        spike_center_px: float = 40.0,
        spike_center_rel: float = 0.30,
        spike_frame_rel: float = 0.10,
        spike_gap_cap: float = 1.6,
        spike_size_ratio: float = 0.25,
        spike_damp_gain: float = 0.30,
        hold_velocity_decay: float = 0.50,
        pan_cancel_step_rel: float = 0.045,
        pan_cancel_cum_rel: float = 0.12,
        locked_pan_cancel_cum_rel: float = 0.25,
        suppress_nested: bool = True,
        nested_iomin_thresh: float = 0.82,
        nested_dup_iou: float = 0.70,
        nested_part_area_ratio: float = 0.65,
        nested_min_independent_hits: int = 5,
    ):
        self.fps = max(1.0, float(fps))
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._init_hold_budgets(max_hold_frames, max_hold_sec, occluded_hold_sec, locked_hold_sec)

        self.hold_drift_frames = max(0, int(hold_drift_frames))
        self.spike_center_px = float(spike_center_px)
        self.spike_center_rel = float(spike_center_rel)
        self.spike_frame_rel = float(spike_frame_rel)
        self.spike_gap_cap = max(1.0, float(spike_gap_cap))
        self.spike_size_ratio = float(spike_size_ratio)
        self.spike_damp_gain = float(spike_damp_gain)
        self.hold_velocity_decay = float(hold_velocity_decay)
        self.pan_cancel_step_rel = max(0.0, float(pan_cancel_step_rel))
        self.pan_cancel_cum_rel = max(0.0, float(pan_cancel_cum_rel))
        self.locked_pan_cancel_cum_rel = max(0.0, float(locked_pan_cancel_cum_rel))
        self.suppress_nested = bool(suppress_nested)
        self.nested_iomin_thresh = float(nested_iomin_thresh)
        self.nested_dup_iou = float(nested_dup_iou)
        self.nested_part_area_ratio = float(nested_part_area_ratio)
        self.nested_min_independent_hits = max(1, int(nested_min_independent_hits))

        self._tracks: Dict[int, _TrackFilterState] = {}
        self.last_nested_suppressed: int = 0
        self.total_nested_suppressed: int = 0

    def _init_hold_budgets(
        self,
        max_hold_frames: Optional[int],
        max_hold_sec: Optional[float],
        occluded_hold_sec: Optional[float],
        locked_hold_sec: Optional[float],
    ) -> None:
        if max_hold_sec is None and max_hold_frames is None:
            self.max_hold_sec: Optional[float] = 0.25
            self.occluded_hold_sec: Optional[float] = (
                0.45 if occluded_hold_sec is None else max(0.0, float(occluded_hold_sec))
            )
            self.locked_hold_sec: Optional[float] = (
                0.50 if locked_hold_sec is None else max(0.0, float(locked_hold_sec))
            )
            self.max_hold_frames: Optional[int] = None
            return

        self.max_hold_sec = None if max_hold_sec is None else max(0.0, float(max_hold_sec))
        if occluded_hold_sec is not None:
            self.occluded_hold_sec = max(0.0, float(occluded_hold_sec))
        elif self.max_hold_sec is not None:
            self.occluded_hold_sec = max(self.max_hold_sec, 0.45)
        else:
            self.occluded_hold_sec = None
        if locked_hold_sec is not None:
            self.locked_hold_sec = max(0.0, float(locked_hold_sec))
        elif self.max_hold_sec is not None:
            self.locked_hold_sec = self.max_hold_sec * 2.0
        else:
            self.locked_hold_sec = None
        self.max_hold_frames = None if max_hold_frames is None else max(0, int(max_hold_frames))

    def reset(self) -> None:
        self._tracks.clear()
        self.last_nested_suppressed = 0
        self.total_nested_suppressed = 0

    def _dedup_keyframe_detections(
        self,
        detections: List[Dict[str, Any]],
        cam_dx: float,
        cam_dy: float,
    ) -> Dict[int, Dict[str, Any]]:
        dedup_dets: Dict[int, Dict[str, Any]] = {}
        for det in detections:
            tid = int(det["track_id"])
            if tid not in dedup_dets:
                dedup_dets[tid] = det
                continue
            st_prev = self._tracks.get(tid)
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

    def _filter_nested_detections(
        self,
        dedup_dets: Dict[int, Dict[str, Any]],
        locked_id: Optional[int] = None,
    ) -> Tuple[Dict[int, Dict[str, Any]], Set[int]]:
        """Track-Aware Nested-Box Suppression ở Tầng 5 (giữ nguyên 100% YOLO26 Native NMS-Free ở Tầng 3)."""
        self.last_nested_suppressed = 0
        if not self.suppress_nested or len(dedup_dets) <= 1:
            return dedup_dets, set()

        tids = list(dedup_dets.keys())
        boxes = {tid: tuple(float(v) for v in dedup_dets[tid]["bbox"]) for tid in tids}
        areas = {tid: max(1.0, (boxes[tid][2] - boxes[tid][0]) * (boxes[tid][3] - boxes[tid][1])) for tid in tids}
        confs = {tid: float(dedup_dets[tid].get("conf", 0.0)) for tid in tids}
        indeps = {tid: (self._tracks[tid].independent_hits if tid in self._tracks else 0) for tid in tids}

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
                if iomin < self.nested_iomin_thresh and iou < self.nested_dup_iou:
                    continue
                if iou >= self.nested_dup_iou:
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
                    and areas[small] <= self.nested_part_area_ratio * areas[big]
                    and confs[small] <= confs[big] + 0.10
                    and b_s[3] <= b_b[3] - 0.08 * h_b
                )
                if (is_same_span and indeps[small] < self.nested_min_independent_hits) or is_upper:
                    suppressed.add(small)

        if suppressed:
            self.last_nested_suppressed = len(suppressed)
            self.total_nested_suppressed += len(suppressed)
            return {tid: det for tid, det in dedup_dets.items() if tid not in suppressed}, contained_ids - suppressed
        return dedup_dets, contained_ids

    def _init_new_track_state(
        self, tid: int, cx: float, cy: float, w: float, h: float, conf: float,
        frame_idx: int, step_dt: float, frame_shape: Optional[Tuple[int, int]], contained_ids: Set[int],
    ) -> Tuple[float, float, float, float]:
        cx_f = OneEuroFilter1D(self.min_cutoff, self.beta, self.d_cutoff)
        cy_f = OneEuroFilter1D(self.min_cutoff, self.beta, self.d_cutoff)
        w_f = OneEuroFilter1D(self.min_cutoff * 0.75, self.beta * 0.5, self.d_cutoff)
        h_f = OneEuroFilter1D(self.min_cutoff * 0.75, self.beta * 0.5, self.d_cutoff)
        smooth_bbox = cxcywh_to_xyxy(
            cx_f.filter(cx, step_dt), cy_f.filter(cy, step_dt), w_f.filter(w, step_dt), h_f.filter(h, step_dt), frame_shape
        )
        self._tracks[tid] = _TrackFilterState(
            cx_f=cx_f, cy_f=cy_f, w_f=w_f, h_f=h_f,
            last_bbox=smooth_bbox, last_conf=conf, last_seen_frame=frame_idx,
            independent_hits=0 if tid in contained_ids else 1,
        )
        return smooth_bbox

    def _update_observed_track(
        self,
        det: Dict[str, Any],
        frame_idx: int,
        step_dt: float,
        cam_dx: float,
        cam_dy: float,
        frame_shape: Optional[Tuple[int, int]],
        contained_ids: Set[int],
    ) -> Dict[str, Any]:
        tid = int(det["track_id"])
        raw_bbox = tuple(float(v) for v in det["bbox"])
        conf = float(det.get("conf", 0.0))
        cx, cy, w, h = xyxy_to_cxcywh(raw_bbox)
        st = self._tracks.get(tid)
        flagged_spike, spike_reason = False, ""

        if st is None:
            smooth_bbox = self._init_new_track_state(tid, cx, cy, w, h, conf, frame_idx, step_dt, frame_shape, contained_ids)
        else:
            prev_cx, prev_cy, prev_w, prev_h = xyxy_to_cxcywh(st.last_bbox)
            pred_cx, pred_cy = prev_cx + cam_dx, prev_cy + cam_dy
            prev_L, cur_L = math.sqrt(max(1.0, prev_w * prev_h)), math.sqrt(max(1.0, w * h))
            frame_gap = max(1, frame_idx - st.last_seen_frame)

            dist_c = math.hypot(cx - pred_cx, cy - pred_cy)
            base_dist = max(self.spike_center_px, self.spike_center_rel * prev_L)
            if frame_shape is not None and min(frame_shape) > 0:
                base_dist = min(base_dist, max(self.spike_center_px, self.spike_frame_rel * min(frame_shape)))
            eff_gap = min(6.0, max(float(frame_gap), step_dt * self.fps))
            max_dist = base_dist * max(min(6.0, step_dt * self.fps), min(self.spike_gap_cap, 1.0 + 0.12 * (eff_gap - 1.0)))
            size_rel = abs(cur_L - prev_L) / max(prev_L, 1.0)

            reasons = []
            if dist_c > max_dist:
                reasons.append(f"center_jump({dist_c:.1f}px>{max_dist:.1f}px)")
            if size_rel > self.spike_size_ratio:
                reasons.append(f"size_jump({size_rel*100:.0f}%)")

            in_cx, in_cy, in_w, in_h = cx, cy, w, h
            if reasons:
                flagged_spike, spike_reason = True, "+".join(reasons)
                st.spike_streak += 1
                if st.spike_streak <= 3:
                    g = self.spike_damp_gain
                    in_cx, in_cy = pred_cx + g * (cx - pred_cx), pred_cy + g * (cy - pred_cy)
                    in_w, in_h = prev_w + g * (w - prev_w), prev_h + g * (h - prev_h)
                else:
                    st.cx_f.reset(); st.cy_f.reset(); st.w_f.reset(); st.h_f.reset()
                    st.spike_streak = 0
            else:
                st.spike_streak = 0
                if math.hypot(cam_dx, cam_dy) > 1.5:
                    st.cx_f.shift(cam_dx); st.cy_f.shift(cam_dy)

            eff_dt = max(1e-3, st.hold_elapsed_sec + step_dt, float(frame_gap) / self.fps)
            scx, scy = st.cx_f.filter(in_cx, eff_dt), st.cy_f.filter(in_cy, eff_dt)
            sw, sh = max(4.0, st.w_f.filter(in_w, eff_dt)), max(4.0, st.h_f.filter(in_h, eff_dt))
            smooth_bbox = cxcywh_to_xyxy(scx, scy, sw, sh, frame_shape)

            st.vel_cx, st.vel_cy = (scx - pred_cx) / eff_dt, (scy - pred_cy) / eff_dt
            st.last_bbox, st.last_conf, st.last_seen_frame = smooth_bbox, conf, frame_idx
            st.hold_streak, st.hold_elapsed_sec, st.hold_pan_cum_px, st.occluded_hold = 0, 0.0, 0.0, False
            if tid not in contained_ids:
                st.independent_hits += 1

        item = dict(det)
        item.update({
            "track_id": tid, "bbox": smooth_bbox, "raw_bbox": raw_bbox, "conf": conf,
            "is_forward_fill": False, "is_occluded_hold": False, "flagged_spike": flagged_spike,
            "spike_reason": spike_reason, "hold_streak": 0, "hold_ratio": 0.0,
        })
        return item

    def _check_active_overlap_on_hold(
        self,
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

    def _advance_held_track(
        self,
        tid: int,
        st: _TrackFilterState,
        step_dt: float,
        cam_dx: float,
        cam_dy: float,
        pan_step_px: float,
        frame_shape: Optional[Tuple[int, int]],
        is_keyframe: bool,
        is_locked: bool,
        active_det_boxes: List[Tuple[float, float, float, float]],
    ) -> Optional[Dict[str, Any]]:
        st.hold_streak += 1
        st.hold_elapsed_sec += step_dt
        st.hold_pan_cum_px += pan_step_px

        if self._check_active_overlap_on_hold(st, active_det_boxes, is_locked):
            return None

        if is_locked and self.locked_hold_sec is not None:
            budget_sec = self.locked_hold_sec
        elif st.occluded_hold and self.occluded_hold_sec is not None:
            budget_sec = max(self.max_hold_sec or 0.0, self.occluded_hold_sec)
        else:
            budget_sec = self.max_hold_sec

        if budget_sec is not None and st.hold_elapsed_sec > budget_sec + 1e-6:
            return None
        if self.max_hold_frames is not None and st.hold_streak > self.max_hold_frames:
            return None

        prev_cx, prev_cy, prev_w, prev_h = xyxy_to_cxcywh(st.last_bbox)
        if st.hold_streak <= self.hold_drift_frames:
            decay = (self.hold_velocity_decay ** st.hold_streak) * (0.5 if is_keyframe else 0.7)
            drift_x, drift_y = st.vel_cx * step_dt * decay, st.vel_cy * step_dt * decay
        else:
            st.vel_cx = st.vel_cy = drift_x = drift_y = 0.0

        next_cx, next_cy = prev_cx + cam_dx + drift_x, prev_cy + cam_dy + drift_y
        if abs(cam_dx) > 0.5 or abs(cam_dy) > 0.5:
            st.cx_f.shift(cam_dx)
            st.cy_f.shift(cam_dy)

        if frame_shape is not None and frame_shape[0] > 0 and frame_shape[1] > 0:
            fh, fw = frame_shape
            ref_dim = float(min(fh, fw))
            cum_limit = self.locked_pan_cancel_cum_rel if is_locked else self.pan_cancel_cum_rel
            if (not is_locked and self.pan_cancel_step_rel > 0.0 and (pan_step_px / ref_dim) > self.pan_cancel_step_rel):
                return None
            if cum_limit > 0.0 and (st.hold_pan_cum_px / ref_dim) > cum_limit:
                return None
            if next_cx < 0.02 * fw or next_cx > 0.98 * fw or next_cy < 0.02 * fh or next_cy > 0.98 * fh:
                return None

        held_bbox = cxcywh_to_xyxy(next_cx, next_cy, prev_w, prev_h, frame_shape)
        st.last_bbox = held_bbox

        ratios = []
        if budget_sec is not None and budget_sec > 1e-6:
            ratios.append(st.hold_elapsed_sec / budget_sec)
        if self.max_hold_frames is not None and self.max_hold_frames > 0:
            ratios.append(st.hold_streak / float(self.max_hold_frames))
        hold_ratio = round(min(1.0, max(ratios) if ratios else 0.0), 3)

        return {
            "track_id": tid, "bbox": held_bbox, "raw_bbox": None,
            "conf": st.last_conf * max(0.4, 1.0 - 0.5 * hold_ratio),
            "is_forward_fill": True, "is_occluded_hold": bool(st.occluded_hold),
            "flagged_spike": False, "spike_reason": "",
            "hold_streak": st.hold_streak, "hold_ratio": hold_ratio, "reacquired": False,
        }

    def update(
        self,
        frame_idx: int,
        detections: List[Dict[str, Any]],
        dt: Optional[float] = None,
        frame_shape: Optional[Tuple[int, int]] = None,
        is_keyframe: bool = True,
        camera_shift: Tuple[float, float] = (0.0, 0.0),
        locked_id: Optional[int] = None,
        retired_ids: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        """Cập nhật ổn định hóa danh sách bbox tại `frame_idx`."""
        step_dt = float(dt) if (dt is not None and dt > 0) else (1.0 / self.fps)
        cam_dx, cam_dy = float(camera_shift[0]), float(camera_shift[1])
        if retired_ids:
            for rid in retired_ids:
                self._tracks.pop(int(rid), None)

        seen_ids: Set[int] = set()
        outputs: List[Dict[str, Any]] = []
        if is_keyframe:
            dedup_dets = self._dedup_keyframe_detections(detections, cam_dx, cam_dy)
            dedup_dets, contained_ids = self._filter_nested_detections(dedup_dets, locked_id=locked_id)
            for det in dedup_dets.values():
                seen_ids.add(int(det["track_id"]))
                outputs.append(
                    self._update_observed_track(det, frame_idx, step_dt, cam_dx, cam_dy, frame_shape, contained_ids)
                )

        active_det_boxes = [o["bbox"] for o in outputs if not o.get("is_forward_fill", False)]
        pan_step_px = math.hypot(cam_dx, cam_dy)
        expired_ids: List[int] = []
        for tid, st in self._tracks.items():
            if tid in seen_ids:
                continue
            is_locked = locked_id is not None and tid == int(locked_id)
            held_item = self._advance_held_track(
                tid, st, step_dt, cam_dx, cam_dy, pan_step_px, frame_shape, is_keyframe, is_locked, active_det_boxes
            )
            if held_item is None:
                expired_ids.append(tid)
            else:
                outputs.append(held_item)

        for tid in expired_ids:
            self._tracks.pop(tid, None)
        return outputs
