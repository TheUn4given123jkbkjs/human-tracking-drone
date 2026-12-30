"""
Tầng Model — Ổn định hóa Khung bao theo Thời gian (1€ Filter, Casiez et al. CHI 2012),
Bộ xử lý lồng hộp nhận thức quỹ đạo (Track-Aware Nested-Box Handler), Spike Gating
và Giữ khung phân cấp theo thời gian thực (`HOLD` / `OCC-HOLD` / `LOCK-HOLD`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

from src.models.geometry import cxcywh_to_xyxy, xyxy_to_cxcywh
from src.models.stabilizer.filters import (
    OneEuroFilter1D,
    _TrackFilterState,
    check_active_overlap_on_hold,
    dedup_keyframe_detections,
    evaluate_bbox_spike,
    filter_nested_detections,
)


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
            frame_gap = max(1, frame_idx - st.last_seen_frame)
            reasons = evaluate_bbox_spike(
                cx, cy, w, h, pred_cx, pred_cy, prev_w, prev_h,
                frame_gap, step_dt, self.fps, frame_shape,
                self.spike_center_px, self.spike_center_rel, self.spike_frame_rel,
                self.spike_gap_cap, self.spike_size_ratio,
            )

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

        if check_active_overlap_on_hold(st, active_det_boxes, is_locked):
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
            dedup_dets = dedup_keyframe_detections(detections, self._tracks, cam_dx, cam_dy)
            self.last_nested_suppressed = 0
            dedup_dets, contained_ids, n_sup = filter_nested_detections(
                dedup_dets, self._tracks, locked_id, self.suppress_nested,
                self.nested_iomin_thresh, self.nested_dup_iou,
                self.nested_part_area_ratio, self.nested_min_independent_hits,
            )
            if n_sup:
                self.last_nested_suppressed = n_sup
                self.total_nested_suppressed += n_sup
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


__all__ = [
    "BBoxStabilizer",
    "OneEuroFilter1D",
    "_TrackFilterState",
]
