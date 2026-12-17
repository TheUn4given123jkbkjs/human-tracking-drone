"""
Module Ổn Định Hóa Bounding Box Theo Thời Gian (Temporal BBox Stabilization)
và Kiểm Định Bất Thường (BBox Anomaly Flagging) phục vụ Planning / Visual Servoing UAV.

Cơ sở khoa học đã kiểm chứng:
1. One Euro Filter (1€ Filter): Casiez, Roussel, Vogel (ACM CHI 2012, DOI: 10.1145/2207676.2208639)
   - Lọc độc lập 4 thành phần (cx, cy, w, h) bằng bộ lọc thông thấp thích nghi theo vận tốc:
     triệt tiêu rung giật (jitter) khi mục tiêu đứng yên, giảm thiểu độ trễ pha khi di chuyển nhanh.
2. Spike / Outlier Gating:
   - Phát hiện và gắn cờ các điểm nhảy tọa độ tâm hoặc thay đổi kích thước cạnh bất thường
     (do motion blur, che khuất bán phần, hoặc crossover) để tránh gây xung đột hàm planning.
3. Bounded Forward-Fill (Full-Frame Continuity):
   - Duy trì khung bao liên tục (lấy bbox ổn định từ frame trước đó) trong các khung trung gian
     (khi detect theo tần số đại diện K FPS) hoặc khi detector rớt khung ngắn hạn, không tạo "box ma"
     nhờ giới hạn thời gian giữ tối đa (max_hold_frames).
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class GlobalMotionEstimator:
    """
    Ước lượng chuyển động nền toàn khung hình (Camera Pan / Ego-motion) chuẩn BoT-SORT
    bằng Sparse Lucas-Kanade Optical Flow + RANSAC Partial Affine (`cv2.estimateAffinePartial2D`)
    có che mặt nạ loại trừ vùng người di động (`fg_boxes`) để kháng Foreground Hijacking ở cự ly gần 1.5–2m.
    Trả về (dx, dy, quality) theo hệ tọa độ pixel khung hình gốc:
    nếu cảnh vật dịch sang phải +dx pixel (camera lia sang trái), hàm trả về (+dx, dy).
    """

    def __init__(
        self,
        work_size: Tuple[int, int] = (320, 180),
        min_response: float = 0.25,
        max_corners: int = 120,
    ):
        self.work_w, self.work_h = int(work_size[0]), int(work_size[1])
        self.min_response = float(min_response)
        self.max_corners = int(max_corners)
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_shape: Optional[Tuple[int, int]] = None
        self.last_affine_full: np.ndarray = np.eye(2, 3, dtype=np.float32)

    def reset(self):
        self._prev_gray = None
        self._prev_shape = None
        self.last_affine_full = np.eye(2, 3, dtype=np.float32)

    def _build_bg_mask(
        self,
        fw: int,
        fh: int,
        fg_boxes: Optional[List[Tuple[float, float, float, float]]],
    ) -> Optional[np.ndarray]:
        if not fg_boxes:
            return None
        mask = np.full((self.work_h, self.work_w), 255, dtype=np.uint8)
        sx = self.work_w / float(fw)
        sy = self.work_h / float(fh)
        for box in fg_boxes:
            x1, y1, x2, y2 = box
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            mx = 0.10 * bw
            my = 0.10 * bh
            ix1 = max(0, int(math.floor((x1 - mx) * sx)))
            iy1 = max(0, int(math.floor((y1 - my) * sy)))
            ix2 = min(self.work_w, int(math.ceil((x2 + mx) * sx)))
            iy2 = min(self.work_h, int(math.ceil((y2 + my) * sy)))
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = 0
        # Chỉ áp mask khi vẫn còn ít nhất 15% diện tích nền để tìm góc đặc trưng
        if int(np.count_nonzero(mask)) < int(0.15 * self.work_w * self.work_h):
            return None
        return mask

    def estimate(
        self,
        frame: np.ndarray,
        fg_boxes: Optional[List[Tuple[float, float, float, float]]] = None,
    ) -> Tuple[float, float, float]:
        if frame is None or frame.ndim < 2 or frame.shape[0] < 32 or frame.shape[1] < 32:
            return 0.0, 0.0, 0.0
        fh, fw = frame.shape[:2]
        src_gray = frame[:, :, 1] if frame.ndim == 3 else frame
        cur = cv2.resize(src_gray, (self.work_w, self.work_h), interpolation=cv2.INTER_AREA)

        if self._prev_gray is None or self._prev_shape != (fh, fw):
            self._prev_gray = cur
            self._prev_shape = (fh, fw)
            self.last_affine_full = np.eye(2, 3, dtype=np.float32)
            return 0.0, 0.0, 1.0

        prev = self._prev_gray
        bg_mask = self._build_bg_mask(fw, fh, fg_boxes)
        pts0 = cv2.goodFeaturesToTrack(
            prev,
            maxCorners=self.max_corners,
            qualityLevel=0.02,
            minDistance=10,
            mask=bg_mask,
            blockSize=5,
        )
        self._prev_gray = cur
        self._prev_shape = (fh, fw)

        if pts0 is None or len(pts0) < 6:
            return 0.0, 0.0, 0.0

        pts1, status, _ = cv2.calcOpticalFlowPyrLK(
            prev,
            cur,
            pts0,
            None,
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )
        if pts1 is None or status is None:
            return 0.0, 0.0, 0.0

        st_flat = status.reshape(-1) == 1
        p0 = pts0.reshape(-1, 2)[st_flat]
        p1 = pts1.reshape(-1, 2)[st_flat]
        if len(p0) < 6:
            return 0.0, 0.0, 0.0

        M, inliers = cv2.estimateAffinePartial2D(
            p0,
            p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.5,
            maxIters=500,
            confidence=0.99,
        )
        if M is None or inliers is None:
            return 0.0, 0.0, 0.0

        n_inliers = int(inliers.sum())
        quality = float(n_inliers) / float(len(p0))
        if n_inliers < 4 or quality < self.min_response:
            return 0.0, 0.0, quality

        # Tính dịch chuyển tương đương tại tâm khung hình (xử lý cả tịnh tiến + xoay/zoom nhẹ)
        cx_s, cy_s = self.work_w * 0.5, self.work_h * 0.5
        new_cx = float(M[0, 0] * cx_s + M[0, 1] * cy_s + M[0, 2])
        new_cy = float(M[1, 0] * cx_s + M[1, 1] * cy_s + M[1, 2])
        dx_s = new_cx - cx_s
        dy_s = new_cy - cy_s

        if not math.isfinite(dx_s) or not math.isfinite(dy_s):
            return 0.0, 0.0, 0.0
        if abs(dx_s) > self.work_w * 0.40 or abs(dy_s) > self.work_h * 0.40:
            return 0.0, 0.0, quality

        dx = float(dx_s) * (fw / float(self.work_w))
        dy = float(dy_s) * (fh / float(self.work_h))
        # Quy đổi ma trận affine 2x3 sang hệ tọa độ khung gốc để chia sẻ cho BoT-SORT (0 ms chạy trùng, WP46.1)
        sx_inv = fw / float(self.work_w)
        sy_inv = fh / float(self.work_h)
        m_full = np.array(
            [
                [float(M[0, 0]), float(M[0, 1]) * (sx_inv / sy_inv), float(M[0, 2]) * sx_inv],
                [float(M[1, 0]) * (sy_inv / sx_inv), float(M[1, 1]), float(M[1, 2]) * sy_inv],
            ],
            dtype=np.float32,
        )
        if np.all(np.isfinite(m_full)):
            self.last_affine_full = m_full
        else:
            self.last_affine_full = np.eye(2, 3, dtype=np.float32)
        return dx, dy, quality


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
        # 1. Ước lượng đạo hàm (tốc độ) đã lọc nhiễu
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        # 2. Tần số cắt thích nghi theo vận tốc: fc = min_cutoff + beta * |dx_hat|
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a_x = self._alpha(cutoff, dt)
        x_hat = a_x * x + (1.0 - a_x) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat

    @property
    def value(self) -> Optional[float]:
        return self._x_prev

    def shift(self, delta: float):
        """Dịch chuyển trạng thái bộ lọc theo ego-motion camera để giảm trễ pha khi lia máy."""
        if self._x_prev is not None:
            self._x_prev += float(delta)

    def reset(self):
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


def xyxy_to_cxcywh(bbox: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    w = max(1.0, float(x2) - float(x1))
    h = max(1.0, float(y2) - float(y1))
    return float(x1) + w / 2.0, float(y1) + h / 2.0, w, h


def cxcywh_to_xyxy(
    cx: float, cy: float, w: float, h: float, frame_shape: Optional[Tuple[int, int]] = None
) -> Tuple[float, float, float, float]:
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    if frame_shape is not None:
        fh, fw = frame_shape
        x1 = max(0.0, min(float(fw - 1), x1))
        y1 = max(0.0, min(float(fh - 1), y1))
        x2 = max(x1 + 1.0, min(float(fw), x2))
        y2 = max(y1 + 1.0, min(float(fh), y2))
    return (x1, y1, x2, y2)


def bbox_side_length(bbox: Tuple[float, float, float, float]) -> float:
    """Độ dài cạnh đại diện L = sqrt(w * h) — bất biến tốt với thay đổi tư thế đứng/ngồi."""
    _, _, w, h = xyxy_to_cxcywh(bbox)
    return math.sqrt(max(1.0, w * h))


def compute_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def compute_iomin(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """Tỷ lệ diện tích giao trên diện tích hộp nhỏ hơn (phát hiện hộp lồng nhau / trùng đối tượng)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


class BBoxStabilizer:
    """
    Bộ ổn định hóa đa mục tiêu (Multi-Track BBox Stabilizer) dành cho chuỗi Planning UAV:
    - Lọc 1€ Filter độc lập cho (cx, cy, w, h).
    - Gắn cờ & giảm chấn các điểm giật bất thường (Spike / Crossover Gating).
    - Forward-Fill có giới hạn (max_hold_frames) giữ hộp liên tục 100% qua các frame bị rớt
      hoặc giữa các frame đại diện khi detect ở tần số thấp hơn FPS video.
    """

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

        # Mặc định dùng ngưỡng Hold theo thời gian thực (0.25s nền / 0.50s mục tiêu khóa)
        # để không bị kéo dài thành bóng ma khi FPS thu nhận thực tế thấp hơn 60 FPS.
        # Vẫn tương thích ngược 100% nếu caller truyền tường minh max_hold_frames.
        if max_hold_sec is None and max_hold_frames is None:
            self.max_hold_sec: Optional[float] = 0.25
            self.occluded_hold_sec: Optional[float] = (
                0.45 if occluded_hold_sec is None else max(0.0, float(occluded_hold_sec))
            )
            self.locked_hold_sec: Optional[float] = (
                0.50 if locked_hold_sec is None else max(0.0, float(locked_hold_sec))
            )
            self.max_hold_frames: Optional[int] = None
        else:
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
        self._last_frame_idx: int = 0
        self.last_nested_suppressed: int = 0
        self.total_nested_suppressed: int = 0

    def reset(self):
        self._tracks.clear()
        self._last_frame_idx = 0
        self.last_nested_suppressed = 0
        self.total_nested_suppressed = 0

    def _filter_nested_detections(
        self,
        dedup_dets: Dict[int, Dict[str, Any]],
        locked_id: Optional[int] = None,
    ) -> Tuple[Dict[int, Dict[str, Any]], set]:
        """
        Bộ xử lý lồng hộp nhận thức quỹ đạo (Track-Aware Nested-Box Suppression) tại Tầng 5:
        - Khác biệt hoàn toàn với Detector NMS (chỉ lọc IoU mù): giữ nguyên 100% YOLO26 Native NMS-Free
          ở Tầng 3, dùng lịch sử độ độc lập (`independent_hits`) + hình học chứa lồng (`IoMin`) +
          bảo vệ `locked_id` để:
            1) Loại hộp bán thân/đầu sinh ra lồng bên trong hộp toàn thân (`IoMin >= 0.82`).
            2) Loại hộp trùng lặp gần như đè khít (`IoU >= 0.70`) trên cùng 1 người.
            3) Bảo vệ 2 người thật (người nhỏ đã đi độc lập >= 5 frame rồi mới đi qua trước người lớn).
        Trả về `(filtered_dets, contained_ids)` để chỉ tăng `independent_hits` cho track không bị lồng.
        """
        self.last_nested_suppressed = 0
        if not self.suppress_nested or len(dedup_dets) <= 1:
            return dedup_dets, set()

        tids = list(dedup_dets.keys())
        boxes = {tid: tuple(float(v) for v in dedup_dets[tid]["bbox"]) for tid in tids}
        areas = {tid: max(1.0, (boxes[tid][2] - boxes[tid][0]) * (boxes[tid][3] - boxes[tid][1])) for tid in tids}
        confs = {tid: float(dedup_dets[tid].get("conf", 0.0)) for tid in tids}
        indeps = {tid: (self._tracks[tid].independent_hits if tid in self._tracks else 0) for tid in tids}

        suppressed = set()
        contained_ids = set()

        for i in range(len(tids)):
            ti = tids[i]
            if ti in suppressed:
                continue
            for j in range(i + 1, len(tids)):
                tj = tids[j]
                if tj in suppressed or ti in suppressed:
                    continue
                bi, bj = boxes[ti], boxes[tj]
                iou = compute_iou(bi, bj)
                iomin = compute_iomin(bi, bj)
                if iomin < self.nested_iomin_thresh and iou < self.nested_dup_iou:
                    continue

                # Nhánh 1: Hai hộp gần như trùng khít nhau (duplicate cùng 1 người)
                if iou >= self.nested_dup_iou:
                    key_i = (1 if (locked_id is not None and ti == locked_id) else 0, indeps[ti], confs[ti], areas[ti])
                    key_j = (1 if (locked_id is not None and tj == locked_id) else 0, indeps[tj], confs[tj], areas[tj])
                    loser = tj if key_i >= key_j else ti
                    if locked_id is None or loser != locked_id:
                        suppressed.add(loser)
                    continue

                # Nhánh 2: Hộp nhỏ lồng sâu bên trong hộp lớn (IoMin >= 0.82)
                if areas[ti] <= areas[tj]:
                    small, big = ti, tj
                else:
                    small, big = tj, ti
                contained_ids.add(small)

                if locked_id is not None and small == locked_id:
                    continue

                b_small, b_big = boxes[small], boxes[big]
                w_small = max(1.0, b_small[2] - b_small[0])
                w_big = max(1.0, b_big[2] - b_big[0])
                h_big = max(1.0, b_big[3] - b_big[1])
                cx_small = 0.5 * (b_small[0] + b_small[2])
                cx_big = 0.5 * (b_big[0] + b_big[2])
                # Hộp bán thân của CÙNG 1 người luôn có bề rộng >= 45% bề rộng vai người đó và tâm ngang gần nhau;
                # người thật ngồi/đứng xa phía sau vai (vd w_small/w_big = 0.25) phải được bảo vệ!
                is_same_person_span = (w_small >= 0.45 * w_big) and (abs(cx_small - cx_big) <= 0.30 * w_big)
                is_upper_part = (
                    is_same_person_span
                    and areas[small] <= self.nested_part_area_ratio * areas[big]
                    and confs[small] <= confs[big] + 0.10
                    and b_small[3] <= b_big[3] - 0.08 * h_big
                )
                is_born_inside = is_same_person_span and (indeps[small] < self.nested_min_independent_hits)
                if is_born_inside or is_upper_part:
                    suppressed.add(small)

        if suppressed:
            self.last_nested_suppressed = len(suppressed)
            self.total_nested_suppressed += len(suppressed)
            filtered = {tid: det for tid, det in dedup_dets.items() if tid not in suppressed}
            return filtered, contained_ids - suppressed
        return dedup_dets, contained_ids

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
        """
        Cập nhật danh sách bbox tại `frame_idx`.

        Args:
            frame_idx: Chỉ số khung hình hiện tại.
            detections: Danh sách dict [{"track_id": int, "bbox": (x1,y1,x2,y2), "conf": float, ...}].
                        Khi `is_keyframe=False`, có thể truyền [] để thực hiện pure Forward-Fill.
            dt: Khoảng thời gian thực giữa 2 frame (giây). Nếu None thì tính từ fps.
            frame_shape: (H, W) để kẹp tọa độ hợp lệ trong khung hình.
            is_keyframe: True nếu frame này chạy detector; False nếu là frame trung gian cần Forward-Fill.
            camera_shift: (dx, dy) độ dịch chuyển toàn khung hình (ego-motion) tính từ GlobalMotionEstimator.
            locked_id: ID mục tiêu đang được khóa (nếu có) để phân cấp thời gian giữ & ngưỡng hủy khi lia máy.

        Returns:
            Danh sách dict đã ổn định, mỗi phần tử bổ sung:
              - "bbox": tuple(float x1, y1, x2, y2) đã lọc mượt
              - "raw_bbox": bbox gốc (hoặc None nếu forward-fill)
              - "is_forward_fill": bool
              - "flagged_spike": bool
              - "spike_reason": str
              - "hold_streak": int
              - "hold_ratio": float (0..1)
        """
        step_dt = float(dt) if (dt is not None and dt > 0) else (1.0 / self.fps)
        cam_dx, cam_dy = float(camera_shift[0]), float(camera_shift[1])
        # Giải phóng ngay các ID tạm đã được Tentative Re-ID hợp nhất về ID gốc để không sinh bóng [HOLD]
        if retired_ids:
            for rid in retired_ids:
                self._tracks.pop(int(rid), None)
        seen_ids = set()
        outputs: List[Dict[str, Any]] = []

        if is_keyframe:
            # Chống xung đột nếu cùng 1 frame có 2 bbox bị gán trùng track_id:
            # ưu tiên bbox gần vị trí dự báo nhất (hoặc confidence cao nhất nếu mới)
            dedup_dets: Dict[int, Dict[str, Any]] = {}
            for det in detections:
                tid = int(det["track_id"])
                if tid not in dedup_dets:
                    dedup_dets[tid] = det
                else:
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

            dedup_dets, contained_ids = self._filter_nested_detections(dedup_dets, locked_id=locked_id)

            for det in dedup_dets.values():
                tid = int(det["track_id"])
                raw_bbox = tuple(float(v) for v in det["bbox"])
                conf = float(det.get("conf", 0.0))
                seen_ids.add(tid)

                cx, cy, w, h = xyxy_to_cxcywh(raw_bbox)
                st = self._tracks.get(tid)
                flagged_spike = False
                spike_reason = ""

                if st is None:
                    cx_f = OneEuroFilter1D(self.min_cutoff, self.beta, self.d_cutoff)
                    cy_f = OneEuroFilter1D(self.min_cutoff, self.beta, self.d_cutoff)
                    w_f = OneEuroFilter1D(self.min_cutoff * 0.75, self.beta * 0.5, self.d_cutoff)
                    h_f = OneEuroFilter1D(self.min_cutoff * 0.75, self.beta * 0.5, self.d_cutoff)
                    scx, scy = cx_f.filter(cx, step_dt), cy_f.filter(cy, step_dt)
                    sw, sh = w_f.filter(w, step_dt), h_f.filter(h, step_dt)
                    smooth_bbox = cxcywh_to_xyxy(scx, scy, sw, sh, frame_shape)
                    self._tracks[tid] = _TrackFilterState(
                        cx_f=cx_f, cy_f=cy_f, w_f=w_f, h_f=h_f,
                        last_bbox=smooth_bbox, last_conf=conf, last_seen_frame=frame_idx,
                        independent_hits=0 if tid in contained_ids else 1,
                    )
                else:
                    prev_cx, prev_cy, prev_w, prev_h = xyxy_to_cxcywh(st.last_bbox)
                    pred_cx = prev_cx + cam_dx
                    pred_cy = prev_cy + cam_dy
                    prev_L = math.sqrt(max(1.0, prev_w * prev_h))
                    cur_L = math.sqrt(max(1.0, w * h))
                    frame_gap = max(1, frame_idx - st.last_seen_frame)

                    # Bù ego-motion camera trước khi so Spike để không báo giả khi lia máy hợp lệ
                    dist_c = math.hypot(cx - pred_cx, cy - pred_cy)
                    gap_mult = min(self.spike_gap_cap, 1.0 + 0.12 * (frame_gap - 1))
                    base_dist = max(self.spike_center_px, self.spike_center_rel * prev_L)
                    if frame_shape is not None and min(frame_shape) > 0:
                        base_dist = min(base_dist, max(self.spike_center_px, self.spike_frame_rel * min(frame_shape)))
                    max_dist = base_dist * gap_mult
                    size_rel = abs(cur_L - prev_L) / max(prev_L, 1.0)

                    reasons = []
                    if dist_c > max_dist:
                        reasons.append(f"center_jump({dist_c:.1f}px>{max_dist:.1f}px)")
                    if size_rel > self.spike_size_ratio:
                        reasons.append(f"size_jump({size_rel*100:.0f}%)")

                    in_cx, in_cy, in_w, in_h = cx, cy, w, h
                    if reasons:
                        flagged_spike = True
                        spike_reason = "+".join(reasons)
                        st.spike_streak += 1
                        if st.spike_streak <= 3:
                            g = self.spike_damp_gain
                            in_cx = pred_cx + g * (cx - pred_cx)
                            in_cy = pred_cy + g * (cy - pred_cy)
                            in_w = prev_w + g * (w - prev_w)
                            in_h = prev_h + g * (h - prev_h)
                        else:
                            st.cx_f.reset(); st.cy_f.reset(); st.w_f.reset(); st.h_f.reset()
                            st.spike_streak = 0
                    else:
                        st.spike_streak = 0
                        # Vùng chết mượt 1.5 px đồng nhất giữa active và HOLD (bỏ nhảy bậc gián đoạn 12px cũ)
                        if math.hypot(cam_dx, cam_dy) > 1.5:
                            st.cx_f.shift(cam_dx)
                            st.cy_f.shift(cam_dy)

                    eff_dt = max(step_dt, st.hold_elapsed_sec + step_dt) if st.hold_elapsed_sec > 0.0 else (step_dt * frame_gap)
                    scx = st.cx_f.filter(in_cx, eff_dt)
                    scy = st.cy_f.filter(in_cy, eff_dt)
                    sw = max(4.0, st.w_f.filter(in_w, eff_dt))
                    sh = max(4.0, st.h_f.filter(in_h, eff_dt))
                    smooth_bbox = cxcywh_to_xyxy(scx, scy, sw, sh, frame_shape)

                    st.vel_cx = (scx - pred_cx) / frame_gap
                    st.vel_cy = (scy - pred_cy) / frame_gap
                    st.last_bbox = smooth_bbox
                    st.last_conf = conf
                    st.last_seen_frame = frame_idx
                    st.hold_streak = 0
                    st.hold_elapsed_sec = 0.0
                    st.hold_pan_cum_px = 0.0
                    st.occluded_hold = False
                    if tid not in contained_ids:
                        st.independent_hits += 1

                item = dict(det)
                item.update({
                    "track_id": tid,
                    "bbox": smooth_bbox,
                    "raw_bbox": raw_bbox,
                    "conf": conf,
                    "is_forward_fill": False,
                    "is_occluded_hold": False,
                    "flagged_spike": flagged_spike,
                    "spike_reason": spike_reason,
                    "hold_streak": 0,
                    "hold_ratio": 0.0,
                })
                outputs.append(item)

        # Forward-Fill theo thời gian thực + Occlusion-Aware Hold + bù lia camera + tự hủy chống bóng ma
        active_det_boxes = [o["bbox"] for o in outputs if not o.get("is_forward_fill", False)]
        pan_step_px = math.hypot(cam_dx, cam_dy)
        expired_ids = []
        for tid, st in self._tracks.items():
            if tid in seen_ids:
                continue
            st.hold_streak += 1
            st.hold_elapsed_sec += step_dt
            st.hold_pan_cum_px += pan_step_px

            is_locked = (locked_id is not None and tid == int(locked_id))

            # Kiểm tra tương tác với các hộp thật đang active trong khung:
            # 1) Nếu hộp thật mới phủ đè gần như hoàn toàn lên hộp [HOLD] (IoU > 0.55 hoặc IoMin > 0.80)
            #    => đối tượng đã có ID/hộp thật mới -> HỦY [HOLD] ngay lập tức chống chồng bóng ma!
            # 2) Chỉ kích hoạt OCC-HOLD (0.45s) khi 2 người đi che sượt ngang (0.05 <= IoU <= 0.45 & IoMin < 0.75).
            if active_det_boxes:
                hcx, hcy, hw, hh = xyxy_to_cxcywh(st.last_bbox)
                hL = math.sqrt(max(1.0, hw * hh))
                covered_by_active = False
                glancing_occ = False
                for ab in active_det_boxes:
                    iou_ab = compute_iou(st.last_bbox, ab)
                    iomin_ab = compute_iomin(st.last_bbox, ab)
                    if (not is_locked) and (iou_ab > 0.55 or iomin_ab > 0.80):
                        covered_by_active = True
                        break
                    if (0.05 <= iou_ab <= 0.45) and (iomin_ab < 0.75):
                        glancing_occ = True
                    elif iou_ab <= 0.45 and iomin_ab < 0.75:
                        acx, acy, aw, ah = xyxy_to_cxcywh(ab)
                        aL = math.sqrt(max(1.0, aw * ah))
                        d_ab = math.hypot(hcx - acx, hcy - acy)
                        if (0.35 * 0.5 * (hL + aL)) <= d_ab < (0.75 * 0.5 * (hL + aL)):
                            glancing_occ = True
                if covered_by_active:
                    expired_ids.append(tid)
                    continue
                if glancing_occ:
                    st.occluded_hold = True

            if is_locked and self.locked_hold_sec is not None:
                budget_sec = self.locked_hold_sec
            elif st.occluded_hold and self.occluded_hold_sec is not None:
                budget_sec = max(self.max_hold_sec or 0.0, self.occluded_hold_sec)
            else:
                budget_sec = self.max_hold_sec

            if budget_sec is not None and st.hold_elapsed_sec > budget_sec + 1e-6:
                expired_ids.append(tid)
                continue
            if self.max_hold_frames is not None and st.hold_streak > self.max_hold_frames:
                expired_ids.append(tid)
                continue

            prev_cx, prev_cy, prev_w, prev_h = xyxy_to_cxcywh(st.last_bbox)
            if st.hold_streak <= self.hold_drift_frames:
                decay = self.hold_velocity_decay ** st.hold_streak
                drift_x = st.vel_cx * decay * (0.5 if is_keyframe else 0.7)
                drift_y = st.vel_cy * decay * (0.5 if is_keyframe else 0.7)
            else:
                st.vel_cx = 0.0
                st.vel_cy = 0.0
                drift_x = 0.0
                drift_y = 0.0

            next_cx = prev_cx + cam_dx + drift_x
            next_cy = prev_cy + cam_dy + drift_y
            if abs(cam_dx) > 0.5 or abs(cam_dy) > 0.5:
                st.cx_f.shift(cam_dx)
                st.cy_f.shift(cam_dy)

            # Tự hủy [HOLD] ngay lập tức nếu camera lia gắt hoặc hộp trôi sát mép khung hình
            if frame_shape is not None and frame_shape[0] > 0 and frame_shape[1] > 0:
                fh, fw = frame_shape
                ref_dim = float(min(fh, fw))
                pan_step_rel = pan_step_px / ref_dim
                pan_cum_rel = st.hold_pan_cum_px / ref_dim
                cum_limit = self.locked_pan_cancel_cum_rel if is_locked else self.pan_cancel_cum_rel
                if (not is_locked and self.pan_cancel_step_rel > 0.0 and pan_step_rel > self.pan_cancel_step_rel):
                    expired_ids.append(tid)
                    continue
                if cum_limit > 0.0 and pan_cum_rel > cum_limit:
                    expired_ids.append(tid)
                    continue
                if next_cx < 0.02 * fw or next_cx > 0.98 * fw or next_cy < 0.02 * fh or next_cy > 0.98 * fh:
                    expired_ids.append(tid)
                    continue

            held_bbox = cxcywh_to_xyxy(next_cx, next_cy, prev_w, prev_h, frame_shape)
            st.last_bbox = held_bbox

            ratios = []
            if budget_sec is not None and budget_sec > 1e-6:
                ratios.append(st.hold_elapsed_sec / budget_sec)
            if self.max_hold_frames is not None and self.max_hold_frames > 0:
                ratios.append(st.hold_streak / float(self.max_hold_frames))
            hold_ratio = round(min(1.0, max(ratios) if ratios else 0.0), 3)

            outputs.append({
                "track_id": tid,
                "bbox": held_bbox,
                "raw_bbox": None,
                "conf": st.last_conf * max(0.4, 1.0 - 0.5 * hold_ratio),
                "is_forward_fill": True,
                "is_occluded_hold": bool(st.occluded_hold),
                "flagged_spike": False,
                "spike_reason": "",
                "hold_streak": st.hold_streak,
                "hold_ratio": hold_ratio,
                "reacquired": False,
            })

        for tid in expired_ids:
            self._tracks.pop(tid, None)

        self._last_frame_idx = frame_idx
        return outputs
