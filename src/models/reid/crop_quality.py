"""
Tầng Model — Kiểm định chất lượng mẫu crop (`compute_crop_quality`), phát hiện chồng lấn tương tác,
kiểm tra rời mép ảnh (`is_exiting_border`) và giới hạn không gian thích nghi theo tỷ lệ.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np

from src.config import (
    DEFAULT_BORDER_MARGIN_PX,
    DEFAULT_BORDER_MARGIN_RATIO,
    DEFAULT_PROTO_CLEAN_CONF,
)
from src.models.geometry import compute_iou


def compute_crop_quality(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    conf: float,
    is_interacting: bool,
    min_conf: float = DEFAULT_PROTO_CLEAN_CONF,
    border_margin_px: int = DEFAULT_BORDER_MARGIN_PX,
    prev_box_size: float = 0.0,
    border_margin_ratio: float = DEFAULT_BORDER_MARGIN_RATIO,
) -> Tuple[float, bool, str]:
    """Chấm điểm chất lượng mẫu crop `q_score` trong `[0.0, 1.0]` và phát hiện cắt viền/dải hẹp sát cửa."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    bw = max(0, min(w_img, x2) - max(0, x1))
    bh = max(0, min(h_img, y2) - max(0, y1))

    margin_x = (
        max(int(border_margin_px), int(round(float(border_margin_ratio) * w_img)))
        if bw >= 48
        else int(border_margin_px)
    )
    margin_y = max(int(border_margin_px), int(round(0.015 * h_img)))

    ar = float(bh) / max(1.0, float(bw))
    near_side = (bw >= 48) and (x1 <= int(round(0.10 * w_img)) or x2 >= int(round(0.90 * w_img)))
    is_border_clipped = bool(
        (x1 <= margin_x)
        or (x2 >= w_img - margin_x)
        or ((y1 <= margin_y) and (bh < 0.60 * h_img))
        or ((y2 >= h_img - margin_y) and (bh < 0.18 * h_img))
        or (near_side and ar > 2.8)
    )

    if bw < 8 or bh < 8:
        return 0.0, is_border_clipped, "tiny_box"
    if is_interacting:
        return 0.0, is_border_clipped, "interacting"
    if conf < min_conf:
        return 0.0, is_border_clipped, "low_conf"
    if is_border_clipped:
        return 0.15, True, "border_clipped"

    cx1, cy1 = max(0, x1 + int(bw * 0.15)), max(0, y1 + int(bh * 0.10))
    cx2, cy2 = min(w_img, x2 - int(bw * 0.15)), min(h_img, y2 - int(bh * 0.10))
    q_sharp = 0.65
    if cx2 - cx1 >= 8 and cy2 - cy1 >= 8:
        gray = cv2.cvtColor(cv2.resize(frame[cy1:cy2, cx1:cx2], (48, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        q_sharp = min(1.0, max(0.15, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 55.0))

    q_geom = 1.0
    box_size = math.sqrt(max(1.0, float(bw * bh)))
    if prev_box_size > 10.0:
        size_jump = abs(box_size - prev_box_size) / prev_box_size
        if size_jump > 0.18:
            q_geom = max(0.25, 1.0 - (size_jump - 0.18) * 1.8)

    conf_term = min(1.0, max(0.45, (conf - 0.20) / 0.70))
    q_score = max(0.0, min(1.0, float(conf_term * (0.45 + 0.35 * q_sharp + 0.20 * q_geom))))
    return q_score, False, "clean"


def find_interacting_detections(
    raw_detections: List[Dict[str, Any]],
    iou_thresh: float = 0.10,
    center_dist_scale: float = 0.60,
) -> List[bool]:
    """Đánh dấu cặp detection đang chồng lấn hoặc đứng sát nhau (khóa cập nhật EMA/Prototype)."""
    n = len(raw_detections)
    if n <= 1:
        return [False] * n
    interacting = [False] * n
    boxes = [d["bbox"] for d in raw_detections]
    for i in range(n):
        b1 = boxes[i]
        w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
        c1x, c1y = (b1[0] + b1[2]) / 2.0, (b1[1] + b1[3]) / 2.0
        for j in range(i + 1, n):
            b2 = boxes[j]
            if compute_iou(b1, b2) >= iou_thresh:
                interacting[i] = interacting[j] = True
                continue
            w_avg, h_avg = (w1 + b2[2] - b2[0]) / 2.0, (h1 + b2[3] - b2[1]) / 2.0
            if abs(c1x - (b2[0] + b2[2]) / 2.0) < (center_dist_scale * w_avg) and abs(
                c1y - (b2[1] + b2[3]) / 2.0
            ) < (0.55 * h_avg):
                interacting[i] = interacting[j] = True
    return interacting


def is_exiting_border(track: Any, w_img: int, h_img: int, border_margin_px: int) -> bool:
    """Kiểm tra xem track biến mất do đi ra sát mép ảnh hay do che khuất nội khung."""
    if track.recent_border_clip:
        return True
    x1, y1, x2, _ = track.last_bbox
    mx = max(border_margin_px + 8, int(round(0.03 * w_img)))
    my = max(border_margin_px + 8, int(round(0.03 * h_img)))
    if x1 <= mx or x2 >= (w_img - mx) or y1 <= my:
        return True
    px = track.last_center[0] + track.velocity[0] * 4.0
    py = track.last_center[1] + track.velocity[1] * 4.0
    return bool(px <= mx or px >= (w_img - mx) or py <= my)


def compute_spatial_limit(
    lost_track: Any,
    max_spatial_distance: float,
    border_exit_no_prox_sec: float,
    frame_diag: float = 800.0,
) -> float:
    """Scale-Aware Spatial Gate mở rộng toàn khung cho track rời mép > 1.5s."""
    if lost_track.exited_border and lost_track.lost_elapsed_sec > border_exit_no_prox_sec:
        return max(max_spatial_distance, frame_diag * 1.5)
    L = max(40.0, lost_track.last_box_size)
    return min(max_spatial_distance, max(120.0, 2.2 * L + 28.0 * lost_track.lost_elapsed_sec))
