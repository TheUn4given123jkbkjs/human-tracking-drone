"""
Tầng Model — Kiểm định chất lượng mẫu crop (`compute_crop_quality`), mặt nạ độc quyền kháng ô nhiễm
(`compute_exclusive_mask_clean_ratio`), tâm neo vùng đầu (`compute_head_anchor`), phát hiện chồng lấn
tương tác, kiểm tra rời mép ảnh (`is_exiting_border`) và giới hạn không gian thích nghi theo tỷ lệ.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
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
    ignore_interacting: bool = False,
    ignore_border: bool = False,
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
    if is_interacting and not ignore_interacting:
        return 0.0, is_border_clipped, "interacting"
    if conf < min_conf:
        return 0.0, is_border_clipped, "low_conf"
    if is_border_clipped and not ignore_border:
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
    return q_score, is_border_clipped, ("border_safe_clean" if is_border_clipped else "clean")


def is_large_border_safe_foreground(
    frame_shape: Tuple[int, int],
    bbox: Tuple[int, int, int, int],
    conf: float,
    is_interacting: bool,
    det_mask: Optional[np.ndarray],
) -> bool:
    """Định lý 8B-1: Phân tách người cận cảnh lớn ngồi sát biên (w/W>=0.25, h/w<=2.0, >=2/3 dải mask sạch) với khe cửa hẹp."""
    if is_interacting or conf < 0.60 or det_mask is None or getattr(det_mask, "size", 0) < 4:
        return False
    h_img, w_img = int(frame_shape[0]), int(frame_shape[1])
    if h_img <= 0 or w_img <= 0:
        return False
    x1, y1, x2, y2 = map(float, bbox)
    bw = max(0.0, min(float(w_img), x2) - max(0.0, x1))
    bh = max(0.0, min(float(h_img), y2) - max(0.0, y1))
    if bw < 0.25 * float(w_img) or bh <= 0.0 or (bh / max(1.0, bw)) > 2.0:
        return False
    m = np.asarray(det_mask, dtype=np.float32)
    if m.ndim == 3:
        m = m[:, :, 0]
    if m.ndim != 2 or m.size < 4:
        return False
    max_v = float(m.max())
    if max_v <= 0.0:
        return False
    if max_v > 1.5:
        m = m * (1.0 / 255.0)
    if m.shape != (16, 8):
        m = cv2.resize(m, (8, 16), interpolation=cv2.INTER_AREA)
    clean_strips = sum(1 for r0, r1 in ((0, 5), (5, 11), (11, 16)) if float(m[r0:r1, :].mean()) >= 0.30)
    return clean_strips >= 2


def _erase_neighbor_on_mask(
    exclusive: np.ndarray,
    det_box: Tuple[float, float, float, float],
    other: Dict[str, Any],
) -> None:
    """Chiếu mặt nạ của lân cận `other` (hoặc vùng giao hộp bảo thủ nếu không có mask) và xóa khỏi `exclusive`."""
    x1i, y1i, x2i, y2i = det_box
    bwi, bhi = x2i - x1i, y2i - y1i
    x1j, y1j, x2j, y2j = map(float, other["bbox"])
    ix1, iy1 = max(x1i, x1j), max(y1i, y1j)
    ix2, iy2 = min(x2i, x2j), min(y2i, y2j)
    if ix2 <= ix1 or iy2 <= iy1:
        return

    h_m, w_m = exclusive.shape
    mi_x1 = max(0, min(w_m - 1, int(math.floor((ix1 - x1i) / bwi * w_m))))
    mi_x2 = max(mi_x1 + 1, min(w_m, int(math.ceil((ix2 - x1i) / bwi * w_m))))
    mi_y1 = max(0, min(h_m - 1, int(math.floor((iy1 - y1i) / bhi * h_m))))
    mi_y2 = max(mi_y1 + 1, min(h_m, int(math.ceil((iy2 - y1i) / bhi * h_m))))
    tw, th = mi_x2 - mi_x1, mi_y2 - mi_y1

    other_mask = other.get("mask")
    bwj, bhj = x2j - x1j, y2j - y1j
    raw_j = np.asarray(other_mask) if other_mask is not None else None
    if raw_j is not None and raw_j.ndim == 3:
        raw_j = raw_j[:, :, 0]
    if raw_j is None or raw_j.ndim != 2 or raw_j.size < 4 or bwj <= 0.0 or bhj <= 0.0:
        exclusive[mi_y1:mi_y2, mi_x1:mi_x2] = False
        return
    max_j = 1.0 if raw_j.dtype == np.bool_ else float(raw_j.max())
    if (not bool(raw_j.any())) if raw_j.dtype == np.bool_ else (max_j <= 0.0):
        exclusive[mi_y1:mi_y2, mi_x1:mi_x2] = False
        return

    h_j, w_j = raw_j.shape
    mj_x1 = max(0, min(w_j - 1, int(math.floor((ix1 - x1j) / bwj * w_j))))
    mj_x2 = max(mj_x1 + 1, min(w_j, int(math.ceil((ix2 - x1j) / bwj * w_j))))
    mj_y1 = max(0, min(h_j - 1, int(math.floor((iy1 - y1j) / bhj * h_j))))
    mj_y2 = max(mj_y1 + 1, min(h_j, int(math.ceil((iy2 - y1j) / bhj * h_j))))
    patch_raw = raw_j[mj_y1:mj_y2, mj_x1:mj_x2]
    patch_j = patch_raw if patch_raw.dtype == np.bool_ else (patch_raw > (0.5 if max_j <= 1.5 else 127.0))
    if patch_j.any():
        proj_j = (
            cv2.resize(patch_j.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
            if patch_j.shape != (th, tw)
            else patch_j
        )
        exclusive[mi_y1:mi_y2, mi_x1:mi_x2] &= ~proj_j


def compute_exclusive_mask_clean_ratio(
    det_idx: int,
    raw_detections: List[Dict[str, Any]],
) -> Tuple[float, Optional[np.ndarray]]:
    """
    Tính Mặt nạ Độc quyền `M_i^clean = M_i & ~Union_{j!=i} M̃_j` (0% pixel lân cận)
    và tỷ lệ mặt nạ sạch `r_clean(i) = |M_i^clean| / |M_i| ∈ [0, 1]` trên lưới tối ưu `<= 64×64`.
    """
    if det_idx < 0 or det_idx >= len(raw_detections):
        return 0.0, None
    det = raw_detections[det_idx]
    raw_mask = det.get("mask")
    if raw_mask is None:
        return 0.0, None

    m_arr = np.asarray(raw_mask)
    if m_arr.ndim == 3:
        m_arr = m_arr[:, :, 0]
    if m_arr.ndim != 2 or m_arr.size < 4:
        return 0.0, None

    if m_arr.dtype == np.bool_:
        m_bin = m_arr.copy()
    else:
        max_v = float(m_arr.max())
        if max_v <= 0.0:
            return 0.0, None
        m_bin = m_arr > (0.5 if max_v <= 1.5 else 127.0)

    h_m, w_m = m_bin.shape
    if max(h_m, w_m) > 64:
        scale = 64.0 / float(max(h_m, w_m))
        nw, nh = max(1, int(round(w_m * scale))), max(1, int(round(h_m * scale)))
        m_bin = cv2.resize(m_bin.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0

    orig_area = int(np.count_nonzero(m_bin))
    if orig_area < 4:
        return 0.0, None

    det_box = tuple(float(v) for v in det["bbox"])
    if (det_box[2] - det_box[0]) <= 0.0 or (det_box[3] - det_box[1]) <= 0.0:
        return 0.0, None

    exclusive = m_bin.copy()
    for j, other in enumerate(raw_detections):
        if j != det_idx:
            _erase_neighbor_on_mask(exclusive, det_box, other)

    clean_ratio = float(np.count_nonzero(exclusive)) / float(orig_area)
    return clean_ratio, exclusive.astype(np.float32)


def compute_head_anchor(
    bbox: Tuple[int, int, int, int],
    mask: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Tính tâm khối lát 35% trên cùng của mặt nạ ROI (bất biến dưới che thân dưới/mặt bàn)."""
    x1, y1, x2, y2 = map(float, bbox)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    fallback = ((x1 + x2) * 0.5, y1 + 0.175 * bh)
    if mask is None:
        return fallback

    m_arr = np.asarray(mask)
    if m_arr.ndim == 3:
        m_arr = m_arr[:, :, 0]
    if m_arr.ndim != 2 or m_arr.size < 4:
        return fallback

    h_m, w_m = m_arr.shape
    top_h = max(1, int(round(0.35 * h_m)))
    top_raw = m_arr[:top_h, :]
    if top_raw.dtype == np.bool_:
        top_bin = top_raw
    else:
        max_v = float(m_arr.max())
        if max_v <= 0.0:
            return fallback
        top_bin = top_raw > (0.5 if max_v <= 1.5 else 127.0)

    ys, xs = np.nonzero(top_bin)
    if ys.size < 4:
        return fallback
    cx_m = float(xs.mean()) + 0.5
    cy_m = float(ys.mean()) + 0.5
    return (x1 + cx_m * bw / float(w_m), y1 + cy_m * bh / float(h_m))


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
