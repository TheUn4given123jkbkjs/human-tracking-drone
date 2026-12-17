"""
Hạt nhân Hình học 2D Khung bao (Bounding Box Geometry Primitives — Tầng Model).
Nguồn chân lý duy nhất cho chuyển đổi tọa độ, tâm, tỷ lệ cạnh, IoU và IoMin trên toàn hệ thống.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

BBoxLike = Sequence[float]


def xyxy_to_cxcywh(bbox: BBoxLike) -> Tuple[float, float, float, float]:
    """Chuyển đổi (x1, y1, x2, y2) -> (cx, cy, w, h) với độ rộng/cao tối thiểu 1.0 px."""
    x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
    w = max(1.0, float(x2) - float(x1))
    h = max(1.0, float(y2) - float(y1))
    return float(x1) + w / 2.0, float(y1) + h / 2.0, w, h


def cxcywh_to_xyxy(
    cx: float,
    cy: float,
    w: float,
    h: float,
    frame_shape: Optional[Tuple[int, int]] = None,
) -> Tuple[float, float, float, float]:
    """Chuyển đổi (cx, cy, w, h) -> (x1, y1, x2, y2), tùy chọn kẹp trong biên khung hình (fh, fw)."""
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


def bbox_center(bbox: BBoxLike) -> Tuple[float, float]:
    """Tính tọa độ tâm (cx, cy) của khung bao (x1, y1, x2, y2)."""
    return ((float(bbox[0]) + float(bbox[2])) / 2.0, (float(bbox[1]) + float(bbox[3])) / 2.0)


def bbox_aspect_ratio(bbox: BBoxLike) -> float:
    """Tính tỷ lệ khung h / w an toàn."""
    w = max(1.0, float(bbox[2]) - float(bbox[0]))
    h = max(1.0, float(bbox[3]) - float(bbox[1]))
    return h / w


def bbox_side_length(bbox: BBoxLike) -> float:
    """Độ dài cạnh đại diện L = sqrt(w * h) — bất biến tốt với thay đổi tư thế đứng/ngồi."""
    w = max(1.0, float(bbox[2]) - float(bbox[0]))
    h = max(1.0, float(bbox[3]) - float(bbox[1]))
    return math.sqrt(w * h)


def compute_iou(a: BBoxLike, b: BBoxLike) -> float:
    """Tính Intersection-over-Union (IoU) giữa 2 khung bao (x1, y1, x2, y2)."""
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    area_b = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1e-6, area_a + area_b - inter)


def compute_iomin(a: BBoxLike, b: BBoxLike) -> float:
    """Tỷ lệ diện tích giao trên diện tích hộp nhỏ hơn (phát hiện hộp lồng nhau / trùng đối tượng)."""
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    area_b = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / min(area_a, area_b)
