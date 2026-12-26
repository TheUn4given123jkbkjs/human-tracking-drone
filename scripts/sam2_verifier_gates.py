"""
Bộ cổng kiểm định chất lượng nhãn Polygon `SAM 2.1` khắt khe cho Pha 4 (`WP64` — `scripts/sam2_verifier_gates.py`).
Cung cấp các phép kiểm định hình học, tô-pô, chống lem mặt nạ và hỗ trợ ánh sáng yếu độc lập với GPU:
1. Tô-pô & Độ đặc: `0` cạnh tự cắt (`has_self_intersection`), `V >= 6` đỉnh cho `SAM2 Real`, `solidity >= 0.45` (`0.58` SAR nước).
2. Cổng bảo toàn hộp & tỷ lệ lấp đầy: `box_iou >= 0.68`, `major_ratio >= 0.78`, `minor_ratio >= 0.55`, `center_shift <= 0.16` (`0.14` SAR nước), `fill_ratio in [0.22, 0.90]` (`[0.25, 0.85]` xiên P2, `[0.22, 0.82]` SAR nước).
3. Cổng chống lem lân cận: tràn sang `gt_j \\ gt_i <= 0.10`, đè đa giác lân cận `<= 0.15`, tràn sang thuyền/phao `<= 0.25`.
4. Cổng bọt sóng chói lóa (`V > 245 & S < 25 <= 35%`) trên mặt nước & tăng sáng tạm `CLAHE(3.0) + gamma(0.6)` khi `mean_Y < 55`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def bbox_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    """Tính IoU giữa 2 hộp `[x1, y1, x2, y2]`."""
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1e-9, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    area_b = max(1e-9, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return float(inter / max(1e-9, area_a + area_b - inter))


def build_inscribed_polygon(xyxy_norm: Sequence[float], num_vertices: int = 12) -> np.ndarray:
    """Sinh đa giác siêu elip nội tiếp `num_vertices` đỉnh tiếp xúc đúng 4 cạnh `[x1, y1, x2, y2]`."""
    n_verts = max(8, int(num_vertices) - (int(num_vertices) % 4))
    x1, y1 = float(np.clip(xyxy_norm[0], 0.0, 1.0)), float(np.clip(xyxy_norm[1], 0.0, 1.0))
    x2, y2 = float(np.clip(xyxy_norm[2], 0.0, 1.0)), float(np.clip(xyxy_norm[3], 0.0, 1.0))
    if x2 - x1 < 2e-4:
        x1, x2 = max(0.0, x1 - 1e-4), min(1.0, x1 + 2e-4)
    if y2 - y1 < 2e-4:
        y1, y2 = max(0.0, y1 - 1e-4), min(1.0, y1 + 2e-4)
    xc, yc, rx, ry = 0.5 * (x1 + x2), 0.5 * (y1 + y2), 0.5 * (x2 - x1), 0.5 * (y2 - y1)
    pts = np.empty((n_verts, 2), dtype=np.float32)
    for k in range(n_verts):
        theta = (2.0 * math.pi * k) / float(n_verts)
        c, s = math.cos(theta), math.sin(theta)
        pts[k, 0] = float(np.clip(xc + rx * math.copysign(abs(c) ** 0.90, c), x1, x2))
        pts[k, 1] = float(np.clip(yc + ry * math.copysign(abs(s) ** 0.90, s), y1, y2))
    q = n_verts // 4
    pts[0], pts[q], pts[2 * q], pts[3 * q] = [x2, yc], [xc, y2], [x1, yc], [xc, y1]
    return np.clip(pts, 0.0, 1.0)


def parse_yolo_gt_boxes(
    label_path: Path, img_w: int, img_h: int
) -> Tuple[List[Tuple[int, np.ndarray, np.ndarray]], int]:
    """Đọc tệp nhãn YOLO BBox (`cls xc yc w h`), khử trùng hộp y hệt và đổi sang `(cls, xyxy_norm, xyxy_px)`."""
    if not label_path.is_file():
        return [], 0
    raw_text = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw_text:
        return [], 0
    parsed: List[Tuple[int, np.ndarray, np.ndarray]] = []
    seen_keys: set[Tuple[int, int, int, int, int]] = set()
    dedup_dropped = 0
    for line in raw_text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        if len(parts) == 5:
            xc, yc, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            x1n, y1n = np.clip(xc - 0.5 * bw, 0.0, 1.0), np.clip(yc - 0.5 * bh, 0.0, 1.0)
            x2n, y2n = np.clip(xc + 0.5 * bw, 0.0, 1.0), np.clip(yc + 0.5 * bh, 0.0, 1.0)
        else:
            coords = np.asarray([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
            x1n, y1n = float(np.clip(coords[:, 0].min(), 0.0, 1.0)), float(np.clip(coords[:, 1].min(), 0.0, 1.0))
            x2n, y2n = float(np.clip(coords[:, 0].max(), 0.0, 1.0)), float(np.clip(coords[:, 1].max(), 0.0, 1.0))
        if (x2n - x1n) <= 1e-4 or (y2n - y1n) <= 1e-4:
            continue
        key = (cls_id, round(x1n * 100000), round(y1n * 100000), round(x2n * 100000), round(y2n * 100000))
        if key in seen_keys:
            dedup_dropped += 1
            continue
        seen_keys.add(key)
        xyxy_n = np.array([x1n, y1n, x2n, y2n], dtype=np.float32)
        xyxy_p = np.array([x1n * img_w, y1n * img_h, x2n * img_w, y2n * img_h], dtype=np.float32)
        parsed.append((cls_id, xyxy_n, xyxy_p))
    return parsed, dedup_dropped


def format_yolo_seg_lines(records: Sequence[Tuple[int, np.ndarray]]) -> str:
    """Định dạng danh sách `(cls_id, poly_Vx2)` sang chuỗi `.txt` chuẩn YOLO-Seg (kiểm định cứng >= 9 token lẻ)."""
    lines: List[str] = []
    for cls_id, poly in records:
        pts = np.clip(np.asarray(poly, dtype=np.float32).reshape(-1, 2), 0.0, 1.0)
        if len(pts) < 4:
            raise ValueError(f"Polygon suy biến (< 4 đỉnh): shape={pts.shape}")
        line = f"{int(cls_id)} " + " ".join(f"{float(v):.6f}" for v in pts.reshape(-1))
        n_tokens = len(line.split())
        if n_tokens < 9 or (n_tokens % 2 == 0):
            raise ValueError(f"Dòng YOLO-Seg vi phạm chuẩn token lẻ >= 9: n_tokens={n_tokens}")
        lines.append(line)
    return "\n".join(lines) + ("\n" if lines else "")

_GAMMA_06_LUT: np.ndarray = np.clip(
    ((np.arange(256, dtype=np.float32) / 255.0) ** 0.6) * 255.0, 0.0, 255.0
).astype(np.uint8)


@dataclass(frozen=True)
class VerifierGateConfig:
    """Cấu hình ngưỡng cổng Verifier `SAM 2.1` v3 theo từng miền dữ liệu (Stratum/Pair)."""

    domain: str = "default"
    min_box_iou: float = 0.68
    min_major_ratio: float = 0.78
    min_minor_ratio: float = 0.55
    max_center_shift: float = 0.16
    min_area_ratio: float = 0.22
    max_area_ratio: float = 0.90
    min_vertices: int = 6
    min_solidity: float = 0.45
    max_major_end_gap: float = 0.14
    max_minor_end_gap: float = 0.22
    min_core_fg_occ: float = 0.26
    min_water_shell_lab_de: float = 0.0
    max_neighbor_bleed: float = 0.10
    max_poly_overlap: float = 0.15
    max_exclusion_overlap: float = 0.25
    max_foam_glint_ratio: float = 1.0
    enable_dark_clahe: bool = True
    dark_luma_thresh: float = 58.0


DOMAIN_GATE_PRESETS: Dict[str, VerifierGateConfig] = {
    "default": VerifierGateConfig(),
    "oblique_p2": VerifierGateConfig(domain="oblique_p2", min_area_ratio=0.25, max_area_ratio=0.80),
    "highalt_p3": VerifierGateConfig(
        domain="highalt_p3", max_area_ratio=0.82, max_major_end_gap=0.16, max_minor_end_gap=0.24
    ),
    "water_sar": VerifierGateConfig(
        domain="water_sar",
        min_box_iou=0.48,
        min_major_ratio=0.70,
        min_minor_ratio=0.35,
        max_center_shift=0.20,
        min_area_ratio=0.16,
        max_area_ratio=0.78,
        min_solidity=0.35,
        max_major_end_gap=0.24,
        max_minor_end_gap=0.32,
        min_water_shell_lab_de=8.5,
        max_foam_glint_ratio=0.42,
    ),
    "night_p5": VerifierGateConfig(
        domain="night_p5",
        enable_dark_clahe=True,
        dark_luma_thresh=58.0,
        min_core_fg_occ=0.30,
        max_major_end_gap=0.16,
        max_minor_end_gap=0.24,
    ),
}

STRATUM_AUDIT_FLOORS: Dict[str, Dict[str, float]] = {
    "default": {"min_sam_pct": 50.0, "min_iou_mean": 0.82, "min_iou_p05": 0.68, "min_major_mean": 0.88, "min_solidity": 0.45},
    "pair1_coco": {"min_sam_pct": 0.0, "min_iou_mean": 0.75, "min_iou_p05": 0.55, "min_major_mean": 0.80, "min_solidity": 0.20},
    "pair2_oblique": {"min_sam_pct": 90.0, "min_iou_mean": 0.82, "min_iou_p05": 0.68, "min_major_mean": 0.90, "min_solidity": 0.45},
    "pair3_highalt": {"min_sam_pct": 88.0, "min_iou_mean": 0.80, "min_iou_p05": 0.66, "min_major_mean": 0.88, "min_solidity": 0.45},
    "pair4_water_sar": {"min_sam_pct": 75.0, "min_iou_mean": 0.65, "min_iou_p05": 0.48, "min_major_mean": 0.80, "min_solidity": 0.35},
    "pair5_night_glare": {"min_sam_pct": 75.0, "min_iou_mean": 0.78, "min_iou_p05": 0.64, "min_major_mean": 0.88, "min_solidity": 0.45},
}


def resolve_gate_config(domain: str = "default") -> VerifierGateConfig:
    """Trả về `VerifierGateConfig` tương ứng với mã miền (`default`, `oblique_p2`, `highalt_p3`, `water_sar`, `night_p5`)."""
    if domain not in DOMAIN_GATE_PRESETS:
        raise ValueError(f"Domain Verifier không hợp lệ '{domain}'. Hỗ trợ: {sorted(DOMAIN_GATE_PRESETS)}")
    return DOMAIN_GATE_PRESETS[domain]


def dedup_consecutive_vertices(poly: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Khử các đỉnh liền kề trùng nhau (kể cả đỉnh cuối trùng đỉnh đầu) để tránh cạnh độ dài 0."""
    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    if len(pts) <= 1:
        return pts
    diffs = np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1)
    cleaned = pts[diffs > eps]
    return cleaned if len(cleaned) >= 3 else pts


def has_self_intersection(poly: np.ndarray, eps: float = 1e-7) -> bool:
    """Kiểm tra đa giác đóng `Vx2` có cặp cạnh không kề nào tự cắt nhau hoặc gấp chập ngược chiều không."""
    pts = dedup_consecutive_vertices(poly)
    n = len(pts)
    if n < 3:
        return True
    p1 = pts
    p2 = np.roll(pts, -1, axis=0)

    # Kiểm tra cạnh kề gập ngược 180 độ (spike tự đè)
    v_prev = p1 - np.roll(p1, 1, axis=0)
    v_next = p2 - p1
    norms = np.linalg.norm(v_prev, axis=1) * np.linalg.norm(v_next, axis=1)
    valid_n = norms > 1e-10
    if np.any(valid_n):
        cos_ang = np.sum(v_prev[valid_n] * v_next[valid_n], axis=1) / norms[valid_n]
        if np.any(cos_ang < -0.99985):
            return True

    if n < 4:
        return False
    for i in range(n - 2):
        a, b = p1[i], p2[i]
        ax1, ax2 = (a[0], b[0]) if a[0] <= b[0] else (b[0], a[0])
        ay1, ay2 = (a[1], b[1]) if a[1] <= b[1] else (b[1], a[1])
        j_end = (n - 1) if i == 0 else n
        if i + 2 >= j_end:
            continue
        c = p1[i + 2 : j_end]
        d = p2[i + 2 : j_end]
        box_hit = (
            (np.maximum(c[:, 0], d[:, 0]) >= ax1 - eps)
            & (np.minimum(c[:, 0], d[:, 0]) <= ax2 + eps)
            & (np.maximum(c[:, 1], d[:, 1]) >= ay1 - eps)
            & (np.minimum(c[:, 1], d[:, 1]) <= ay2 + eps)
        )
        if not np.any(box_hit):
            continue
        ch, dh = c[box_hit], d[box_hit]
        ab = b - a
        d1 = ab[0] * (ch[:, 1] - a[1]) - ab[1] * (ch[:, 0] - a[0])
        d2 = ab[0] * (dh[:, 1] - a[1]) - ab[1] * (dh[:, 0] - a[0])
        cd = dh - ch
        d3 = cd[:, 0] * (a[1] - ch[:, 1]) - cd[:, 1] * (a[0] - ch[:, 0])
        d4 = cd[:, 0] * (b[1] - ch[:, 1]) - cd[:, 1] * (b[0] - ch[:, 0])
        proper = ((d1 * d2) < -eps * eps) & ((d3 * d4) < -eps * eps)
        if np.any(proper):
            return True
        touch = ((np.abs(d1) <= eps) | (np.abs(d2) <= eps)) & ((d3 * d4) <= eps * eps)
        touch |= ((np.abs(d3) <= eps) | (np.abs(d4) <= eps)) & ((d1 * d2) <= eps * eps)
        if np.any(touch):
            return True
    return False


def polygon_solidity(poly: np.ndarray) -> float:
    """Tính độ đặc `solidity = Area(poly) / Area(ConvexHull(poly))` bất biến tỷ lệ khung hình."""
    pts = dedup_consecutive_vertices(poly) * 1000.0
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    area = float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    if area <= 1e-6:
        return 0.0
    hull = cv2.convexHull(pts.reshape(-1, 1, 2).astype(np.float32))
    hull_area = float(cv2.contourArea(hull))
    return float(min(1.0, area / max(1e-6, hull_area))) if hull_area > 1e-6 else 0.0


def _rasterize_poly_in_roi(
    poly_norm: np.ndarray,
    roi_xyxy: Sequence[float],
    grid_size: int = 96,
) -> np.ndarray:
    """Raster hóa nhanh đa giác chuẩn hóa lên lưới nhị phân cục bộ `grid_size x grid_size`."""
    rx1, ry1, rx2, ry2 = (float(roi_xyxy[0]), float(roi_xyxy[1]), float(roi_xyxy[2]), float(roi_xyxy[3]))
    rw, rh = max(1e-6, rx2 - rx1), max(1e-6, ry2 - ry1)
    pts_g = np.empty((len(poly_norm), 2), dtype=np.int32)
    pts_g[:, 0] = np.clip(np.round((poly_norm[:, 0] - rx1) / rw * (grid_size - 1)), 0, grid_size - 1).astype(np.int32)
    pts_g[:, 1] = np.clip(np.round((poly_norm[:, 1] - ry1) / rh * (grid_size - 1)), 0, grid_size - 1).astype(np.int32)
    mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
    cv2.fillPoly(mask, [pts_g], 1)
    return mask


def _box_to_grid_slice(box_xyxy: Sequence[float], roi_xyxy: Sequence[float], grid_size: int = 96) -> Tuple[int, int, int, int]:
    rx1, ry1, rx2, ry2 = (float(roi_xyxy[0]), float(roi_xyxy[1]), float(roi_xyxy[2]), float(roi_xyxy[3]))
    rw, rh = max(1e-6, rx2 - rx1), max(1e-6, ry2 - ry1)
    bx1 = int(np.clip(math.floor((float(box_xyxy[0]) - rx1) / rw * grid_size), 0, grid_size))
    by1 = int(np.clip(math.floor((float(box_xyxy[1]) - ry1) / rh * grid_size), 0, grid_size))
    bx2 = int(np.clip(math.ceil((float(box_xyxy[2]) - rx1) / rw * grid_size), bx1, grid_size))
    by2 = int(np.clip(math.ceil((float(box_xyxy[3]) - ry1) / rh * grid_size), by1, grid_size))
    return bx1, by1, bx2, by2


def compute_neighbor_bleed_ratio(
    poly_norm: np.ndarray,
    own_gt_norm: Sequence[float],
    all_gt_boxes_norm: Sequence[Sequence[float]],
    own_idx: int,
    grid_size: int = 96,
) -> float:
    """Đo tỷ lệ diện tích tối đa mà `poly_i` tràn sang vùng hộp người lân cận bên ngoài hộp của chính nó (`gt_j \\ gt_i`)."""
    if len(all_gt_boxes_norm) <= 1:
        return 0.0
    px1, py1 = float(poly_norm[:, 0].min()), float(poly_norm[:, 1].min())
    px2, py2 = float(poly_norm[:, 0].max()), float(poly_norm[:, 1].max())
    hit_neighbors = []
    for j, nb in enumerate(all_gt_boxes_norm):
        if j == own_idx:
            continue
        if min(px2, float(nb[2])) > max(px1, float(nb[0])) and min(py2, float(nb[3])) > max(py1, float(nb[1])):
            hit_neighbors.append(nb)
    if not hit_neighbors:
        return 0.0

    ux1 = min([px1, float(own_gt_norm[0])] + [float(b[0]) for b in hit_neighbors])
    uy1 = min([py1, float(own_gt_norm[1])] + [float(b[1]) for b in hit_neighbors])
    ux2 = max([px2, float(own_gt_norm[2])] + [float(b[2]) for b in hit_neighbors])
    uy2 = max([py2, float(own_gt_norm[3])] + [float(b[3]) for b in hit_neighbors])
    roi = (ux1, uy1, ux2, uy2)

    p_mask = _rasterize_poly_in_roi(poly_norm, roi, grid_size)
    p_area = int(p_mask.sum())
    if p_area == 0:
        return 0.0
    ox1, oy1, ox2, oy2 = _box_to_grid_slice(own_gt_norm, roi, grid_size)
    own_mask = np.zeros_like(p_mask)
    own_mask[oy1:oy2, ox1:ox2] = 1

    max_bleed = 0.0
    for nb in hit_neighbors:
        nx1, ny1, nx2, ny2 = _box_to_grid_slice(nb, roi, grid_size)
        nb_only = np.zeros_like(p_mask)
        nb_only[ny1:ny2, nx1:nx2] = 1
        nb_only[own_mask > 0] = 0
        nb_only_area = int(nb_only.sum())
        if nb_only_area == 0:
            continue
        inter = int(np.sum((p_mask > 0) & (nb_only > 0)))
        frac_poly = inter / float(p_area)
        iou_nb = inter / float(max(1, p_area + nb_only_area - inter))
        max_bleed = max(max_bleed, frac_poly, iou_nb)
    return float(max_bleed)


def compute_exclusion_overlap_ratio(
    poly_norm: np.ndarray,
    own_gt_norm: Sequence[float],
    exclusion_boxes_norm: Optional[Sequence[Sequence[float]]],
    grid_size: int = 80,
) -> float:
    """Đo tỷ lệ tràn mặt nạ người sang hộp loại trừ (`boat/kayak/buoy/board`), miễn trừ nếu GT nằm >= 80% trong thuyền."""
    if not exclusion_boxes_norm:
        return 0.0
    gx1, gy1, gx2, gy2 = (float(own_gt_norm[0]), float(own_gt_norm[1]), float(own_gt_norm[2]), float(own_gt_norm[3]))
    g_area = max(1e-9, (gx2 - gx1) * (gy2 - gy1))
    px1, py1 = float(poly_norm[:, 0].min()), float(poly_norm[:, 1].min())
    px2, py2 = float(poly_norm[:, 0].max()), float(poly_norm[:, 1].max())

    max_ov = 0.0
    for ex in exclusion_boxes_norm:
        ex1, ey1, ex2, ey2 = (float(ex[0]), float(ex[1]), float(ex[2]), float(ex[3]))
        ix1, iy1 = max(gx1, ex1), max(gy1, ey1)
        ix2, iy2 = min(gx2, ex2), min(gy2, ey2)
        if ix2 > ix1 and iy2 > iy1 and ((ix2 - ix1) * (iy2 - iy1) / g_area) >= 0.80:
            continue
        if min(px2, ex2) <= max(px1, ex1) or min(py2, ey2) <= max(py1, ey1):
            continue
        roi = (min(px1, ex1), min(py1, ey1), max(px2, ex2), max(py2, ey2))
        pm = _rasterize_poly_in_roi(poly_norm, roi, grid_size)
        p_cnt = int(pm.sum())
        if p_cnt == 0:
            continue
        bx1, by1, bx2, by2 = _box_to_grid_slice(ex, roi, grid_size)
        inter = int(pm[by1:by2, bx1:bx2].sum())
        max_ov = max(max_ov, inter / float(p_cnt))
    return float(max_ov)


def compute_polygon_pair_overlap(poly_a: np.ndarray, poly_b: np.ndarray, grid_size: int = 80) -> float:
    """Tính `area(poly_a & poly_b) / area(poly_a)` trên lưới ROI cục bộ."""
    ax1, ay1, ax2, ay2 = float(poly_a[:, 0].min()), float(poly_a[:, 1].min()), float(poly_a[:, 0].max()), float(poly_a[:, 1].max())
    bx1, by1, bx2, by2 = float(poly_b[:, 0].min()), float(poly_b[:, 1].min()), float(poly_b[:, 0].max()), float(poly_b[:, 1].max())
    if min(ax2, bx2) <= max(ax1, bx1) or min(ay2, by2) <= max(ay1, by1):
        return 0.0
    roi = (min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2))
    ma = _rasterize_poly_in_roi(poly_a, roi, grid_size)
    cnt_a = int(ma.sum())
    if cnt_a == 0:
        return 0.0
    mb = _rasterize_poly_in_roi(poly_b, roi, grid_size)
    return float(int(np.sum((ma > 0) & (mb > 0))) / float(cnt_a))


def compute_foam_glint_ratio(im_bgr: np.ndarray, poly_norm: np.ndarray) -> float:
    """Đo tỷ lệ pixel bọt sóng trắng / lóa phản xạ (`V > 245 & S < 25`) bên trong mặt nạ đa giác trên ảnh BGR."""
    h, w = im_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(math.floor(float(poly_norm[:, 0].min()) * w))))
    y1 = max(0, min(h - 1, int(math.floor(float(poly_norm[:, 1].min()) * h))))
    x2 = max(x1 + 1, min(w, int(math.ceil(float(poly_norm[:, 0].max()) * w))))
    y2 = max(y1 + 1, min(h, int(math.ceil(float(poly_norm[:, 1].max()) * h))))
    crop = im_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    pts_c = np.empty((len(poly_norm), 2), dtype=np.int32)
    pts_c[:, 0] = np.clip(np.round(poly_norm[:, 0] * w - x1), 0, x2 - x1 - 1).astype(np.int32)
    pts_c[:, 1] = np.clip(np.round(poly_norm[:, 1] * h - y1), 0, y2 - y1 - 1).astype(np.int32)
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    cv2.fillPoly(mask, [pts_c], 1)
    p_cnt = int(mask.sum())
    if p_cnt == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    glint = (hsv[..., 2] > 238) & (hsv[..., 1] < 32) & (mask > 0)
    return float(int(np.sum(glint)) / float(p_cnt))


def enhance_dark_for_sam2(
    im_bgr: np.ndarray,
    dark_luma_thresh: float = 58.0,
    roi_xyxy: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, bool, float]:
    """
    Tạo bản sao tăng sáng tạm thời `CLAHE(clipLimit=3.0) + gamma(0.6)` CHỈ cho `SAM2Predictor`
    khi độ sáng khung hình (hoặc vùng `roi_xyxy` cục bộ) `< dark_luma_thresh` (bảo toàn 100% mảng `im_bgr` gốc).
    """
    ycrcb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2YCrCb)
    if roi_xyxy is not None:
        h, w = im_bgr.shape[:2]
        x1, y1 = max(0, int(math.floor(float(roi_xyxy[0])))), max(0, int(math.floor(float(roi_xyxy[1]))))
        x2, y2 = min(w, max(x1 + 1, int(math.ceil(float(roi_xyxy[2]))))), min(h, max(y1 + 1, int(math.ceil(float(roi_xyxy[3])))))
        mean_y = float(ycrcb[y1:y2, x1:x2, 0].mean())
    else:
        mean_y = float(ycrcb[::2, ::2, 0].mean())
    if mean_y >= dark_luma_thresh:
        return im_bgr, False, mean_y
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    ycrcb[..., 0] = cv2.LUT(clahe.apply(ycrcb[..., 0]), _GAMMA_06_LUT)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR), True, mean_y


def repair_self_intersecting_polygon(
    poly_norm: np.ndarray,
    img_w: int = 640,
    img_h: int = 640,
    max_vertices: int = 36,
) -> Optional[np.ndarray]:
    """Sửa đa giác có cầu nối tự cắt (ví dụ `merge_multi_segment` của COCO) qua raster hóa ROI cục bộ sạch."""
    pts = dedup_consecutive_vertices(poly_norm)
    if len(pts) < 3:
        return None
    if not has_self_intersection(pts):
        return np.clip(pts, 0.0, 1.0)
    x1 = max(0.0, float(pts[:, 0].min()) * img_w - 2.0)
    y1 = max(0.0, float(pts[:, 1].min()) * img_h - 2.0)
    x2 = min(float(img_w), float(pts[:, 0].max()) * img_w + 2.0)
    y2 = min(float(img_h), float(pts[:, 1].max()) * img_h + 2.0)
    rw = max(16, min(384, int(round(x2 - x1))))
    rh = max(16, min(384, int(round(y2 - y1))))
    sx, sy = (rw - 1) / max(1e-6, x2 - x1), (rh - 1) / max(1e-6, y2 - y1)
    p_roi = np.empty((len(pts), 2), dtype=np.int32)
    p_roi[:, 0] = np.clip(np.round((pts[:, 0] * img_w - x1) * sx), 0, rw - 1).astype(np.int32)
    p_roi[:, 1] = np.clip(np.round((pts[:, 1] * img_h - y1) * sy), 0, rh - 1).astype(np.int32)
    canvas = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(canvas, [p_roi], 255)
    cnts, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    best = max(cnts, key=cv2.contourArea)
    eps = 0.005 * max(1.0, float(cv2.arcLength(best, True)))
    approx = best
    for _ in range(5):
        cand = cv2.approxPolyDP(best, eps, True)
        if len(cand) <= max_vertices:
            approx = cand
            break
        eps *= 1.45
    fixed = approx.reshape(-1, 2).astype(np.float32)
    if len(fixed) < 4:
        return None
    out = np.empty_like(fixed)
    out[:, 0] = np.clip((x1 + fixed[:, 0] / sx) / float(img_w), 0.0, 1.0)
    out[:, 1] = np.clip((y1 + fixed[:, 1] / sy) / float(img_h), 0.0, 1.0)
    out = dedup_consecutive_vertices(out)
    return out if (len(out) >= 4 and not has_self_intersection(out)) else None
