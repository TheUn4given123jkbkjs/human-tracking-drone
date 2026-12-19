"""
Tiện ích Tinh chỉnh Hình học & ROI cho `SAM 2.1` Verifier v3 (`scripts/sam2_roi_refiner.py`).
Cung cấp 6 thuật toán cốt lõi đã được Hội đồng 10 Agents kiểm chứng:
1. `merge_coco_multipart_mst_jordan`: ghép đa mảnh COCO bị che khuất bằng cầu ruy-băng Jordan 4px theo cây MST (0 cạnh tự cắt).
2. `plan_adaptive_roi_tiles`: gom cụm hộp UAV nhỏ vào tối đa `max_tiles` ô ROI vuông (`640px` P2/P3, `512px` P4/P5) để nâng 3x–7.5x độ phân giải logit.
3. `bridge_split_human_contours`: nối cầu 2px giữ chi/đầu/chân tách rời trong cùng hộp người (`min_side >= 24px`).
4. `build_guided_point_prompts`: sinh 1 điểm dương tương phản Lab cao nhất trong lõi + điểm âm ở 4 góc / thuyền / người lân cận cho vòng retry SAM 2.1.
5. `check_extremity_coverage`: kiểm định độ phủ 4 cạnh cực trị độc lập (chặn cụt đầu / cụt chân / chỉ còn quần bơi).
6. `compute_core_vs_border_fg_ratio` & `compute_water_ring_lab_affinity`: chống đảo ngược nền (`LLVIP`) và chống hào quang mặt nước (`AFO/SDS`).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from scripts.sam2_verifier_gates import dedup_consecutive_vertices, has_self_intersection


def _sample_contour_pts(cnt: np.ndarray, max_pts: int = 96) -> np.ndarray:
    pts = cnt.reshape(-1, 2)
    if len(pts) <= max_pts:
        return pts.astype(np.float32)
    idx = np.linspace(0, len(pts) - 1, max_pts).astype(np.int32)
    return pts[idx].astype(np.float32)


def _connect_contours_mst(canvas: np.ndarray, contours: Sequence[np.ndarray], ribbon_px: int) -> None:
    """Nối tất cả thành phần liên thông rời rạc bằng cây khung nhỏ nhất (Prim MST) với cầu dày `ribbon_px`."""
    k = len(contours)
    if k <= 1:
        return
    sampled = [_sample_contour_pts(c) for c in contours]
    visited = [False] * k
    visited[0] = True
    thick = max(3, int(ribbon_px))
    for _ in range(k - 1):
        best_dist = float("inf")
        best_pair: Optional[Tuple[int, Tuple[int, int], Tuple[int, int]]] = None
        for i in range(k):
            if not visited[i]:
                continue
            pi = sampled[i]
            for j in range(k):
                if visited[j]:
                    continue
                pj = sampled[j]
                d2 = np.sum((pi[:, None, :] - pj[None, :, :]) ** 2, axis=2)
                flat_idx = int(np.argmin(d2))
                ai, aj = divmod(flat_idx, len(pj))
                dist = float(d2[ai, aj])
                if dist < best_dist:
                    best_dist = dist
                    p1 = (int(round(float(pi[ai, 0]))), int(round(float(pi[ai, 1]))))
                    p2 = (int(round(float(pj[aj, 0]))), int(round(float(pj[aj, 1]))))
                    best_pair = (j, p1, p2)
        if best_pair is None:
            break
        j_next, pt1, pt2 = best_pair
        cv2.line(canvas, pt1, pt2, 255, thickness=thick, lineType=cv2.LINE_8)
        visited[j_next] = True


def _approx_contour_to_norm(
    cnt: np.ndarray,
    x1: float,
    y1: float,
    sx: float,
    sy: float,
    img_w: int,
    img_h: int,
    max_vertices: int,
) -> Optional[np.ndarray]:
    perim = max(1.0, float(cv2.arcLength(cnt, True)))
    eps = 0.0025 * perim
    approx = cnt
    for _ in range(7):
        cand = cv2.approxPolyDP(cnt, eps, True)
        if len(cand) <= max_vertices:
            approx = cand
            break
        eps *= 1.45
    pts = approx.reshape(-1, 2).astype(np.float32)
    if len(pts) < 4:
        return None
    out = np.empty_like(pts)
    out[:, 0] = np.clip((x1 + pts[:, 0] / sx) / float(img_w), 0.0, 1.0)
    out[:, 1] = np.clip((y1 + pts[:, 1] / sy) / float(img_h), 0.0, 1.0)
    out = dedup_consecutive_vertices(out)
    return out if (len(out) >= 4 and not has_self_intersection(out)) else None


def merge_coco_multipart_mst_jordan(
    segments_px: Sequence[Sequence[float]],
    img_w: int,
    img_h: int,
    ribbon_px: int = 4,
    max_vertices: int = 48,
) -> Optional[np.ndarray]:
    """
    Hợp nhất 1 hoặc nhiều mảnh polygon COCO (`[[x0,y0,...], ...]`) thành 1 đường cong Jordan đơn
    không tự cắt bằng cầu ruy-băng dày `ribbon_px` trên lưới ROI cục bộ theo Prim MST.
    """
    parts: List[np.ndarray] = []
    for seg in segments_px:
        arr = np.asarray(seg, dtype=np.float32).reshape(-1, 2)
        if len(arr) >= 3:
            parts.append(arr)
    if not parts:
        return None
    if len(parts) == 1:
        single = np.empty_like(parts[0])
        single[:, 0] = np.clip(parts[0][:, 0] / float(img_w), 0.0, 1.0)
        single[:, 1] = np.clip(parts[0][:, 1] / float(img_h), 0.0, 1.0)
        single = dedup_consecutive_vertices(single)
        if len(single) >= 4 and len(single) <= max_vertices and not has_self_intersection(single):
            return single

    all_pts = np.concatenate(parts, axis=0)
    pad = max(6.0, float(ribbon_px) + 2.0)
    x1 = max(0.0, float(all_pts[:, 0].min()) - pad)
    y1 = max(0.0, float(all_pts[:, 1].min()) - pad)
    x2 = min(float(img_w), float(all_pts[:, 0].max()) + pad)
    y2 = min(float(img_h), float(all_pts[:, 1].max()) + pad)
    span_w, span_h = max(4.0, x2 - x1), max(4.0, y2 - y1)
    scale = min(512.0 / max(span_w, span_h), max(1.0, 128.0 / max(span_w, span_h)))
    cw = max(24, min(512, int(round(span_w * scale))))
    ch = max(24, min(512, int(round(span_h * scale))))
    sx, sy = (cw - 1) / span_w, (ch - 1) / span_h

    canvas = np.zeros((ch, cw), dtype=np.uint8)
    for part in parts:
        p_roi = np.empty((len(part), 2), dtype=np.int32)
        p_roi[:, 0] = np.clip(np.round((part[:, 0] - x1) * sx), 0, cw - 1).astype(np.int32)
        p_roi[:, 1] = np.clip(np.round((part[:, 1] - y1) * sy), 0, ch - 1).astype(np.int32)
        cv2.fillPoly(canvas, [p_roi], 255)

    cnts, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    if len(cnts) > 1:
        _connect_contours_mst(canvas, cnts, max(3, int(round(ribbon_px * max(1.0, scale)))))
        cnts, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
    best = max(cnts, key=cv2.contourArea)
    if float(cv2.contourArea(best)) < 4.0:
        return None
    return _approx_contour_to_norm(best, x1, y1, sx, sy, img_w, img_h, max_vertices)


def plan_adaptive_roi_tiles(
    boxes_px: np.ndarray,
    img_w: int,
    img_h: int,
    tile_size: int = 640,
    max_tiles: int = 4,
    context_pad: float = 0.25,
) -> Tuple[List[Tuple[Tuple[int, int, int, int], List[int]]], List[int]]:
    """
    Gom cụm tham lam các hộp GT vừa/nhỏ vào tối đa `max_tiles` ô ROI vuông `tile_size x tile_size`
    để nâng độ phân giải logit `SAM 2.1` từ `3x` tới `7.5x`.
    Trả về `(tiles, fallback_fullframe_indices)`.
    """
    n = len(boxes_px)
    if n == 0 or max(img_w, img_h) <= int(tile_size * 1.08):
        return [], list(range(n))

    ts = max(256, min(int(tile_size), max(img_w, img_h)))
    max_box_fit = ts * (1.0 / (1.0 + 2.0 * context_pad))
    eligible: List[int] = []
    fullframe: List[int] = []
    for i in range(n):
        bw = float(boxes_px[i, 2] - boxes_px[i, 0])
        bh = float(boxes_px[i, 3] - boxes_px[i, 1])
        if max(bw, bh) <= max_box_fit:
            eligible.append(i)
        else:
            fullframe.append(i)

    # Sắp xếp hộp nhỏ nhất trước để ưu tiên giữ độ nét tối đa cho đối tượng siêu nhỏ
    eligible.sort(key=lambda idx: float((boxes_px[idx, 2] - boxes_px[idx, 0]) * (boxes_px[idx, 3] - boxes_px[idx, 1])))
    remaining = set(eligible)
    tiles: List[Tuple[Tuple[int, int, int, int], List[int]]] = []

    while remaining and len(tiles) < max_tiles:
        seed = min(remaining, key=lambda idx: float((boxes_px[idx, 2] - boxes_px[idx, 0]) * (boxes_px[idx, 3] - boxes_px[idx, 1])))
        cx = 0.5 * float(boxes_px[seed, 0] + boxes_px[seed, 2])
        cy = 0.5 * float(boxes_px[seed, 1] + boxes_px[seed, 3])
        tx1 = int(np.clip(round(cx - 0.5 * ts), 0, max(0, img_w - ts)))
        ty1 = int(np.clip(round(cy - 0.5 * ts), 0, max(0, img_h - ts)))
        tx2, ty2 = min(img_w, tx1 + ts), min(img_h, ty1 + ts)

        covered: List[int] = []
        for idx in sorted(remaining):
            bx1, by1, bx2, by2 = (float(boxes_px[idx, 0]), float(boxes_px[idx, 1]), float(boxes_px[idx, 2]), float(boxes_px[idx, 3]))
            mx, my = (bx2 - bx1) * context_pad, (by2 - by1) * context_pad
            if (bx1 - mx) >= tx1 - 1 and (by1 - my) >= ty1 - 1 and (bx2 + mx) <= tx2 + 1 and (by2 + my) <= ty2 + 1:
                covered.append(idx)
        if not covered:
            covered = [seed]
        for idx in covered:
            remaining.discard(idx)
        tiles.append(((tx1, ty1, tx2, ty2), covered))

    fullframe.extend(sorted(remaining))
    return tiles, fullframe


def bridge_split_human_contours(
    clamped_u8: np.ndarray,
    min_side_px: float,
    max_vertices: int = 32,
) -> Optional[np.ndarray]:
    """
    Trích đường bao ngoài với chế độ nối cầu mảnh 2px bảo toàn chi/đầu/chân tách rời trong cùng hộp
    (`min_side_px >= 24px`) thay vì vứt bỏ mảnh phụ bằng `max(contours)`.
    """
    contours, _ = cv2.findContours(clamped_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    areas = [float(cv2.contourArea(c)) for c in contours]
    best_idx = int(np.argmax(areas))
    max_area = areas[best_idx]
    if max_area < 4.0:
        return None

    work_cnt = contours[best_idx]
    if len(contours) > 1 and min_side_px >= 24.0:
        rh, rw = clamped_u8.shape[:2]
        max_gap_sq = (0.16 * max(rh, rw)) ** 2
        main_pts = _sample_contour_pts(work_cnt, 64)
        keep_cnts = [work_cnt]
        for idx, cnt in enumerate(contours):
            if idx == best_idx or areas[idx] < max(6.0, 0.08 * max_area):
                continue
            sub_pts = _sample_contour_pts(cnt, 48)
            d2 = np.sum((main_pts[:, None, :] - sub_pts[None, :, :]) ** 2, axis=2)
            if float(np.min(d2)) <= max_gap_sq:
                keep_cnts.append(cnt)
        if len(keep_cnts) > 1:
            bridged = np.zeros_like(clamped_u8)
            cv2.drawContours(bridged, keep_cnts, -1, 255, thickness=-1)
            _connect_contours_mst(bridged, keep_cnts, ribbon_px=2)
            c2, _ = cv2.findContours(bridged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if c2:
                work_cnt = max(c2, key=cv2.contourArea)

    perim = max(1.0, float(cv2.arcLength(work_cnt, True)))
    eps = 0.0055 * perim
    approx = work_cnt
    for _ in range(5):
        cand = cv2.approxPolyDP(work_cnt, eps, True)
        if len(cand) <= max_vertices:
            approx = cand
            break
        eps *= 1.45
    if len(approx) < 6 and len(work_cnt) >= 6:
        fine = cv2.approxPolyDP(work_cnt, 0.0025 * perim, True)
        if 6 <= len(fine) <= max_vertices:
            approx = fine
    pts_roi = dedup_consecutive_vertices(approx.reshape(-1, 2).astype(np.float32))
    return pts_roi if len(pts_roi) >= 4 else None


def check_extremity_coverage(
    poly_norm: np.ndarray,
    gt_xyxy_norm: Sequence[float],
    max_major_end_gap: float = 0.14,
    max_minor_end_gap: float = 0.22,
) -> bool:
    """
    Kiểm định độ phủ 4 cạnh cực trị độc lập (trên/dưới/trái/phải):
    ngăn cắt cụt đầu/chân (`> max_major_end_gap`) hoặc cắt hẹp lệch 1 bên (`> max_minor_end_gap`).
    """
    gx1, gy1, gx2, gy2 = float(gt_xyxy_norm[0]), float(gt_xyxy_norm[1]), float(gt_xyxy_norm[2]), float(gt_xyxy_norm[3])
    gw, gh = max(1e-6, gx2 - gx1), max(1e-6, gy2 - gy1)
    px1, py1 = float(poly_norm[:, 0].min()), float(poly_norm[:, 1].min())
    px2, py2 = float(poly_norm[:, 0].max()), float(poly_norm[:, 1].max())
    g_top = max(0.0, (py1 - gy1) / gh)
    g_bot = max(0.0, (gy2 - py2) / gh)
    g_left = max(0.0, (px1 - gx1) / gw)
    g_right = max(0.0, (gx2 - px2) / gw)
    if gh >= gw:
        return (
            g_top <= max_major_end_gap
            and g_bot <= max_major_end_gap
            and g_left <= max_minor_end_gap
            and g_right <= max_minor_end_gap
        )
    return (
        g_left <= max_major_end_gap
        and g_right <= max_major_end_gap
        and g_top <= max_minor_end_gap
        and g_bot <= max_minor_end_gap
    )


def compute_core_vs_border_fg_ratio(
    poly_norm: np.ndarray,
    gt_xyxy_norm: Sequence[float],
    grid_size: int = 48,
) -> Tuple[float, float]:
    """
    Chống đảo ngược nền (`LLVIP` lề đường/vũng nước hoặc hào quang rỗng lõi):
    trả về `(core_fg_occ, border_ring_occ)` trên lưới chuẩn hóa bên trong `gt_xyxy_norm`.
    """
    gx1, gy1, gx2, gy2 = float(gt_xyxy_norm[0]), float(gt_xyxy_norm[1]), float(gt_xyxy_norm[2]), float(gt_xyxy_norm[3])
    gw, gh = max(1e-6, gx2 - gx1), max(1e-6, gy2 - gy1)
    pts = np.empty((len(poly_norm), 2), dtype=np.int32)
    pts[:, 0] = np.clip(np.round((poly_norm[:, 0] - gx1) / gw * (grid_size - 1)), 0, grid_size - 1).astype(np.int32)
    pts[:, 1] = np.clip(np.round((poly_norm[:, 1] - gy1) / gh * (grid_size - 1)), 0, grid_size - 1).astype(np.int32)
    mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)

    c0, c1 = int(round(grid_size * 0.30)), int(round(grid_size * 0.70))
    b = max(2, int(round(grid_size * 0.14)))
    core_occ = float(mask[c0:c1, c0:c1].mean()) if c1 > c0 else 0.0
    border_mask = np.ones((grid_size, grid_size), dtype=bool)
    border_mask[b : grid_size - b, b : grid_size - b] = False
    border_occ = float(mask[border_mask].mean()) if np.any(border_mask) else 0.0
    return core_occ, border_occ


def compute_water_ring_lab_affinity(
    im_bgr: np.ndarray,
    poly_norm: np.ndarray,
    gt_xyxy_norm: Sequence[float],
) -> float:
    """
    Đo khoảng cách màu CIE Lab (`delta_E`) giữa vành ngoài mặt nạ (vùng 25% sát rìa) và vòng nước bên ngoài hộp GT.
    `delta_E` càng nhỏ (< 11.0) chứng tỏ rìa mặt nạ đang hòa lẫn trực tiếp vào nền nước/hào quang sóng.
    """
    h, w = im_bgr.shape[:2]
    gx1, gy1, gx2, gy2 = float(gt_xyxy_norm[0]) * w, float(gt_xyxy_norm[1]) * h, float(gt_xyxy_norm[2]) * w, float(gt_xyxy_norm[3]) * h
    bw, bh = max(4.0, gx2 - gx1), max(4.0, gy2 - gy1)
    rx1 = max(0, int(math.floor(gx1 - 0.35 * bw)))
    ry1 = max(0, int(math.floor(gy1 - 0.35 * bh)))
    rx2 = min(w, int(math.ceil(gx2 + 0.35 * bw)))
    ry2 = min(h, int(math.ceil(gy2 + 0.35 * bh)))
    crop = im_bgr[ry1:ry2, rx1:rx2]
    if crop.size == 0 or min(crop.shape[:2]) < 6:
        return 99.0

    ch, cw = crop.shape[:2]
    pts = np.empty((len(poly_norm), 2), dtype=np.int32)
    pts[:, 0] = np.clip(np.round(poly_norm[:, 0] * w - rx1), 0, cw - 1).astype(np.int32)
    pts[:, 1] = np.clip(np.round(poly_norm[:, 1] * h - ry1), 0, ch - 1).astype(np.int32)
    pm = np.zeros((ch, cw), dtype=np.uint8)
    cv2.fillPoly(pm, [pts], 1)

    k_er = max(3, int(round(min(bw, bh) * 0.14)) | 1)
    inner = cv2.erode(pm, np.ones((k_er, k_er), dtype=np.uint8), iterations=1)
    shell = (pm > 0) & (inner == 0)
    gt_m = np.zeros((ch, cw), dtype=np.uint8)
    bx1, by1 = max(0, int(round(gx1 - rx1))), max(0, int(round(gy1 - ry1)))
    bx2, by2 = min(cw, int(round(gx2 - rx1))), min(ch, int(round(gy2 - ry1)))
    gt_m[by1:by2, bx1:bx2] = 1
    ext_ring = (gt_m == 0) & (pm == 0)
    if int(shell.sum()) < 4 or int(ext_ring.sum()) < 8:
        return 99.0
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    med_shell = np.median(lab[shell], axis=0)
    med_ext = np.median(lab[ext_ring], axis=0)
    return float(np.linalg.norm(med_shell - med_ext))


def build_guided_point_prompts(
    im_bgr: np.ndarray,
    gt_px: Sequence[float],
    neighbor_boxes_px: Sequence[Sequence[float]] = (),
    excl_boxes_px: Sequence[Sequence[float]] = (),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sinh cặp `(points_xy, labels)` cho vòng retry SAM 2.1:
    - 1 điểm dương (`1`) có tương phản Lab cao nhất so với viền ngoài nằm trong lõi 50% hộp GT.
    - 4 điểm âm (`0`) ở 4 góc ngoài hộp GT + tối đa 2 điểm âm trên thuyền/người lân cận.
    """
    h, w = im_bgr.shape[:2]
    x1, y1, x2, y2 = float(gt_px[0]), float(gt_px[1]), float(gt_px[2]), float(gt_px[3])
    bw, bh = max(4.0, x2 - x1), max(4.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    rx1, ry1 = max(0, int(math.floor(x1 - 0.15 * bw))), max(0, int(math.floor(y1 - 0.15 * bh)))
    rx2, ry2 = min(w, int(math.ceil(x2 + 0.15 * bw))), min(h, int(math.ceil(y2 + 0.15 * bh)))
    pos_x, pos_y = cx, cy
    crop = im_bgr[ry1:ry2, rx1:rx2]
    if crop.size > 0 and min(crop.shape[:2]) >= 6:
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_med = np.median(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0), axis=0)
        ix1 = max(0, int(round(x1 + 0.25 * bw - rx1)))
        iy1 = max(0, int(round(y1 + 0.25 * bh - ry1)))
        ix2 = min(crop.shape[1], max(ix1 + 1, int(round(x2 - 0.25 * bw - rx1))))
        iy2 = min(crop.shape[0], max(iy1 + 1, int(round(y2 - 0.25 * bh - ry1))))
        sub = lab[iy1:iy2, ix1:ix2]
        if sub.size > 0:
            dist = np.linalg.norm(sub - bg_med[None, None, :], axis=2)
            by, bx = np.unravel_index(int(np.argmax(dist)), dist.shape)
            pos_x, pos_y = float(rx1 + ix1 + bx), float(ry1 + iy1 + by)

    pts: List[List[float]] = [[float(np.clip(pos_x, 0, w - 1)), float(np.clip(pos_y, 0, h - 1))]]
    lbls: List[int] = [1]
    dx, dy = max(2.0, 0.08 * bw), max(2.0, 0.08 * bh)
    for ox, oy in ((x1 - dx, y1 - dy), (x2 + dx, y1 - dy), (x1 - dx, y2 + dy), (x2 + dx, y2 + dy)):
        pts.append([float(np.clip(ox, 0, w - 1)), float(np.clip(oy, 0, h - 1))])
        lbls.append(0)
    extra_neg = 0
    for box in (*excl_boxes_px, *neighbor_boxes_px):
        if extra_neg >= 2:
            break
        nx, ny = 0.5 * (float(box[0]) + float(box[2])), 0.5 * (float(box[1]) + float(box[3]))
        if not (x1 + 0.15 * bw <= nx <= x2 - 0.15 * bw and y1 + 0.15 * bh <= ny <= y2 - 0.15 * bh):
            pts.append([float(np.clip(nx, 0, w - 1)), float(np.clip(ny, 0, h - 1))])
            lbls.append(0)
            extra_neg += 1
    return np.asarray(pts, dtype=np.float32), np.asarray(lbls, dtype=np.int32)
