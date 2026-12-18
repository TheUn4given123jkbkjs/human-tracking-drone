"""
Engine chuyển đổi nhãn Ground-Truth BBox YOLO sang YOLO-Seg Polygon bằng SAM 2.1 (`SAM2Predictor`).
Bảo toàn 100% số lượng nhãn GT (0 dòng rớt, 0 dòng BBox 5 cột) qua Cổng Kiểm Định Hình Học Bất Biến Hướng:
1. Encode Hiera-FPN đúng 1 lần/ảnh (`1024x1024` FP16), giải mã prompt `bboxes` theo chunk `<= 32` chống tràn VRAM.
2. Cắt ROI trực tiếp trên lưới logit `256x256` (`LetterBox(center=False)`, không kẹp sớm `rx2/ry2` ở mép dưới `16:9`) và kẹp biên `GT-BBox (+4% pad)` chống lem sang người cạnh.
3. Kiểm định bất biến hướng (`min_box_iou >= 0.64`, `major_ratio >= 0.75`, `minor_ratio >= 0.55`, `shift <= 0.18`); tự động fallback đa giác nội tiếp 12 đỉnh khớp khít 100% `GT-BBox` cho mục tiêu siêu nhỏ (`< 16 px`) hoặc mặt nạ nhiễu.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch


@dataclass
class ConversionStats:
    """Thống kê định lượng quá trình chuyển đổi GT-BBox -> YOLO-Seg Polygon."""

    images_processed: int = 0
    empty_images: int = 0
    total_gt_boxes: int = 0
    dedup_dropped_boxes: int = 0
    sam_accepted: int = 0
    tiny_ellipse_fallback: int = 0
    quality_ellipse_fallback: int = 0
    total_output_polygons: int = 0

    def to_dict(self) -> Dict[str, Any]:
        tot = max(1, self.total_gt_boxes)
        elig = max(1, self.total_gt_boxes - self.tiny_ellipse_fallback)
        return {
            "images_processed": self.images_processed,
            "empty_images": self.empty_images,
            "total_gt_boxes": self.total_gt_boxes,
            "dedup_dropped_boxes": self.dedup_dropped_boxes,
            "total_output_polygons": self.total_output_polygons,
            "zero_drop_verified": self.total_output_polygons == self.total_gt_boxes,
            "sam_accepted": self.sam_accepted,
            "sam_accepted_pct": round(100.0 * self.sam_accepted / tot, 2),
            "sam_eligible_accept_pct": round(100.0 * self.sam_accepted / elig, 2),
            "tiny_ellipse_fallback": self.tiny_ellipse_fallback,
            "quality_ellipse_fallback": self.quality_ellipse_fallback,
            "ellipse_fallback_pct": round(
                100.0 * (self.tiny_ellipse_fallback + self.quality_ellipse_fallback) / tot, 2
            ),
        }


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


def build_inscribed_polygon(
    xyxy_norm: Sequence[float],
    num_vertices: int = 12,
) -> np.ndarray:
    """
    Sinh đa giác siêu elip nội tiếp `num_vertices` đỉnh (`>= 8`, chia hết cho 4)
    tiếp xúc đúng 4 cạnh `[x1, y1, x2, y2]` để `segments2boxes` tái tạo chính xác 100% GT BBox.
    """
    n_verts = max(8, int(num_vertices) - (int(num_vertices) % 4))
    x1 = float(np.clip(xyxy_norm[0], 0.0, 1.0))
    y1 = float(np.clip(xyxy_norm[1], 0.0, 1.0))
    x2 = float(np.clip(xyxy_norm[2], 0.0, 1.0))
    y2 = float(np.clip(xyxy_norm[3], 0.0, 1.0))
    if x2 - x1 < 2e-4:
        x1 = max(0.0, x1 - 1e-4)
        x2 = min(1.0, x1 + 2e-4)
    if y2 - y1 < 2e-4:
        y1 = max(0.0, y1 - 1e-4)
        y2 = min(1.0, y1 + 2e-4)

    xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    rx, ry = 0.5 * (x2 - x1), 0.5 * (y2 - y1)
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
    label_path: Path,
    img_w: int,
    img_h: int,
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
            xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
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


def _simplify_main_contour(clamped_u8: np.ndarray, max_vertices: int) -> Optional[np.ndarray]:
    """Trích contour ngoài lớn nhất và rút gọn đỉnh bằng Douglas-Peucker (`4 <= V <= max_vertices`)."""
    contours, _ = cv2.findContours(clamped_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best_cnt = max(contours, key=cv2.contourArea)
    if float(cv2.contourArea(best_cnt)) < 4.0:
        return None
    eps = 0.006 * max(1.0, float(cv2.arcLength(best_cnt, True)))
    approx = best_cnt
    for _ in range(5):
        cand = cv2.approxPolyDP(best_cnt, eps, True)
        if len(cand) <= max_vertices:
            approx = cand
            break
        eps *= 1.45
    pts_roi = approx.reshape(-1, 2).astype(np.float32)
    return pts_roi if len(pts_roi) >= 4 else None


def extract_polygon_from_logit_256(
    logit_256: np.ndarray,
    gt_xyxy_px: np.ndarray,
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.04,
    max_vertices: int = 32,
) -> Optional[Tuple[np.ndarray, float, float]]:
    """
    Cắt ROI trên lưới logit `256x256` (`LetterBox(center=False)`), giữ hệ tọa độ thực không kẹp sớm `rx2/ry2`,
    upsample cục bộ, tìm contour chính và trả về `(poly_norm_Vx2, box_iou, area_ratio)`.
    """
    x1, y1, x2, y2 = (float(gt_xyxy_px[0]), float(gt_xyxy_px[1]), float(gt_xyxy_px[2]), float(gt_xyxy_px[3]))
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    px1, py1 = max(0.0, x1 - bw * pad_ratio), max(0.0, y1 - bh * pad_ratio)
    px2, py2 = min(float(img_w), x2 + bw * pad_ratio), min(float(img_h), y2 + bh * pad_ratio)

    r_256 = min(256.0 / float(img_h), 256.0 / float(img_w))
    sx1 = max(0, min(255, int(math.floor(px1 * r_256)) - 1))
    sy1 = max(0, min(255, int(math.floor(py1 * r_256)) - 1))
    sx2 = max(sx1 + 1, min(256, int(math.ceil(px2 * r_256)) + 1))
    sy2 = max(sy1 + 1, min(256, int(math.ceil(py2 * r_256)) + 1))

    sub_logit = logit_256[sy1:sy2, sx1:sx2].astype(np.float32, copy=False)
    # Không kẹp sớm `rx2/ry2` vào `img_w/img_h` để tránh nén lệch 1 ô logit (~7.5 px) ở đáy ảnh 16:9
    rx1, ry1 = sx1 / r_256, sy1 / r_256
    rx2, ry2 = sx2 / r_256, sy2 / r_256
    rw = max(8, min(384, int(round(rx2 - rx1))))
    rh = max(8, min(384, int(round(ry2 - ry1))))

    mask_u8 = (cv2.resize(sub_logit, (rw, rh), interpolation=cv2.INTER_LINEAR) > 0.0).astype(np.uint8) * 255
    cx1 = max(0, int(math.floor((px1 - rx1) * rw / max(1e-6, rx2 - rx1))))
    cy1 = max(0, int(math.floor((py1 - ry1) * rh / max(1e-6, ry2 - ry1))))
    cx2 = min(rw, int(math.ceil((px2 - rx1) * rw / max(1e-6, rx2 - rx1))))
    cy2 = min(rh, int(math.ceil((py2 - ry1) * rh / max(1e-6, ry2 - ry1))))
    clamped = np.zeros_like(mask_u8)
    clamped[cy1:cy2, cx1:cx2] = mask_u8[cy1:cy2, cx1:cx2]

    pts_roi = _simplify_main_contour(clamped, max_vertices)
    if pts_roi is None:
        return None

    scale_x, scale_y = (rx2 - rx1) / float(rw), (ry2 - ry1) / float(rh)
    pts_px = np.empty_like(pts_roi)
    pts_px[:, 0] = np.clip(rx1 + (pts_roi[:, 0] + 0.5) * scale_x, px1, px2)
    pts_px[:, 1] = np.clip(ry1 + (pts_roi[:, 1] + 0.5) * scale_y, py1, py2)

    area_ratio = float(cv2.contourArea(pts_px.reshape(-1, 1, 2))) / max(1.0, bw * bh)
    poly_box = [float(pts_px[:, 0].min()), float(pts_px[:, 1].min()), float(pts_px[:, 0].max()), float(pts_px[:, 1].max())]
    iou = bbox_iou_xyxy(poly_box, gt_xyxy_px)

    pts_norm = np.empty_like(pts_px)
    pts_norm[:, 0] = np.clip(pts_px[:, 0] / float(img_w), 0.0, 1.0)
    pts_norm[:, 1] = np.clip(pts_px[:, 1] / float(img_h), 0.0, 1.0)
    if (pts_norm[:, 0].max() - pts_norm[:, 0].min()) <= 1e-4 or (pts_norm[:, 1].max() - pts_norm[:, 1].min()) <= 1e-4:
        return None
    return pts_norm, iou, area_ratio


def format_yolo_seg_lines(records: Sequence[Tuple[int, np.ndarray]]) -> str:
    """Định dạng danh sách `(cls_id, poly_Vx2)` sang chuỗi `.txt` chuẩn YOLO-Seg (kiểm định cứng >= 9 token lẻ)."""
    lines: List[str] = []
    for cls_id, poly in records:
        pts = np.clip(np.asarray(poly, dtype=np.float32).reshape(-1, 2), 0.0, 1.0)
        if len(pts) < 4:
            raise ValueError(f"Polygon suy biến (< 4 đỉnh): shape={pts.shape}")
        coords_flat = " ".join(f"{float(v):.6f}" for v in pts.reshape(-1))
        line = f"{int(cls_id)} {coords_flat}"
        n_tokens = len(line.split())
        if n_tokens < 9 or (n_tokens % 2 == 0):
            raise ValueError(f"Dòng YOLO-Seg vi phạm chuẩn token lẻ >= 9: n_tokens={n_tokens}")
        lines.append(line)
    return "\n".join(lines) + ("\n" if lines else "")


def _create_sam2_predictor(sam_weights: str, device: str, use_fp16: bool) -> Any:
    """Khởi tạo `SAM2Predictor` ở chế độ trích đặc trưng trực tiếp (`conf=0.0`, không rơi hộp GT)."""
    try:
        from ultralytics.models.sam.predict import SAM2Predictor as _SamCls
    except ImportError:
        from ultralytics.models.sam.predict import Predictor as _SamCls

    dev = device if (str(device).lower() == "cpu" or torch.cuda.is_available()) else "cpu"
    half = bool(use_fp16) and (str(dev).lower() != "cpu")
    pred = _SamCls(
        overrides={
            "model": sam_weights,
            "imgsz": 1024,
            "half": half,
            "conf": 0.0,
            "save": False,
            "verbose": False,
            "device": dev,
        }
    )
    pred.setup_model(model=None, verbose=False)
    pred.imgsz = (1024, 1024)
    if hasattr(pred, "_bb_feat_sizes"):
        pred._bb_feat_sizes = [(256, 256), (128, 128), (64, 64)]
    return pred


def is_box_preserving_polygon(
    poly_norm: np.ndarray,
    gt_xyxy_norm: Sequence[float],
    box_iou: float,
    area_ratio: float,
    min_box_iou: float = 0.64,
    min_area_ratio: float = 0.16,
    max_area_ratio: float = 1.02,
    min_major_ratio: float = 0.75,
    min_minor_ratio: float = 0.55,
) -> bool:
    """
    Cổng hình học bất biến hướng (`major / minor axis`): bảo toàn hộp suy dẫn `segments2boxes`
    trên cả góc xiên đô thị (`gh >= gw`) lẫn góc chúc đỉnh đầu Bird's-Eye View (`gw > gh`).
    """
    if not (box_iou >= min_box_iou and (min_area_ratio <= area_ratio <= max_area_ratio)):
        return False
    gx1, gy1, gx2, gy2 = (float(gt_xyxy_norm[0]), float(gt_xyxy_norm[1]), float(gt_xyxy_norm[2]), float(gt_xyxy_norm[3]))
    gw, gh = max(1e-6, gx2 - gx1), max(1e-6, gy2 - gy1)
    px1, py1 = float(poly_norm[:, 0].min()), float(poly_norm[:, 1].min())
    px2, py2 = float(poly_norm[:, 0].max()), float(poly_norm[:, 1].max())
    w_rat, h_rat = (px2 - px1) / gw, (py2 - py1) / gh
    major_r, minor_r = (h_rat, w_rat) if gh >= gw else (w_rat, h_rat)
    if major_r < min_major_ratio or minor_r < min_minor_ratio:
        return False
    cx_shift = abs(0.5 * (px1 + px2) - 0.5 * (gx1 + gx2)) / gw
    cy_shift = abs(0.5 * (py1 + py2) - 0.5 * (gy1 + gy2)) / gh
    return cx_shift <= 0.18 and cy_shift <= 0.18


@dataclass
class SAM2PolygonConverter:
    """Bộ chuyển đổi hàng loạt GT-BBox -> YOLO-Seg Polygon bảo toàn 100% nhãn GT."""

    sam_weights: str = "sam2.1_b.pt"
    device: str = "0"
    use_fp16: bool = True
    chunk_size: int = 32
    min_sam_px: float = 16.0
    min_sam_score: float = 0.35
    min_box_iou: float = 0.64
    min_area_ratio: float = 0.16
    max_area_ratio: float = 1.02
    fallback_vertices: int = 12
    _predictor: Any = field(default=None, init=False, repr=False)

    def _ensure_predictor(self) -> Any:
        if self._predictor is None:
            self._predictor = _create_sam2_predictor(self.sam_weights, self.device, self.use_fp16)
        return self._predictor

    def _run_sam_chunks(
        self,
        im_bgr: np.ndarray,
        boxes_px: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Encode ảnh đúng 1 lần, giải mã mặt nạ `256x256` theo từng chunk `<= chunk_size`."""
        pred = self._ensure_predictor()
        h, w = im_bgr.shape[:2]
        with torch.inference_mode():
            if hasattr(pred, "reset_image"):
                pred.reset_image()
            im_tensor = pred.preprocess([im_bgr])
            features = pred.get_im_features(im_tensor)
            logits_list: List[np.ndarray] = []
            scores_list: List[np.ndarray] = []
            step = max(1, int(self.chunk_size))
            for start in range(0, len(boxes_px), step):
                chunk = boxes_px[start : start + step]
                prompts = pred._prepare_prompts((1024, 1024), (h, w), bboxes=chunk, points=None, labels=None, masks=None)
                inf_out = pred._inference_features(features, *prompts, multimask_output=False)
                pred_masks, pred_scores = inf_out[0], inf_out[1]
                m_np = pred_masks.detach().float().cpu().numpy()
                if m_np.ndim == 4:
                    m_np = m_np[:, 0]
                logits_list.append(m_np)
                scores_list.append(pred_scores.detach().float().cpu().numpy().reshape(-1))
        return np.concatenate(logits_list, axis=0), np.concatenate(scores_list, axis=0)

    def convert_single_image(
        self,
        im_bgr: np.ndarray,
        label_path: Path,
        stats: Optional[ConversionStats] = None,
    ) -> List[Tuple[int, np.ndarray]]:
        """Chuyển 1 ảnh + tệp nhãn GT sang danh sách `(cls_id, poly_norm_Vx2)` khớp 1-1."""
        st = stats if stats is not None else ConversionStats()
        h, w = im_bgr.shape[:2]
        gt_items, dropped = parse_yolo_gt_boxes(label_path, w, h)
        st.images_processed += 1
        st.dedup_dropped_boxes += dropped
        if not gt_items:
            st.empty_images += 1
            return []

        n = len(gt_items)
        st.total_gt_boxes += n
        results: List[Optional[Tuple[int, np.ndarray]]] = [None] * n
        sam_indices: List[int] = []
        for idx, (cls_id, xyxy_n, xyxy_p) in enumerate(gt_items):
            if min(float(xyxy_p[2] - xyxy_p[0]), float(xyxy_p[3] - xyxy_p[1])) < self.min_sam_px:
                results[idx] = (cls_id, build_inscribed_polygon(xyxy_n, self.fallback_vertices))
                st.tiny_ellipse_fallback += 1
            else:
                sam_indices.append(idx)

        if sam_indices:
            sam_boxes = np.stack([gt_items[i][2] for i in sam_indices], axis=0)
            logits_256, scores = self._run_sam_chunks(im_bgr, sam_boxes)
            for j, orig_idx in enumerate(sam_indices):
                cls_id, xyxy_n, xyxy_p = gt_items[orig_idx]
                ext = extract_polygon_from_logit_256(logits_256[j], xyxy_p, w, h) if float(scores[j]) >= self.min_sam_score else None
                if ext is not None and is_box_preserving_polygon(
                    ext[0], xyxy_n, ext[1], ext[2], self.min_box_iou, self.min_area_ratio, self.max_area_ratio
                ):
                    results[orig_idx] = (cls_id, ext[0])
                    st.sam_accepted += 1
                    continue
                results[orig_idx] = (cls_id, build_inscribed_polygon(xyxy_n, self.fallback_vertices))
                st.quality_ellipse_fallback += 1

        final_records = [rec for rec in results if rec is not None]
        if len(final_records) != n:
            raise AssertionError(f"Mất nhãn GT: expected={n}, actual={len(final_records)}")
        st.total_output_polygons += len(final_records)
        return final_records


def render_qc_montage(
    samples: Sequence[Tuple[np.ndarray, Sequence[Tuple[int, np.ndarray]]]],
    out_png: Path,
    tile_w: int = 640,
    tile_h: int = 360,
) -> None:
    """Vẽ lưới ảnh kiểm định trực quan (QC Montage) phủ mặt nạ đa giác lên khung hình gốc."""
    if not samples:
        return
    tiles: List[np.ndarray] = []
    palette = [(0, 255, 140), (255, 200, 0), (0, 180, 255), (255, 90, 180), (130, 255, 80)]
    for im_bgr, records in samples[:6]:
        vis = cv2.resize(im_bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        overlay = vis.copy()
        for k, (_, poly_n) in enumerate(records):
            pts = np.empty_like(poly_n, dtype=np.int32)
            pts[:, 0] = np.clip(np.round(poly_n[:, 0] * tile_w), 0, tile_w - 1).astype(np.int32)
            pts[:, 1] = np.clip(np.round(poly_n[:, 1] * tile_h), 0, tile_h - 1).astype(np.int32)
            color = palette[k % len(palette)]
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(vis, [pts], True, color, 1, cv2.LINE_AA)
        blended = cv2.addWeighted(overlay, 0.34, vis, 0.66, 0.0)
        cv2.putText(blended, f"Polygons: {len(records)}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(blended)

    cols = min(2, len(tiles))
    rows = int(math.ceil(len(tiles) / float(cols)))
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)]))


def convert_directory(
    images_dir: Path,
    labels_dir: Path,
    out_labels_dir: Path,
    converter: SAM2PolygonConverter,
    max_images: int = 0,
    qc_png: Optional[Path] = None,
) -> ConversionStats:
    """Chuyển đổi hàng loạt một thư mục ảnh + nhãn GT BBox sang nhãn YOLO-Seg Polygon."""
    out_labels_dir.mkdir(parents=True, exist_ok=True)
    img_files = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if max_images > 0:
        img_files = img_files[:max_images]

    stats = ConversionStats()
    qc_samples: List[Tuple[np.ndarray, List[Tuple[int, np.ndarray]]]] = []
    for img_path in img_files:
        im_bgr = cv2.imread(str(img_path))
        if im_bgr is None:
            continue
        records = converter.convert_single_image(im_bgr, labels_dir / f"{img_path.stem}.txt", stats=stats)
        (out_labels_dir / f"{img_path.stem}.txt").write_text(format_yolo_seg_lines(records), encoding="utf-8")
        if qc_png is not None and records and len(qc_samples) < 6:
            qc_samples.append((im_bgr, records))

    if qc_png is not None and qc_samples:
        render_qc_montage(qc_samples, qc_png)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert YOLO GT-BBox labels to SAM 2.1 YOLO-Seg Polygons.")
    parser.add_argument("--images", type=Path, required=True, help="Thư mục ảnh nguồn.")
    parser.add_argument("--labels", type=Path, required=True, help="Thư mục nhãn YOLO GT BBox.")
    parser.add_argument("--out-labels", type=Path, required=True, help="Thư mục xuất nhãn YOLO-Seg Polygon.")
    parser.add_argument("--sam-model", type=str, default="sam2.1_b.pt", help="Trọng số SAM 2.1.")
    parser.add_argument("--device", type=str, default="0", help="Thiết bị CUDA ('0') hoặc 'cpu'.")
    parser.add_argument("--max-images", type=int, default=0, help="Giới hạn số ảnh smoke-test (0 = tất cả).")
    parser.add_argument("--qc-png", type=Path, default=None, help="Đường dẫn ảnh lưới QC montage.")
    args = parser.parse_args()

    conv = SAM2PolygonConverter(sam_weights=args.sam_model, device=args.device)
    st = convert_directory(args.images, args.labels, args.out_labels, conv, max_images=args.max_images, qc_png=args.qc_png)
    print(json.dumps(st.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
