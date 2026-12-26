"""
Engine chuyển đổi nhãn Ground-Truth BBox YOLO sang YOLO-Seg Polygon bằng SAM 2.1 (`SAM2Predictor`).
Bảo toàn 100% số lượng nhãn GT (0 dòng rớt, 0 dòng BBox 5 cột) qua Cổng Verifier Đa Tiêu Chí (`WP58` + `WP64`):
1. Encode Hiera-FPN đúng 1 lần/ảnh (`1024x1024` FP16), hỗ trợ tăng sáng tạm `CLAHE(3.0)+gamma(0.6)` khi `mean_Y < 55`.
2. Cắt ROI trực tiếp trên lưới logit `256x256` (`LetterBox(center=False)`, không kẹp sớm `rx2/ry2` ở đáy `16:9`) + kẹp `GT+4%`.
3. Cổng Verifier khắt khe: `box_iou >= 0.68`, `major >= 0.78`, `minor >= 0.55`, `shift <= 0.16` (`0.14` nước), `fill in [0.22, 0.90]`
   (`<= 0.82` nước + bọt trắng `<= 35%`), `0` cạnh tự cắt, `V >= 6`, `solidity >= 0.45` (`0.58` nước), lem người cạnh `<= 0.10`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.sam2_roi_refiner import (
    bridge_split_human_contours,
    check_extremity_coverage,
    compute_core_vs_border_fg_ratio,
    compute_water_ring_lab_affinity,
)
from scripts.sam2_verifier_gates import (
    DOMAIN_GATE_PRESETS,
    bbox_iou_xyxy,
    build_inscribed_polygon,
    compute_exclusion_overlap_ratio,
    compute_foam_glint_ratio,
    compute_neighbor_bleed_ratio,
    compute_polygon_pair_overlap,
    dedup_consecutive_vertices,
    enhance_dark_for_sam2,
    format_yolo_seg_lines,
    has_self_intersection,
    parse_yolo_gt_boxes,
    polygon_solidity,
    resolve_gate_config,
)


@dataclass
class ConversionStats:
    """Thống kê định lượng quá trình chuyển đổi GT-BBox -> YOLO-Seg Polygon."""

    images_processed: int = 0
    empty_images: int = 0
    dark_clahe_enhanced_images: int = 0
    total_gt_boxes: int = 0
    dedup_dropped_boxes: int = 0
    sam_accepted: int = 0
    tiny_ellipse_fallback: int = 0
    quality_ellipse_fallback: int = 0
    rejected_topology_or_solidity: int = 0
    rejected_bleed_or_glint: int = 0
    quarantined_images: int = 0
    total_output_polygons: int = 0

    def to_dict(self) -> Dict[str, Any]:
        tot = max(1, self.total_gt_boxes)
        elig = max(1, self.total_gt_boxes - self.tiny_ellipse_fallback)
        return {
            "images_processed": self.images_processed,
            "empty_images": self.empty_images,
            "dark_clahe_enhanced_images": self.dark_clahe_enhanced_images,
            "total_gt_boxes": self.total_gt_boxes,
            "dedup_dropped_boxes": self.dedup_dropped_boxes,
            "total_output_polygons": self.total_output_polygons,
            "zero_drop_verified": self.total_output_polygons == self.total_gt_boxes,
            "sam_accepted": self.sam_accepted,
            "sam_accepted_pct": round(100.0 * self.sam_accepted / tot, 2),
            "sam_eligible_accept_pct": round(100.0 * self.sam_accepted / elig, 2),
            "tiny_ellipse_fallback": self.tiny_ellipse_fallback,
            "quality_ellipse_fallback": self.quality_ellipse_fallback,
            "rejected_topology_or_solidity": self.rejected_topology_or_solidity,
            "rejected_bleed_or_glint": self.rejected_bleed_or_glint,
            "quarantined_images": self.quarantined_images,
            "ellipse_fallback_pct": round(
                100.0 * (self.tiny_ellipse_fallback + self.quality_ellipse_fallback) / tot, 2
            ),
        }


def extract_polygon_from_logit_256(
    logit_256: np.ndarray,
    gt_xyxy_px: np.ndarray,
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.04,
    max_vertices: int = 32,
) -> Optional[Tuple[np.ndarray, float, float]]:
    """Cắt ROI trên lưới logit `256x256` (`LetterBox(center=False)`), không kẹp sớm `rx2/ry2`, trả về `(poly_norm_Vx2, box_iou, area_ratio)`."""
    x1, y1, x2, y2 = float(gt_xyxy_px[0]), float(gt_xyxy_px[1]), float(gt_xyxy_px[2]), float(gt_xyxy_px[3])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    px1, py1 = max(0.0, x1 - bw * pad_ratio), max(0.0, y1 - bh * pad_ratio)
    px2, py2 = min(float(img_w), x2 + bw * pad_ratio), min(float(img_h), y2 + bh * pad_ratio)

    r_256 = min(256.0 / float(img_h), 256.0 / float(img_w))
    sx1, sy1 = max(0, min(255, int(math.floor(px1 * r_256)) - 1)), max(0, min(255, int(math.floor(py1 * r_256)) - 1))
    sx2, sy2 = max(sx1 + 1, min(256, int(math.ceil(px2 * r_256)) + 1)), max(sy1 + 1, min(256, int(math.ceil(py2 * r_256)) + 1))

    sub_logit = logit_256[sy1:sy2, sx1:sx2].astype(np.float32, copy=False)
    rx1, ry1, rx2, ry2 = sx1 / r_256, sy1 / r_256, sx2 / r_256, sy2 / r_256
    rw, rh = max(8, min(384, int(round(rx2 - rx1)))), max(8, min(384, int(round(ry2 - ry1))))

    mask_u8 = (cv2.resize(sub_logit, (rw, rh), interpolation=cv2.INTER_LINEAR) > 0.0).astype(np.uint8) * 255
    cx1 = max(0, int(math.floor((px1 - rx1) * rw / max(1e-6, rx2 - rx1))))
    cy1 = max(0, int(math.floor((py1 - ry1) * rh / max(1e-6, ry2 - ry1))))
    cx2 = min(rw, int(math.ceil((px2 - rx1) * rw / max(1e-6, rx2 - rx1))))
    cy2 = min(rh, int(math.ceil((py2 - ry1) * rh / max(1e-6, ry2 - ry1))))
    clamped = np.zeros_like(mask_u8)
    clamped[cy1:cy2, cx1:cx2] = mask_u8[cy1:cy2, cx1:cx2]

    pts_roi = bridge_split_human_contours(clamped, min(bw, bh), max_vertices)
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
    pts_norm = dedup_consecutive_vertices(pts_norm)
    if len(pts_norm) < 4:
        return None
    if (pts_norm[:, 0].max() - pts_norm[:, 0].min()) <= 1e-4 or (pts_norm[:, 1].max() - pts_norm[:, 1].min()) <= 1e-4:
        return None
    return pts_norm, iou, area_ratio


def _create_sam2_predictor(sam_weights: str, device: str, use_fp16: bool) -> Any:
    """Khởi tạo `SAM2Predictor` ở chế độ trích đặc trưng trực tiếp (`conf=0.0`, không rơi hộp GT)."""
    try:
        from ultralytics.models.sam.predict import SAM2Predictor as _SamCls
    except ImportError:
        from ultralytics.models.sam.predict import Predictor as _SamCls

    dev = device if (str(device).lower() == "cpu" or torch.cuda.is_available()) else "cpu"
    half = bool(use_fp16) and (str(dev).lower() != "cpu")
    pred = _SamCls(
        overrides={"model": sam_weights, "imgsz": 1024, "half": half, "conf": 0.0, "save": False, "verbose": False, "device": dev}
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
    min_box_iou: float = 0.68,
    min_area_ratio: float = 0.22,
    max_area_ratio: float = 0.90,
    min_major_ratio: float = 0.78,
    min_minor_ratio: float = 0.55,
    max_center_shift: float = 0.16,
    min_vertices: int = 6,
    min_solidity: float = 0.45,
    max_major_end_gap: float = 0.14,
    max_minor_end_gap: float = 0.22,
    min_core_fg_occ: float = 0.26,
) -> bool:
    """Cổng hình học, 4-cạnh cực trị, chống đảo nền & tô-pô (`WP64 v3`): bảo toàn hộp & thân người trọn vẹn."""
    pts = dedup_consecutive_vertices(poly_norm)
    if len(pts) < min_vertices or not (box_iou >= min_box_iou and (min_area_ratio <= area_ratio <= max_area_ratio)):
        return False
    gx1, gy1, gx2, gy2 = float(gt_xyxy_norm[0]), float(gt_xyxy_norm[1]), float(gt_xyxy_norm[2]), float(gt_xyxy_norm[3])
    gw, gh = max(1e-6, gx2 - gx1), max(1e-6, gy2 - gy1)
    px1, py1, px2, py2 = float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())
    w_rat, h_rat = (px2 - px1) / gw, (py2 - py1) / gh
    major_r, minor_r = (h_rat, w_rat) if gh >= gw else (w_rat, h_rat)
    if major_r < min_major_ratio or minor_r < min_minor_ratio:
        return False
    if not check_extremity_coverage(pts, gt_xyxy_norm, max_major_end_gap, max_minor_end_gap):
        return False
    cx_shift = abs(0.5 * (px1 + px2) - 0.5 * (gx1 + gx2)) / gw
    cy_shift = abs(0.5 * (py1 + py2) - 0.5 * (gy1 + gy2)) / gh
    if math.hypot(cx_shift, cy_shift) > max_center_shift or has_self_intersection(pts):
        return False
    if polygon_solidity(pts) < min_solidity:
        return False
    core_occ, border_occ = compute_core_vs_border_fg_ratio(pts, gt_xyxy_norm)
    return not (core_occ < min_core_fg_occ and border_occ > 0.45)


@dataclass
class SAM2PolygonConverter:
    """Bộ chuyển đổi hàng loạt GT-BBox -> YOLO-Seg Polygon với cổng Verifier khắt khe bảo toàn 100% nhãn GT."""

    sam_weights: str = "sam2.1_b.pt"
    device: str = "0"
    use_fp16: bool = True
    chunk_size: int = 32
    domain: str = "default"
    min_sam_px: float = 16.0
    min_sam_score: float = 0.35
    min_box_iou: Optional[float] = None
    min_area_ratio: Optional[float] = None
    max_area_ratio: Optional[float] = None
    min_major_ratio: Optional[float] = None
    min_minor_ratio: Optional[float] = None
    max_center_shift: Optional[float] = None
    min_vertices: Optional[int] = None
    min_solidity: Optional[float] = None
    max_major_end_gap: Optional[float] = None
    max_minor_end_gap: Optional[float] = None
    min_core_fg_occ: Optional[float] = None
    min_water_shell_lab_de: Optional[float] = None
    max_neighbor_bleed: Optional[float] = None
    max_poly_overlap: Optional[float] = None
    max_exclusion_overlap: Optional[float] = None
    max_foam_glint_ratio: Optional[float] = None
    enable_dark_clahe: Optional[bool] = None
    dark_luma_thresh: Optional[float] = None
    strict_zero_fb12: bool = False
    fallback_vertices: int = 12
    _predictor: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        cfg = resolve_gate_config(self.domain)
        for fld in (
            "min_box_iou", "min_area_ratio", "max_area_ratio", "min_major_ratio", "min_minor_ratio",
            "max_center_shift", "min_vertices", "min_solidity", "max_major_end_gap", "max_minor_end_gap",
            "min_core_fg_occ", "min_water_shell_lab_de", "max_neighbor_bleed", "max_poly_overlap",
            "max_exclusion_overlap", "max_foam_glint_ratio", "enable_dark_clahe", "dark_luma_thresh",
        ):
            if getattr(self, fld) is None:
                setattr(self, fld, getattr(cfg, fld))

    def _ensure_predictor(self) -> Any:
        if self._predictor is None:
            self._predictor = _create_sam2_predictor(self.sam_weights, self.device, self.use_fp16)
        return self._predictor

    def _run_sam_chunks(self, im_bgr: np.ndarray, boxes_px: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Encode ảnh đúng 1 lần, giải mã mặt nạ `256x256` theo từng chunk `<= chunk_size`."""
        pred = self._ensure_predictor()
        h, w = im_bgr.shape[:2]
        with torch.inference_mode():
            if hasattr(pred, "reset_image"):
                pred.reset_image()
            features = pred.get_im_features(pred.preprocess([im_bgr]))
            logits_list: List[np.ndarray] = []
            scores_list: List[np.ndarray] = []
            step = max(1, int(self.chunk_size))
            for start in range(0, len(boxes_px), step):
                chunk = boxes_px[start : start + step]
                prompts = pred._prepare_prompts((1024, 1024), (h, w), bboxes=chunk, points=None, labels=None, masks=None)
                pred_masks, pred_scores = pred._inference_features(features, *prompts, multimask_output=False)[:2]
                m_np = pred_masks.detach().float().cpu().numpy()
                logits_list.append(m_np[:, 0] if m_np.ndim == 4 else m_np)
                scores_list.append(pred_scores.detach().float().cpu().numpy().reshape(-1))
        return np.concatenate(logits_list, axis=0), np.concatenate(scores_list, axis=0)

    def _verify_candidate(
        self,
        im_bgr: np.ndarray,
        poly_n: np.ndarray,
        box_iou: float,
        area_ratio: float,
        own_idx: int,
        all_gt_n: Sequence[np.ndarray],
        exclusion_boxes_norm: Optional[Sequence[Sequence[float]]],
        st: ConversionStats,
    ) -> bool:
        """Kiểm định 1 ứng viên SAM qua cổng hình học, tô-pô, lem người cạnh, lem thuyền/phao và bọt sóng lóa."""
        xyxy_n = all_gt_n[own_idx]
        if not is_box_preserving_polygon(
            poly_n, xyxy_n, box_iou, area_ratio, float(self.min_box_iou), float(self.min_area_ratio),
            float(self.max_area_ratio), float(self.min_major_ratio), float(self.min_minor_ratio),
            float(self.max_center_shift), int(self.min_vertices), float(self.min_solidity),
            float(self.max_major_end_gap), float(self.max_minor_end_gap), float(self.min_core_fg_occ),
        ):
            st.rejected_topology_or_solidity += 1
            return False
        if compute_neighbor_bleed_ratio(poly_n, xyxy_n, all_gt_n, own_idx) > float(self.max_neighbor_bleed):
            st.rejected_bleed_or_glint += 1
            return False
        if compute_exclusion_overlap_ratio(poly_n, xyxy_n, exclusion_boxes_norm) > float(self.max_exclusion_overlap):
            st.rejected_bleed_or_glint += 1
            return False
        if float(self.max_foam_glint_ratio) < 1.0 and compute_foam_glint_ratio(im_bgr, poly_n) > float(self.max_foam_glint_ratio):
            st.rejected_bleed_or_glint += 1
            return False
        if float(self.min_water_shell_lab_de) > 0.0 and area_ratio > 0.52:
            if compute_water_ring_lab_affinity(im_bgr, poly_n, xyxy_n) < float(self.min_water_shell_lab_de):
                st.rejected_bleed_or_glint += 1
                return False
        return True

    def _resolve_pairwise_overlaps(
        self,
        results: List[Optional[Tuple[int, np.ndarray]]],
        accepted_flags: List[bool],
        accepted_ious: List[float],
        gt_items: Sequence[Tuple[int, np.ndarray, np.ndarray]],
        st: ConversionStats,
    ) -> None:
        """Chặn 2 mặt nạ SAM của 2 người ít chồng hộp (`IoU(gt_i, gt_j) <= 0.10`) đè lên nhau `> max_poly_overlap`."""
        n = len(gt_items)
        for i in range(n):
            if not accepted_flags[i] or results[i] is None:
                continue
            for m in range(i + 1, n):
                if not accepted_flags[m] or results[m] is None or bbox_iou_xyxy(gt_items[i][1], gt_items[m][1]) > 0.10:
                    continue
                pi, pm = results[i][1], results[m][1]
                if max(compute_polygon_pair_overlap(pi, pm), compute_polygon_pair_overlap(pm, pi)) > float(self.max_poly_overlap):
                    drop_k = i if accepted_ious[i] < accepted_ious[m] else m
                    cls_d, gt_d, _ = gt_items[drop_k]
                    results[drop_k] = (cls_d, build_inscribed_polygon(gt_d, self.fallback_vertices))
                    accepted_flags[drop_k] = False
                    st.sam_accepted -= 1
                    st.quality_ellipse_fallback += 1
                    st.rejected_bleed_or_glint += 1
                    if drop_k == i:
                        break

    def convert_single_image(
        self,
        im_bgr: np.ndarray,
        label_path: Path,
        stats: Optional[ConversionStats] = None,
        exclusion_boxes_norm: Optional[Sequence[Sequence[float]]] = None,
    ) -> List[Tuple[int, np.ndarray]]:
        """Chuyển 1 ảnh + tệp nhãn GT sang danh sách `(cls_id, poly_norm_Vx2)` khớp 1-1 qua cổng Verifier khắt khe."""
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
        accepted_flags, accepted_ious = [False] * n, [0.0] * n
        sam_indices: List[int] = []
        for idx, (cls_id, xyxy_n, xyxy_p) in enumerate(gt_items):
            if min(float(xyxy_p[2] - xyxy_p[0]), float(xyxy_p[3] - xyxy_p[1])) < self.min_sam_px:
                results[idx] = (cls_id, build_inscribed_polygon(xyxy_n, self.fallback_vertices))
                st.tiny_ellipse_fallback += 1
            else:
                sam_indices.append(idx)

        if sam_indices:
            sam_input = im_bgr
            if bool(self.enable_dark_clahe):
                sam_input, did_enh, _ = enhance_dark_for_sam2(im_bgr, float(self.dark_luma_thresh))
                if did_enh:
                    st.dark_clahe_enhanced_images += 1
            logits_256, scores = self._run_sam_chunks(sam_input, np.stack([gt_items[i][2] for i in sam_indices], axis=0))
            all_gt_n = [g[1] for g in gt_items]
            for j, orig_idx in enumerate(sam_indices):
                cls_id, xyxy_n, xyxy_p = gt_items[orig_idx]
                ext = extract_polygon_from_logit_256(logits_256[j], xyxy_p, w, h) if float(scores[j]) >= self.min_sam_score else None
                if ext is not None and self._verify_candidate(im_bgr, ext[0], ext[1], ext[2], orig_idx, all_gt_n, exclusion_boxes_norm, st):
                    results[orig_idx] = (cls_id, ext[0])
                    accepted_flags[orig_idx], accepted_ious[orig_idx] = True, ext[1]
                    st.sam_accepted += 1
                    continue
                results[orig_idx] = (cls_id, build_inscribed_polygon(xyxy_n, self.fallback_vertices))
                st.quality_ellipse_fallback += 1
            self._resolve_pairwise_overlaps(results, accepted_flags, accepted_ious, gt_items, st)

        if self.strict_zero_fb12 and not all(accepted_flags):
            st.quarantined_images += 1
            return []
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
    exclusions_dir: Optional[Path] = None,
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
        excl_boxes = None
        if exclusions_dir is not None:
            excl_p = exclusions_dir / f"{img_path.stem}.txt"
            if excl_p.is_file():
                excl_boxes = [it[1] for it in parse_yolo_gt_boxes(excl_p, im_bgr.shape[1], im_bgr.shape[0])[0]]
        records = converter.convert_single_image(
            im_bgr, labels_dir / f"{img_path.stem}.txt", stats=stats, exclusion_boxes_norm=excl_boxes
        )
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
    parser.add_argument("--domain", type=str, default="default", choices=sorted(DOMAIN_GATE_PRESETS), help="Chế độ cổng Verifier.")
    parser.add_argument("--exclusions", type=Path, default=None, help="Thư mục hộp loại trừ (thuyền/phao SAR).")
    parser.add_argument("--max-images", type=int, default=0, help="Giới hạn số ảnh Pilot/smoke-test (0 = tất cả).")
    parser.add_argument("--qc-png", type=Path, default=None, help="Đường dẫn ảnh lưới QC montage.")
    args = parser.parse_args()

    conv = SAM2PolygonConverter(sam_weights=args.sam_model, device=args.device, domain=args.domain)
    st = convert_directory(
        args.images, args.labels, args.out_labels, conv, max_images=args.max_images, qc_png=args.qc_png, exclusions_dir=args.exclusions
    )
    print(json.dumps(st.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
