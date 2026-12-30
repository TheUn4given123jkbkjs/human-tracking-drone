"""
Tầng Model — Trích xuất đặc trưng ngoại hình Pluggable Mask-First (`hybrid` | `osnet` | `hsv_legacy`).
Kết hợp OSNet-AIN-x1.0 SPReID `conv5` Mask Pooling, Mask-Cleaned FG-CIELAB và Neighbor Geometric Mask fallback.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple
import cv2
import numpy as np

from src.config import (
    DEFAULT_REID_BACKEND,
    DEFAULT_REID_TINY_BOX_PX,
    DEFAULT_REID_WEIGHTS,
    REID_WEIGHTS_REGISTRY,
)
from src.models.reid.hsv_legacy import (
    extract_hsv_crop_features,
    hsv_part_similarity,
    infer_hsv_slicing_mode,
)
from src.models.reid.osnet_extractor import get_cached_osnet

_ERODE_KERNEL_3X3 = np.ones((3, 3), dtype=np.uint8)
_YY_64, _XX_32 = np.ogrid[:64, :32]
_DEFAULT_ELLIPSE_64X32: np.ndarray = (((_YY_64 - 31.5) / 28.0) ** 2 + ((_XX_32 - 15.5) / 12.5) ** 2) <= 1.0


def build_neighbor_occlusion_mask(
    bbox: Tuple[int, int, int, int],
    other_bboxes: Sequence[Tuple[int, int, int, int]],
    grid_hw: Tuple[int, int] = (16, 8),
    occluded_weight: float = 0.08,
) -> Optional[np.ndarray]:
    """Fallback mặt nạ hình học trên lưới `conv5 (16×8)` cho mô hình chỉ có BBox (`yolo26n_merged`)."""
    x1, y1, x2, y2 = bbox
    bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
    area = bw * bh
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    mask: Optional[np.ndarray] = None
    for ox1, oy1, ox2, oy2 in other_bboxes:
        ix1, iy1 = max(x1, ox1), max(y1, oy1)
        ix2, iy2 = min(x2, ox2), min(y2, oy2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        o_area = max(1.0, float(ox2 - ox1) * float(oy2 - oy1))
        if (oy2 >= y2 - 0.05 * bh) or (o_area > 1.25 * area):
            if mask is None:
                mask = np.ones((gh, gw), dtype=np.float32)
            gx1 = max(0, int(math.floor((ix1 - x1) / bw * gw)))
            gx2 = min(gw, int(math.ceil((ix2 - x1) / bw * gw)))
            gy1 = max(0, int(math.floor((iy1 - y1) / bh * gh)))
            gy2 = min(gh, int(math.ceil((iy2 - y1) / bh * gh)))
            if gx2 > gx1 and gy2 > gy1:
                mask[gy1:gy2, gx1:gx2] = occluded_weight
    return mask


class AppearanceFeatureExtractor:
    """Bộ trích xuất đặc trưng ngoại hình Pluggable (`hybrid` | `osnet` | `hsv_legacy`)."""

    FG_COLOR_DIM = 96

    def __init__(
        self,
        h_bins: int = 12,
        s_bins: int = 6,
        v_bins: int = 4,
        margin_ratio: float = 0.05,
        aspect_ratio_thresh: float = 1.65,
        slicing_mode: str = "adaptive",
        backend: str = DEFAULT_REID_BACKEND,
        reid_weights: Optional[str] = None,
        reid_arch: Optional[str] = None,
        reid_device: str = "auto",
        reid_fp16: bool = True,
        tiny_box_px: int = DEFAULT_REID_TINY_BOX_PX,
        naive_rgb_black_mask: bool = False,
    ):
        self.h_bins, self.s_bins, self.v_bins = h_bins, s_bins, v_bins
        self.margin_ratio = margin_ratio
        self.aspect_ratio_thresh = aspect_ratio_thresh
        self.slicing_mode = slicing_mode.lower()
        self.tiny_box_px = max(8, int(tiny_box_px))
        self.naive_rgb_black_mask = bool(naive_rgb_black_mask)

        if reid_weights is None:
            arch_key = str(reid_arch).lower() if reid_arch else ""
            reid_weights = REID_WEIGHTS_REGISTRY.get(arch_key, DEFAULT_REID_WEIGHTS)

        self.requested_backend = (backend or DEFAULT_REID_BACKEND).lower().strip()
        if self.requested_backend in ("hsv", "legacy", "hsv_legacy"):
            self.backend = "hsv_legacy"
        elif self.requested_backend == "osnet":
            self.backend = "osnet"
        else:
            self.backend = "hybrid"

        self.zone_dim = self.h_bins * self.s_bins * self.v_bins
        self._osnet = None
        self.uses_deep_embedding = False

        if self.backend in ("hybrid", "osnet"):
            self._osnet = get_cached_osnet(reid_weights, device=reid_device, use_fp16=reid_fp16)
            if self._osnet is not None and self._osnet.available:
                self.uses_deep_embedding = True
                self.feature_dim = (
                    self._osnet.feature_dim + self.FG_COLOR_DIM
                    if self.backend == "hybrid"
                    else self._osnet.feature_dim
                )
            else:
                self.backend = "fg_color"
                self.feature_dim = self.FG_COLOR_DIM
        else:
            self.feature_dim = 3 * self.zone_dim

    @property
    def backend_info(self) -> str:
        if self._osnet is not None and self._osnet.available:
            return f"{self.backend}:{self._osnet.device_label}"
        return self.backend

    @staticmethod
    def _resolve_fg_bool_64x32(fg_mask: Optional[np.ndarray]) -> np.ndarray:
        if fg_mask is not None and getattr(fg_mask, "size", 0) > 0:
            m_arr = np.asarray(fg_mask, dtype=np.float32)
            if m_arr.ndim == 3:
                m_arr = m_arr[:, :, 0]
            if m_arr.max() > 1.5:
                m_arr = m_arr * (1.0 / 255.0)
            m_bin = (cv2.resize(m_arr, (32, 64), interpolation=cv2.INTER_AREA) >= 0.45).astype(np.uint8)
            if int(np.count_nonzero(m_bin)) >= 40:
                eroded = cv2.erode(m_bin, _ERODE_KERNEL_3X3, iterations=1)
                return (eroded > 0) if int(np.count_nonzero(eroded)) >= 28 else (m_bin > 0)
        return _DEFAULT_ELLIPSE_64X32

    @staticmethod
    def _calc_ab_hist(lab_slice: np.ndarray, mask_bool_slice: np.ndarray, bins: int) -> np.ndarray:
        m_u8 = mask_bool_slice.astype(np.uint8) * 255
        if int(np.count_nonzero(m_u8)) < 4:
            return np.zeros(bins * bins, dtype=np.float32)
        h = cv2.calcHist([lab_slice], [1, 2], m_u8, [bins, bins], [64, 192, 64, 192]).flatten().astype(np.float32)
        n = float(np.linalg.norm(h))
        return (h / n) if n > 1e-6 else h

    def _extract_fg_lab_color(self, crop: np.ndarray, fg_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Trích xuất vector 96-D màu tiền cảnh CIELAB (cắt lát trực tiếp không cấp phát 2 mặt nạ 64×32 rỗng)."""
        if crop.shape[0] < 2 or crop.shape[1] < 2:
            return np.zeros(self.FG_COLOR_DIM, dtype=np.float32)
        lab = cv2.cvtColor(cv2.resize(crop, (32, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
        fg_bool = self._resolve_fg_bool_64x32(fg_mask)

        ys = np.where(fg_bool.any(axis=1))[0]
        if ys.size >= 4:
            y_top, span_y = int(ys[0]), max(4, int(ys[-1]) - int(ys[0]) + 1)
            u0 = min(63, y_top + int(0.15 * span_y))
            u1 = min(64, max(u0 + 2, y_top + int(0.65 * span_y)))
            l0 = min(62, y_top + int(0.60 * span_y))
            l1 = min(64, max(l0 + 2, y_top + int(0.95 * span_y)))
        else:
            u0, u1, l0, l1 = 10, 42, 38, 61

        h_upper = self._calc_ab_hist(lab[u0:u1, :], fg_bool[u0:u1, :], bins=8)
        h_lower = self._calc_ab_hist(lab[l0:l1, :], fg_bool[l0:l1, :], bins=4)

        L_vals = lab[:, :, 0][fg_bool].astype(np.float32)
        if L_vals.size >= 8:
            p5, p95 = float(np.percentile(L_vals, 5)), float(np.percentile(L_vals, 95))
            L_norm = np.clip((L_vals - p5) / max(20.0, p95 - p5) * 255.0, 0.0, 255.0).astype(np.uint8)
            h_lum = cv2.calcHist([L_norm], [0], None, [16], [0, 256]).flatten().astype(np.float32)
            nlm = float(np.linalg.norm(h_lum))
            if nlm > 1e-6:
                h_lum /= nlm
        else:
            h_lum = np.zeros(16, dtype=np.float32)

        vec = np.concatenate([
            math.sqrt(0.60) * h_upper, math.sqrt(0.25) * h_lower, math.sqrt(0.15) * h_lum
        ]).astype(np.float32)
        vn = float(np.linalg.norm(vec))
        return (vec / vn) if vn > 1e-6 else vec

    def infer_slicing_mode(self, bbox: Tuple[int, int, int, int]) -> str:
        if self.backend != "hsv_legacy":
            return "unified"
        return infer_hsv_slicing_mode(bbox, self.slicing_mode, self.aspect_ratio_thresh)

    def _crop_bbox(
        self, frame: np.ndarray, bbox: Tuple[int, int, int, int], apply_margin: bool = True
    ) -> Tuple[Optional[np.ndarray], int, int]:
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)
        x1, y1 = max(0, min(x1, w_img - 1)), max(0, min(y1, h_img - 1))
        x2, y2 = max(0, min(x2, w_img)), max(0, min(y2, h_img))
        bw, bh = x2 - x1, y2 - y1
        if bw < 4 or bh < 4:
            return None, bw, bh
        if apply_margin and self.margin_ratio > 0.0:
            mx, my = int(bw * self.margin_ratio), int(bh * self.margin_ratio)
            cx1, cy1 = min(x1 + mx, x2 - 2), min(y1 + my, y2 - 2)
            crop = frame[cy1 : max(y2 - my, cy1 + 2), cx1 : max(x2 - mx, cx1 + 2)]
        else:
            crop = frame[y1:y2, x1:x2]
        return (None, bw, bh) if (crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2) else (crop, bw, bh)

    def _extract_hsv_legacy_single(
        self, frame: np.ndarray, bbox: Tuple[int, int, int, int], mode_override: Optional[str] = None
    ) -> np.ndarray:
        crop, _, _ = self._crop_bbox(frame, bbox, apply_margin=True)
        if crop is None:
            return np.zeros(self.feature_dim, dtype=np.float32)
        mode = mode_override if mode_override in ("radial", "vertical") else self.infer_slicing_mode(bbox)
        return extract_hsv_crop_features(crop, mode, self.h_bins, self.s_bins, self.v_bins)

    def _prepare_batch_inputs(
        self,
        frame: np.ndarray,
        bboxes: Sequence[Tuple[int, int, int, int]],
        masks: Optional[Sequence[Optional[np.ndarray]]],
        all_frame_bboxes: Optional[Sequence[Tuple[int, int, int, int]]],
    ):
        n = len(bboxes)
        dims: List[Tuple[int, int]] = []
        valid_indices: List[int] = []
        valid_crops: List[np.ndarray] = []
        conv5_masks: List[Optional[np.ndarray]] = []
        lab_masks: List[Optional[np.ndarray]] = []
        has_conv5 = False
        use_margin = self.backend == "fg_color"
        neighbor_pool = list(all_frame_bboxes) if all_frame_bboxes is not None else (list(bboxes) if n > 1 else [])

        for idx, bbox in enumerate(bboxes):
            crop, bw, bh = self._crop_bbox(frame, bbox, apply_margin=use_margin)
            dims.append((bw, bh))
            if crop is None:
                continue
            valid_indices.append(idx)
            m_in = masks[idx] if (masks is not None and idx < len(masks)) else None
            if self.naive_rgb_black_mask and m_in is not None and getattr(m_in, "size", 0) > 0:
                m_r = cv2.resize(np.asarray(m_in, dtype=np.float32), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
                valid_crops.append((crop * (m_r >= 0.45)[..., None]).astype(np.uint8))
                conv5_masks.append(None)
                lab_masks.append(m_in)
            else:
                valid_crops.append(crop)
                if m_in is not None:
                    conv5_masks.append(m_in)
                    lab_masks.append(m_in)
                    has_conv5 = True
                elif len(neighbor_pool) > 1:
                    geo_m = build_neighbor_occlusion_mask(bbox, [ob for ob in neighbor_pool if ob != bbox])
                    conv5_masks.append(geo_m)
                    lab_masks.append(None)
                    has_conv5 = has_conv5 or (geo_m is not None)
                else:
                    conv5_masks.append(None)
                    lab_masks.append(None)
        return dims, valid_indices, valid_crops, conv5_masks, lab_masks, has_conv5

    def extract_batch_with_parts(
        self,
        frame: np.ndarray,
        bboxes: Sequence[Tuple[int, int, int, int]],
        mode_overrides: Optional[Sequence[Optional[str]]] = None,
        masks: Optional[Sequence[Optional[np.ndarray]]] = None,
        all_frame_bboxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    ) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
        """Trích xuất đồng thời Global + 3 Part Tokens `(3, 512)` + Visibility `(3,)` trong 1 lượt GPU."""
        n = len(bboxes)
        if n == 0:
            return [], [], []
        if self.backend == "hsv_legacy":
            global_vecs = [
                self._extract_hsv_legacy_single(
                    frame, bbox, mode_overrides[idx] if (mode_overrides and idx < len(mode_overrides)) else None
                )
                for idx, bbox in enumerate(bboxes)
            ]
            return global_vecs, [None] * n, [None] * n

        dims, valid_indices, valid_crops, conv5_masks, lab_masks, has_conv5 = self._prepare_batch_inputs(
            frame, bboxes, masks, all_frame_bboxes
        )
        results = [np.zeros(self.feature_dim, dtype=np.float32) for _ in range(n)]
        part_vecs: List[Optional[np.ndarray]] = [None] * n
        part_vis: List[Optional[np.ndarray]] = [None] * n
        if not valid_crops:
            return results, part_vecs, part_vis

        if self.backend == "fg_color":
            for orig_idx, crop, lm in zip(valid_indices, valid_crops, lab_masks):
                results[orig_idx] = self._extract_fg_lab_color(crop, fg_mask=lm)
            return results, part_vecs, part_vis

        assert self._osnet is not None
        deep_embs, deep_parts, deep_vis = self._osnet.extract_batch_with_parts(
            valid_crops, masks=conv5_masks if has_conv5 else None
        )
        for orig_idx, p_emb, p_vis in zip(valid_indices, deep_parts, deep_vis):
            part_vecs[orig_idx] = p_emb
            part_vis[orig_idx] = p_vis
        if self.backend == "osnet":
            for orig_idx, emb in zip(valid_indices, deep_embs):
                results[orig_idx] = emb
            return results, part_vecs, part_vis

        for orig_idx, crop, d_emb, lm in zip(valid_indices, valid_crops, deep_embs, lab_masks):
            bw, bh = dims[orig_idx]
            c_emb = self._extract_fg_lab_color(crop, fg_mask=lm)
            w_d, w_c = (
                (math.sqrt(0.55), math.sqrt(0.45))
                if min(bw, bh) < self.tiny_box_px
                else (math.sqrt(0.80), math.sqrt(0.20))
            )
            fused = np.concatenate([w_d * d_emb, w_c * c_emb]).astype(np.float32)
            fn = float(np.linalg.norm(fused))
            results[orig_idx] = (fused / fn) if fn > 1e-6 else fused
        return results, part_vecs, part_vis

    def extract_batch(
        self,
        frame: np.ndarray,
        bboxes: Sequence[Tuple[int, int, int, int]],
        mode_overrides: Optional[Sequence[Optional[str]]] = None,
        masks: Optional[Sequence[Optional[np.ndarray]]] = None,
        all_frame_bboxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    ) -> List[np.ndarray]:
        """Trích xuất hàng loạt đặc trưng trong 1 lượt forward GPU cho tất cả bbox hợp lệ."""
        return self.extract_batch_with_parts(
            frame,
            bboxes,
            mode_overrides=mode_overrides,
            masks=masks,
            all_frame_bboxes=all_frame_bboxes,
        )[0]

    def extract(
        self, frame: np.ndarray, bbox: Tuple[int, int, int, int], mode_override: Optional[str] = None
    ) -> np.ndarray:
        if self.backend == "hsv_legacy":
            return self._extract_hsv_legacy_single(frame, bbox, mode_override=mode_override)
        return self.extract_batch(frame, [bbox], mode_overrides=[mode_override])[0]

    @staticmethod
    def cosine_similarity(feat1: np.ndarray, feat2: np.ndarray) -> float:
        if feat1.size == 0 or feat2.size == 0 or feat1.size != feat2.size:
            return 0.0
        return max(0.0, min(1.0, float(np.dot(feat1, feat2))))

    @staticmethod
    def part_similarity(
        feat1: np.ndarray, feat2: np.ndarray, zone_dim: int = 288
    ) -> Tuple[float, float, Tuple[float, float, float]]:
        return hsv_part_similarity(feat1, feat2, zone_dim=zone_dim)
