"""
Module trích xuất đặc trưng ngoại hình Pluggable cho UAV Human Tracking & Re-ID (WP35).

Hỗ trợ 3 backend chuyển đổi linh hoạt (phục vụ vận hành thực tế & đối chứng Ablation NCKH):
1. `hybrid` (Mặc định): Hợp nhất không gian thống nhất 608-D gồm:
   - 512-D Deep Re-ID `OSNet-x0.25` (Zhou et al., ICCV 2019; pretrained MSMT17, FP16+JIT GPU / CPU fallback)
     bất biến ánh sáng, góc xoay, tư thế đứng/ngồi và kháng nền tường/cửa.
   - 96-D Foreground-Masked CIELAB Chrominance (tách kênh màu `a,b` khỏi độ sáng `L`, mặt nạ elip tiền cảnh)
     tự động tăng trọng số cho hộp UAV siêu nhỏ (`min(w, h) < 24 px`) khi bay cao.
   - Tự động fallback sang thuần 96-D Foreground-Masked CIELAB nếu chưa có tệp trọng số OSNet.
2. `osnet`: Thuần 512-D `OSNet-x0.25` (MSMT17).
3. `hsv_legacy`: Giữ nguyên bản 864-D Part-Based 3D HSV (12×6×4 × 3 vùng, Adaptive Vertical/Radial)
   để đối chứng thực nghiệm A/B (Ablation).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import cv2
import numpy as np

from src.config import (
    DEFAULT_REID_BACKEND,
    DEFAULT_REID_WEIGHTS,
    DEFAULT_REID_TINY_BOX_PX,
)

# Bộ đệm dùng chung mô hình OSNet theo đường dẫn trọng số để không nạp trùng VRAM khi reset/tạo lại tracker
_OSNET_CACHE = {}


def _get_cached_osnet(weights_path: str, device: str = "auto", use_fp16: bool = True):
    key = (str(Path(weights_path).resolve()) if weights_path else "", str(device), bool(use_fp16))
    ext = _OSNET_CACHE.get(key)
    if ext is not None and ext.available:
        return ext
    try:
        from src.reid_backbone import OSNetReIDExtractor

        ext = OSNetReIDExtractor(weights_path=weights_path, device=device, use_fp16=use_fp16)
        if ext.available:
            _OSNET_CACHE[key] = ext
            return ext
    except Exception as exc:
        print(f"[!] [AppearanceFeatureExtractor] Không thể nạp OSNet-x0.25 ({exc}); dùng Foreground-Masked CIELAB fallback.")
    return None


class AppearanceFeatureExtractor:
    """
    Bộ trích xuất đặc trưng ngoại hình Pluggable (`hybrid` | `osnet` | `hsv_legacy`)
    hỗ trợ trích xuất từng hộp (`extract`) và hàng loạt 1 lượt forward (`extract_batch`).
    """

    FG_COLOR_DIM = 96  # 64-D upper/torso (a,b 8x8) + 16-D lower (a,b 4x4) + 16-D coarse norm-L

    def __init__(
        self,
        h_bins: int = 12,
        s_bins: int = 6,
        v_bins: int = 4,
        margin_ratio: float = 0.05,
        aspect_ratio_thresh: float = 1.65,
        slicing_mode: str = "adaptive",
        backend: str = DEFAULT_REID_BACKEND,
        reid_weights: str = DEFAULT_REID_WEIGHTS,
        reid_device: str = "auto",
        reid_fp16: bool = True,
        tiny_box_px: int = DEFAULT_REID_TINY_BOX_PX,
    ):
        self.h_bins = h_bins
        self.s_bins = s_bins
        self.v_bins = v_bins
        self.margin_ratio = margin_ratio
        self.aspect_ratio_thresh = aspect_ratio_thresh
        self.slicing_mode = slicing_mode.lower()
        self.tiny_box_px = max(8, int(tiny_box_px))

        self.requested_backend = (backend or DEFAULT_REID_BACKEND).lower().strip()
        if self.requested_backend in ("hsv", "legacy", "hsv_legacy"):
            self.backend = "hsv_legacy"
        elif self.requested_backend == "osnet":
            self.backend = "osnet"
        else:
            self.backend = "hybrid"

        # Mỗi vùng legacy HSV: 12 * 6 * 4 = 288 chiều -> 3 vùng = 864 chiều
        self.zone_dim = self.h_bins * self.s_bins * self.v_bins
        self._osnet = None
        self.uses_deep_embedding = False

        if self.backend in ("hybrid", "osnet"):
            self._osnet = _get_cached_osnet(reid_weights, device=reid_device, use_fp16=reid_fp16)
            if self._osnet is not None and self._osnet.available:
                self.uses_deep_embedding = True
                self.feature_dim = (
                    self._osnet.feature_dim + self.FG_COLOR_DIM
                    if self.backend == "hybrid"
                    else self._osnet.feature_dim
                )
            else:
                # Fallback an toàn không crash khi thiếu trọng số hoặc offline không tải được
                self.backend = "fg_color"
                self.uses_deep_embedding = False
                self.feature_dim = self.FG_COLOR_DIM
        else:
            self.feature_dim = 3 * self.zone_dim

    @property
    def backend_info(self) -> str:
        if self._osnet is not None and self._osnet.available:
            return f"{self.backend}:{self._osnet.device_label}"
        return self.backend

    # ------------------------------------------------------------------
    # Nhánh 1: Foreground-Masked CIELAB (kháng nền & kháng đổi độ sáng)
    # ------------------------------------------------------------------
    def _extract_fg_lab_color(self, crop: np.ndarray) -> np.ndarray:
        """
        Trích xuất vector 96-D màu tiền cảnh trong không gian CIELAB (tách sắc độ a,b khỏi độ sáng L)
        kèm mặt nạ elip trung tâm loại bỏ >50% nền tường/cửa ở 4 góc hộp.
        """
        ch, cw = crop.shape[:2]
        if ch < 2 or cw < 2:
            return np.zeros(self.FG_COLOR_DIM, dtype=np.float32)

        # Resize về kích thước chuẩn nhỏ gọn (64×32) để tính cực nhanh (<0.05 ms) và đồng nhất mask
        small = cv2.resize(crop, (32, 64), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)

        # Mặt nạ elip tiền cảnh: tập trung phần thân/đầu, loại 4 góc nền
        yy, xx = np.ogrid[:64, :32]
        ell = (((yy - 31.5) / 28.0) ** 2 + ((xx - 15.5) / 12.5) ** 2) <= 1.0

        # Vùng thân trên/áo (15%..65% chiều cao) -> 8×8 histogram (a, b) = 64 chiều
        m_upper = np.zeros((64, 32), dtype=np.uint8)
        m_upper[10:42, :] = (ell[10:42, :]).astype(np.uint8) * 255
        h_upper = cv2.calcHist([lab], [1, 2], m_upper, [8, 8], [64, 192, 64, 192]).flatten().astype(np.float32)
        nu = float(np.linalg.norm(h_upper))
        if nu > 1e-6:
            h_upper /= nu

        # Vùng thân dưới/quần (60%..95% chiều cao) -> 4×4 histogram (a, b) = 16 chiều
        m_lower = np.zeros((64, 32), dtype=np.uint8)
        m_lower[38:61, :] = (ell[38:61, :]).astype(np.uint8) * 255
        h_lower = cv2.calcHist([lab], [1, 2], m_lower, [4, 4], [64, 192, 64, 192]).flatten().astype(np.float32)
        nl = float(np.linalg.norm(h_lower))
        if nl > 1e-6:
            h_lower /= nl

        # Kênh độ sáng tương đối (L chuẩn hóa min-max trong chính elip tiền cảnh -> kháng tối/sáng toàn cục) = 16 chiều
        m_all = (ell).astype(np.uint8) * 255
        L_vals = lab[:, :, 0][ell].astype(np.float32)
        if L_vals.size >= 8:
            p5, p95 = float(np.percentile(L_vals, 5)), float(np.percentile(L_vals, 95))
            span = max(20.0, p95 - p5)
            L_norm = np.clip((L_vals - p5) / span * 255.0, 0.0, 255.0).astype(np.uint8)
            h_lum = cv2.calcHist([L_norm], [0], None, [16], [0, 256]).flatten().astype(np.float32)
            nlm = float(np.linalg.norm(h_lum))
            if nlm > 1e-6:
                h_lum /= nlm
        else:
            h_lum = np.zeros(16, dtype=np.float32)

        # Trọng số: 60% thân trên (a,b) + 25% thân dưới (a,b) + 15% phân bố sáng tương đối
        vec = np.concatenate([
            math.sqrt(0.60) * h_upper,
            math.sqrt(0.25) * h_lower,
            math.sqrt(0.15) * h_lum,
        ]).astype(np.float32)
        vn = float(np.linalg.norm(vec))
        if vn > 1e-6:
            vec /= vn
        return vec

    # ------------------------------------------------------------------
    # Nhánh 2: Legacy 864-D 3D HSV (giữ nguyên để chạy Ablation NCKH)
    # ------------------------------------------------------------------
    def _extract_zone_hist(self, hsv_img: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        if hsv_img.size == 0 or hsv_img.shape[0] < 2 or hsv_img.shape[1] < 2:
            return np.zeros(self.zone_dim, dtype=np.float32)
        if mask is not None and np.count_nonzero(mask) < 4:
            return np.zeros(self.zone_dim, dtype=np.float32)

        hist = cv2.calcHist(
            [hsv_img],
            [0, 1, 2],
            mask,
            [self.h_bins, self.s_bins, self.v_bins],
            [0, 180, 0, 256, 0, 256],
        )
        hist = hist.flatten().astype(np.float32)
        norm = float(np.linalg.norm(hist))
        if norm > 1e-6:
            hist /= norm
        return hist

    def _extract_vertical_features(self, hsv_crop: np.ndarray) -> np.ndarray:
        crop_h = hsv_crop.shape[0]
        z1_end = int(crop_h * 0.35)
        z2_end = int(crop_h * 0.70)
        h1 = self._extract_zone_hist(hsv_crop[0:z1_end, :])
        h2 = self._extract_zone_hist(hsv_crop[z1_end:z2_end, :])
        h3 = self._extract_zone_hist(hsv_crop[z2_end:, :])
        return np.concatenate([h1, h2, h3])

    def _extract_radial_features(self, hsv_crop: np.ndarray) -> np.ndarray:
        crop_h, crop_w = hsv_crop.shape[:2]
        y, x = np.ogrid[:crop_h, :crop_w]
        cy, cx = crop_h / 2.0, crop_w / 2.0
        ry, rx = max(1.0, cy), max(1.0, cx)
        dist_sq = ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2
        m1 = (dist_sq <= (0.40 ** 2)).astype(np.uint8) * 255
        m2 = ((dist_sq > (0.40 ** 2)) & (dist_sq <= (0.75 ** 2))).astype(np.uint8) * 255
        m3 = ((dist_sq > (0.75 ** 2)) & (dist_sq <= (1.15 ** 2))).astype(np.uint8) * 255
        return np.concatenate([
            self._extract_zone_hist(hsv_crop, mask=m1),
            self._extract_zone_hist(hsv_crop, mask=m2),
            self._extract_zone_hist(hsv_crop, mask=m3),
        ])

    def infer_slicing_mode(self, bbox: Tuple[int, int, int, int]) -> str:
        """
        Với Deep/Hybrid embedding, trả về 'unified' (không chia rẽ vertical/radial).
        Với `hsv_legacy`, giữ nguyên suy luận theo tỷ lệ h/w.
        """
        if self.backend != "hsv_legacy":
            return "unified"
        if self.slicing_mode in ("radial", "vertical"):
            return self.slicing_mode
        x1, y1, x2, y2 = bbox
        bw = max(1.0, float(x2 - x1))
        bh = max(1.0, float(y2 - y1))
        return "vertical" if (bh / bw) >= self.aspect_ratio_thresh else "radial"

    def _crop_bbox(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        apply_margin: bool = True,
    ) -> Tuple[Optional[np.ndarray], int, int]:
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)
        x1 = max(0, min(x1, w_img - 1))
        y1 = max(0, min(y1, h_img - 1))
        x2 = max(0, min(x2, w_img))
        y2 = max(0, min(y2, h_img))
        bw, bh = x2 - x1, y2 - y1
        if bw < 4 or bh < 4:
            return None, bw, bh
        if apply_margin and self.margin_ratio > 0.0:
            mx = int(bw * self.margin_ratio)
            my = int(bh * self.margin_ratio)
            cx1 = min(x1 + mx, x2 - 2)
            cy1 = min(y1 + my, y2 - 2)
            cx2 = max(x2 - mx, cx1 + 2)
            cy2 = max(y2 - my, cy1 + 2)
            crop = frame[cy1:cy2, cx1:cx2]
        else:
            crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
            return None, bw, bh
        return crop, bw, bh

    def extract_batch(
        self,
        frame: np.ndarray,
        bboxes: Sequence[Tuple[int, int, int, int]],
        mode_overrides: Optional[Sequence[Optional[str]]] = None,
    ) -> List[np.ndarray]:
        """
        Trích xuất hàng loạt đặc trưng trong 1 lượt forward GPU cho tất cả bbox hợp lệ.
        """
        n = len(bboxes)
        if n == 0:
            return []

        if self.backend == "hsv_legacy":
            out = []
            for idx, bbox in enumerate(bboxes):
                mo = mode_overrides[idx] if (mode_overrides is not None and idx < len(mode_overrides)) else None
                out.append(self._extract_hsv_legacy_single(frame, bbox, mode_override=mo))
            return out

        crops: List[Optional[np.ndarray]] = []
        dims: List[Tuple[int, int]] = []
        valid_indices: List[int] = []
        valid_crops: List[np.ndarray] = []

        # Deep Re-ID OSNet được huấn luyện trên full tight person crop (không cắt mất đầu/vai)
        use_margin = (self.backend == "fg_color")
        for idx, bbox in enumerate(bboxes):
            crop, bw, bh = self._crop_bbox(frame, bbox, apply_margin=use_margin)
            crops.append(crop)
            dims.append((bw, bh))
            if crop is not None:
                valid_indices.append(idx)
                valid_crops.append(crop)

        results: List[np.ndarray] = [np.zeros(self.feature_dim, dtype=np.float32) for _ in range(n)]
        if not valid_crops:
            return results

        if self.backend == "fg_color":
            for orig_idx, crop in zip(valid_indices, valid_crops):
                results[orig_idx] = self._extract_fg_lab_color(crop)
            return results

        deep_embs = self._osnet.extract_batch(valid_crops)
        if self.backend == "osnet":
            for orig_idx, emb in zip(valid_indices, deep_embs):
                results[orig_idx] = emb
            return results

        # Hybrid (608-D thống nhất): 80% Deep OSNet + 20% FG-CIELAB (box bình thường)
        # và chuyển mượt sang 55% Deep + 45% FG-CIELAB khi box UAV siêu nhỏ (< tiny_box_px)
        for orig_idx, crop, d_emb in zip(valid_indices, valid_crops, deep_embs):
            bw, bh = dims[orig_idx]
            c_emb = self._extract_fg_lab_color(crop)
            if min(bw, bh) < self.tiny_box_px:
                w_deep, w_col = math.sqrt(0.55), math.sqrt(0.45)
            else:
                w_deep, w_col = math.sqrt(0.80), math.sqrt(0.20)
            fused = np.concatenate([w_deep * d_emb, w_col * c_emb]).astype(np.float32)
            fn = float(np.linalg.norm(fused))
            if fn > 1e-6:
                fused /= fn
            results[orig_idx] = fused
        return results

    def _extract_hsv_legacy_single(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        mode_override: Optional[str] = None,
    ) -> np.ndarray:
        crop, _, _ = self._crop_bbox(frame, bbox, apply_margin=True)
        if crop is None:
            return np.zeros(self.feature_dim, dtype=np.float32)
        hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        if mode_override in ("radial", "vertical"):
            active_mode = mode_override
        else:
            active_mode = self.infer_slicing_mode(bbox)
        feature = (
            self._extract_radial_features(hsv_crop)
            if active_mode == "radial"
            else self._extract_vertical_features(hsv_crop)
        )
        total_norm = float(np.linalg.norm(feature))
        if total_norm > 1e-6:
            feature /= total_norm
        return feature

    def extract(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        mode_override: Optional[str] = None,
    ) -> np.ndarray:
        """Trích xuất vector đặc trưng L2-normalized cho 1 bounding box."""
        if self.backend == "hsv_legacy":
            return self._extract_hsv_legacy_single(frame, bbox, mode_override=mode_override)
        return self.extract_batch(frame, [bbox], mode_overrides=[mode_override])[0]

    @staticmethod
    def cosine_similarity(feat1: np.ndarray, feat2: np.ndarray) -> float:
        """Tính độ tương đồng Cosine chuẩn hóa L2."""
        if feat1.size == 0 or feat2.size == 0 or feat1.size != feat2.size:
            return 0.0
        dot = float(np.dot(feat1, feat2))
        return max(0.0, min(1.0, dot))

    @staticmethod
    def part_similarity(
        feat1: np.ndarray,
        feat2: np.ndarray,
        zone_dim: int = 288,
    ) -> Tuple[float, float, Tuple[float, float, float]]:
        """
        - Với vector Deep/Hybrid/FG-Color (không phải 864-D 3-zone HSV): trả về trực tiếp
          Cosine toàn phần (`sim_top2 == sim_global`) để không cắt nát không gian nhúng 512-D/608-D
          và không vứt bỏ vùng thân như lỗi Top-2/3 cũ.
        - Với `hsv_legacy` (864-D = 3 × 288): giữ nguyên tính toán 3 vùng để đối chứng Ablation.
        """
        if feat1.size == 0 or feat2.size == 0 or feat1.size != feat2.size:
            return 0.0, 0.0, (0.0, 0.0, 0.0)

        sim_global = max(0.0, min(1.0, float(np.dot(feat1, feat2))))
        if feat1.size != zone_dim * 3:
            return sim_global, sim_global, (sim_global, sim_global, sim_global)

        zone_sims: List[float] = []
        for k in range(3):
            a = feat1[k * zone_dim : (k + 1) * zone_dim]
            b = feat2[k * zone_dim : (k + 1) * zone_dim]
            na = float(np.linalg.norm(a))
            nb = float(np.linalg.norm(b))
            if na > 1e-6 and nb > 1e-6:
                s = max(0.0, min(1.0, float(np.dot(a, b)) / (na * nb)))
            else:
                s = 0.0
            zone_sims.append(s)

        top2 = sorted(zone_sims, reverse=True)[:2]
        sim_top2 = 0.5 * (top2[0] + top2[1])
        return sim_global, sim_top2, (zone_sims[0], zone_sims[1], zone_sims[2])
