"""
Tầng Model — Nhánh di sản 864-D Part-Based 3D HSV (12×6×4 × 3 vùng, Adaptive Vertical/Radial).
Được cô lập độc lập để giữ mã nguồn Mask-First sạch sẽ nhưng vẫn phục vụ 100% đối chứng Ablation NCKH.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import cv2
import numpy as np


def infer_hsv_slicing_mode(
    bbox: Tuple[int, int, int, int],
    slicing_mode: str = "adaptive",
    aspect_ratio_thresh: float = 1.65,
) -> str:
    if slicing_mode in ("radial", "vertical"):
        return slicing_mode
    x1, y1, x2, y2 = bbox
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))
    return "vertical" if (bh / bw) >= aspect_ratio_thresh else "radial"


def _extract_zone_hist(
    hsv_img: np.ndarray,
    h_bins: int,
    s_bins: int,
    v_bins: int,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    zone_dim = h_bins * s_bins * v_bins
    if hsv_img.size == 0 or hsv_img.shape[0] < 2 or hsv_img.shape[1] < 2:
        return np.zeros(zone_dim, dtype=np.float32)
    if mask is not None and np.count_nonzero(mask) < 4:
        return np.zeros(zone_dim, dtype=np.float32)

    hist = cv2.calcHist([hsv_img], [0, 1, 2], mask, [h_bins, s_bins, v_bins], [0, 180, 0, 256, 0, 256])
    vec = hist.flatten().astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def extract_hsv_crop_features(
    crop: np.ndarray,
    active_mode: str,
    h_bins: int = 12,
    s_bins: int = 6,
    v_bins: int = 4,
) -> np.ndarray:
    hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    if active_mode == "radial":
        crop_h, crop_w = hsv_crop.shape[:2]
        y, x = np.ogrid[:crop_h, :crop_w]
        cy, cx = crop_h / 2.0, crop_w / 2.0
        dist_sq = ((y - cy) / max(1.0, cy)) ** 2 + ((x - cx) / max(1.0, cx)) ** 2
        m1 = (dist_sq <= (0.40 ** 2)).astype(np.uint8) * 255
        m2 = ((dist_sq > (0.40 ** 2)) & (dist_sq <= (0.75 ** 2))).astype(np.uint8) * 255
        m3 = ((dist_sq > (0.75 ** 2)) & (dist_sq <= (1.15 ** 2))).astype(np.uint8) * 255
        feature = np.concatenate([
            _extract_zone_hist(hsv_crop, h_bins, s_bins, v_bins, mask=m1),
            _extract_zone_hist(hsv_crop, h_bins, s_bins, v_bins, mask=m2),
            _extract_zone_hist(hsv_crop, h_bins, s_bins, v_bins, mask=m3),
        ])
    else:
        crop_h = hsv_crop.shape[0]
        z1_end, z2_end = int(crop_h * 0.35), int(crop_h * 0.70)
        feature = np.concatenate([
            _extract_zone_hist(hsv_crop[0:z1_end, :], h_bins, s_bins, v_bins),
            _extract_zone_hist(hsv_crop[z1_end:z2_end, :], h_bins, s_bins, v_bins),
            _extract_zone_hist(hsv_crop[z2_end:, :], h_bins, s_bins, v_bins),
        ])
    total_norm = float(np.linalg.norm(feature))
    if total_norm > 1e-6:
        feature /= total_norm
    return feature


def hsv_part_similarity(
    feat1: np.ndarray,
    feat2: np.ndarray,
    zone_dim: int = 288,
) -> Tuple[float, float, Tuple[float, float, float]]:
    """Chấm điểm 3 vùng độc lập cho vector 864-D HSV (hoặc trả Cosine toàn phần cho vector Deep/Hybrid)."""
    if feat1.size == 0 or feat2.size == 0 or feat1.size != feat2.size:
        return 0.0, 0.0, (0.0, 0.0, 0.0)
    sim_global = max(0.0, min(1.0, float(np.dot(feat1, feat2))))
    if feat1.size != zone_dim * 3:
        return sim_global, sim_global, (sim_global, sim_global, sim_global)

    zone_sims: List[float] = []
    for k in range(3):
        a = feat1[k * zone_dim : (k + 1) * zone_dim]
        b = feat2[k * zone_dim : (k + 1) * zone_dim]
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        s = max(0.0, min(1.0, float(np.dot(a, b)) / (na * nb))) if (na > 1e-6 and nb > 1e-6) else 0.0
        zone_sims.append(s)
    top2 = sorted(zone_sims, reverse=True)[:2]
    return sim_global, 0.5 * (top2[0] + top2[1]), (zone_sims[0], zone_sims[1], zone_sims[2])
