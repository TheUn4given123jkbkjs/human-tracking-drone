"""
Tầng Model — Ước lượng chuyển động nền toàn khung hình (Camera Ego-Motion / GMC chuẩn BoT-SORT)
và Bộ điều hợp chia sẻ ma trận Affine 2×3 song song không chạy trùng Optical Flow.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np


class SharedGMCAdapter:
    """
    Bộ điều hợp chia sẻ ma trận affine 2×3 từ GlobalMotionEstimator song song vào BoT-SORT
    để tuyệt đối không chạy trùng 2 lần Optical Flow trên cùng 1 khung hình (WP46.1).
    """

    def __init__(self):
        self.method = "shared_gme"
        self._pending_future = None
        self._pending_matrix: Optional[np.ndarray] = None
        self._identity = np.eye(2, 3, dtype=np.float32)

    def set_pending(self, gmc_matrix: Optional[np.ndarray] = None, gmc_future: Any = None) -> None:
        self._pending_matrix = gmc_matrix
        self._pending_future = gmc_future

    def apply(self, raw_frame: np.ndarray, detections: Any = None) -> np.ndarray:
        if self._pending_future is not None:
            try:
                res = self._pending_future.result()
                if isinstance(res, tuple) and len(res) >= 5 and res[4] is not None:
                    mat = np.asarray(res[4], dtype=np.float32)
                    if mat.shape == (2, 3) and np.all(np.isfinite(mat)):
                        return mat
            except Exception:
                pass
        if self._pending_matrix is not None:
            mat = np.asarray(self._pending_matrix, dtype=np.float32)
            if mat.shape == (2, 3) and np.all(np.isfinite(mat)):
                return mat
        return self._identity.copy()

    def reset_params(self) -> None:
        self._pending_future = None
        self._pending_matrix = None


class GlobalMotionEstimator:
    """
    Ước lượng chuyển động nền toàn khung hình chuẩn BoT-SORT bằng Sparse Lucas-Kanade Optical Flow
    + RANSAC Partial Affine (`cv2.estimateAffinePartial2D`) có mặt nạ loại trừ vùng người (`fg_boxes`).
    """

    def __init__(
        self,
        work_size: Tuple[int, int] = (320, 180),
        min_response: float = 0.25,
        max_corners: int = 120,
    ):
        self.work_w, self.work_h = int(work_size[0]), int(work_size[1])
        self.min_response = float(min_response)
        self.max_corners = int(max_corners)
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_shape: Optional[Tuple[int, int]] = None
        self.last_affine_full: np.ndarray = np.eye(2, 3, dtype=np.float32)

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_shape = None
        self.last_affine_full = np.eye(2, 3, dtype=np.float32)

    def _build_bg_mask(
        self,
        fw: int,
        fh: int,
        fg_boxes: Optional[List[Tuple[float, float, float, float]]],
    ) -> Tuple[Optional[np.ndarray], bool]:
        if not fg_boxes:
            return None, False
        mask = np.full((self.work_h, self.work_w), 255, dtype=np.uint8)
        sx = self.work_w / float(fw)
        sy = self.work_h / float(fh)
        for box in fg_boxes:
            x1, y1, x2, y2 = box
            mx = 0.10 * max(1.0, x2 - x1)
            my = 0.10 * max(1.0, y2 - y1)
            ix1 = max(0, int(math.floor((x1 - mx) * sx)))
            iy1 = max(0, int(math.floor((y1 - my) * sy)))
            ix2 = min(self.work_w, int(math.ceil((x2 + mx) * sx)))
            iy2 = min(self.work_h, int(math.ceil((y2 + my) * sy)))
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = 0
        bg_ratio = float(np.count_nonzero(mask)) / float(max(1, self.work_w * self.work_h))
        if bg_ratio < 0.05:
            return None, True
        return mask, False

    def _track_sparse_affine(
        self,
        prev: np.ndarray,
        cur: np.ndarray,
        bg_mask: Optional[np.ndarray],
    ) -> Tuple[Optional[np.ndarray], float]:
        pts0 = cv2.goodFeaturesToTrack(
            prev, maxCorners=self.max_corners, qualityLevel=0.02, minDistance=10, mask=bg_mask, blockSize=5
        )
        if pts0 is None or len(pts0) < 6:
            return None, 0.0
        pts1, status, _ = cv2.calcOpticalFlowPyrLK(
            prev,
            cur,
            pts0,
            None,
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )
        if pts1 is None or status is None:
            return None, 0.0
        st_flat = status.reshape(-1) == 1
        p0 = pts0.reshape(-1, 2)[st_flat]
        p1 = pts1.reshape(-1, 2)[st_flat]
        if len(p0) < 6:
            return None, 0.0
        M, inliers = cv2.estimateAffinePartial2D(
            p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=500, confidence=0.99
        )
        if M is None or inliers is None:
            return None, 0.0
        n_inliers = int(inliers.sum())
        quality = float(n_inliers) / float(len(p0))
        if n_inliers < 4 or quality < self.min_response:
            return None, quality
        return M, quality

    def estimate(
        self,
        frame: np.ndarray,
        fg_boxes: Optional[List[Tuple[float, float, float, float]]] = None,
    ) -> Tuple[float, float, float]:
        if frame is None or frame.ndim < 2 or frame.shape[0] < 32 or frame.shape[1] < 32:
            return 0.0, 0.0, 0.0
        fh, fw = frame.shape[:2]
        src_gray = frame[:, :, 1] if frame.ndim == 3 else frame
        cur = cv2.resize(src_gray, (self.work_w, self.work_h), interpolation=cv2.INTER_AREA)

        if self._prev_gray is None or self._prev_shape != (fh, fw):
            self._prev_gray = cur
            self._prev_shape = (fh, fw)
            self.last_affine_full = np.eye(2, 3, dtype=np.float32)
            return 0.0, 0.0, 1.0

        prev = self._prev_gray
        bg_mask, skip_gmc = self._build_bg_mask(fw, fh, fg_boxes)
        self._prev_gray = cur
        self._prev_shape = (fh, fw)
        if skip_gmc:
            self.last_affine_full = np.eye(2, 3, dtype=np.float32)
            return 0.0, 0.0, 0.0

        M, quality = self._track_sparse_affine(prev, cur, bg_mask)
        if M is None:
            self.last_affine_full = np.eye(2, 3, dtype=np.float32)
            return 0.0, 0.0, quality

        cx_s, cy_s = self.work_w * 0.5, self.work_h * 0.5
        dx_s = float(M[0, 0] * cx_s + M[0, 1] * cy_s + M[0, 2]) - cx_s
        dy_s = float(M[1, 0] * cx_s + M[1, 1] * cy_s + M[1, 2]) - cy_s
        if not math.isfinite(dx_s) or not math.isfinite(dy_s):
            return 0.0, 0.0, 0.0
        if abs(dx_s) > self.work_w * 0.40 or abs(dy_s) > self.work_h * 0.40:
            return 0.0, 0.0, quality

        sx_inv = fw / float(self.work_w)
        sy_inv = fh / float(self.work_h)
        m_full = np.array(
            [
                [float(M[0, 0]), float(M[0, 1]) * (sx_inv / sy_inv), float(M[0, 2]) * sx_inv],
                [float(M[1, 0]) * (sy_inv / sx_inv), float(M[1, 1]), float(M[1, 2]) * sy_inv],
            ],
            dtype=np.float32,
        )
        self.last_affine_full = m_full if np.all(np.isfinite(m_full)) else np.eye(2, 3, dtype=np.float32)
        return float(dx_s) * sx_inv, float(dy_s) * sy_inv, quality
