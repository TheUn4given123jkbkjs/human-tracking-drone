"""
Module Quản lý Bộ nhớ Ngoại hình Đa Góc Nhìn 5 Tầng (WP35–WP39)
cho UAV Human Tracking & Re-Identification thời gian thực.

Cơ sở khoa học:
- OSNet-x0.25 Pre-ReLU BNNeck (Zhou et al., ICCV 2019; Luo et al., CVPRW 2019) + Foreground-Masked CIELAB
  trong không gian nhúng thống nhất (`hybrid` 608-D / `osnet` 512-D), giữ chế độ `hsv_legacy` cho Ablation.
- LookOut! (Sayed et al., ACM TOG 2022, DOI: 10.1145/3506693): Diversity-Gated Multi-Prototype Bank (K=10)
  nâng cấp trọng số chất lượng (`quality_score`) chống mẫu cắt viền/nhòe đuổi mất góc nhìn sạch.
- StrongSORT (Du et al., IEEE TMM 2023) & Deep OC-SORT (Maggiolino et al., 2023):
  Quality-Aware EMA, khóa cập nhật khi che khuất/cắt viền khung hình, và tách rời cơ chế
  che khuất nội khung (In-Frame Occlusion) khỏi rời mép khung (Border Exit).

5 cơ chế bảo vệ chống cướp ID & churn (WP36–WP37):
1. Crop Quality & Border-Clipping Gate (`compute_crop_quality`): loại 100% mẫu cắt sát mép trái/phải/trên,
   mẫu nhòe nặng hoặc sốc tỷ lệ khỏi Prototype Gallery.
2. Không gian nhúng thống nhất & Quality-Weighted `Add–Merge–Evict` (K=10): gỡ bỏ khóa cứng `slicing_mode`,
   khôi phục kiểm tra `Inter-Track Margin` chéo giữa mọi track active.
3. Active <-> Dormant (<= 0.35s) <-> Lost Hysteresis: nối mượt các đợt rớt 1–3 frame mà không tạo churn `REID_OK`.
4. Border-Exit vs. In-Frame Occlusion Split: track rời mép khung > 1.5s bị tắt hoàn toàn proximity bonus &
   partial threshold (dứt điểm Doorway Hijack tại cửa/mép ảnh).
5. Tentative Tracklet Confirmation (3–5 frame sạch không cắt viền) + Competitive Ambiguity Margin (nhất–nhì)
   + gán khớp 1-1 Hungarian (`linear_sum_assignment`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from src.features import AppearanceFeatureExtractor
from src.config import (
    DEFAULT_REID_BACKEND,
    DEFAULT_SIM_THRESH,
    DEFAULT_PARTIAL_SIM_THRESH,
    DEFAULT_DEEP_SIM_THRESH,
    DEFAULT_DEEP_PARTIAL_SIM_THRESH,
    DEFAULT_DEEP_PROTO_DUP_THRESH,
    DEFAULT_DEEP_PROTO_MIN_THRESH,
    DEFAULT_DEEP_PROTO_CONSIST_SIM,
    DEFAULT_MAX_LOST_FRAMES,
    DEFAULT_MAX_LOST_SEC,
    DEFAULT_LOCKED_LOST_SEC,
    DEFAULT_ADAPTIVE_EXTRACTION,
    DEFAULT_FEATURE_UPDATE_INTERVAL,
    DEFAULT_REID_UPDATE_INTERVAL,
    DEFAULT_PROXIMITY_THRESH,
    DEFAULT_LOW_CONF_THRESH,
    DEFAULT_MAX_PROTOTYPES,
    DEFAULT_PROTO_DUP_THRESH,
    DEFAULT_PROTO_MIN_THRESH,
    DEFAULT_PROTO_CLEAN_CONF,
    DEFAULT_PROTO_INTER_MARGIN,
    DEFAULT_PROTO_CONSIST_SIM,
    DEFAULT_BORDER_MARGIN_PX,
    DEFAULT_BORDER_MARGIN_RATIO,
    DEFAULT_MIN_QUALITY_SCORE,
    DEFAULT_DORMANT_GRACE_SEC,
    DEFAULT_BORDER_EXIT_NO_PROX_SEC,
    DEFAULT_TENTATIVE_MIN_CLEAN,
    DEFAULT_TENTATIVE_MAX_FRAMES,
    DEFAULT_AMBIGUITY_MARGIN,
)


@dataclass
class _Prototype:
    """Một góc nhìn đại diện (Prototype) gắn trực tiếp `anchor_frame_idx` & `quality_score`."""
    vector: np.ndarray
    anchor_frame_idx: int
    last_seen_frame: int
    last_seen_ts: float
    count: int = 1
    slicing_mode: str = "unified"
    quality_score: float = 0.75


def compute_crop_quality(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    conf: float,
    is_interacting: bool,
    min_conf: float = DEFAULT_PROTO_CLEAN_CONF,
    border_margin_px: int = DEFAULT_BORDER_MARGIN_PX,
    prev_box_size: float = 0.0,
    border_margin_ratio: float = DEFAULT_BORDER_MARGIN_RATIO,
) -> Tuple[float, bool, str]:
    """
    Chấm điểm chất lượng mẫu crop `q_score` trong [0.0, 1.0] và phát hiện cắt viền/dải hẹp sát cửa.

    Lưu ý:
    - Với hộp UAV siêu nhỏ (`bw < 48 px`), chỉ áp dụng biên cố định `border_margin_px` (~10 px)
      để không loại nhầm người bay cao gần mép ảnh.
    - Với hộp trung/cận cảnh (`bw >= 48 px`), áp dụng vùng đệm biên theo tỷ lệ (`4.5% * W`, vd ~29 px
      trên ảnh 640px) cộng thêm kiểm tra dải thân hẹp bị che khuất sát cửa (`x1 <= 10%*W` hoặc
      `x2 >= 90%*W` kèm `h/w > 2.8`), ngăn chốt Re-ID hay nạp prototype khi người mới thò nửa thân.
    """
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    bw = max(0, min(w_img, x2) - max(0, x1))
    bh = max(0, min(h_img, y2) - max(0, y1))

    if bw >= 48:
        margin_x = max(int(border_margin_px), int(round(float(border_margin_ratio) * w_img)))
    else:
        margin_x = int(border_margin_px)
    margin_y = max(int(border_margin_px), int(round(0.015 * h_img)))

    ar = float(bh) / max(1.0, float(bw))
    near_side_zone = (bw >= 48) and (x1 <= int(round(0.10 * w_img)) or x2 >= int(round(0.90 * w_img)))
    side_sliver_clip = near_side_zone and (ar > 2.8)

    left_clip = x1 <= margin_x
    right_clip = x2 >= (w_img - margin_x)
    top_clip = (y1 <= margin_y) and (bh < 0.60 * h_img)
    bottom_peek_clip = (y2 >= (h_img - margin_y)) and (bh < 0.18 * h_img)
    is_border_clipped = bool(left_clip or right_clip or top_clip or bottom_peek_clip or side_sliver_clip)

    if bw < 8 or bh < 8:
        return 0.0, is_border_clipped, "tiny_box"
    if is_interacting:
        return 0.0, is_border_clipped, "interacting"
    if conf < min_conf:
        return 0.0, is_border_clipped, "low_conf"
    if is_border_clipped:
        return 0.15, True, "border_clipped"

    # Đánh giá nhanh độ sắc nét (Laplacian variance trên vùng thân giữa 64×64 -> ~0.02 ms)
    cx1 = max(0, x1 + int(bw * 0.15))
    cy1 = max(0, y1 + int(bh * 0.10))
    cx2 = min(w_img, x2 - int(bw * 0.15))
    cy2 = min(h_img, y2 - int(bh * 0.10))
    q_sharp = 0.65
    if cx2 - cx1 >= 8 and cy2 - cy1 >= 8:
        patch = frame[cy1:cy2, cx1:cx2]
        gray = cv2.cvtColor(cv2.resize(patch, (48, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        q_sharp = min(1.0, max(0.15, lap_var / 55.0))

    # Ổn định kích thước tức thời (tránh frame kéo giãn đột ngột khi xoay/rời khung)
    q_geom = 1.0
    box_size = math.sqrt(max(1.0, float(bw * bh)))
    if prev_box_size > 10.0:
        size_jump = abs(box_size - prev_box_size) / prev_box_size
        if size_jump > 0.18:
            q_geom = max(0.25, 1.0 - (size_jump - 0.18) * 1.8)

    conf_term = min(1.0, max(0.45, (conf - 0.20) / 0.70))
    q_score = float(conf_term * (0.45 + 0.35 * q_sharp + 0.20 * q_geom))
    q_score = max(0.0, min(1.0, q_score))
    return q_score, False, "clean"


def _bbox_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    a1 = float(max(1, (b1[2] - b1[0]) * (b1[3] - b1[1])))
    a2 = float(max(1, (b2[2] - b2[0]) * (b2[3] - b2[1])))
    return inter / max(1.0, a1 + a2 - inter)


class TrackMemory:
    """
    Lưu trữ quỹ đạo không-thời gian, trạng thái rời mép/tentative và ngân hàng K Prototype
    có trọng số chất lượng (`quality_score`) cho một đối tượng.
    """

    def __init__(
        self,
        track_id: int,
        initial_feature: np.ndarray,
        initial_bbox: Tuple[int, int, int, int],
        frame_idx: int,
        max_history: int = DEFAULT_MAX_PROTOTYPES,
        ema_alpha: float = 0.25,
        slicing_mode: str = "unified",
        proto_dup_thresh: float = DEFAULT_DEEP_PROTO_DUP_THRESH,
        proto_min_thresh: float = DEFAULT_DEEP_PROTO_MIN_THRESH,
        proto_consist_sim: float = DEFAULT_DEEP_PROTO_CONSIST_SIM,
        initial_quality: float = 0.75,
        uses_deep_embedding: bool = True,
    ):
        self.track_id = track_id
        self.max_prototypes = max(1, int(max_history))
        self.max_history = self.max_prototypes
        self.ema_alpha = float(ema_alpha)
        self.slicing_mode = slicing_mode
        self.proto_dup_thresh = float(proto_dup_thresh)
        self.proto_min_thresh = float(proto_min_thresh)
        self.proto_consist_sim = float(proto_consist_sim)
        self.uses_deep_embedding = bool(uses_deep_embedding)

        now_ts = time.monotonic()
        self.prototypes: List[_Prototype] = []
        if initial_feature is not None and initial_feature.size > 0 and float(np.linalg.norm(initial_feature)) > 1e-6:
            self.prototypes.append(
                _Prototype(
                    vector=initial_feature.copy(),
                    anchor_frame_idx=int(frame_idx),
                    last_seen_frame=int(frame_idx),
                    last_seen_ts=now_ts,
                    count=1,
                    slicing_mode=slicing_mode,
                    quality_score=float(max(0.1, min(1.0, initial_quality))),
                )
            )
            self.mean_feature: np.ndarray = initial_feature.copy()
        else:
            self.mean_feature = np.array([], dtype=np.float32)

        # Bộ đệm chờ xác nhận 2-Frame Consistency cho góc nhìn mới: (vec, frame_idx, mode, quality)
        self._pending_proto: Optional[Tuple[np.ndarray, int, str, float]] = None

        self.last_bbox: Tuple[int, int, int, int] = initial_bbox
        self.last_center: Tuple[float, float] = self._calc_center(initial_bbox)
        self.last_aspect_ratio: float = self._calc_aspect_ratio(initial_bbox)
        self.last_box_size: float = self._calc_box_size(initial_bbox)
        self.last_seen_frame: int = frame_idx
        self.first_seen_frame: int = frame_idx
        self.last_feat_frame: int = frame_idx

        # Observation-Centric Momentum (OCM)
        self.center_history: deque = deque(maxlen=15)
        self.center_history.append((self.last_center, frame_idx))
        self.velocity: Tuple[float, float] = (0.0, 0.0)
        self.speed: float = 0.0
        self.heading_angle: float = 0.0

        self.hits: int = 1
        self.lost_frames: int = 0
        self.lost_elapsed_sec: float = 0.0
        self.age: int = 1
        self.is_locked: bool = False
        self.was_ema_locked: bool = False

        # Cờ rời mép khung hình & bộ đệm Tentative Tracklet Confirmation (WP37)
        self.exited_border: bool = False
        self.recent_border_clip: bool = False
        self.tentative_reid_active: bool = False
        self.was_tentative: bool = False
        self.tentative_raw_id: Optional[int] = None
        self.tentative_clean_feats: List[Tuple[np.ndarray, float]] = []
        self.tentative_age_frames: int = 0
        self.tentative_ambiguous_logged: bool = False
        # Tập ID từng đồng thời xuất hiện trong cùng 1 frame -> chắc chắn là người KHÁC (cấm gộp clone!)
        self.coexisted_ids: set = set()

    @property
    def feature_history(self) -> List[np.ndarray]:
        return [p.vector for p in self.prototypes]

    @staticmethod
    def _calc_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @staticmethod
    def _calc_aspect_ratio(bbox: Tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = bbox
        return max(1.0, float(y2 - y1)) / max(1.0, float(x2 - x1))

    @staticmethod
    def _calc_box_size(bbox: Tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = bbox
        return float(np.sqrt(max(1.0, float(x2 - x1) * float(y2 - y1))))

    def _update_mean_feature(self, feat: np.ndarray, alpha: Optional[float] = None):
        a = self.ema_alpha if alpha is None else float(alpha)
        if self.mean_feature.size > 0 and self.mean_feature.size == feat.size:
            self.mean_feature = (1.0 - a) * self.mean_feature + a * feat
            norm = float(np.linalg.norm(self.mean_feature))
            if norm > 1e-6:
                self.mean_feature /= norm
        else:
            self.mean_feature = feat.copy()

    def _merge_most_redundant_pair(self) -> Tuple[int, int, int, float]:
        """
        Khi đầy K slot, gộp cặp 2 prototype giống nhau nhất theo trọng số (count * quality_score)
        để bảo toàn tối đa độ phủ góc nhìn sạch chất lượng cao.
        """
        n = len(self.prototypes)
        best_i, best_j, best_s = 0, 1, -1.0
        for i in range(n):
            vi = self.prototypes[i].vector
            for j in range(i + 1, n):
                s = AppearanceFeatureExtractor.cosine_similarity(vi, self.prototypes[j].vector)
                if s > best_s:
                    best_s = s
                    best_i, best_j = i, j
        pa, pb = self.prototypes[best_i], self.prototypes[best_j]
        wa = float(max(1, pa.count)) * max(0.2, pa.quality_score)
        wb = float(max(1, pb.count)) * max(0.2, pb.quality_score)
        merged_vec = (pa.vector * wa + pb.vector * wb) / max(1e-6, wa + wb)
        norm = float(np.linalg.norm(merged_vec))
        if norm > 1e-6:
            merged_vec /= norm
        score_a = pa.quality_score * math.log1p(pa.count)
        score_b = pb.quality_score * math.log1p(pb.count)
        keep_anchor = pa.anchor_frame_idx if score_a >= score_b else pb.anchor_frame_idx
        keep_mode = pa.slicing_mode if score_a >= score_b else pb.slicing_mode
        a_f, b_f = pa.anchor_frame_idx, pb.anchor_frame_idx
        self.prototypes[best_i] = _Prototype(
            vector=merged_vec,
            anchor_frame_idx=keep_anchor,
            last_seen_frame=max(pa.last_seen_frame, pb.last_seen_frame),
            last_seen_ts=max(pa.last_seen_ts, pb.last_seen_ts),
            count=pa.count + pb.count,
            slicing_mode=keep_mode,
            quality_score=max(pa.quality_score, pb.quality_score),
        )
        self.prototypes.pop(best_j)
        return a_f, b_f, keep_anchor, best_s

    def _update_prototype_bank(
        self,
        feature: np.ndarray,
        frame_idx: int,
        slicing_mode: str,
        quality_score: float = 0.75,
        other_active_max_sim: float = 0.0,
        inter_margin: float = DEFAULT_PROTO_INTER_MARGIN,
    ) -> Optional[Dict[str, Any]]:
        """
        Quy trình Band-Pass Quality-Weighted Add-Merge-Evict:
          - >= dup_thresh: Merge EMA theo trọng số chất lượng vào prototype gần nhất (0 tốn slot).
          - [min_thresh, dup_thresh): Yêu cầu 2-Frame Consistency -> Add (hoặc Quality-Protected Evict-Merge khi đầy K).
          - < min_thresh: Ngoại lai -> Từ chối nạp.
        """
        now_ts = time.monotonic()
        q = float(max(0.0, min(1.0, quality_score)))
        if not self.prototypes:
            self.prototypes.append(
                _Prototype(
                    vector=feature.copy(),
                    anchor_frame_idx=int(frame_idx),
                    last_seen_frame=int(frame_idx),
                    last_seen_ts=now_ts,
                    count=1,
                    slicing_mode=slicing_mode,
                    quality_score=max(0.25, q),
                )
            )
            self._update_mean_feature(feature, alpha=1.0)
            self.last_feat_frame = frame_idx
            return {
                "type": "PROTO_ADD",
                "f": frame_idx,
                "track_id": self.track_id,
                "anchor_frame": frame_idx,
                "detail": f"#{self.track_id} init proto 1/{self.max_prototypes} (anchor=f{frame_idx}, q={q:.2f})",
            }

        # Nếu prototype khởi tạo ban đầu có chất lượng thấp (do sinh ra sát mép) mà nay có mẫu sạch đầu tiên -> thay thế sạch!
        if len(self.prototypes) == 1 and self.prototypes[0].quality_score < 0.30 and q >= 0.50:
            self.prototypes[0] = _Prototype(
                vector=feature.copy(),
                anchor_frame_idx=int(frame_idx),
                last_seen_frame=int(frame_idx),
                last_seen_ts=now_ts,
                count=1,
                slicing_mode=slicing_mode,
                quality_score=q,
            )
            self._update_mean_feature(feature, alpha=1.0)
            self.last_feat_frame = frame_idx
            self._pending_proto = None
            return {
                "type": "PROTO_ADD",
                "f": frame_idx,
                "track_id": self.track_id,
                "anchor_frame": frame_idx,
                "detail": f"#{self.track_id} nâng cấp proto gốc sạch 1/{self.max_prototypes} (anchor=f{frame_idx}, q={q:.2f})",
            }

        best_k = 0
        s_max = -1.0
        for idx_p, p in enumerate(self.prototypes):
            s = AppearanceFeatureExtractor.cosine_similarity(feature, p.vector)
            if s > s_max:
                s_max = s
                best_k = idx_p

        # Chốt Inter-Track Margin:
        # - Khi track đã có >= 3 góc nhìn: đòi hỏi vượt trội hơn track active khác >= inter_margin.
        # - Khi track còn đói góc nhìn (< 3 prototype) và mẫu sạch cô lập (q >= 0.55): nới lỏng biên
        #   sang -0.02 (vẫn chặn tuyệt đối nếu giống người khác hơn chính mình > 0.02) để không chết cứng ở 1 góc nhìn (WP45.4).
        eff_margin = (
            -0.02
            if (len(self.prototypes) < 3 and q >= 0.55 and s_max >= (self.proto_min_thresh + 0.05))
            else inter_margin
        )
        if other_active_max_sim > 0.0 and s_max < (other_active_max_sim + eff_margin):
            self._pending_proto = None
            return {
                "type": "PROTO_REJECT",
                "f": frame_idx,
                "track_id": self.track_id,
                "detail": f"#{self.track_id} chặn góc nhìn (inter-track margin: self={s_max:.2f} vs other={other_active_max_sim:.2f})",
            }

        # Vùng 1: Trùng góc nhìn -> Merge EMA có trọng số chất lượng
        if s_max >= self.proto_dup_thresh:
            p = self.prototypes[best_k]
            base_w = max(0.06, min(self.ema_alpha, 1.0 / float(p.count + 1)))
            w = base_w * max(0.35, q)
            p.vector = (1.0 - w) * p.vector + w * feature
            norm = float(np.linalg.norm(p.vector))
            if norm > 1e-6:
                p.vector /= norm
            p.count += 1
            p.last_seen_frame = int(frame_idx)
            p.last_seen_ts = now_ts
            p.quality_score = max(p.quality_score, q)
            self._update_mean_feature(feature, alpha=0.12 * max(0.4, q))
            self.last_feat_frame = frame_idx
            self._pending_proto = None
            return None

        # Vùng 3: Ngoại lai đột ngột -> Từ chối nạp
        if s_max < self.proto_min_thresh:
            self._pending_proto = None
            return {
                "type": "PROTO_REJECT",
                "f": frame_idx,
                "track_id": self.track_id,
                "detail": f"#{self.track_id} chặn ngoại lai (s_max={s_max:.2f} < {self.proto_min_thresh:.2f})",
            }

        # Vùng 2: Góc nhìn mới hợp lệ -> Kiểm tra 2-Frame Consistency Gate
        if self._pending_proto is None:
            self._pending_proto = (feature.copy(), int(frame_idx), slicing_mode, q)
            return None

        pend_vec, pend_frame, _, pend_q = self._pending_proto
        s_cons = AppearanceFeatureExtractor.cosine_similarity(feature, pend_vec)
        if s_cons >= self.proto_consist_sim and (frame_idx - pend_frame) <= 18:
            w1, w2 = max(0.2, pend_q), max(0.2, q)
            new_vec = (w1 * pend_vec + w2 * feature) / (w1 + w2)
            norm = float(np.linalg.norm(new_vec))
            if norm > 1e-6:
                new_vec /= norm
            new_q = 0.5 * (pend_q + q)
            self._pending_proto = None
            self.last_feat_frame = frame_idx
            self._update_mean_feature(new_vec, alpha=0.14 * max(0.4, new_q))

            if len(self.prototypes) >= self.max_prototypes:
                # Bảo vệ chất lượng: khi đã đầy K góc nhìn sạch, không để mẫu chất lượng thấp đẩy mất
                min_existing_q = min(p.quality_score for p in self.prototypes)
                if new_q < min(0.55, min_existing_q - 0.15):
                    return None
                a_f, b_f, keep_f, _ = self._merge_most_redundant_pair()
                self.prototypes.append(
                    _Prototype(
                        vector=new_vec,
                        anchor_frame_idx=int(frame_idx),
                        last_seen_frame=int(frame_idx),
                        last_seen_ts=now_ts,
                        count=2,
                        slicing_mode=slicing_mode,
                        quality_score=new_q,
                    )
                )
                return {
                    "type": "PROTO_MERGE",
                    "f": frame_idx,
                    "track_id": self.track_id,
                    "anchor_frame": frame_idx,
                    "detail": (
                        f"#{self.track_id} đầy {self.max_prototypes}/{self.max_prototypes}: "
                        f"gộp f{a_f}+f{b_f}→f{keep_f}, thêm góc mới anchor=f{frame_idx} (s_prev={s_max:.2f}, q={new_q:.2f})"
                    ),
                }

            self.prototypes.append(
                _Prototype(
                    vector=new_vec,
                    anchor_frame_idx=int(frame_idx),
                    last_seen_frame=int(frame_idx),
                    last_seen_ts=now_ts,
                    count=2,
                    slicing_mode=slicing_mode,
                    quality_score=new_q,
                )
            )
            return {
                "type": "PROTO_ADD",
                "f": frame_idx,
                "track_id": self.track_id,
                "anchor_frame": frame_idx,
                "detail": (
                    f"#{self.track_id} thêm góc nhìn {len(self.prototypes)}/{self.max_prototypes} "
                    f"(anchor=f{frame_idx}, s_prev={s_max:.2f}, cons={s_cons:.2f}, q={new_q:.2f})"
                ),
            }

        self._pending_proto = (feature.copy(), int(frame_idx), slicing_mode, q)
        return None

    def update(
        self,
        feature: Optional[np.ndarray],
        bbox: Tuple[int, int, int, int],
        frame_idx: int,
        allow_feature_update: bool = True,
        slicing_mode: Optional[str] = None,
        other_active_max_sim: float = 0.0,
        inter_margin: float = DEFAULT_PROTO_INTER_MARGIN,
        quality_score: float = 0.75,
        is_border_clipped: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Cập nhật quỹ đạo + ngân hàng Prototype đa góc nhìn có kiểm soát chất lượng."""
        proto_event = None
        if (
            feature is not None
            and feature.size > 0
            and float(np.linalg.norm(feature)) > 1e-6
            and (allow_feature_update or self.mean_feature.size == 0)
        ):
            mode_use = slicing_mode or self.slicing_mode
            if self.mean_feature.size == 0:
                self.slicing_mode = mode_use
            proto_event = self._update_prototype_bank(
                feature,
                frame_idx=frame_idx,
                slicing_mode=mode_use,
                quality_score=quality_score,
                other_active_max_sim=other_active_max_sim,
                inter_margin=inter_margin,
            )
        elif not allow_feature_update:
            self._pending_proto = None

        new_center = self._calc_center(bbox)
        dt = max(1, frame_idx - self.last_seen_frame)

        vx = (new_center[0] - self.last_center[0]) / float(dt)
        vy = (new_center[1] - self.last_center[1]) / float(dt)

        if self.hits > 1:
            self.velocity = (0.7 * self.velocity[0] + 0.3 * vx, 0.7 * self.velocity[1] + 0.3 * vy)
        else:
            self.velocity = (vx, vy)

        self.speed = float(np.hypot(self.velocity[0], self.velocity[1]))
        if self.speed > 0.5:
            self.heading_angle = float(np.arctan2(self.velocity[1], self.velocity[0]))

        self.last_bbox = bbox
        self.last_center = new_center
        self.last_aspect_ratio = self._calc_aspect_ratio(bbox)
        self.last_box_size = self._calc_box_size(bbox)
        self.recent_border_clip = bool(is_border_clipped)
        self.center_history.append((new_center, frame_idx))
        self.last_seen_frame = frame_idx
        self.lost_frames = 0
        self.lost_elapsed_sec = 0.0
        self.hits += 1
        self.age = frame_idx - self.first_seen_frame + 1
        return proto_event

    def predict_center(self, target_frame_idx: int, max_extrap_frames: int = 30) -> Tuple[float, float]:
        dt = min(max_extrap_frames, max(0, target_frame_idx - self.last_seen_frame))
        pred_x = self.last_center[0] + self.velocity[0] * dt
        pred_y = self.last_center[1] + self.velocity[1] * dt
        return (pred_x, pred_y)

    def compute_part_similarity_detailed(self, candidate_feature: np.ndarray) -> Tuple[float, float, int]:
        """
        Chấm điểm Re-ID giữa vector ứng viên và ngân hàng Prototype:
        - Deep/Hybrid không gian thống nhất: `0.65 * Top-1 + 0.15 * Top-2 Mean + 0.20 * Mean`
          (bảo toàn khả năng khớp đúng góc xoay đồng thời giảm nhiễu outlier 1 frame).
        - `hsv_legacy`: giữ nguyên công thức `0.80 * Top-1 + 0.20 * Mean` + `Part-Based Top-2/3`
          phục vụ đối chứng Ablation trung thực.
        """
        if candidate_feature is None or candidate_feature.size == 0 or self.mean_feature.size == 0:
            return 0.0, 0.0, -1
        if candidate_feature.size != self.mean_feature.size:
            return 0.0, 0.0, -1

        if self.uses_deep_embedding or candidate_feature.size != 864:
            sim_mean = AppearanceFeatureExtractor.cosine_similarity(candidate_feature, self.mean_feature)
            best_anchor = self.first_seen_frame
            if not self.prototypes:
                return sim_mean, sim_mean, int(best_anchor)
            # Chỉ dùng các prototype sạch (q >= 0.35) nếu track đã có ít nhất 1 góc nhìn sạch;
            # ngăn hoàn toàn prototype cắt viền lúc khởi tạo (q=0.15) cướp ID tại mép cửa!
            clean_protos = [p for p in self.prototypes if p.quality_score >= 0.35]
            pool = clean_protos if clean_protos else self.prototypes
            scored = [
                (AppearanceFeatureExtractor.cosine_similarity(candidate_feature, p.vector), p.anchor_frame_idx)
                for p in pool
            ]
            scored.sort(key=lambda t: t[0], reverse=True)
            top1, best_anchor = scored[0]
            # Không trừ điểm track giàu góc nhìn (10 góc khác tư thế) bằng mean_feature toàn phần;
            # chỉ lấy trung bình củng cố với top2 khi top2 thuộc cùng cụm tư thế (top2 >= top1 - 0.10).
            if len(scored) >= 2 and scored[1][0] >= (top1 - 0.10):
                score = 0.82 * top1 + 0.18 * scored[1][0]
            else:
                score = top1
            return float(score), float(score), int(best_anchor)

        # Legacy 864-D 3D HSV Part-Based scoring
        sim_g_mean, sim_p_mean, _ = AppearanceFeatureExtractor.part_similarity(
            candidate_feature, self.mean_feature
        )
        sim_g_max = sim_g_mean
        sim_p_max = sim_p_mean
        best_anchor = self.first_seen_frame
        if self.prototypes:
            sim_g_max = 0.0
            sim_p_max = 0.0
            for p in self.prototypes:
                sg, sp, _ = AppearanceFeatureExtractor.part_similarity(candidate_feature, p.vector)
                if sg > sim_g_max:
                    sim_g_max = sg
                if sp > sim_p_max:
                    sim_p_max = sp
                    best_anchor = p.anchor_frame_idx
        return (
            0.80 * sim_g_max + 0.20 * sim_g_mean,
            0.80 * sim_p_max + 0.20 * sim_p_mean,
            int(best_anchor),
        )

    def compute_part_similarity(self, candidate_feature: np.ndarray) -> Tuple[float, float]:
        sg, sp, _ = self.compute_part_similarity_detailed(candidate_feature)
        return sg, sp

    def compute_similarity(self, candidate_feature: np.ndarray) -> float:
        sg, _, _ = self.compute_part_similarity_detailed(candidate_feature)
        return sg

    def get_prototype_summary(self, status: str = "active") -> Dict[str, Any]:
        return {
            "status": status,
            "count": len(self.prototypes),
            "hits": self.hits,
            "exited_border": self.exited_border,
            "tentative": self.tentative_reid_active,
            "prototypes": [
                {
                    "idx": i,
                    "anchor_frame": p.anchor_frame_idx,
                    "last_frame": p.last_seen_frame,
                    "count": p.count,
                    "mode": p.slicing_mode,
                    "q": round(float(p.quality_score), 2),
                }
                for i, p in enumerate(self.prototypes)
            ],
        }


class AppearanceMemoryBank:
    """
    Hệ thống Ngân hàng Bộ nhớ Ngoại hình 5 Tầng (WP35–WP39) thời gian thực theo giây.
    """

    def __init__(
        self,
        feature_extractor: Optional[AppearanceFeatureExtractor] = None,
        similarity_thresh: Optional[float] = None,
        partial_sim_thresh: Optional[float] = None,
        max_lost_frames: int = DEFAULT_MAX_LOST_FRAMES,
        max_lost_sec: Optional[float] = DEFAULT_MAX_LOST_SEC,
        locked_lost_sec: Optional[float] = DEFAULT_LOCKED_LOST_SEC,
        max_spatial_distance: float = 450.0,
        max_history: int = DEFAULT_MAX_PROTOTYPES,
        mode: str = "all",
        adaptive_extraction: bool = DEFAULT_ADAPTIVE_EXTRACTION,
        feature_update_interval: Optional[int] = None,
        proximity_thresh: float = DEFAULT_PROXIMITY_THRESH,
        low_conf_thresh: float = DEFAULT_LOW_CONF_THRESH,
        assumed_fps: float = 30.0,
        proto_dup_thresh: Optional[float] = None,
        proto_min_thresh: Optional[float] = None,
        proto_clean_conf: float = DEFAULT_PROTO_CLEAN_CONF,
        proto_inter_margin: float = DEFAULT_PROTO_INTER_MARGIN,
        proto_consist_sim: Optional[float] = None,
        reid_backend: str = DEFAULT_REID_BACKEND,
        reid_arch: Optional[str] = None,
        naive_rgb_black_mask: bool = False,
        border_margin_px: int = DEFAULT_BORDER_MARGIN_PX,
        min_quality_score: float = DEFAULT_MIN_QUALITY_SCORE,
        dormant_grace_sec: float = DEFAULT_DORMANT_GRACE_SEC,
        border_exit_no_prox_sec: float = DEFAULT_BORDER_EXIT_NO_PROX_SEC,
        tentative_min_clean: int = DEFAULT_TENTATIVE_MIN_CLEAN,
        tentative_max_frames: int = DEFAULT_TENTATIVE_MAX_FRAMES,
        ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
    ):
        self.extractor = feature_extractor or AppearanceFeatureExtractor(
            backend=reid_backend,
            reid_arch=reid_arch,
            naive_rgb_black_mask=naive_rgb_black_mask,
        )
        is_deep = bool(self.extractor.uses_deep_embedding)

        self.similarity_thresh = float(
            similarity_thresh
            if similarity_thresh is not None
            else (DEFAULT_DEEP_SIM_THRESH if is_deep else DEFAULT_SIM_THRESH)
        )
        self.partial_sim_thresh = float(
            partial_sim_thresh
            if partial_sim_thresh is not None
            else (DEFAULT_DEEP_PARTIAL_SIM_THRESH if is_deep else DEFAULT_PARTIAL_SIM_THRESH)
        )
        self.max_lost_frames = int(max_lost_frames)
        self.max_lost_sec = None if max_lost_sec is None else max(0.0, float(max_lost_sec))
        self.locked_lost_sec = None if locked_lost_sec is None else max(0.0, float(locked_lost_sec))
        self.max_spatial_distance = float(max_spatial_distance)
        self.max_history = max(1, int(max_history))
        self.mode = mode.lower()

        self.adaptive_extraction = adaptive_extraction
        self.feature_update_interval = max(
            1,
            int(
                feature_update_interval
                if feature_update_interval is not None
                else (DEFAULT_REID_UPDATE_INTERVAL if is_deep else DEFAULT_FEATURE_UPDATE_INTERVAL)
            ),
        )
        self.proximity_thresh = float(proximity_thresh)
        self.low_conf_thresh = float(low_conf_thresh)
        self.assumed_fps = max(1.0, float(assumed_fps))

        self.proto_dup_thresh = float(
            proto_dup_thresh
            if proto_dup_thresh is not None
            else (DEFAULT_DEEP_PROTO_DUP_THRESH if is_deep else DEFAULT_PROTO_DUP_THRESH)
        )
        self.proto_min_thresh = float(
            proto_min_thresh
            if proto_min_thresh is not None
            else (DEFAULT_DEEP_PROTO_MIN_THRESH if is_deep else DEFAULT_PROTO_MIN_THRESH)
        )
        self.proto_clean_conf = max(float(low_conf_thresh), float(proto_clean_conf))
        self.proto_inter_margin = float(proto_inter_margin)
        self.proto_consist_sim = float(
            proto_consist_sim
            if proto_consist_sim is not None
            else (DEFAULT_DEEP_PROTO_CONSIST_SIM if is_deep else DEFAULT_PROTO_CONSIST_SIM)
        )

        # Tham số 5 tầng mới (WP36–WP37)
        self.border_margin_px = max(2, int(border_margin_px))
        self.min_quality_score = float(min_quality_score)
        self.dormant_grace_sec = max(0.0, float(dormant_grace_sec))
        self.border_exit_no_prox_sec = max(0.0, float(border_exit_no_prox_sec))
        self.tentative_min_clean = max(1, int(tentative_min_clean))
        self.tentative_max_frames = max(self.tentative_min_clean, int(tentative_max_frames))
        self.ambiguity_margin = max(0.0, float(ambiguity_margin))

        self.id_remap_table: Dict[int, int] = {}
        self.next_canonical_id: int = 1
        self._next_provisional_id: int = -1

        self.active_tracks: Dict[int, TrackMemory] = {}
        self.dormant_tracks: Dict[int, TrackMemory] = {}
        self.lost_tracks: Dict[int, TrackMemory] = {}

        self.locked_target_id: Optional[int] = None
        self._lock_anchor_protos: List[np.ndarray] = []
        self._lock_post_overlap_watch: int = 0
        self._lock_swap_streak: Dict[int, int] = {}
        self.total_lock_swap_recoveries: int = 0
        self._lock = threading.RLock()

        self.reacquired_events: deque = deque(maxlen=2000)
        self.last_frame_events: List[Dict[str, Any]] = []
        self.last_promoted_ids: List[Tuple[int, int]] = []
        self.last_reid_ms: float = 0.0
        self.total_reacquired_count: int = 0
        self.total_extractions_performed: int = 0
        self.total_extractions_skipped: int = 0
        self.total_remap_changes: int = 0
        self.total_ema_locked_frames: int = 0
        self.ema_locked_this_frame: int = 0
        self.total_border_clip_skips: int = 0
        self.total_dormant_recoveries: int = 0
        self.total_ambiguous_skips: int = 0
        self.total_clone_merges: int = 0

    @staticmethod
    def _find_interacting_detections(
        raw_detections: List[Dict[str, Any]],
        iou_thresh: float = 0.10,
        center_dist_scale: float = 0.60,
    ) -> List[bool]:
        n = len(raw_detections)
        if n <= 1:
            return [False] * n

        interacting = [False] * n
        boxes = [d["bbox"] for d in raw_detections]

        for i in range(n):
            b1 = boxes[i]
            w1 = b1[2] - b1[0]
            h1 = b1[3] - b1[1]
            c1x = (b1[0] + b1[2]) / 2.0
            c1y = (b1[1] + b1[3]) / 2.0
            area1 = max(1, w1 * h1)

            for j in range(i + 1, n):
                b2 = boxes[j]
                w2 = b2[2] - b2[0]
                h2 = b2[3] - b2[1]
                c2x = (b2[0] + b2[2]) / 2.0
                c2y = (b2[1] + b2[3]) / 2.0

                ix1 = max(b1[0], b2[0])
                iy1 = max(b1[1], b2[1])
                ix2 = min(b1[2], b2[2])
                iy2 = min(b1[3], b2[3])
                if ix2 > ix1 and iy2 > iy1:
                    inter_area = (ix2 - ix1) * (iy2 - iy1)
                    area2 = max(1, w2 * h2)
                    iou = inter_area / float(area1 + area2 - inter_area)
                    if iou >= iou_thresh:
                        interacting[i] = True
                        interacting[j] = True
                        continue

                w_avg = (w1 + w2) / 2.0
                h_avg = (h1 + h2) / 2.0
                dx = abs(c1x - c2x)
                dy = abs(c1y - c2y)
                if dx < (center_dist_scale * w_avg) and dy < (0.55 * h_avg):
                    interacting[i] = True
                    interacting[j] = True

        return interacting

    def _max_other_active_sim(
        self,
        self_cid: int,
        feat: np.ndarray,
        slicing_mode: Optional[str] = None,
    ) -> float:
        """
        Tính độ tương đồng lớn nhất của `feat` tới mọi track active KHÁC (chỉ xét canonical ID > 0).
        Với không gian Deep/Hybrid thống nhất, kiểm tra chéo TOÀN BỘ track active bất kể tư thế!
        """
        if feat is None or feat.size == 0 or len(self.active_tracks) <= 1:
            return 0.0
        best = 0.0
        is_unified = self.extractor.uses_deep_embedding or (slicing_mode == "unified")
        for other_id, other_tr in self.active_tracks.items():
            if other_id == self_cid or other_id < 0 or other_tr.mean_feature.size != feat.size:
                continue
            if (not is_unified) and slicing_mode is not None and other_tr.slicing_mode != slicing_mode:
                continue
            s = float(np.dot(feat, other_tr.mean_feature))
            if s > best:
                best = s
        return max(0.0, min(1.0, best))

    def _compute_spatial_limit(self, lost_track: TrackMemory, frame_diag: float = 800.0) -> float:
        """
        Scale-Aware Spatial Gate:
        - Nếu track đã rời mép ảnh (`exited_border`) > `border_exit_no_prox_sec`, mở rộng toàn khung
          vì người có thể bước vào từ bất kỳ hướng nào (so khớp hoàn toàn bằng ngoại hình thuần).
        - Nếu che khuất nội khung: giới hạn theo kích thước người + thời gian mất dấu.
        """
        if lost_track.exited_border and lost_track.lost_elapsed_sec > self.border_exit_no_prox_sec:
            return max(self.max_spatial_distance, frame_diag * 1.5)
        L = max(40.0, lost_track.last_box_size)
        scale_dist = max(120.0, 2.2 * L + 28.0 * lost_track.lost_elapsed_sec)
        return min(self.max_spatial_distance, scale_dist)

    def _is_exiting_border(self, track: TrackMemory, w_img: int, h_img: int) -> bool:
        """Kiểm tra xem track biến mất do đi ra sát mép ảnh hay do che khuất bên trong khung."""
        if track.recent_border_clip:
            return True
        x1, y1, x2, y2 = track.last_bbox
        mx = max(self.border_margin_px + 8, int(round(0.03 * w_img)))
        my = max(self.border_margin_px + 8, int(round(0.03 * h_img)))
        if x1 <= mx or x2 >= (w_img - mx) or y1 <= my:
            return True
        # Kiểm tra quỹ đạo vận tốc dự phóng 4 frame có vượt ra ngoài mép ảnh không
        px = track.last_center[0] + track.velocity[0] * 4.0
        py = track.last_center[1] + track.velocity[1] * 4.0
        if px <= mx or px >= (w_img - mx) or py <= my:
            return True
        return False

    def _refresh_lock_anchors_from_track(self, track: TrackMemory):
        """Khởi tạo/bổ sung Lock-Anchor Gallery từ các prototype sạch nhất của mục tiêu khóa (WP46.3)."""
        sorted_p = sorted(track.prototypes, key=lambda p: (p.quality_score, p.count), reverse=True)
        for p in sorted_p:
            if p.vector.size == 0:
                continue
            if len(self._lock_anchor_protos) >= 6:
                break
            dup = any(
                float(np.dot(p.vector, a)) >= 0.88
                for a in self._lock_anchor_protos
                if a.size == p.vector.size
            )
            if not dup:
                self._lock_anchor_protos.append(p.vector.copy())
        if not self._lock_anchor_protos and track.mean_feature.size > 0:
            self._lock_anchor_protos.append(track.mean_feature.copy())

    def _lock_anchor_sim(self, feat: Optional[np.ndarray]) -> float:
        if feat is None or feat.size == 0 or not self._lock_anchor_protos:
            return 0.0
        best = 0.0
        for anc in self._lock_anchor_protos:
            if anc.size == feat.size:
                s = float(np.dot(feat, anc))
                if s > best:
                    best = s
        return max(0.0, min(1.0, best))

    def lock_target(self, target_id: int) -> bool:
        with self._lock:
            canonical_id = self.id_remap_table.get(target_id, target_id)
            if canonical_id <= 0:
                return False
            for pool_name, pool in (
                ("Active", self.active_tracks),
                ("Dormant", self.dormant_tracks),
                ("Lost", self.lost_tracks),
            ):
                if canonical_id in pool:
                    # Hủy cờ lock cũ nếu chuyển mục tiêu
                    if self.locked_target_id is not None and self.locked_target_id != canonical_id:
                        for p_old in (self.active_tracks, self.dormant_tracks, self.lost_tracks):
                            if self.locked_target_id in p_old:
                                p_old[self.locked_target_id].is_locked = False
                    self.locked_target_id = canonical_id
                    tr = pool[canonical_id]
                    tr.is_locked = True
                    tr.tentative_reid_active = False
                    self._lock_anchor_protos.clear()
                    self._lock_swap_streak.clear()
                    self._lock_post_overlap_watch = 0
                    self._refresh_lock_anchors_from_track(tr)
                    print(f"[*] [MemoryBank] ĐÃ KHÓA MỤC TIÊU ({pool_name}): ID #{canonical_id} (anchors={len(self._lock_anchor_protos)})")
                    return True
            print(f"[!] [MemoryBank] Không tìm thấy ID #{target_id} để khóa mục tiêu.")
            return False

    def unlock_target(self) -> None:
        with self._lock:
            if self.locked_target_id is not None:
                for pool in (self.active_tracks, self.dormant_tracks, self.lost_tracks):
                    if self.locked_target_id in pool:
                        pool[self.locked_target_id].is_locked = False
                print(f"[*] [MemoryBank] Đã hủy khóa mục tiêu ID #{self.locked_target_id}")
                self.locked_target_id = None
                self._lock_anchor_protos.clear()
                self._lock_swap_streak.clear()
                self._lock_post_overlap_watch = 0

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        raw_detections: List[Dict[str, Any]],
        dt: Optional[float] = None,
        precomputed_feats: Optional[Dict[Tuple[int, int, int, int], np.ndarray]] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            return self._process_frame_locked(
                frame, frame_idx, raw_detections, dt=dt, precomputed_feats=precomputed_feats
            )

    def _promote_provisional_to_canonical(
        self,
        prov_cid: int,
        frame_idx: int,
        raw_id: Optional[int],
        frame_events: List[Dict[str, Any]],
        det_result: Optional[Dict[str, Any]],
        current_frame_canonical_ids: set,
    ) -> int:
        """Thăng cấp một Provisional Hidden ID (< 0) thành canonical ID dương thật khi đã xác nhận độc lập (WP45.1)."""
        if prov_cid >= 0:
            return prov_cid
        tr = self.active_tracks.pop(prov_cid, None)
        if tr is None:
            return prov_cid
        real_cid = self.next_canonical_id
        self.next_canonical_id += 1
        tr.track_id = real_cid
        tr.tentative_reid_active = False
        tr.tentative_clean_feats.clear()
        self.active_tracks[real_cid] = tr
        current_frame_canonical_ids.discard(prov_cid)
        current_frame_canonical_ids.add(real_cid)
        for r_k, c_v in list(self.id_remap_table.items()):
            if c_v == prov_cid:
                self.id_remap_table[r_k] = real_cid
        if raw_id is not None:
            self.id_remap_table[raw_id] = real_cid
        self.last_promoted_ids.append((int(prov_cid), int(real_cid)))
        if det_result is not None:
            det_result["canonical_id"] = real_cid
            det_result["track_id"] = real_cid
        frame_events.append(
            {
                "type": "NEW_ID",
                "f": frame_idx,
                "raw_id": raw_id,
                "track_id": real_cid,
                "anchor_frame": tr.first_seen_frame,
                "detail": f"Xác nhận #{real_cid} từ tạm {prov_cid} (raw#{raw_id}, anchor=f{tr.first_seen_frame}, protos={len(tr.prototypes)})",
            }
        )
        return real_cid

    @staticmethod
    def _compute_ambiguity_margin(
        passing: List[Tuple[float, float, int, int, float, float]],
        all_scores: List[Tuple[float, float, int, float]],
    ) -> Tuple[float, Optional[int], float]:
        """
        Tính biên chênh lệch nhất–nhì mà TUYỆT ĐỐI không tự so với chính `best_lid`
        (vá triệt để bug `#58 vs #58`, WP45.2).
        """
        best_comp, _, best_lid, *_ = passing[0]
        other_candidates: List[Tuple[float, int]] = [
            (comp, lid) for (comp, _eff, lid, _anc, _dst, _rt) in passing if lid != best_lid
        ]
        if not other_candidates:
            other_candidates = [
                (comp, lid)
                for (comp, eff_s, lid, rt) in all_scores
                if lid != best_lid and eff_s >= (rt - 0.04)
            ]
        if not other_candidates:
            return 1.0, None, 0.0
        other_candidates.sort(key=lambda x: x[0], reverse=True)
        second_score, second_lid = other_candidates[0]
        return float(best_comp - second_score), int(second_lid), float(second_score)

    def _deduplicate_lost_pool(self, frame_idx: int, frame_events: List[Dict[str, Any]]) -> int:
        """
        Gộp các bản sao (clone) của CÙNG 1 người trong `lost_tracks` để triệt tiêu vòng xoáy `REID_AMBIGUOUS`.
        Bất biến an toàn: TUYỆT ĐỐI KHÔNG gộp 2 ID từng cùng xuất hiện trong cùng 1 frame (`coexisted_ids`),
        bảo vệ nguyên vẹn 2 người thật mặc đồng phục giống hệt nhau (WP45.2).
        """
        if len(self.lost_tracks) < 2:
            return 0
        clone_thresh = 0.85 if self.extractor.uses_deep_embedding else 0.90
        merged_count = 0
        changed = True
        while changed and len(self.lost_tracks) >= 2:
            changed = False
            ids = sorted(self.lost_tracks.keys())
            for i in range(len(ids)):
                id_a = ids[i]
                tr_a = self.lost_tracks.get(id_a)
                if tr_a is None or not tr_a.prototypes:
                    continue
                for j in range(i + 1, len(ids)):
                    id_b = ids[j]
                    tr_b = self.lost_tracks.get(id_b)
                    if tr_b is None or not tr_b.prototypes:
                        continue
                    # Nếu 2 track từng cùng hiện diện đồng thời trong 1 frame -> 2 người khác nhau, CẤM gộp!
                    if (id_b in tr_a.coexisted_ids) or (id_a in tr_b.coexisted_ids):
                        continue
                    if (not self.extractor.uses_deep_embedding) and tr_a.slicing_mode != tr_b.slicing_mode:
                        continue
                    max_p_sim = -1.0
                    for pa in tr_a.prototypes:
                        for pb in tr_b.prototypes:
                            if pa.vector.size == pb.vector.size and pa.vector.size > 0:
                                s = float(np.dot(pa.vector, pb.vector))
                                if s > max_p_sim:
                                    max_p_sim = s
                    mean_sim = (
                        float(np.dot(tr_a.mean_feature, tr_b.mean_feature))
                        if (tr_a.mean_feature.size > 0 and tr_a.mean_feature.size == tr_b.mean_feature.size)
                        else max_p_sim
                    )
                    if max_p_sim >= clone_thresh and mean_sim >= (clone_thresh - 0.06):
                        if tr_b.is_locked and not tr_a.is_locked:
                            keep_id, drop_id = id_b, id_a
                        else:
                            keep_id, drop_id = id_a, id_b
                        keep_tr = self.lost_tracks[keep_id]
                        drop_tr = self.lost_tracks.pop(drop_id)
                        for pb in drop_tr.prototypes:
                            if len(keep_tr.prototypes) < keep_tr.max_prototypes:
                                dup = any(
                                    float(np.dot(pb.vector, pa.vector)) >= keep_tr.proto_dup_thresh
                                    for pa in keep_tr.prototypes
                                    if pa.vector.size == pb.vector.size
                                )
                                if not dup:
                                    keep_tr.prototypes.append(pb)
                        keep_tr.coexisted_ids.update(drop_tr.coexisted_ids)
                        keep_tr.coexisted_ids.discard(keep_id)
                        keep_tr.coexisted_ids.discard(drop_id)
                        if drop_tr.last_seen_frame > keep_tr.last_seen_frame:
                            keep_tr.last_seen_frame = drop_tr.last_seen_frame
                            keep_tr.last_bbox = drop_tr.last_bbox
                            keep_tr.last_center = drop_tr.last_center
                            keep_tr.last_box_size = drop_tr.last_box_size
                            keep_tr.last_aspect_ratio = drop_tr.last_aspect_ratio
                            keep_tr.exited_border = drop_tr.exited_border
                        keep_tr.lost_elapsed_sec = min(keep_tr.lost_elapsed_sec, drop_tr.lost_elapsed_sec)
                        keep_tr.lost_frames = min(keep_tr.lost_frames, drop_tr.lost_frames)
                        keep_tr.hits += drop_tr.hits
                        for r_k, c_v in list(self.id_remap_table.items()):
                            if c_v == drop_id:
                                self.id_remap_table[r_k] = keep_id
                        for pool in (self.active_tracks, self.dormant_tracks, self.lost_tracks):
                            for oth in pool.values():
                                if drop_id in oth.coexisted_ids:
                                    oth.coexisted_ids.discard(drop_id)
                                    if oth.track_id != keep_id:
                                        oth.coexisted_ids.add(keep_id)
                        self.total_clone_merges += 1
                        merged_count += 1
                        frame_events.append(
                            {
                                "type": "CLONE_MERGED",
                                "f": frame_idx,
                                "track_id": keep_id,
                                "dropped_id": drop_id,
                                "sim": round(max_p_sim, 3),
                                "detail": f"Gộp bản sao #{drop_id}→#{keep_id} trong lost_tracks (max_sim={max_p_sim:.2f}, mean={mean_sim:.2f})",
                            }
                        )
                        changed = True
                        break
                if changed:
                    break
        return merged_count

    def _pop_waiting_track(self, cid: int) -> Tuple[Optional[TrackMemory], bool]:
        """Lấy track từ `lost_tracks` (ưu tiên) hoặc `dormant_tracks` (WP45.3)."""
        tr = self.lost_tracks.pop(cid, None)
        if tr is not None:
            return tr, False
        tr = self.dormant_tracks.pop(cid, None)
        if tr is not None:
            return tr, True
        return None, False

    def _score_against_lost_pool(
        self,
        cand_feat_getter,
        bbox: Tuple[int, int, int, int],
        center: Tuple[float, float],
        conf: float,
        is_interacting: bool,
        cid: int,
        had_prior: bool,
        frame_idx: int,
        max_extrap: int,
        frame_diag: float,
        current_frame_canonical_ids: set,
        include_dormant: bool = False,
    ) -> Tuple[List[Tuple[float, float, int, int, float, float]], List[Tuple[float, float, int, float]]]:
        """
        Chấm điểm một ứng viên (hoặc vector tracklet tentative) với `lost_tracks` (và tùy chọn `dormant_tracks`).
        Trả về:
          - `passing`: danh sách `(composite, eff_sim, lost_id, best_anchor, dist, req_thresh)` đạt ngưỡng
          - `all_scores`: danh sách `(composite, eff_sim, lost_id, req_thresh)` của mọi ứng viên hợp lệ về không gian.
        """
        passing: List[Tuple[float, float, int, int, float, float]] = []
        all_scores: List[Tuple[float, float, int, float]] = []
        cand_ar = TrackMemory._calc_aspect_ratio(bbox)
        pool_items: List[Tuple[int, TrackMemory]] = list(self.lost_tracks.items())
        if include_dormant and self.dormant_tracks:
            for did, dtr in self.dormant_tracks.items():
                if did > 0 and did not in self.lost_tracks:
                    pool_items.append((did, dtr))
        prior_lost_alive = bool(
            had_prior and (cid in self.lost_tracks or (include_dormant and cid in self.dormant_tracks))
        )

        for lost_id, lost_track in pool_items:
            if lost_id < 0:
                continue
            if self.mode == "locked_only" and self.locked_target_id is not None:
                if lost_id != self.locked_target_id:
                    continue
            if lost_id in current_frame_canonical_ids:
                continue

            feat_aligned = cand_feat_getter(lost_track.slicing_mode)
            if feat_aligned is None or feat_aligned.size == 0:
                continue

            sim_global, sim_top2, best_anchor = lost_track.compute_part_similarity_detailed(feat_aligned)

            pred_c = lost_track.predict_center(frame_idx, max_extrap_frames=max_extrap)
            dist = min(
                float(np.hypot(center[0] - lost_track.last_center[0], center[1] - lost_track.last_center[1])),
                float(np.hypot(center[0] - pred_c[0], center[1] - pred_c[1])),
            )
            max_dist = self._compute_spatial_limit(lost_track, frame_diag=frame_diag)
            if dist > max_dist:
                continue

            # Phân tách dứt khoát Border-Exit (> 1.5s) vs. In-Frame Occlusion (WP37.2)
            is_border_exit_long = bool(
                lost_track.exited_border and lost_track.lost_elapsed_sec > self.border_exit_no_prox_sec
            )
            near_radius = max(90.0, 1.0 * lost_track.last_box_size)
            ar_changed = (
                abs(cand_ar - lost_track.last_aspect_ratio) / max(0.5, lost_track.last_aspect_ratio)
                > 0.25
            )
            is_near = (not is_border_exit_long) and (dist <= near_radius)
            is_partial_context = is_near and (
                is_interacting
                or ar_changed
                or conf < 0.55
                or lost_track.lost_elapsed_sec <= 3.0
            )

            if self.extractor.uses_deep_embedding:
                eff_sim = sim_global
                if is_border_exit_long:
                    req_thresh = self.similarity_thresh
                elif cid == lost_id:
                    req_thresh = max(self.partial_sim_thresh, self.similarity_thresh - 0.06)
                elif is_partial_context:
                    if dist <= near_radius * 0.70:
                        req_thresh = self.partial_sim_thresh
                    else:
                        alpha_d = min(1.0, (dist - near_radius * 0.70) / max(1.0, max_dist - near_radius * 0.70))
                        req_thresh = self.partial_sim_thresh + alpha_d * (
                            self.similarity_thresh - self.partial_sim_thresh
                        )
                else:
                    req_thresh = self.similarity_thresh
            else:
                if is_border_exit_long:
                    eff_sim = sim_global
                    req_thresh = self.similarity_thresh
                elif cid == lost_id:
                    eff_sim = max(sim_global, 0.92 * sim_top2)
                    req_thresh = max(self.partial_sim_thresh, self.similarity_thresh - 0.10)
                elif is_partial_context:
                    eff_sim = 0.40 * sim_global + 0.60 * sim_top2
                    if dist <= near_radius * 0.70:
                        req_thresh = self.partial_sim_thresh
                    else:
                        alpha_d = min(1.0, (dist - near_radius * 0.70) / max(1.0, max_dist - near_radius * 0.70))
                        req_thresh = self.partial_sim_thresh + alpha_d * (
                            self.similarity_thresh - self.partial_sim_thresh
                        )
                else:
                    eff_sim = max(sim_global, 0.85 * sim_top2)
                    req_thresh = self.similarity_thresh

            if prior_lost_alive and lost_id != cid:
                req_thresh = min(0.92, req_thresh + 0.12)

            # Tắt hoàn toàn spatial proximity bonus cho track rời mép > 1.5s!
            prox_bonus = (
                0.0
                if is_border_exit_long
                else 0.04 * max(0.0, 1.0 - dist / max(1.0, max_dist))
            )
            same_id_bonus = 0.05 if (had_prior and cid == lost_id and not is_border_exit_long) else 0.0
            composite = eff_sim + prox_bonus + same_id_bonus
            all_scores.append((composite, eff_sim, lost_id, req_thresh))

            if eff_sim >= req_thresh:
                passing.append((composite, eff_sim, lost_id, best_anchor, dist, req_thresh))

        passing.sort(key=lambda t: t[0], reverse=True)
        all_scores.sort(key=lambda t: t[0], reverse=True)
        return passing, all_scores

    def _run_hungarian(
        self,
        candidate_pairs: List[Tuple[float, float, int, int, int, float, float]],
    ) -> List[Tuple[float, float, int, int, int, float, float]]:
        matched_records: List[Tuple[float, float, int, int, int, float, float]] = []
        if not candidate_pairs:
            return matched_records
        cand_ids_u = sorted({p[2] for p in candidate_pairs})
        lost_ids_u = sorted({p[3] for p in candidate_pairs})
        pair_lookup: Dict[Tuple[int, int], Tuple[float, float, int, int, int, float, float]] = {}
        for p in candidate_pairs:
            key = (p[2], p[3])
            if key not in pair_lookup or p[0] > pair_lookup[key][0]:
                pair_lookup[key] = p
        try:
            from scipy.optimize import linear_sum_assignment

            cost = np.full((len(cand_ids_u), len(lost_ids_u)), 1e6, dtype=np.float64)
            for r_i, ip in enumerate(cand_ids_u):
                for c_i, lid in enumerate(lost_ids_u):
                    rec = pair_lookup.get((ip, lid))
                    if rec is not None:
                        cost[r_i, c_i] = -float(rec[0])
            row_ind, col_ind = linear_sum_assignment(cost)
            for r_i, c_i in zip(row_ind, col_ind):
                if cost[r_i, c_i] < 1e5:
                    matched_records.append(pair_lookup[(cand_ids_u[r_i], lost_ids_u[c_i])])
        except Exception:
            candidate_pairs.sort(key=lambda x: x[0], reverse=True)
            used_c, used_l = set(), set()
            for rec in candidate_pairs:
                if rec[2] in used_c or rec[3] in used_l:
                    continue
                used_c.add(rec[2])
                used_l.add(rec[3])
                matched_records.append(rec)
        return matched_records

    def _process_frame_locked(
        self,
        frame: np.ndarray,
        frame_idx: int,
        raw_detections: List[Dict[str, Any]],
        dt: Optional[float] = None,
        precomputed_feats: Optional[Dict[Tuple[int, int, int, int], np.ndarray]] = None,
    ) -> List[Dict[str, Any]]:
        t_reid_start = time.perf_counter()
        step_dt = float(dt) if (dt is not None and dt > 0.0) else (1.0 / self.assumed_fps)
        h_img, w_img = frame.shape[:2]
        frame_diag = float(math.hypot(w_img, h_img))
        n_dets = len(raw_detections)
        results: List[Optional[Dict[str, Any]]] = [None] * n_dets
        current_frame_canonical_ids = set()
        frame_events: List[Dict[str, Any]] = []
        self.last_promoted_ids = []
        self.ema_locked_this_frame = 0

        interacting = self._find_interacting_detections(raw_detections)

        # Chặn tuyệt đối 2 raw_id cùng ánh xạ về 1 canonical_id trong cùng 1 frame
        active_winner_idx: Dict[int, int] = {}
        for i, det in enumerate(raw_detections):
            cid = self.id_remap_table.get(det["raw_id"], det["raw_id"])
            if cid not in self.active_tracks:
                continue
            if cid not in active_winner_idx:
                active_winner_idx[cid] = i
            else:
                tr = self.active_tracks[cid]
                prev_i = active_winner_idx[cid]
                b_prev, b_cur = raw_detections[prev_i]["bbox"], det["bbox"]
                d_prev = float(
                    np.hypot(
                        (b_prev[0] + b_prev[2]) / 2.0 - tr.last_center[0],
                        (b_prev[1] + b_prev[3]) / 2.0 - tr.last_center[1],
                    )
                )
                d_cur = float(
                    np.hypot(
                        (b_cur[0] + b_cur[2]) / 2.0 - tr.last_center[0],
                        (b_cur[1] + b_cur[3]) / 2.0 - tr.last_center[1],
                    )
                )
                if (d_cur < d_prev - 1e-3) or (
                    abs(d_cur - d_prev) <= 1e-3
                    and float(det["conf"]) > float(raw_detections[prev_i]["conf"])
                ):
                    active_winner_idx[cid] = i

        # Tiền tính chất lượng crop + quyết định danh sách cần trích xuất để gom 1 lượt `extract_batch` GPU!
        det_meta: List[Dict[str, Any]] = []
        batch_req_indices: List[int] = []
        batch_req_bboxes: List[Tuple[int, int, int, int]] = []
        batch_req_modes: List[Optional[str]] = []
        batch_req_masks: List[Optional[np.ndarray]] = []
        all_frame_bboxes: List[Tuple[int, int, int, int]] = [d["bbox"] for d in raw_detections]

        for i, det in enumerate(raw_detections):
            raw_id = det["raw_id"]
            bbox = det["bbox"]
            conf = float(det["conf"])
            det_mask = det.get("mask")
            mask_vis_ratio = det.get("mask_vis_ratio")
            canonical_id = self.id_remap_table.get(raw_id, raw_id)
            center = ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
            cand_mode = self.extractor.infer_slicing_mode(bbox)
            is_active_win = (canonical_id in self.active_tracks) and (active_winner_idx.get(canonical_id) == i)
            prev_size = self.active_tracks[canonical_id].last_box_size if is_active_win else 0.0

            q_score, is_border_clipped, q_reason = compute_crop_quality(
                frame,
                bbox,
                conf=conf,
                is_interacting=interacting[i],
                min_conf=self.proto_clean_conf,
                border_margin_px=self.border_margin_px,
                prev_box_size=prev_size,
            )
            # Nếu YOLO26n-seg báo tỷ lệ pixel thân người < 22% diện tích hộp -> che khuất nặng, bảo vệ Prototype Bank
            if mask_vis_ratio is not None and mask_vis_ratio < 0.22:
                q_score = min(q_score, 0.30)
                q_reason = "mask_occluded"
            is_clean_for_proto = (
                (not interacting[i])
                and (not is_border_clipped)
                and (conf >= self.proto_clean_conf)
                and (q_score >= self.min_quality_score)
            )

            need_extract = False
            extract_mode = cand_mode
            ema_locked_now = False

            if is_active_win:
                track = self.active_tracks[canonical_id]
                ema_locked_now = (not is_clean_for_proto) and (track.mean_feature.size > 0)
                if track.tentative_reid_active and is_clean_for_proto and (len(self.lost_tracks) > 0 or len(self.dormant_tracks) > 0):
                    need_extract = True
                elif ema_locked_now:
                    need_extract = False
                elif not self.adaptive_extraction:
                    need_extract = True
                elif canonical_id == self.locked_target_id:
                    need_extract = (frame_idx - track.last_feat_frame) >= max(
                        1, self.feature_update_interval // 2
                    )
                elif track.hits < 3 or track._pending_proto is not None:
                    need_extract = True
                elif (frame_idx % self.feature_update_interval == 0) and (
                    (frame_idx - track.last_feat_frame) >= max(1, self.feature_update_interval - 1)
                ):
                    # Đồng bộ pha batching (WP41): gom nhiều track ổn định vào cùng 1 lượt CUDA Graph
                    need_extract = True
                elif (frame_idx - track.last_feat_frame) >= (self.feature_update_interval * 2):
                    need_extract = True
                if not self.extractor.uses_deep_embedding:
                    extract_mode = track.slicing_mode if track.hits >= 3 else cand_mode
                else:
                    extract_mode = "unified"
            else:
                # Ứng viên mới / dormant / lost:
                # Nếu đang bị cắt viền & đã có lost_tracks (sẽ đẩy sang Tentative chờ frame sạch)
                # và không có dormant_tracks cần so khớp -> bỏ qua GPU forward vô ích trên crop cắt nửa người!
                if is_border_clipped and len(self.lost_tracks) > 0 and len(self.dormant_tracks) == 0:
                    need_extract = False
                else:
                    need_extract = True

            pre_vec = None
            # Khi có Instance Mask thật từ YOLO26n-seg và track cần trích xuất (`need_extract`),
            # ưu tiên trích đặc trưng SPReID conv5 Mask Pooling sạch thay vì dùng lại vector không mask từ BoT-SORT
            if (
                precomputed_feats
                and (det_mask is None or not need_extract)
                and (self.extractor.uses_deep_embedding or extract_mode == "unified")
            ):
                pre_vec = precomputed_feats.get(bbox)
                if pre_vec is None:
                    for k_box, k_vec in precomputed_feats.items():
                        if (
                            abs(k_box[0] - bbox[0]) <= 2
                            and abs(k_box[1] - bbox[1]) <= 2
                            and abs(k_box[2] - bbox[2]) <= 2
                            and abs(k_box[3] - bbox[3]) <= 2
                        ):
                            pre_vec = k_vec
                            break

            if need_extract and pre_vec is None:
                batch_req_indices.append(i)
                batch_req_bboxes.append(bbox)
                batch_req_modes.append(extract_mode)
                batch_req_masks.append(det_mask)

            det_meta.append(
                {
                    "raw_id": raw_id,
                    "bbox": bbox,
                    "conf": conf,
                    "canonical_id": canonical_id,
                    "center": center,
                    "cand_mode": cand_mode,
                    "extract_mode": extract_mode,
                    "is_active_win": is_active_win,
                    "q_score": q_score,
                    "is_border_clipped": is_border_clipped,
                    "q_reason": q_reason,
                    "is_clean": is_clean_for_proto,
                    "ema_locked_now": ema_locked_now,
                    "need_extract": need_extract or (pre_vec is not None),
                    "feat": pre_vec,
                    "mask": det_mask,
                }
            )

        # 1 lượt batch forward duy nhất trên GPU cho toàn bộ detection cần trích xuất (kèm instance_masks / neighbor mask)!
        if batch_req_bboxes:
            has_masks = any(m_item is not None for m_item in batch_req_masks)
            try:
                batch_feats = self.extractor.extract_batch(
                    frame,
                    batch_req_bboxes,
                    mode_overrides=batch_req_modes,
                    masks=batch_req_masks if has_masks else None,
                    all_frame_bboxes=all_frame_bboxes,
                )
            except TypeError:
                batch_feats = self.extractor.extract_batch(
                    frame, batch_req_bboxes, mode_overrides=batch_req_modes
                )
            for idx_det, vec in zip(batch_req_indices, batch_feats):
                det_meta[idx_det]["feat"] = vec
            self.total_extractions_performed += len(batch_req_bboxes)
        self.total_extractions_skipped += max(0, n_dets - len(batch_req_bboxes))

        # Bước 1: Cập nhật các track đang Active + xử lý Tentative Tracklet Confirmation (WP37.3)
        candidates: List[Dict[str, Any]] = []
        reid_indices: List[int] = []
        tentative_ready_indices: List[Tuple[int, int]] = []  # (det_idx, provisional_cid)

        for i, m in enumerate(det_meta):
            raw_id = m["raw_id"]
            bbox = m["bbox"]
            conf = m["conf"]
            canonical_id = m["canonical_id"]
            center = m["center"]
            feat = m["feat"]

            if m["is_active_win"]:
                track = self.active_tracks[canonical_id]
                if m["ema_locked_now"]:
                    self.total_ema_locked_frames += 1
                    self.ema_locked_this_frame += 1
                    if interacting[i] and not track.was_ema_locked:
                        frame_events.append(
                            {
                                "type": "EMA_LOCKED",
                                "f": frame_idx,
                                "track_id": canonical_id,
                                "detail": f"#{canonical_id} bắt đầu khóa cập nhật góc nhìn (đang chồng lấn, conf={conf:.2f})",
                            }
                        )
                    elif m["is_border_clipped"] and not track.recent_border_clip:
                        self.total_border_clip_skips += 1
                        frame_events.append(
                            {
                                "type": "BORDER_CLIP_SKIP",
                                "f": frame_idx,
                                "track_id": canonical_id,
                                "detail": f"#{canonical_id} bỏ qua cập nhật góc nhìn (cắt mép khung hình)",
                            }
                        )
                track.was_ema_locked = bool(m["ema_locked_now"] and interacting[i])

                other_sim = (
                    self._max_other_active_sim(canonical_id, feat, slicing_mode=m["extract_mode"])
                    if (feat is not None and m["is_clean"])
                    else 0.0
                )
                p_ev = track.update(
                    feat,
                    bbox,
                    frame_idx,
                    allow_feature_update=m["is_clean"],
                    slicing_mode=m["extract_mode"],
                    other_active_max_sim=other_sim,
                    inter_margin=self.proto_inter_margin,
                    quality_score=m["q_score"],
                    is_border_clipped=m["is_border_clipped"],
                )
                if p_ev is not None:
                    frame_events.append(p_ev)

                # Tích lũy frame sạch cho tracklet đang chờ Tentative Tracklet Confirmation (WP37.3 + WP45.1)
                if track.tentative_reid_active:
                    has_clean_proto = any(p.quality_score >= 0.35 for p in track.prototypes) or (
                        len(track.tentative_clean_feats) > 0
                    )
                    if track.is_locked or (len(self.lost_tracks) == 0 and len(self.dormant_tracks) == 0):
                        track.tentative_reid_active = False
                        track.tentative_clean_feats.clear()
                        if canonical_id < 0 and has_clean_proto:
                            canonical_id = self._promote_provisional_to_canonical(
                                canonical_id, frame_idx, raw_id, frame_events, None, current_frame_canonical_ids
                            )
                    else:
                        track.tentative_age_frames += 1
                        if m["is_clean"] and feat is not None and feat.size > 0:
                            track.tentative_clean_feats.append((feat.copy(), m["q_score"]))
                        if len(track.tentative_clean_feats) >= self.tentative_min_clean and (
                            len(self.lost_tracks) > 0 or any(d > 0 for d in self.dormant_tracks)
                        ):
                            tentative_ready_indices.append((i, canonical_id))
                        elif track.tentative_age_frames >= max(36, self.tentative_max_frames * 4):
                            track.tentative_reid_active = False
                            track.tentative_clean_feats.clear()
                            if canonical_id < 0 and has_clean_proto:
                                canonical_id = self._promote_provisional_to_canonical(
                                    canonical_id, frame_idx, raw_id, frame_events, None, current_frame_canonical_ids
                                )

                current_frame_canonical_ids.add(canonical_id)
                # Cập nhật Lock-Anchor Gallery CHỈ từ frame cô lập cực sạch, KHÔNG sau giao cắt
                # và PHẢI tương đồng cao (>= 0.65) với anchor hiện có (chống nhiễm độc sau swap, WP46.3)
                if (
                    canonical_id == self.locked_target_id
                    and self._lock_post_overlap_watch == 0
                    and m["is_clean"]
                    and m["q_score"] >= 0.70
                    and feat is not None
                    and feat.size > 0
                ):
                    if len(self._lock_anchor_protos) < 6:
                        anc_sim = self._lock_anchor_sim(feat) if self._lock_anchor_protos else 1.0
                        if anc_sim >= 0.65 and anc_sim < 0.88:
                            self._lock_anchor_protos.append(feat.copy())

                cand_out = {
                    "raw_id": raw_id,
                    "canonical_id": canonical_id,
                    "track_id": canonical_id,
                    "bbox": bbox,
                    "conf": conf,
                    "feat": feat,
                    "center": center,
                    "reacquired": False,
                    "sim": 0.0,
                    "feat_extracted": m["need_extract"],
                    "mask": m["mask"],
                }
                candidates.append(cand_out)
                results[i] = cand_out
            else:
                is_dup_active_cid = canonical_id in self.active_tracks
                cand = {
                    "idx": i,
                    "raw_id": raw_id,
                    "canonical_id": -1 if is_dup_active_cid else canonical_id,
                    "had_prior_remap": (False if is_dup_active_cid else (raw_id in self.id_remap_table)),
                    "bbox": bbox,
                    "conf": conf,
                    "feat": feat,
                    "feat_by_mode": {m["cand_mode"]: feat} if feat is not None else {},
                    "slicing_mode": m["cand_mode"],
                    "is_clean": m["is_clean"],
                    "q_score": m["q_score"],
                    "is_border_clipped": m["is_border_clipped"],
                    "is_interacting": interacting[i],
                    "center": center,
                    "reacquired": False,
                    "sim": 0.0,
                    "feat_extracted": True,
                    "mask": m["mask"],
                }
                candidates.append(cand)
                reid_indices.append(i)

        # Bước 1.2: Target-Lock Active Swap Guard (WP46.3) — phát hiện đảo ID thầm lặng của tracker khi 2 người giao cắt
        if (
            self.locked_target_id is not None
            and self.locked_target_id in current_frame_canonical_ids
            and self._lock_anchor_protos
        ):
            locked_det_idx = next(
                (idx for idx, r in enumerate(results) if r is not None and r["track_id"] == self.locked_target_id),
                None,
            )
            if locked_det_idx is not None:
                locked_is_inter = bool(interacting[locked_det_idx])
                if locked_is_inter:
                    self._lock_post_overlap_watch = 6
                elif self._lock_post_overlap_watch > 0:
                    self._lock_post_overlap_watch -= 1

                need_swap_check = locked_is_inter or self._lock_post_overlap_watch > 0 or (frame_idx % 10 == 0)
                if need_swap_check:
                    l_res = results[locked_det_idx]
                    l_box = l_res["bbox"]
                    l_size = TrackMemory._calc_box_size(l_box)
                    l_c = l_res["center"]
                    # Gom các active track lân cận cần kiểm tra ngoại hình
                    check_indices = [locked_det_idx]
                    for o_idx, o_res in enumerate(results):
                        if o_idx == locked_det_idx or o_res is None or o_res["track_id"] <= 0:
                            continue
                        dist_o = float(np.hypot(o_res["center"][0] - l_c[0], o_res["center"][1] - l_c[1]))
                        if dist_o <= max(180.0, 2.8 * l_size):
                            check_indices.append(o_idx)

                    if len(check_indices) >= 2:
                        miss_idx = [ci for ci in check_indices if results[ci].get("feat") is None]
                        if miss_idx:
                            miss_boxes = [results[ci]["bbox"] for ci in miss_idx]
                            miss_feats = self.extractor.extract_batch(frame, miss_boxes)
                            for ci, fv in zip(miss_idx, miss_feats):
                                results[ci]["feat"] = fv

                        sim_locked = self._lock_anchor_sim(results[locked_det_idx].get("feat"))
                        best_o_idx = None
                        best_o_sim = 0.0
                        for ci in check_indices[1:]:
                            so = self._lock_anchor_sim(results[ci].get("feat"))
                            if so > best_o_sim:
                                best_o_sim = so
                                best_o_idx = ci

                        low_gate = max(0.52, self.similarity_thresh - 0.06)
                        high_gate = max(0.62, self.similarity_thresh + 0.02)
                        if (
                            best_o_idx is not None
                            and sim_locked < low_gate
                            and best_o_sim >= high_gate
                            and (best_o_sim - sim_locked) >= 0.12
                        ):
                            o_cid = int(results[best_o_idx]["track_id"])
                            streak = self._lock_swap_streak.get(o_cid, 0) + 1
                            self._lock_swap_streak = {o_cid: streak}
                            if streak >= 2 or (best_o_sim - sim_locked) >= 0.22:
                                # Xác nhận đảo ID thầm lặng -> hoán đổi lại ánh xạ raw_id <-> canonical_id!
                                locked_cid = self.locked_target_id
                                l_raw = int(results[locked_det_idx]["raw_id"])
                                o_raw = int(results[best_o_idx]["raw_id"])
                                self.id_remap_table[o_raw] = locked_cid
                                self.id_remap_table[l_raw] = o_cid
                                tr_l = self.active_tracks.get(locked_cid)
                                tr_o = self.active_tracks.get(o_cid)
                                if tr_l is not None and tr_o is not None:
                                    # Cập nhật vị trí đúng lại cho cả 2 track
                                    tr_l.last_bbox = results[best_o_idx]["bbox"]
                                    tr_l.last_center = results[best_o_idx]["center"]
                                    tr_o.last_bbox = results[locked_det_idx]["bbox"]
                                    tr_o.last_center = results[locked_det_idx]["center"]
                                results[best_o_idx]["canonical_id"] = locked_cid
                                results[best_o_idx]["track_id"] = locked_cid
                                results[best_o_idx]["reacquired"] = True
                                results[best_o_idx]["sim"] = float(best_o_sim)
                                results[locked_det_idx]["canonical_id"] = o_cid
                                results[locked_det_idx]["track_id"] = o_cid
                                self._lock_swap_streak.clear()
                                self.total_lock_swap_recoveries += 1
                                frame_events.append(
                                    {
                                        "type": "LOCK_SWAP_RECOVERED",
                                        "f": frame_idx,
                                        "track_id": locked_cid,
                                        "other_id": o_cid,
                                        "sim": round(float(best_o_sim), 3),
                                        "detail": (
                                            f"Phát hiện đảo khóa #{locked_cid}↔#{o_cid} "
                                            f"(sim_locked={sim_locked:.2f} vs sim_other={best_o_sim:.2f}) -> kéo khóa về đúng chủ!"
                                        ),
                                    }
                                )
                        else:
                            self._lock_swap_streak.clear()

        # Bước 1.5: Phục hồi im lặng từ `dormant_tracks` (<= 0.35s) để diệt churn `REID_OK` 1–3 frame (WP37.1)
        if reid_indices and self.dormant_tracks:
            remaining_reid: List[int] = []
            for idx_pos in reid_indices:
                cand = candidates[idx_pos]
                cid = cand["canonical_id"]
                bbox = cand["bbox"]
                center = cand["center"]
                matched_did: Optional[int] = None

                # Ưu tiên 1: cùng raw_id đang nằm trong dormant_tracks
                if cid in self.dormant_tracks and cid not in current_frame_canonical_ids:
                    dtr = self.dormant_tracks[cid]
                    iou_d = _bbox_iou(bbox, dtr.last_bbox)
                    dist_d = float(np.hypot(center[0] - dtr.last_center[0], center[1] - dtr.last_center[1]))
                    if iou_d >= 0.25 or dist_d <= max(70.0, 0.85 * dtr.last_box_size):
                        matched_did = cid

                # Ưu tiên 2: raw_id mới nhưng IoU cao + ngoại hình tương thích với track vừa chớp mất <= 0.35s
                if matched_did is None:
                    best_d_score = -1.0
                    for did, dtr in self.dormant_tracks.items():
                        if did in current_frame_canonical_ids:
                            continue
                        iou_d = _bbox_iou(bbox, dtr.last_bbox)
                        dist_d = float(
                            np.hypot(center[0] - dtr.last_center[0], center[1] - dtr.last_center[1])
                        )
                        if iou_d < 0.35 and dist_d > max(55.0, 0.55 * dtr.last_box_size):
                            continue
                        f_use = cand["feat_by_mode"].get(dtr.slicing_mode)
                        if f_use is None and cand["feat"] is not None:
                            if self.extractor.uses_deep_embedding:
                                f_use = cand["feat"]
                            else:
                                f_use = self.extractor.extract(frame, bbox, mode_override=dtr.slicing_mode)
                                cand["feat_by_mode"][dtr.slicing_mode] = f_use
                        sim_d = dtr.compute_similarity(f_use) if f_use is not None else 0.0
                        min_dormant_sim = max(0.32, self.similarity_thresh - 0.20)
                        if sim_d >= min_dormant_sim:
                            sc = iou_d + 0.5 * sim_d
                            if sc > best_d_score:
                                best_d_score = sc
                                matched_did = did

                if matched_did is not None:
                    dtr = self.dormant_tracks.pop(matched_did)
                    f_upd = cand["feat_by_mode"].get(dtr.slicing_mode, cand["feat"])
                    other_sim = (
                        self._max_other_active_sim(matched_did, f_upd, slicing_mode=dtr.slicing_mode)
                        if (cand["is_clean"] and f_upd is not None)
                        else 0.0
                    )
                    p_ev = dtr.update(
                        f_upd,
                        bbox,
                        frame_idx,
                        allow_feature_update=cand["is_clean"],
                        slicing_mode=dtr.slicing_mode,
                        other_active_max_sim=other_sim,
                        inter_margin=self.proto_inter_margin,
                        quality_score=cand["q_score"],
                        is_border_clipped=cand["is_border_clipped"],
                    )
                    if p_ev is not None:
                        frame_events.append(p_ev)
                    self.active_tracks[matched_did] = dtr
                    self.id_remap_table[cand["raw_id"]] = matched_did
                    current_frame_canonical_ids.add(matched_did)
                    self.total_dormant_recoveries += 1
                    cand["canonical_id"] = matched_did
                    cand["track_id"] = matched_did
                    cand["reacquired"] = False
                    results[idx_pos] = cand
                else:
                    remaining_reid.append(idx_pos)
            reid_indices = remaining_reid

        # Bước 2A: Chốt Re-ID cho các Tentative Tracklet đã tích lũy đủ >= 3 frame sạch (WP37.3 + WP45.1/45.2)
        if len(self.lost_tracks) >= 2:
            self._deduplicate_lost_pool(frame_idx, frame_events)
        max_extrap = max(15, int(round(1.5 / max(step_dt, 1e-3))))
        if tentative_ready_indices and (self.lost_tracks or any(d > 0 for d in self.dormant_tracks)):
            tent_pairs: List[Tuple[float, float, int, int, int, float, float]] = []
            tent_lookup: Dict[int, Tuple[int, np.ndarray, float]] = {}

            for det_idx, prov_cid in tentative_ready_indices:
                prov_tr = self.active_tracks.get(prov_cid)
                if prov_tr is None or not prov_tr.tentative_clean_feats:
                    continue
                w_sum = 0.0
                acc = np.zeros_like(prov_tr.tentative_clean_feats[0][0], dtype=np.float32)
                for fv, fq in prov_tr.tentative_clean_feats:
                    w = max(0.2, float(fq))
                    acc += w * fv
                    w_sum += w
                norm = float(np.linalg.norm(acc))
                if norm <= 1e-6:
                    continue
                q_vec = acc / norm
                avg_q = w_sum / float(len(prov_tr.tentative_clean_feats))
                tent_lookup[det_idx] = (prov_cid, q_vec, avg_q)

                def _t_feat_getter(req_mode: str, _v=q_vec, _bbox=prov_tr.last_bbox):
                    if self.extractor.uses_deep_embedding or req_mode == prov_tr.slicing_mode:
                        return _v
                    return self.extractor.extract(frame, _bbox, mode_override=req_mode)

                passing, all_scores = self._score_against_lost_pool(
                    _t_feat_getter,
                    bbox=prov_tr.last_bbox,
                    center=prov_tr.last_center,
                    conf=float(raw_detections[det_idx]["conf"]),
                    is_interacting=interacting[det_idx],
                    cid=-1,
                    had_prior=False,
                    frame_idx=frame_idx,
                    max_extrap=max_extrap,
                    frame_diag=frame_diag,
                    current_frame_canonical_ids=current_frame_canonical_ids,
                    include_dormant=True,
                )

                if not passing:
                    if len(prov_tr.tentative_clean_feats) >= self.tentative_max_frames:
                        prov_tr.tentative_reid_active = False
                        prov_tr.tentative_clean_feats.clear()
                        if prov_cid < 0:
                            self._promote_provisional_to_canonical(
                                prov_cid,
                                frame_idx,
                                raw_detections[det_idx]["raw_id"],
                                frame_events,
                                results[det_idx],
                                current_frame_canonical_ids,
                            )
                    continue

                # Kiểm tra Competitive Ambiguity Margin (nhất–nhì, loại trừ chính best_lid — WP45.2)
                best_rec = passing[0]
                margin, second_lid, second_score = self._compute_ambiguity_margin(passing, all_scores)
                if second_lid is not None and margin < self.ambiguity_margin:
                    self.total_ambiguous_skips += 1
                    if not prov_tr.tentative_ambiguous_logged:
                        prov_tr.tentative_ambiguous_logged = True
                        frame_events.append(
                            {
                                "type": "REID_AMBIGUOUS",
                                "f": frame_idx,
                                "track_id": prov_cid,
                                "detail": (
                                    f"Tạm giữ #{prov_cid} do mơ hồ ứng viên "
                                    f"(#{best_rec[2]}={best_rec[0]:.2f} vs #{second_lid}={second_score:.2f}, margin={margin:.2f}<{self.ambiguity_margin:.2f})"
                                ),
                            }
                        )
                    if len(prov_tr.tentative_clean_feats) >= self.tentative_max_frames:
                        prov_tr.tentative_reid_active = False
                        prov_tr.tentative_clean_feats.clear()
                        if prov_cid < 0:
                            self._promote_provisional_to_canonical(
                                prov_cid,
                                frame_idx,
                                raw_detections[det_idx]["raw_id"],
                                frame_events,
                                results[det_idx],
                                current_frame_canonical_ids,
                            )
                    continue

                for comp, eff_s, lid, anc, dst, rt in passing:
                    tent_pairs.append((comp, eff_s, det_idx, lid, anc, dst, rt))

            matched_tent = self._run_hungarian(tent_pairs)
            for _, eff_sim, det_idx, lost_id, best_anchor, dist_px, req_t in matched_tent:
                prov_cid, q_vec, avg_q = tent_lookup[det_idx]
                reacq, _was_dorm = self._pop_waiting_track(lost_id)
                prov_tr = self.active_tracks.pop(prov_cid, None)
                if reacq is None or prov_tr is None:
                    if prov_tr is not None:
                        self.active_tracks[prov_cid] = prov_tr
                    if reacq is not None:
                        if _was_dorm:
                            self.dormant_tracks[lost_id] = reacq
                        else:
                            self.lost_tracks[lost_id] = reacq
                    continue
                current_frame_canonical_ids.discard(prov_cid)
                raw_id = raw_detections[det_idx]["raw_id"]
                reacq.exited_border = False
                reacq.tentative_reid_active = False
                reacq.tentative_clean_feats.clear()
                other_sim = self._max_other_active_sim(lost_id, q_vec, slicing_mode=reacq.slicing_mode)
                p_ev = reacq.update(
                    q_vec,
                    prov_tr.last_bbox,
                    frame_idx,
                    allow_feature_update=True,
                    slicing_mode=reacq.slicing_mode,
                    other_active_max_sim=other_sim,
                    inter_margin=self.proto_inter_margin,
                    quality_score=avg_q,
                    is_border_clipped=False,
                )
                if p_ev is not None:
                    frame_events.append(p_ev)

                self.active_tracks[lost_id] = reacq
                self.id_remap_table[raw_id] = lost_id
                self.last_promoted_ids.append((int(prov_cid), int(lost_id)))
                for r_k, c_v in list(self.id_remap_table.items()):
                    if c_v == prov_cid:
                        self.id_remap_table[r_k] = lost_id
                if prov_cid > 0 and prov_cid == self.next_canonical_id - 1 and prov_cid > lost_id:
                    self.next_canonical_id -= 1

                current_frame_canonical_ids.add(lost_id)
                self.total_reacquired_count += 1
                self.reacquired_events.append(
                    {
                        "frame": frame_idx,
                        "raw_id": raw_id,
                        "canonical_id": lost_id,
                        "sim": round(float(eff_sim), 4),
                        "matched_proto_frame": best_anchor,
                    }
                )
                frame_events.append(
                    {
                        "type": "REID_OK",
                        "f": frame_idx,
                        "raw_id": raw_id,
                        "track_id": lost_id,
                        "sim": round(float(eff_sim), 3),
                        "dist": round(dist_px, 1),
                        "matched_proto_frame": best_anchor,
                        "detail": (
                            f"raw#{raw_id}→#{lost_id} chốt sau {len(prov_tr.tentative_clean_feats)}f sạch "
                            f"(proto=f{best_anchor}, sim={eff_sim:.2f}>={req_t:.2f}, dist={dist_px:.0f}px)"
                        ),
                    }
                )
                if results[det_idx] is not None:
                    results[det_idx]["canonical_id"] = lost_id
                    results[det_idx]["track_id"] = lost_id
                    results[det_idx]["reacquired"] = True
                    results[det_idx]["sim"] = float(eff_sim)
                    results[det_idx]["matched_proto_frame"] = best_anchor

        # Bước 2B: Khớp Re-ID tức thì cho trường hợp tái xuất hiện sạch nội khung (gồm cả `dormant_tracks`, WP45.3);
        # mọi trường hợp cắt viền / vào từ mép ảnh khi có `exited_border` sẽ đi qua Tentative Confirmation!
        defer_to_tentative: set = set()
        has_positive_dormant = any(d > 0 for d in self.dormant_tracks)
        if reid_indices and (self.lost_tracks or has_positive_dormant):
            candidate_pairs: List[Tuple[float, float, int, int, int, float, float]] = []
            has_border_exited_lost = any(
                tr.exited_border
                for lid, tr in list(self.lost_tracks.items()) + list(self.dormant_tracks.items())
                if lid > 0 and lid not in current_frame_canonical_ids
            )

            for idx_pos in reid_indices:
                cand = candidates[idx_pos]
                if cand["is_border_clipped"]:
                    cid_p = cand["canonical_id"]
                    if cand["had_prior_remap"] and cid_p in self.lost_tracks and cid_p not in current_frame_canonical_ids:
                        ltr_p = self.lost_tracks[cid_p]
                        dist_p = float(
                            np.hypot(
                                cand["center"][0] - ltr_p.last_center[0],
                                cand["center"][1] - ltr_p.last_center[1],
                            )
                        )
                        if dist_p <= max(50.0, 0.50 * ltr_p.last_box_size) or _bbox_iou(cand["bbox"], ltr_p.last_bbox) >= 0.30:
                            reacq_p = self.lost_tracks.pop(cid_p)
                            reacq_p.update(
                                None,
                                cand["bbox"],
                                frame_idx,
                                allow_feature_update=False,
                                is_border_clipped=True,
                            )
                            self.active_tracks[cid_p] = reacq_p
                            current_frame_canonical_ids.add(cid_p)
                            cand["canonical_id"] = cid_p
                            cand["track_id"] = cid_p
                            results[idx_pos] = cand
                            continue
                    defer_to_tentative.add(idx_pos)
                    continue
                if not cand["is_clean"] and has_border_exited_lost:
                    defer_to_tentative.add(idx_pos)
                    continue

                def _cand_feat_getter(req_mode: str, _c=cand):
                    fa = _c["feat_by_mode"].get(req_mode)
                    if fa is None:
                        if self.extractor.uses_deep_embedding:
                            fa = _c["feat"]
                        else:
                            fa = self.extractor.extract(frame, _c["bbox"], mode_override=req_mode)
                            _c["feat_by_mode"][req_mode] = fa
                    return fa

                passing, all_scores = self._score_against_lost_pool(
                    _cand_feat_getter,
                    bbox=cand["bbox"],
                    center=cand["center"],
                    conf=cand["conf"],
                    is_interacting=cand["is_interacting"],
                    cid=cand["canonical_id"],
                    had_prior=cand["had_prior_remap"],
                    frame_idx=frame_idx,
                    max_extrap=max_extrap,
                    frame_diag=frame_diag,
                    current_frame_canonical_ids=current_frame_canonical_ids,
                    include_dormant=True,
                )

                if not passing:
                    # Nếu mẫu sạch ở giữa khung nhưng hoàn toàn khác biệt (max_eff_sim < thresh - 0.12)
                    # -> xác nhận người mới ngay, tránh đẩy mọi người mới vào TENTATIVE_WAIT suốt 60s!
                    max_eff_sim = max((eff_s for (_c, eff_s, _l, _rt) in all_scores), default=0.0)
                    if has_border_exited_lost and max_eff_sim >= (self.similarity_thresh - 0.12):
                        defer_to_tentative.add(idx_pos)
                    continue

                best_rec = passing[0]
                best_lid = best_rec[2]
                best_tr = self.lost_tracks.get(best_lid) or self.dormant_tracks.get(best_lid)
                margin, second_lid, _ = self._compute_ambiguity_margin(passing, all_scores)

                if (best_tr is not None and best_tr.exited_border and self.tentative_min_clean > 1) or (
                    second_lid is not None and margin < self.ambiguity_margin
                ):
                    defer_to_tentative.add(idx_pos)
                    continue

                for comp, eff_s, lid, anc, dst, rt in passing:
                    candidate_pairs.append((comp, eff_s, idx_pos, lid, anc, dst, rt))

            matched_records = self._run_hungarian(candidate_pairs)
            matched_lost_ids = {rec[3] for rec in matched_records}
            for _, eff_sim, idx_pos, lost_id, best_anchor, dist_px, req_t in matched_records:
                cand = candidates[idx_pos]
                raw_id = cand["raw_id"]
                prev_mapped = self.id_remap_table.get(raw_id)
                bbox = cand["bbox"]

                reacquired_track, was_dormant = self._pop_waiting_track(lost_id)
                if reacquired_track is None:
                    continue
                reacquired_track.exited_border = False
                reacquired_track.tentative_reid_active = False
                feat_for_update = cand["feat_by_mode"].get(reacquired_track.slicing_mode, cand["feat"])
                other_sim = (
                    self._max_other_active_sim(lost_id, feat_for_update, slicing_mode=reacquired_track.slicing_mode)
                    if (cand["is_clean"] and feat_for_update is not None)
                    else 0.0
                )
                p_ev = reacquired_track.update(
                    feat_for_update,
                    bbox,
                    frame_idx,
                    allow_feature_update=cand["is_clean"],
                    slicing_mode=reacquired_track.slicing_mode,
                    other_active_max_sim=other_sim,
                    inter_margin=self.proto_inter_margin,
                    quality_score=cand["q_score"],
                    is_border_clipped=cand["is_border_clipped"],
                )
                if p_ev is not None:
                    frame_events.append(p_ev)

                self.active_tracks[lost_id] = reacquired_track
                self.id_remap_table[raw_id] = lost_id
                current_frame_canonical_ids.add(lost_id)

                # Khử track song sinh ngắn hạn nằm đè đúng cùng vị trí trong lost_tracks
                twin_limit = max(45.0, 0.55 * reacquired_track.last_box_size)
                for other_lid in list(self.lost_tracks.keys()):
                    if other_lid in matched_lost_ids:
                        continue
                    otr = self.lost_tracks[other_lid]
                    if otr.is_locked or otr.hits > 5:
                        continue
                    d_twin = float(
                        np.hypot(
                            reacquired_track.last_center[0] - otr.last_center[0],
                            reacquired_track.last_center[1] - otr.last_center[1],
                        )
                    )
                    if (
                        d_twin <= twin_limit
                        and feat_for_update is not None
                        and otr.compute_similarity(feat_for_update) >= 0.72
                    ):
                        del self.lost_tracks[other_lid]

                self.total_reacquired_count += 1
                self.reacquired_events.append(
                    {
                        "frame": frame_idx,
                        "raw_id": raw_id,
                        "canonical_id": lost_id,
                        "sim": round(float(eff_sim), 4),
                        "matched_proto_frame": best_anchor,
                    }
                )

                if prev_mapped is not None and prev_mapped != lost_id:
                    self.total_remap_changes += 1
                    frame_events.append(
                        {
                            "type": "REMAP_CHANGE",
                            "f": frame_idx,
                            "raw_id": raw_id,
                            "old_id": prev_mapped,
                            "track_id": lost_id,
                            "sim": round(float(eff_sim), 3),
                            "dist": round(dist_px, 1),
                            "matched_proto_frame": best_anchor,
                            "detail": (
                                f"raw#{raw_id} đổi #{prev_mapped}→#{lost_id} "
                                f"(sim={eff_sim:.2f}>={req_t:.2f}, dist={dist_px:.0f}px, proto=f{best_anchor})"
                            ),
                        }
                    )
                else:
                    frame_events.append(
                        {
                            "type": "REID_OK",
                            "f": frame_idx,
                            "raw_id": raw_id,
                            "track_id": lost_id,
                            "sim": round(float(eff_sim), 3),
                            "dist": round(dist_px, 1),
                            "matched_proto_frame": best_anchor,
                            "detail": (
                                f"raw#{raw_id}→#{lost_id} khớp proto f{best_anchor} "
                                f"(sim={eff_sim:.2f}>={req_t:.2f}, dist={dist_px:.0f}px)"
                            ),
                        }
                    )

                cand["canonical_id"] = lost_id
                cand["track_id"] = lost_id
                cand["reacquired"] = True
                cand["sim"] = float(eff_sim)
                cand["matched_proto_frame"] = best_anchor
                results[idx_pos] = cand

        # Tạo track mới (hoặc Provisional Hidden ID < 0 cho Tentative — KHÔNG tăng `next_canonical_id`!, WP45.1)
        for idx_pos in reid_indices:
            if results[idx_pos] is not None:
                continue
            cand = candidates[idx_pos]
            raw_id = cand["raw_id"]
            bbox = cand["bbox"]
            feat = cand["feat"]

            has_waiting_pool = (len(self.lost_tracks) > 0) or any(d > 0 for d in self.dormant_tracks)
            want_tentative = ((idx_pos in defer_to_tentative) and has_waiting_pool) or (
                len(self.lost_tracks) == 0
                and any(d > 0 for d in self.dormant_tracks)
                and (cand["is_border_clipped"] or not cand["is_clean"])
            )
            use_provisional = bool(want_tentative and has_waiting_pool)

            if use_provisional:
                assigned_id = self._next_provisional_id
                self._next_provisional_id -= 1
                self.id_remap_table[raw_id] = assigned_id
            elif (
                raw_id in self.id_remap_table
                and self.id_remap_table[raw_id] > 0
                and self.id_remap_table[raw_id] not in self.active_tracks
                and self.id_remap_table[raw_id] not in self.dormant_tracks
                and self.id_remap_table[raw_id] not in self.lost_tracks
            ):
                assigned_id = self.id_remap_table[raw_id]
            else:
                assigned_id = self.next_canonical_id
                self.next_canonical_id += 1
                self.id_remap_table[raw_id] = assigned_id

            init_q = cand["q_score"] if cand["is_clean"] else 0.15
            new_track = TrackMemory(
                track_id=assigned_id,
                initial_feature=feat if feat is not None else np.array([], dtype=np.float32),
                initial_bbox=bbox,
                frame_idx=frame_idx,
                max_history=self.max_history,
                slicing_mode=cand["slicing_mode"],
                proto_dup_thresh=self.proto_dup_thresh,
                proto_min_thresh=self.proto_min_thresh,
                proto_consist_sim=self.proto_consist_sim,
                initial_quality=init_q,
                uses_deep_embedding=self.extractor.uses_deep_embedding,
            )
            new_track.recent_border_clip = bool(cand["is_border_clipped"])

            if use_provisional:
                new_track.tentative_reid_active = True
                new_track.was_tentative = True
                new_track.tentative_raw_id = raw_id
                if cand["is_clean"] and feat is not None and feat.size > 0:
                    new_track.tentative_clean_feats.append((feat.copy(), cand["q_score"]))
                frame_events.append(
                    {
                        "type": "TENTATIVE_WAIT",
                        "f": frame_idx,
                        "raw_id": raw_id,
                        "track_id": assigned_id,
                        "detail": (
                            f"Tạm giữ {assigned_id} (raw#{raw_id}) chờ {self.tentative_min_clean}f sạch "
                            f"trước khi đối khớp {len(self.lost_tracks) + sum(1 for d in self.dormant_tracks if d > 0)} track lost/dormant"
                        ),
                    }
                )
            else:
                frame_events.append(
                    {
                        "type": "NEW_ID",
                        "f": frame_idx,
                        "raw_id": raw_id,
                        "track_id": assigned_id,
                        "anchor_frame": frame_idx,
                        "detail": f"Tạo #{assigned_id} (raw#{raw_id}, anchor=f{frame_idx}, mode={cand['slicing_mode']})",
                    }
                )

            self.active_tracks[assigned_id] = new_track
            current_frame_canonical_ids.add(assigned_id)
            cand["canonical_id"] = assigned_id
            cand["track_id"] = assigned_id
            results[idx_pos] = cand

        # Ghi nhận quan hệ đồng hiện diện (co-existence) giữa các canonical ID > 0 đang active cùng khung (WP45.2)
        confirmed_active = [cid for cid in current_frame_canonical_ids if cid > 0 and cid in self.active_tracks]
        if len(confirmed_active) >= 2:
            for i_c in range(len(confirmed_active)):
                ca = confirmed_active[i_c]
                ta = self.active_tracks[ca]
                for j_c in range(i_c + 1, len(confirmed_active)):
                    cb = confirmed_active[j_c]
                    ta.coexisted_ids.add(cb)
                    self.active_tracks[cb].coexisted_ids.add(ca)

        # Bước 3: Active -> Dormant (nếu dormant_grace_sec > 0) hoặc Lost ngay
        newly_moved_ids = set()
        for aid in list(self.active_tracks.keys()):
            if aid not in current_frame_canonical_ids:
                track = self.active_tracks.pop(aid)
                track.lost_frames += 1
                track.lost_elapsed_sec += step_dt
                track.exited_border = self._is_exiting_border(track, w_img, h_img)
                if self.dormant_grace_sec > 0.0:
                    self.dormant_tracks[aid] = track
                elif aid > 0:
                    self.lost_tracks[aid] = track
                else:
                    for rid in [r for r, c in self.id_remap_table.items() if c == aid]:
                        del self.id_remap_table[rid]
                    continue
                newly_moved_ids.add(aid)

        # Bước 3.5: Luân chuyển Dormant quá hạn grace (`> 0.35s`) sang `lost_tracks` (hoặc loại bỏ rác provisional/1-2 hit)
        moved_to_lost = False
        for did in list(self.dormant_tracks.keys()):
            if did in newly_moved_ids:
                continue
            dtr = self.dormant_tracks[did]
            dtr.lost_frames += 1
            dtr.lost_elapsed_sec += step_dt
            if dtr.lost_elapsed_sec > self.dormant_grace_sec + 1e-6:
                self.dormant_tracks.pop(did, None)
                has_clean_proto = any(p.quality_score >= 0.35 for p in dtr.prototypes)
                is_transient_tentative_glitch = (did < 0 or dtr.was_tentative) and (
                    (dtr.tentative_reid_active and len(dtr.tentative_clean_feats) < self.tentative_min_clean)
                    or dtr.hits <= 3
                    or not has_clean_proto
                )
                if (not dtr.is_locked) and (is_transient_tentative_glitch or (dtr.tentative_reid_active and not has_clean_proto)):
                    for rid in [r for r, c in self.id_remap_table.items() if c == did]:
                        del self.id_remap_table[rid]
                    if did > 0 and did == self.next_canonical_id - 1 and did > 1:
                        self.next_canonical_id -= 1
                    continue
                target_lid = did
                if did < 0:
                    target_lid = self.next_canonical_id
                    self.next_canonical_id += 1
                    dtr.track_id = target_lid
                    for rid in [r for r, c in self.id_remap_table.items() if c == did]:
                        self.id_remap_table[rid] = target_lid
                    frame_events.append(
                        {
                            "type": "NEW_ID",
                            "f": frame_idx,
                            "raw_id": dtr.tentative_raw_id,
                            "track_id": target_lid,
                            "anchor_frame": dtr.first_seen_frame,
                            "detail": f"Chốt #{target_lid} từ tạm {did} trước khi vào lost ({dtr.hits} hits)",
                        }
                    )
                dtr.tentative_reid_active = False
                dtr.tentative_clean_feats.clear()
                self.lost_tracks[target_lid] = dtr
                newly_moved_ids.add(target_lid)
                moved_to_lost = True

        # Khử bản sao (clone) ngay khi có track mới vào `lost_tracks` (WP45.2)
        if moved_to_lost and len(self.lost_tracks) >= 2:
            self._deduplicate_lost_pool(frame_idx, frame_events)

        # Bước 4: Cập nhật đồng hồ mất dấu trong `lost_tracks` và giải phóng track hết hạn
        for lid in list(self.lost_tracks.keys()):
            if lid not in current_frame_canonical_ids:
                if lid not in newly_moved_ids:
                    self.lost_tracks[lid].lost_frames += 1
                    self.lost_tracks[lid].lost_elapsed_sec += step_dt

                tr = self.lost_tracks[lid]
                expired = False
                if self.max_lost_sec is not None:
                    max_sec = (
                        self.locked_lost_sec
                        if (tr.is_locked and self.locked_lost_sec is not None)
                        else self.max_lost_sec
                    )
                    if tr.lost_elapsed_sec > max_sec + 1e-6:
                        expired = True
                else:
                    max_allowed = self.max_lost_frames * 3 if tr.is_locked else self.max_lost_frames
                    if tr.lost_frames > max_allowed:
                        expired = True

                if expired:
                    frame_events.append(
                        {
                            "type": "LOST_EXPIRED",
                            "f": frame_idx,
                            "track_id": lid,
                            "detail": (
                                f"Giải phóng #{lid} sau {tr.lost_elapsed_sec:.1f}s "
                                f"({len(tr.prototypes)} góc nhìn, exit_border={tr.exited_border})"
                            ),
                        }
                    )
                    del self.lost_tracks[lid]
                    for rid in [r for r, c in self.id_remap_table.items() if c == lid]:
                        del self.id_remap_table[rid]

        self.last_reid_ms = (time.perf_counter() - t_reid_start) * 1000.0
        self.last_frame_events = frame_events
        return [r for r in results if r is not None]

    def get_prototype_bank_snapshot(self, max_tracks: int = 20) -> Dict[str, Any]:
        with self._lock:
            snap: Dict[str, Any] = {}
            for tid, tr in sorted(self.active_tracks.items()):
                snap[str(tid)] = tr.get_prototype_summary("active")
            for tid, tr in sorted(self.dormant_tracks.items(), key=lambda kv: kv[1].lost_elapsed_sec):
                if len(snap) >= max_tracks:
                    break
                snap[str(tid)] = tr.get_prototype_summary("dormant")
            for tid, tr in sorted(self.lost_tracks.items(), key=lambda kv: kv[1].lost_elapsed_sec):
                if len(snap) >= max_tracks:
                    break
                snap[str(tid)] = tr.get_prototype_summary("lost")
            return snap

    def reset(self):
        with self._lock:
            self.next_canonical_id = 1
            self._next_provisional_id = -1
            self.id_remap_table.clear()
            self.active_tracks.clear()
            self.dormant_tracks.clear()
            self.lost_tracks.clear()
            self.reacquired_events.clear()
            self.last_frame_events.clear()
            self.last_promoted_ids.clear()
            self.last_reid_ms = 0.0
            self.total_reacquired_count = 0
            self.total_extractions_performed = 0
            self.total_extractions_skipped = 0
            self.total_remap_changes = 0
            self.total_ema_locked_frames = 0
            self.ema_locked_this_frame = 0
            self.total_border_clip_skips = 0
            self.total_dormant_recoveries = 0
            self.total_ambiguous_skips = 0
            self.total_clone_merges = 0
            self.total_lock_swap_recoveries = 0
            self.locked_target_id = None
            self._lock_anchor_protos.clear()
            self._lock_swap_streak.clear()
            self._lock_post_overlap_watch = 0

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            total_ops = self.total_extractions_performed + self.total_extractions_skipped
            skip_pct = (self.total_extractions_skipped / total_ops * 100.0) if total_ops > 0 else 0.0
            total_protos = (
                sum(len(t.prototypes) for t in self.active_tracks.values())
                + sum(len(t.prototypes) for t in self.dormant_tracks.values())
                + sum(len(t.prototypes) for t in self.lost_tracks.values())
            )
            return {
                "reid_backend": self.extractor.backend_info,
                "total_reacquired": self.total_reacquired_count,
                "total_remap_changes": self.total_remap_changes,
                "total_dormant_recoveries": self.total_dormant_recoveries,
                "total_border_clip_skips": self.total_border_clip_skips,
                "total_ambiguous_skips": self.total_ambiguous_skips,
                "total_clone_merges": self.total_clone_merges,
                "total_lock_swap_recoveries": self.total_lock_swap_recoveries,
                "active_tracks_count": sum(1 for k in self.active_tracks if k > 0),
                "dormant_tracks_count": len(self.dormant_tracks),
                "lost_tracks_count": len(self.lost_tracks),
                "total_prototypes": total_protos,
                "unique_canonical_ids": max(0, self.next_canonical_id - 1),
                "extractions_performed": self.total_extractions_performed,
                "extractions_skipped": self.total_extractions_skipped,
                "extractions_skipped_percent": skip_pct,
                "events": list(self.reacquired_events),
            }
