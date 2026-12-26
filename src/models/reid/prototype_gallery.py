"""
Tầng Model — Ngân hàng K Prototype Đa Góc Nhìn Có Trọng Số Chất Lượng (`TrackMemory` & `_Prototype`,
LookOut! Sayed et al. ACM TOG 2022 + Quality-Weighted `Add–Merge–Evict` + Vectorized BLAS Scoring).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from src.config import (
    DEFAULT_DEEP_PROTO_CONSIST_SIM,
    DEFAULT_DEEP_PROTO_DUP_THRESH,
    DEFAULT_DEEP_PROTO_MIN_THRESH,
    DEFAULT_MAX_PROTOTYPES,
    DEFAULT_PROTO_INTER_MARGIN,
)
from src.models.geometry import bbox_aspect_ratio, bbox_center, bbox_side_length
from src.models.reid.features import AppearanceFeatureExtractor


@dataclass
class _Prototype:
    """Một góc nhìn đại diện (Prototype) gắn trực tiếp `anchor_frame_idx` & `quality_score`."""

    vector: np.ndarray
    anchor_frame_idx: int
    last_seen_frame: int
    count: int = 1
    slicing_mode: str = "unified"
    quality_score: float = 0.75


class TrackMemory:
    """Lưu trữ quỹ đạo không-thời gian, trạng thái rời mép/tentative và ngân hàng K Prototype cho 1 đối tượng."""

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

        self.prototypes: List[_Prototype] = []
        if initial_feature is not None and initial_feature.size > 0 and float(np.linalg.norm(initial_feature)) > 1e-6:
            self.prototypes.append(
                _Prototype(
                    vector=initial_feature.copy(),
                    anchor_frame_idx=int(frame_idx),
                    last_seen_frame=int(frame_idx),
                    count=1,
                    slicing_mode=slicing_mode,
                    quality_score=float(max(0.1, min(1.0, initial_quality))),
                )
            )
            self.mean_feature: np.ndarray = initial_feature.copy()
        else:
            self.mean_feature = np.array([], dtype=np.float32)

        self._pending_proto: Optional[Tuple[np.ndarray, int, str, float]] = None
        self.last_bbox: Tuple[int, int, int, int] = initial_bbox
        self.last_center: Tuple[float, float] = bbox_center(initial_bbox)
        self.last_aspect_ratio: float = bbox_aspect_ratio(initial_bbox)
        self.last_box_size: float = bbox_side_length(initial_bbox)
        self.last_seen_frame: int = frame_idx
        self.first_seen_frame: int = frame_idx
        self.last_feat_frame: int = frame_idx

        self.velocity: Tuple[float, float] = (0.0, 0.0)
        self.hits: int = 1
        self.lost_frames: int = 0
        self.lost_elapsed_sec: float = 0.0
        self.is_locked: bool = False
        self.was_ema_locked: bool = False

        self.exited_border: bool = False
        self.recent_border_clip: bool = False
        self.tentative_reid_active: bool = False
        self.was_tentative: bool = False
        self.tentative_raw_id: Optional[int] = None
        self.tentative_clean_feats: List[Tuple[np.ndarray, float]] = []
        self.tentative_age_frames: int = 0
        self.tentative_ambiguous_logged: bool = False
        self.coexisted_ids: Set[int] = set()

    @staticmethod
    def _calc_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
        return bbox_center(bbox)

    @staticmethod
    def _calc_aspect_ratio(bbox: Tuple[int, int, int, int]) -> float:
        return bbox_aspect_ratio(bbox)

    @staticmethod
    def _calc_box_size(bbox: Tuple[int, int, int, int]) -> float:
        return bbox_side_length(bbox)

    def _update_mean_feature(self, feat: np.ndarray, alpha: Optional[float] = None) -> None:
        a = self.ema_alpha if alpha is None else float(alpha)
        if self.mean_feature.size > 0 and self.mean_feature.size == feat.size:
            self.mean_feature = (1.0 - a) * self.mean_feature + a * feat
            norm = float(np.linalg.norm(self.mean_feature))
            if norm > 1e-6:
                self.mean_feature /= norm
        else:
            self.mean_feature = feat.copy()

    def _merge_most_redundant_pair(self) -> Tuple[int, int, int, float]:
        n = len(self.prototypes)
        best_i, best_j, best_s = 0, 1, -1.0
        for i in range(n):
            vi = self.prototypes[i].vector
            for j in range(i + 1, n):
                s = AppearanceFeatureExtractor.cosine_similarity(vi, self.prototypes[j].vector)
                if s > best_s:
                    best_s, best_i, best_j = s, i, j
        pa, pb = self.prototypes[best_i], self.prototypes[best_j]
        wa = float(max(1, pa.count)) * max(0.2, pa.quality_score)
        wb = float(max(1, pb.count)) * max(0.2, pb.quality_score)
        merged_vec = (pa.vector * wa + pb.vector * wb) / max(1e-6, wa + wb)
        norm = float(np.linalg.norm(merged_vec))
        if norm > 1e-6:
            merged_vec /= norm
        keep_a = (pa.quality_score * math.log1p(pa.count)) >= (pb.quality_score * math.log1p(pb.count))
        keep_anchor = pa.anchor_frame_idx if keep_a else pb.anchor_frame_idx
        a_f, b_f = pa.anchor_frame_idx, pb.anchor_frame_idx
        self.prototypes[best_i] = _Prototype(
            vector=merged_vec,
            anchor_frame_idx=keep_anchor,
            last_seen_frame=max(pa.last_seen_frame, pb.last_seen_frame),
            count=pa.count + pb.count,
            slicing_mode=pa.slicing_mode if keep_a else pb.slicing_mode,
            quality_score=max(pa.quality_score, pb.quality_score),
        )
        self.prototypes.pop(best_j)
        return a_f, b_f, keep_anchor, best_s

    def _try_init_or_upgrade_proto(
        self, feature: np.ndarray, frame_idx: int, slicing_mode: str, q: float
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        if not self.prototypes:
            self.prototypes.append(
                _Prototype(feature.copy(), int(frame_idx), int(frame_idx), 1, slicing_mode, max(0.25, q))
            )
            self._update_mean_feature(feature, alpha=1.0)
            self.last_feat_frame = frame_idx
            return True, {
                "type": "PROTO_ADD", "f": frame_idx, "track_id": self.track_id, "anchor_frame": frame_idx,
                "detail": f"#{self.track_id} init proto 1/{self.max_prototypes} (anchor=f{frame_idx}, q={q:.2f})",
            }
        if len(self.prototypes) == 1 and self.prototypes[0].quality_score < 0.30 and q >= 0.50:
            self.prototypes[0] = _Prototype(feature.copy(), int(frame_idx), int(frame_idx), 1, slicing_mode, q)
            self._update_mean_feature(feature, alpha=1.0)
            self.last_feat_frame = frame_idx
            self._pending_proto = None
            return True, {
                "type": "PROTO_ADD", "f": frame_idx, "track_id": self.track_id, "anchor_frame": frame_idx,
                "detail": f"#{self.track_id} nâng cấp proto gốc sạch 1/{self.max_prototypes} (anchor=f{frame_idx}, q={q:.2f})",
            }
        return False, None

    def _commit_consistent_proto(
        self, feature: np.ndarray, frame_idx: int, slicing_mode: str, q: float, s_max: float
    ) -> Optional[Dict[str, Any]]:
        if self._pending_proto is None:
            self._pending_proto = (feature.copy(), int(frame_idx), slicing_mode, q)
            return None

        pend_vec, pend_frame, _, pend_q = self._pending_proto
        s_cons = AppearanceFeatureExtractor.cosine_similarity(feature, pend_vec)
        if s_cons < self.proto_consist_sim or (frame_idx - pend_frame) > 18:
            self._pending_proto = (feature.copy(), int(frame_idx), slicing_mode, q)
            return None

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
            min_existing_q = min(p.quality_score for p in self.prototypes)
            if new_q < min(0.55, min_existing_q - 0.15):
                return None
            a_f, b_f, keep_f, _ = self._merge_most_redundant_pair()
            self.prototypes.append(_Prototype(new_vec, int(frame_idx), int(frame_idx), 2, slicing_mode, new_q))
            return {
                "type": "PROTO_MERGE", "f": frame_idx, "track_id": self.track_id, "anchor_frame": frame_idx,
                "detail": (
                    f"#{self.track_id} đầy {self.max_prototypes}/{self.max_prototypes}: "
                    f"gộp f{a_f}+f{b_f}→f{keep_f}, thêm góc mới anchor=f{frame_idx} (s_prev={s_max:.2f}, q={new_q:.2f})"
                ),
            }

        self.prototypes.append(_Prototype(new_vec, int(frame_idx), int(frame_idx), 2, slicing_mode, new_q))
        return {
            "type": "PROTO_ADD", "f": frame_idx, "track_id": self.track_id, "anchor_frame": frame_idx,
            "detail": (
                f"#{self.track_id} thêm góc nhìn {len(self.prototypes)}/{self.max_prototypes} "
                f"(anchor=f{frame_idx}, s_prev={s_max:.2f}, cons={s_cons:.2f}, q={new_q:.2f})"
            ),
        }

    def _update_prototype_bank(
        self,
        feature: np.ndarray,
        frame_idx: int,
        slicing_mode: str,
        quality_score: float = 0.75,
        other_active_max_sim: float = 0.0,
        inter_margin: float = DEFAULT_PROTO_INTER_MARGIN,
    ) -> Optional[Dict[str, Any]]:
        """Quy trình Band-Pass Quality-Weighted Add–Merge–Evict ($K=10$)."""
        q = float(max(0.0, min(1.0, quality_score)))
        handled, init_ev = self._try_init_or_upgrade_proto(feature, frame_idx, slicing_mode, q)
        if handled:
            return init_ev

        sims = [AppearanceFeatureExtractor.cosine_similarity(feature, p.vector) for p in self.prototypes]
        best_k = int(np.argmax(sims))
        s_max = float(sims[best_k])

        eff_margin = (
            -0.02 if (len(self.prototypes) < 3 and q >= 0.55 and s_max >= (self.proto_min_thresh + 0.05)) else inter_margin
        )
        if other_active_max_sim > 0.0 and s_max < (other_active_max_sim + eff_margin):
            self._pending_proto = None
            return {
                "type": "PROTO_REJECT", "f": frame_idx, "track_id": self.track_id,
                "detail": f"#{self.track_id} chặn góc nhìn (inter-track margin: self={s_max:.2f} vs other={other_active_max_sim:.2f})",
            }

        if s_max >= self.proto_dup_thresh:
            p = self.prototypes[best_k]
            w = max(0.06, min(self.ema_alpha, 1.0 / float(p.count + 1))) * max(0.35, q)
            p.vector = (1.0 - w) * p.vector + w * feature
            norm = float(np.linalg.norm(p.vector))
            if norm > 1e-6:
                p.vector /= norm
            p.count += 1
            p.last_seen_frame = int(frame_idx)
            p.quality_score = max(p.quality_score, q)
            self._update_mean_feature(feature, alpha=0.12 * max(0.4, q))
            self.last_feat_frame = frame_idx
            self._pending_proto = None
            return None

        if s_max < self.proto_min_thresh:
            self._pending_proto = None
            return {
                "type": "PROTO_REJECT", "f": frame_idx, "track_id": self.track_id,
                "detail": f"#{self.track_id} chặn ngoại lai (s_max={s_max:.2f} < {self.proto_min_thresh:.2f})",
            }

        return self._commit_consistent_proto(feature, frame_idx, slicing_mode, q, s_max)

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
        """Cập nhật quỹ đạo OCM + ngân hàng Prototype đa góc nhìn có kiểm soát chất lượng."""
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

        new_center = bbox_center(bbox)
        dt = max(1, frame_idx - self.last_seen_frame)
        vx = (new_center[0] - self.last_center[0]) / float(dt)
        vy = (new_center[1] - self.last_center[1]) / float(dt)
        self.velocity = (
            (0.7 * self.velocity[0] + 0.3 * vx, 0.7 * self.velocity[1] + 0.3 * vy) if self.hits > 1 else (vx, vy)
        )

        self.last_bbox = bbox
        self.last_center = new_center
        self.last_aspect_ratio = bbox_aspect_ratio(bbox)
        self.last_box_size = bbox_side_length(bbox)
        self.recent_border_clip = bool(is_border_clipped)
        self.last_seen_frame = frame_idx
        self.lost_frames = 0
        self.lost_elapsed_sec = 0.0
        self.hits += 1
        return proto_event

    def predict_center(self, target_frame_idx: int, max_extrap_frames: int = 30) -> Tuple[float, float]:
        dt = min(max_extrap_frames, max(0, target_frame_idx - self.last_seen_frame))
        return (self.last_center[0] + self.velocity[0] * dt, self.last_center[1] + self.velocity[1] * dt)

    def compute_part_similarity_detailed(self, candidate_feature: np.ndarray) -> Tuple[float, float, int]:
        """Chấm điểm Re-ID vector hóa BLAS `(K, D)` giữa ứng viên và ngân hàng Prototype (`0.82*top1 + 0.18*top2`)."""
        if (
            candidate_feature is None
            or candidate_feature.size == 0
            or self.mean_feature.size == 0
            or candidate_feature.size != self.mean_feature.size
        ):
            return 0.0, 0.0, -1

        if self.uses_deep_embedding or candidate_feature.size != 864:
            if not self.prototypes:
                sim_mean = AppearanceFeatureExtractor.cosine_similarity(candidate_feature, self.mean_feature)
                return sim_mean, sim_mean, int(self.first_seen_frame)
            clean_protos = [p for p in self.prototypes if p.quality_score >= 0.35]
            pool = clean_protos if clean_protos else self.prototypes
            mat = np.stack([p.vector for p in pool], axis=0)
            sims = np.clip(mat @ candidate_feature, 0.0, 1.0)
            order = np.argsort(-sims)
            top1_idx = int(order[0])
            top1 = float(sims[top1_idx])
            best_anchor = int(pool[top1_idx].anchor_frame_idx)
            if len(order) >= 2:
                top2 = float(sims[int(order[1])])
                score = (0.82 * top1 + 0.18 * top2) if top2 >= (top1 - 0.10) else top1
            else:
                score = top1
            return float(score), float(score), best_anchor

        sim_g_mean, sim_p_mean, _ = AppearanceFeatureExtractor.part_similarity(candidate_feature, self.mean_feature)
        sim_g_max, sim_p_max, best_anchor = sim_g_mean, sim_p_mean, self.first_seen_frame
        if self.prototypes:
            sim_g_max = sim_p_max = 0.0
            for p in self.prototypes:
                sg, sp, _ = AppearanceFeatureExtractor.part_similarity(candidate_feature, p.vector)
                if sg > sim_g_max:
                    sim_g_max = sg
                if sp > sim_p_max:
                    sim_p_max, best_anchor = sp, p.anchor_frame_idx
        return 0.80 * sim_g_max + 0.20 * sim_g_mean, 0.80 * sim_p_max + 0.20 * sim_p_mean, int(best_anchor)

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
