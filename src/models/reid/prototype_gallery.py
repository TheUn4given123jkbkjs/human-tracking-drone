"""
Tầng Model — Ngân hàng K Prototype Đa Góc Nhìn Có Trọng Số Chất Lượng (`TrackMemory` & `_Prototype`,
LookOut! Sayed et al. ACM TOG 2022 + Quality-Weighted `Add–Merge–Evict` + Vectorized BLAS Scoring).
"""

from __future__ import annotations

from dataclasses import dataclass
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
from src.models.reid.gallery_ops import (
    _blend_part_tokens,
    _default_head_anchor,
    blend_consistent_prototype,
    compute_track_similarity_detailed,
    format_prototype_summary,
    merge_most_redundant_prototype,
    try_bounded_reanchor_op,
    update_ema_mean,
    update_matched_prototype,
)


@dataclass
class _Prototype:
    """Một góc nhìn đại diện (Prototype) gắn trực tiếp `anchor_frame_idx` & `quality_score`."""

    vector: np.ndarray
    anchor_frame_idx: int
    last_seen_frame: int
    count: int = 1
    slicing_mode: str = "unified"
    quality_score: float = 0.75
    part_vectors: Optional[np.ndarray] = None
    part_vis: Optional[np.ndarray] = None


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
        part_vectors: Optional[np.ndarray] = None,
        part_vis: Optional[np.ndarray] = None,
    ):
        self.track_id = track_id
        self.max_prototypes = self.max_history = max(1, int(max_history))
        self.ema_alpha, self.slicing_mode = float(ema_alpha), slicing_mode
        self.proto_dup_thresh, self.proto_min_thresh = float(proto_dup_thresh), float(proto_min_thresh)
        self.proto_consist_sim, self.uses_deep_embedding = float(proto_consist_sim), bool(uses_deep_embedding)

        self.prototypes: List[_Prototype] = []
        if initial_feature is not None and initial_feature.size > 0 and float(np.linalg.norm(initial_feature)) > 1e-6:
            pv, pvis = _blend_part_tokens(None, None, part_vectors, part_vis, 1.0)
            self.prototypes.append(
                _Prototype(
                    vector=initial_feature.copy(), anchor_frame_idx=int(frame_idx), last_seen_frame=int(frame_idx),
                    count=1, slicing_mode=slicing_mode, quality_score=float(max(0.1, min(1.0, initial_quality))),
                    part_vectors=pv, part_vis=pvis,
                )
            )
            self.mean_feature: np.ndarray = initial_feature.copy()
        else:
            self.mean_feature = np.array([], dtype=np.float32)

        self._pending_proto: Optional[Tuple[np.ndarray, int, str, float]] = None
        self._pending_parts: Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = None
        self._reanchor_buf: List[Tuple[np.ndarray, float, int]] = []
        self.last_bbox: Tuple[int, int, int, int] = initial_bbox
        self.last_center: Tuple[float, float] = bbox_center(initial_bbox)
        self.last_head_anchor: Tuple[float, float] = _default_head_anchor(initial_bbox)
        self.last_aspect_ratio, self.last_box_size = bbox_aspect_ratio(initial_bbox), bbox_side_length(initial_bbox)
        self.last_seen_frame = self.first_seen_frame = self.last_feat_frame = frame_idx

        self.velocity: Tuple[float, float] = (0.0, 0.0)
        self.hits, self.lost_frames, self.lost_elapsed_sec = 1, 0, 0.0
        self.is_locked = self.was_ema_locked = False
        self.exited_border = self.exited_by_camera_pan = self.recent_border_clip = False
        self.tentative_reid_active = self.was_tentative = self.tentative_ambiguous_logged = False
        self.tentative_raw_id: Optional[int] = None
        self.tentative_clean_feats: List[Tuple[np.ndarray, float]] = []
        self.tentative_age_frames: int = 0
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
        self.mean_feature = update_ema_mean(self.mean_feature, feat, self.ema_alpha if alpha is None else float(alpha))

    def _merge_most_redundant_pair(self) -> Tuple[int, int, int, float]:
        return merge_most_redundant_prototype(self.prototypes, _Prototype)

    def _try_init_or_upgrade_proto(
        self, feature: np.ndarray, frame_idx: int, slicing_mode: str, q: float,
        part_vectors: Optional[np.ndarray] = None, part_vis: Optional[np.ndarray] = None,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        if not self.prototypes:
            pv, pvis = _blend_part_tokens(None, None, part_vectors, part_vis, 1.0)
            self.prototypes.append(
                _Prototype(feature.copy(), int(frame_idx), int(frame_idx), 1, slicing_mode, max(0.25, q), pv, pvis)
            )
            self._update_mean_feature(feature, alpha=1.0)
            self.last_feat_frame = frame_idx
            return True, {
                "type": "PROTO_ADD", "f": frame_idx, "track_id": self.track_id, "anchor_frame": frame_idx,
                "detail": f"#{self.track_id} init proto 1/{self.max_prototypes} (anchor=f{frame_idx}, q={q:.2f})",
            }
        if len(self.prototypes) == 1 and self.prototypes[0].quality_score < 0.30 and q >= 0.50:
            pv, pvis = _blend_part_tokens(None, None, part_vectors, part_vis, 1.0)
            self.prototypes[0] = _Prototype(feature.copy(), int(frame_idx), int(frame_idx), 1, slicing_mode, q, pv, pvis)
            self._update_mean_feature(feature, alpha=1.0)
            self.last_feat_frame = frame_idx
            self._pending_proto = self._pending_parts = None
            self._reanchor_buf.clear()
            return True, {
                "type": "PROTO_ADD", "f": frame_idx, "track_id": self.track_id, "anchor_frame": frame_idx,
                "detail": f"#{self.track_id} nâng cấp proto gốc sạch 1/{self.max_prototypes} (anchor=f{frame_idx}, q={q:.2f})",
            }
        return False, None

    def _commit_consistent_proto(
        self, feature: np.ndarray, frame_idx: int, slicing_mode: str, q: float, s_max: float,
        ema_scale: float = 1.0, part_vectors: Optional[np.ndarray] = None, part_vis: Optional[np.ndarray] = None,
    ) -> Optional[Dict[str, Any]]:
        if self._pending_proto is None:
            self._pending_proto = (feature.copy(), int(frame_idx), slicing_mode, q)
            self._pending_parts = _blend_part_tokens(None, None, part_vectors, part_vis, 1.0)
            return None

        pend_vec, pend_frame, _, pend_q = self._pending_proto
        s_cons = AppearanceFeatureExtractor.cosine_similarity(feature, pend_vec)
        if s_cons < self.proto_consist_sim or (frame_idx - pend_frame) > 18:
            self._pending_proto = (feature.copy(), int(frame_idx), slicing_mode, q)
            self._pending_parts = _blend_part_tokens(None, None, part_vectors, part_vis, 1.0)
            return None

        new_vec, new_q, new_p, new_v = blend_consistent_prototype(
            pend_vec, pend_q, self._pending_parts, feature, q, part_vectors, part_vis
        )
        self._pending_proto = self._pending_parts = None
        self.last_feat_frame = frame_idx
        self._update_mean_feature(new_vec, alpha=0.14 * max(0.4, new_q) * max(0.15, min(1.0, float(ema_scale))))

        if len(self.prototypes) >= self.max_prototypes:
            min_existing_q = min(p.quality_score for p in self.prototypes)
            if new_q < min(0.55, min_existing_q - 0.15):
                return None
            a_f, b_f, keep_f, _ = self._merge_most_redundant_pair()
            self.prototypes.append(_Prototype(new_vec, int(frame_idx), int(frame_idx), 2, slicing_mode, new_q, new_p, new_v))
            return {
                "type": "PROTO_MERGE", "f": frame_idx, "track_id": self.track_id, "anchor_frame": frame_idx,
                "detail": (
                    f"#{self.track_id} đầy {self.max_prototypes}/{self.max_prototypes}: "
                    f"gộp f{a_f}+f{b_f}→f{keep_f}, thêm góc mới anchor=f{frame_idx} (s_prev={s_max:.2f}, q={new_q:.2f})"
                ),
            }

        self.prototypes.append(_Prototype(new_vec, int(frame_idx), int(frame_idx), 2, slicing_mode, new_q, new_p, new_v))
        return {
            "type": "PROTO_ADD", "f": frame_idx, "track_id": self.track_id, "anchor_frame": frame_idx,
            "detail": (
                f"#{self.track_id} thêm góc nhìn {len(self.prototypes)}/{self.max_prototypes} "
                f"(anchor=f{frame_idx}, s_prev={s_max:.2f}, cons={s_cons:.2f}, q={new_q:.2f})"
            ),
        }

    def _try_bounded_reanchor(
        self, feature: np.ndarray, frame_idx: int, slicing_mode: str, q: float, conf: float
    ) -> Optional[Dict[str, Any]]:
        mean_v, ev = try_bounded_reanchor_op(
            self.track_id, self.max_prototypes, self.prototypes, self._reanchor_buf,
            feature, frame_idx, slicing_mode, q, conf, _Prototype,
        )
        if mean_v is not None:
            self._update_mean_feature(mean_v, alpha=1.0)
            self.last_feat_frame = frame_idx
        return ev

    def _update_prototype_bank(
        self,
        feature: np.ndarray,
        frame_idx: int,
        slicing_mode: str,
        quality_score: float = 0.75,
        other_active_max_sim: float = 0.0,
        inter_margin: float = DEFAULT_PROTO_INTER_MARGIN,
        conf: float = 1.0,
        ema_scale: float = 1.0,
        part_vectors: Optional[np.ndarray] = None,
        part_vis: Optional[np.ndarray] = None,
    ) -> Optional[Dict[str, Any]]:
        """Quy trình Band-Pass Quality-Weighted Add–Merge–Evict ($K=10$)."""
        q, s_ema = float(max(0.0, min(1.0, quality_score))), max(0.15, min(1.0, float(ema_scale)))
        handled, init_ev = self._try_init_or_upgrade_proto(feature, frame_idx, slicing_mode, q, part_vectors, part_vis)
        if handled:
            return init_ev

        sims = [AppearanceFeatureExtractor.cosine_similarity(feature, p.vector) for p in self.prototypes]
        best_k = int(np.argmax(sims))
        s_max = float(sims[best_k])

        eff_margin = (
            -0.02 if (len(self.prototypes) < 3 and q >= 0.55 and s_max >= (self.proto_min_thresh + 0.05)) else inter_margin
        )
        if other_active_max_sim > 0.0 and s_max < (other_active_max_sim + eff_margin):
            self._pending_proto = self._pending_parts = None
            return {
                "type": "PROTO_REJECT", "f": frame_idx, "track_id": self.track_id,
                "detail": f"#{self.track_id} chặn góc nhìn (inter-track margin: self={s_max:.2f} vs other={other_active_max_sim:.2f})",
            }

        if s_max >= self.proto_dup_thresh:
            update_matched_prototype(
                self.prototypes[best_k], feature, frame_idx, q, s_ema, self.ema_alpha, part_vectors, part_vis
            )
            self._update_mean_feature(feature, alpha=0.12 * max(0.4, q) * s_ema)
            self.last_feat_frame = frame_idx
            self._pending_proto = self._pending_parts = None
            self._reanchor_buf.clear()
            return None

        if s_max < self.proto_min_thresh:
            self._pending_proto = self._pending_parts = None
            re_ev = self._try_bounded_reanchor(feature, frame_idx, slicing_mode, q, conf)
            return re_ev if re_ev is not None else {
                "type": "PROTO_REJECT", "f": frame_idx, "track_id": self.track_id,
                "detail": f"#{self.track_id} chặn ngoại lai (s_max={s_max:.2f} < {self.proto_min_thresh:.2f})",
            }

        self._reanchor_buf.clear()
        return self._commit_consistent_proto(
            feature, frame_idx, slicing_mode, q, s_max, ema_scale=s_ema, part_vectors=part_vectors, part_vis=part_vis
        )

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
        conf: float = 1.0,
        ema_scale: float = 1.0,
        head_anchor: Optional[Tuple[float, float]] = None,
        part_vectors: Optional[np.ndarray] = None,
        part_vis: Optional[np.ndarray] = None,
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
                feature, frame_idx=frame_idx, slicing_mode=mode_use, quality_score=quality_score,
                other_active_max_sim=other_active_max_sim, inter_margin=inter_margin,
                conf=conf, ema_scale=ema_scale, part_vectors=part_vectors, part_vis=part_vis,
            )
        elif not allow_feature_update:
            self._pending_proto = self._pending_parts = None

        new_center = bbox_center(bbox)
        dt = max(1, frame_idx - self.last_seen_frame)
        vx, vy = (new_center[0] - self.last_center[0]) / float(dt), (new_center[1] - self.last_center[1]) / float(dt)
        self.velocity = (
            (0.7 * self.velocity[0] + 0.3 * vx, 0.7 * self.velocity[1] + 0.3 * vy) if self.hits > 1 else (vx, vy)
        )

        self.last_bbox, self.last_center = bbox, new_center
        self.last_head_anchor = (
            (float(head_anchor[0]), float(head_anchor[1])) if head_anchor is not None else _default_head_anchor(bbox)
        )
        self.last_aspect_ratio, self.last_box_size = bbox_aspect_ratio(bbox), bbox_side_length(bbox)
        self.recent_border_clip, self.last_seen_frame = bool(is_border_clipped), frame_idx
        self.lost_frames, self.lost_elapsed_sec = 0, 0.0
        self.hits += 1
        return proto_event

    def predict_center(self, target_frame_idx: int, max_extrap_frames: int = 30) -> Tuple[float, float]:
        dt = min(max_extrap_frames, max(0, target_frame_idx - self.last_seen_frame))
        return (self.last_center[0] + self.velocity[0] * dt, self.last_center[1] + self.velocity[1] * dt)

    def compute_part_similarity_detailed(
        self,
        candidate_feature: np.ndarray,
        cand_parts: Optional[np.ndarray] = None,
        cand_vis: Optional[np.ndarray] = None,
        drm_vectors: Optional[np.ndarray] = None,
        attention_mode: str = "mini_attn",
    ) -> Tuple[float, float, int]:
        """Chấm điểm Re-ID (`mini_attn` hoặc `legacy_top2` vector hóa BLAS `(K, D)`)."""
        return compute_track_similarity_detailed(
            self.uses_deep_embedding, candidate_feature, self.mean_feature, self.first_seen_frame,
            self.prototypes, cand_parts=cand_parts, cand_vis=cand_vis,
            drm_vectors=drm_vectors, attention_mode=attention_mode,
        )

    def compute_similarity(
        self,
        candidate_feature: np.ndarray,
        cand_parts: Optional[np.ndarray] = None,
        cand_vis: Optional[np.ndarray] = None,
        drm_vectors: Optional[np.ndarray] = None,
        attention_mode: str = "mini_attn",
    ) -> float:
        sg, _, _ = self.compute_part_similarity_detailed(
            candidate_feature, cand_parts=cand_parts, cand_vis=cand_vis,
            drm_vectors=drm_vectors, attention_mode=attention_mode,
        )
        return sg

    def get_prototype_summary(self, status: str = "active") -> Dict[str, Any]:
        return format_prototype_summary(
            status, self.prototypes, self.hits, self.exited_border, self.tentative_reid_active
        )


__all__ = [
    "TrackMemory",
    "_Prototype",
    "_blend_part_tokens",
    "_default_head_anchor",
]
