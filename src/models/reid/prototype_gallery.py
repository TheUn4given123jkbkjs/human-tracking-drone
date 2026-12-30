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
from src.models.reid.memory_attention import score_track_mini_attention


def _default_head_anchor(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    return ((bbox[0] + bbox[2]) * 0.5, bbox[1] + 0.175 * (bbox[3] - bbox[1]))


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


def _blend_part_tokens(
    old_p: Optional[np.ndarray], old_v: Optional[np.ndarray],
    new_p: Optional[np.ndarray], new_v: Optional[np.ndarray], w: float,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if new_p is None or new_v is None:
        return old_p, old_v
    np_arr, nv_arr = np.asarray(new_p, dtype=np.float32), np.asarray(new_v, dtype=np.float32).reshape(-1)
    if old_p is None or old_v is None or old_p.shape != np_arr.shape:
        out_p, out_v = np_arr.copy(), nv_arr.copy()
        for p in range(min(out_p.shape[0], out_v.size)):
            nrm = float(np.linalg.norm(out_p[p]))
            if nrm > 1e-6:
                out_p[p] /= nrm
        return out_p, out_v
    out_p, out_v = np.asarray(old_p, dtype=np.float32).copy(), np.asarray(old_v, dtype=np.float32).reshape(-1).copy()
    wt = float(max(0.0, min(1.0, w)))
    for p in range(min(out_p.shape[0], nv_arr.size, out_v.size)):
        if float(nv_arr[p]) < 0.35:
            continue
        vec = np_arr[p].copy() if (float(out_v[p]) < 0.35 or float(np.linalg.norm(out_p[p])) <= 1e-6) else ((1.0 - wt) * out_p[p] + wt * np_arr[p])
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-6:
            out_p[p] = vec / nrm
        out_v[p] = max(float(out_v[p]), float(nv_arr[p]))
    return out_p, out_v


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
        base_p, other_p = (pa, pb) if keep_a else (pb, pa)
        m_parts, m_vis = _blend_part_tokens(
            base_p.part_vectors, base_p.part_vis, other_p.part_vectors, other_p.part_vis,
            (wb if keep_a else wa) / max(1e-6, wa + wb),
        )
        self.prototypes[best_i] = _Prototype(
            vector=merged_vec, anchor_frame_idx=keep_anchor, last_seen_frame=max(pa.last_seen_frame, pb.last_seen_frame),
            count=pa.count + pb.count, slicing_mode=pa.slicing_mode if keep_a else pb.slicing_mode,
            quality_score=max(pa.quality_score, pb.quality_score), part_vectors=m_parts, part_vis=m_vis,
        )
        self.prototypes.pop(best_j)
        return a_f, b_f, keep_anchor, best_s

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

        w1, w2 = max(0.2, pend_q), max(0.2, q)
        new_vec = (w1 * pend_vec + w2 * feature) / (w1 + w2)
        norm = float(np.linalg.norm(new_vec))
        if norm > 1e-6:
            new_vec /= norm
        new_q = 0.5 * (pend_q + q)
        pend_p, pend_v = self._pending_parts if self._pending_parts is not None else (None, None)
        new_p, new_v = _blend_part_tokens(pend_p, pend_v, part_vectors, part_vis, w2 / (w1 + w2))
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
        if not (len(self.prototypes) == 1 and self.prototypes[0].quality_score < 0.35 and q >= 0.70 and conf >= 0.75):
            return None
        fnorm = float(np.linalg.norm(feature))
        vec = (feature / fnorm).astype(np.float32) if fnorm > 1e-6 else feature.copy()
        if self._reanchor_buf and (
            vec.size != self._reanchor_buf[-1][0].size or float(np.dot(vec, self._reanchor_buf[-1][0])) < 0.75
        ):
            self._reanchor_buf = [(vec, q, int(frame_idx))]
            return None
        self._reanchor_buf.append((vec, q, int(frame_idx)))
        if len(self._reanchor_buf) < 3:
            return None
        mean_v = np.sum([item[0] for item in self._reanchor_buf], axis=0).astype(np.float32)
        norm = float(np.linalg.norm(mean_v))
        if norm <= 1e-6:
            self._reanchor_buf.clear()
            return None
        mean_v /= norm
        mean_q = float(sum(item[1] for item in self._reanchor_buf) / len(self._reanchor_buf))
        self.prototypes[0] = _Prototype(
            vector=mean_v, anchor_frame_idx=int(frame_idx), last_seen_frame=int(frame_idx),
            count=3, slicing_mode=slicing_mode, quality_score=mean_q,
        )
        self._update_mean_feature(mean_v, alpha=1.0)
        self.last_feat_frame = frame_idx
        self._reanchor_buf.clear()
        return {
            "type": "PROTO_ADD", "f": frame_idx, "track_id": self.track_id, "anchor_frame": frame_idx,
            "detail": f"#{self.track_id} re-anchor proto sạch 1/{self.max_prototypes} (anchor=f{frame_idx}, q={mean_q:.2f})",
        }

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
            p = self.prototypes[best_k]
            w = max(0.06, min(self.ema_alpha, 1.0 / float(p.count + 1))) * max(0.35, q) * s_ema
            p.vector = (1.0 - w) * p.vector + w * feature
            norm = float(np.linalg.norm(p.vector))
            if norm > 1e-6:
                p.vector /= norm
            p.part_vectors, p.part_vis = _blend_part_tokens(p.part_vectors, p.part_vis, part_vectors, part_vis, w)
            p.count += 1
            p.last_seen_frame, p.quality_score = int(frame_idx), max(p.quality_score, q)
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
            if attention_mode == "mini_attn":
                score, best_anchor, _ = score_track_mini_attention(
                    candidate_feature, pool, cand_parts=cand_parts, cand_vis=cand_vis, drm_vectors=drm_vectors
                )
                return float(score), float(score), int(best_anchor)
            mat = np.stack([p.vector for p in pool], axis=0)
            sims = np.clip(mat @ candidate_feature, 0.0, 1.0)
            order = np.argsort(-sims)
            top1_idx = int(order[0])
            top1, best_anchor = float(sims[top1_idx]), int(pool[top1_idx].anchor_frame_idx)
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
