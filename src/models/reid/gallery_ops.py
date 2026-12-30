"""
Tầng Model — Phép Toán Thuần Xử Lý Prototype, Part Tokens & Chấm Điểm Gallery (`gallery_ops.py`).
Tách rời khỏi `prototype_gallery.py` để giữ `TrackMemory` gọn nhẹ, 100% bảo toàn hành vi toán học.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Type
import numpy as np

from src.models.reid.features import AppearanceFeatureExtractor
from src.models.reid.memory_attention import score_track_mini_attention


def _default_head_anchor(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    return ((bbox[0] + bbox[2]) * 0.5, bbox[1] + 0.175 * (bbox[3] - bbox[1]))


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
        vec = (
            np_arr[p].copy()
            if (float(out_v[p]) < 0.35 or float(np.linalg.norm(out_p[p])) <= 1e-6)
            else ((1.0 - wt) * out_p[p] + wt * np_arr[p])
        )
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-6:
            out_p[p] = vec / nrm
        out_v[p] = max(float(out_v[p]), float(nv_arr[p]))
    return out_p, out_v


def update_ema_mean(mean_feature: np.ndarray, feat: np.ndarray, alpha: float) -> np.ndarray:
    a = float(alpha)
    if mean_feature.size > 0 and mean_feature.size == feat.size:
        updated = (1.0 - a) * mean_feature + a * feat
        norm = float(np.linalg.norm(updated))
        if norm > 1e-6:
            updated /= norm
        return updated
    return feat.copy()


def merge_most_redundant_prototype(prototypes: List[Any], proto_cls: Type[Any]) -> Tuple[int, int, int, float]:
    n = len(prototypes)
    best_i, best_j, best_s = 0, 1, -1.0
    for i in range(n):
        vi = prototypes[i].vector
        for j in range(i + 1, n):
            s = AppearanceFeatureExtractor.cosine_similarity(vi, prototypes[j].vector)
            if s > best_s:
                best_s, best_i, best_j = s, i, j
    pa, pb = prototypes[best_i], prototypes[best_j]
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
    prototypes[best_i] = proto_cls(
        vector=merged_vec, anchor_frame_idx=keep_anchor, last_seen_frame=max(pa.last_seen_frame, pb.last_seen_frame),
        count=pa.count + pb.count, slicing_mode=pa.slicing_mode if keep_a else pb.slicing_mode,
        quality_score=max(pa.quality_score, pb.quality_score), part_vectors=m_parts, part_vis=m_vis,
    )
    prototypes.pop(best_j)
    return a_f, b_f, keep_anchor, best_s


def update_matched_prototype(
    proto: Any, feature: np.ndarray, frame_idx: int, q: float, s_ema: float, ema_alpha: float,
    part_vectors: Optional[np.ndarray], part_vis: Optional[np.ndarray],
) -> None:
    w = max(0.06, min(ema_alpha, 1.0 / float(proto.count + 1))) * max(0.35, q) * s_ema
    proto.vector = (1.0 - w) * proto.vector + w * feature
    norm = float(np.linalg.norm(proto.vector))
    if norm > 1e-6:
        proto.vector /= norm
    proto.part_vectors, proto.part_vis = _blend_part_tokens(proto.part_vectors, proto.part_vis, part_vectors, part_vis, w)
    proto.count += 1
    proto.last_seen_frame, proto.quality_score = int(frame_idx), max(proto.quality_score, q)


def blend_consistent_prototype(
    pend_vec: np.ndarray, pend_q: float,
    pend_parts: Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray]]],
    feature: np.ndarray, q: float,
    part_vectors: Optional[np.ndarray], part_vis: Optional[np.ndarray],
) -> Tuple[np.ndarray, float, Optional[np.ndarray], Optional[np.ndarray]]:
    w1, w2 = max(0.2, pend_q), max(0.2, q)
    new_vec = (w1 * pend_vec + w2 * feature) / (w1 + w2)
    norm = float(np.linalg.norm(new_vec))
    if norm > 1e-6:
        new_vec /= norm
    new_q = 0.5 * (pend_q + q)
    pend_p, pend_v = pend_parts if pend_parts is not None else (None, None)
    new_p, new_v = _blend_part_tokens(pend_p, pend_v, part_vectors, part_vis, w2 / (w1 + w2))
    return new_vec, new_q, new_p, new_v


def try_bounded_reanchor_op(
    track_id: int, max_prototypes: int, prototypes: List[Any],
    reanchor_buf: List[Tuple[np.ndarray, float, int]], feature: np.ndarray,
    frame_idx: int, slicing_mode: str, q: float, conf: float, proto_cls: Type[Any],
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
    if not (len(prototypes) == 1 and prototypes[0].quality_score < 0.35 and q >= 0.70 and conf >= 0.75):
        return None, None
    fnorm = float(np.linalg.norm(feature))
    vec = (feature / fnorm).astype(np.float32) if fnorm > 1e-6 else feature.copy()
    if reanchor_buf and (
        vec.size != reanchor_buf[-1][0].size or float(np.dot(vec, reanchor_buf[-1][0])) < 0.75
    ):
        reanchor_buf[:] = [(vec, q, int(frame_idx))]
        return None, None
    reanchor_buf.append((vec, q, int(frame_idx)))
    if len(reanchor_buf) < 3:
        return None, None
    mean_v = np.sum([item[0] for item in reanchor_buf], axis=0).astype(np.float32)
    norm = float(np.linalg.norm(mean_v))
    if norm <= 1e-6:
        reanchor_buf.clear()
        return None, None
    mean_v /= norm
    mean_q = float(sum(item[1] for item in reanchor_buf) / len(reanchor_buf))
    prototypes[0] = proto_cls(
        vector=mean_v, anchor_frame_idx=int(frame_idx), last_seen_frame=int(frame_idx),
        count=3, slicing_mode=slicing_mode, quality_score=mean_q,
    )
    reanchor_buf.clear()
    return mean_v, {
        "type": "PROTO_ADD", "f": frame_idx, "track_id": track_id, "anchor_frame": frame_idx,
        "detail": f"#{track_id} re-anchor proto sạch 1/{max_prototypes} (anchor=f{frame_idx}, q={mean_q:.2f})",
    }


def compute_track_similarity_detailed(
    uses_deep_embedding: bool,
    candidate_feature: np.ndarray,
    mean_feature: np.ndarray,
    first_seen_frame: int,
    prototypes: List[Any],
    cand_parts: Optional[np.ndarray] = None,
    cand_vis: Optional[np.ndarray] = None,
    drm_vectors: Optional[np.ndarray] = None,
    attention_mode: str = "mini_attn",
) -> Tuple[float, float, int]:
    """Chấm điểm Re-ID (`mini_attn` hoặc `legacy_top2` vector hóa BLAS `(K, D)`)."""
    if (
        candidate_feature is None
        or candidate_feature.size == 0
        or mean_feature.size == 0
        or candidate_feature.size != mean_feature.size
    ):
        return 0.0, 0.0, -1

    if uses_deep_embedding or candidate_feature.size != 864:
        if not prototypes:
            sim_mean = AppearanceFeatureExtractor.cosine_similarity(candidate_feature, mean_feature)
            return sim_mean, sim_mean, int(first_seen_frame)
        clean_protos = [p for p in prototypes if p.quality_score >= 0.35]
        pool = clean_protos if clean_protos else prototypes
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

    sim_g_mean, sim_p_mean, _ = AppearanceFeatureExtractor.part_similarity(candidate_feature, mean_feature)
    sim_g_max, sim_p_max, best_anchor = sim_g_mean, sim_p_mean, first_seen_frame
    if prototypes:
        sim_g_max = sim_p_max = 0.0
        for p in prototypes:
            sg, sp, _ = AppearanceFeatureExtractor.part_similarity(candidate_feature, p.vector)
            if sg > sim_g_max:
                sim_g_max = sg
            if sp > sim_p_max:
                sim_p_max, best_anchor = sp, p.anchor_frame_idx
    return 0.80 * sim_g_max + 0.20 * sim_g_mean, 0.80 * sim_p_max + 0.20 * sim_p_mean, int(best_anchor)


def format_prototype_summary(
    status: str, prototypes: List[Any], hits: int, exited_border: bool, tentative_reid_active: bool
) -> Dict[str, Any]:
    return {
        "status": status,
        "count": len(prototypes),
        "hits": hits,
        "exited_border": exited_border,
        "tentative": tentative_reid_active,
        "prototypes": [
            {
                "idx": i,
                "anchor_frame": p.anchor_frame_idx,
                "last_frame": p.last_seen_frame,
                "count": p.count,
                "mode": p.slicing_mode,
                "q": round(float(p.quality_score), 2),
            }
            for i, p in enumerate(prototypes)
        ],
    }
