"""
Tầng Model — Bộ chấm điểm Re-ID thích nghi (Border-Exit vs In-Frame Occlusion),
kiểm tra cụm bản sao (`is_clone_pair`, `filter_clone_siblings`) và biên chênh lệch nhất–nhì
có nhận thức cụm bản sao (`compute_ambiguity_margin` & Smart Tie-Breaker).
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Set, Tuple
import numpy as np

from src.models.geometry import bbox_aspect_ratio
from src.models.reid.crop_quality import compute_spatial_limit
from src.models.reid.memory_attention import collect_drm_vectors
from src.models.reid.prototype_gallery import TrackMemory


def _lookup_waiting_track(mb: Any, lid: int) -> Optional[TrackMemory]:
    if mb is None:
        return None
    tr = getattr(mb, "lost_tracks", {}).get(lid)
    return tr if tr is not None else getattr(mb, "dormant_tracks", {}).get(lid)


def _track_feature_matrix(tr: Any) -> Optional[np.ndarray]:
    if tr is None:
        return None
    protos = getattr(tr, "prototypes", None)
    vecs = [p.vector for p in protos if p.vector is not None and p.vector.size > 0] if protos else []
    if not vecs:
        mf = getattr(tr, "mean_feature", None)
        if mf is not None and mf.size > 0:
            vecs = [mf]
    if not vecs:
        return None
    dim = int(vecs[0].size)
    flat = [v.reshape(-1) for v in vecs if int(v.size) == dim]
    mat = np.asarray(flat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-6
    if not np.any(valid):
        return None
    return mat[valid] / norms[valid]


def cross_track_similarity(tr_a: Any, tr_b: Any) -> float:
    """Tính tương đồng chéo lớn nhất S_cross(T_a, T_b) = max_{p in P_a, q in P_b} <p, q>."""
    mat_a = _track_feature_matrix(tr_a)
    mat_b = _track_feature_matrix(tr_b)
    if mat_a is None or mat_b is None or mat_a.shape[1] != mat_b.shape[1]:
        return 0.0
    return max(0.0, min(1.0, float(np.max(mat_a @ mat_b.T))))


def is_clone_pair(tr_a: Any, tr_b: Any, clone_sim_thresh: float = 0.82) -> bool:
    """Vị từ Cặp Bản Sao: khác ID, chưa từng đồng hiện diện hai chiều và S_cross >= ngưỡng."""
    if tr_a is None or tr_b is None:
        return False
    id_a, id_b = tr_a.track_id, tr_b.track_id
    if id_a == id_b:
        return False
    if id_b in getattr(tr_a, "coexisted_ids", ()) or id_a in getattr(tr_b, "coexisted_ids", ()):
        return False
    return cross_track_similarity(tr_a, tr_b) >= float(clone_sim_thresh)


def compute_ambiguity_margin(
    passing: List[Tuple[float, float, int, int, float, float]],
    all_scores: List[Tuple[float, float, int, float]],
    mb: Any = None,
    clone_sim_thresh: float = 0.82,
) -> Tuple[float, Optional[int], float]:
    """Tính biên chênh lệch nhất–nhì có nhận thức cụm bản sao (Cluster-Aware, Định lý 3)."""
    if not passing:
        return 1.0, None, 0.0
    best_comp, _, best_lid, *_ = passing[0]
    orig_best_tr = best_tr = _lookup_waiting_track(mb, best_lid)

    if best_tr is not None:
        oldest_idx = 0
        oldest_lid = best_lid
        for idx in range(1, len(passing)):
            cand_comp, _, cand_lid, *_ = passing[idx]
            if best_comp - cand_comp > 0.03 + 1e-9:
                continue
            if cand_lid < oldest_lid and is_clone_pair(
                best_tr, _lookup_waiting_track(mb, cand_lid), clone_sim_thresh
            ):
                oldest_lid = cand_lid
                oldest_idx = idx
        if oldest_idx != 0:
            passing[0], passing[oldest_idx] = passing[oldest_idx], passing[0]
            best_lid = oldest_lid
            best_tr = _lookup_waiting_track(mb, best_lid)

    def _is_same_cluster(lid: int) -> bool:
        if lid == best_lid:
            return True
        cand_tr = _lookup_waiting_track(mb, lid)
        if best_tr is None or cand_tr is None or not is_clone_pair(best_tr, cand_tr, clone_sim_thresh):
            return False
        if orig_best_tr is not None and orig_best_tr is not best_tr and orig_best_tr.track_id != lid:
            return is_clone_pair(orig_best_tr, cand_tr, clone_sim_thresh)
        return True

    other_candidates: List[Tuple[float, int]] = [
        (comp, lid) for (comp, _eff, lid, _anc, _dst, _rt) in passing if not _is_same_cluster(lid)
    ]
    if not other_candidates:
        other_candidates = [
            (comp, lid)
            for (comp, eff_s, lid, rt) in all_scores
            if eff_s >= (rt - 0.04) and not _is_same_cluster(lid)
        ]
    if not other_candidates:
        return 1.0, None, 0.0
    other_candidates.sort(key=lambda x: x[0], reverse=True)
    second_score, second_lid = other_candidates[0]
    return float(best_comp - second_score), int(second_lid), float(second_score)


def filter_clone_siblings(
    mb: Any,
    passing: List[Tuple[float, float, int, int, float, float]],
    clone_sim_thresh: float = 0.82,
) -> List[Tuple[float, float, int, int, float, float]]:
    """Loại các bản sao cùng cụm với `passing[0]` trước khi đưa vào Hungarian để hội tụ về ID lâu đời nhất."""
    if len(passing) <= 1:
        return list(passing)
    best_lid = passing[0][2]
    best_tr = _lookup_waiting_track(mb, best_lid)
    if best_tr is None:
        return list(passing)
    return [
        item for item in passing
        if item[2] == best_lid or not is_clone_pair(best_tr, _lookup_waiting_track(mb, item[2]), clone_sim_thresh)
    ]


def _resolve_sim_and_threshold(
    uses_deep: bool,
    sim_global: float,
    sim_top2: float,
    sim_thresh: float,
    partial_thresh: float,
    is_border_exit_long: bool,
    same_id: bool,
    is_partial_context: bool,
    dist: float,
    near_radius: float,
    max_dist: float,
) -> Tuple[float, float]:
    def _ramp_thresh() -> float:
        if dist <= near_radius * 0.70:
            return partial_thresh
        alpha_d = min(1.0, (dist - near_radius * 0.70) / max(1.0, max_dist - near_radius * 0.70))
        return partial_thresh + alpha_d * (sim_thresh - partial_thresh)

    if uses_deep:
        if is_border_exit_long:
            return sim_global, sim_thresh
        if same_id:
            return sim_global, max(partial_thresh, sim_thresh - 0.06)
        return sim_global, (_ramp_thresh() if is_partial_context else sim_thresh)

    if is_border_exit_long:
        return sim_global, sim_thresh
    if same_id:
        return max(sim_global, 0.92 * sim_top2), max(partial_thresh, sim_thresh - 0.10)
    if is_partial_context:
        return 0.40 * sim_global + 0.60 * sim_top2, _ramp_thresh()
    return max(sim_global, 0.85 * sim_top2), sim_thresh


def _compute_head_cue(
    tr: TrackMemory, head_anchor: Optional[Tuple[float, float]], disable_prox: bool
) -> Tuple[float, float]:
    """Khoảng cách đầu & thưởng tuyến tính bị chặn trên <= +0.04 (Định lý 3b)."""
    prev_h = getattr(tr, "last_head_anchor", None)
    if head_anchor is None or prev_h is None:
        return float("inf"), 0.0
    head_dist = float(np.hypot(head_anchor[0] - prev_h[0], head_anchor[1] - prev_h[1]))
    if disable_prox:
        return head_dist, 0.0
    r_head = max(1.0, 0.45 * float(tr.last_box_size))
    return head_dist, (0.04 * (1.0 - head_dist / r_head) if head_dist < r_head else 0.0)


def _score_single_waiting_track(
    mb: Any,
    lost_id: int,
    lost_track: TrackMemory,
    feat_aligned: np.ndarray,
    center: Tuple[float, float],
    conf: float,
    cand_ar: float,
    attn_mode: str,
    h_now: Tuple[float, float],
    is_interacting: bool,
    cid: int,
    had_prior: bool,
    prior_lost_alive: bool,
    frame_idx: int,
    max_extrap: int,
    frame_diag: float,
    cand_parts: Optional[np.ndarray],
    cand_vis: Optional[np.ndarray],
) -> Optional[Tuple[float, float, int, int, float, float]]:
    drm_vecs = collect_drm_vectors(mb, lost_track, feat_aligned.size) if attn_mode == "mini_attn" else None
    sim_global, sim_top2, best_anchor = lost_track.compute_part_similarity_detailed(
        feat_aligned, cand_parts=cand_parts, cand_vis=cand_vis, drm_vectors=drm_vecs, attention_mode=attn_mode,
    )
    pred_c = lost_track.predict_center(frame_idx, max_extrap_frames=max_extrap)
    dist = min(
        float(np.hypot(center[0] - lost_track.last_center[0], center[1] - lost_track.last_center[1])),
        float(np.hypot(center[0] - pred_c[0], center[1] - pred_c[1])),
    )
    is_border_exit_long = bool(lost_track.exited_border and lost_track.lost_elapsed_sec > mb.border_exit_no_prox_sec)
    head_dist, head_bonus = _compute_head_cue(lost_track, h_now, is_border_exit_long)
    eff_dist = min(dist, head_dist) if (not is_border_exit_long and not lost_track.exited_border and head_dist < dist) else dist
    max_dist = max(
        compute_spatial_limit(lost_track, mb.max_spatial_distance, mb.border_exit_no_prox_sec, frame_diag),
        0.95 * frame_diag if getattr(lost_track, "exited_by_camera_pan", False) else 0.0,
    )
    if eff_dist > max_dist:
        return None
    near_radius = max(90.0, 1.0 * lost_track.last_box_size)
    ar_changed = abs(cand_ar - lost_track.last_aspect_ratio) / max(0.5, lost_track.last_aspect_ratio) > 0.25
    is_partial = (not is_border_exit_long) and (eff_dist <= near_radius) and (
        is_interacting or ar_changed or conf < 0.55 or lost_track.lost_elapsed_sec <= 3.0
    )
    eff_sim, req_thresh = _resolve_sim_and_threshold(
        mb.extractor.uses_deep_embedding, sim_global, sim_top2,
        mb.similarity_thresh, mb.partial_sim_thresh, is_border_exit_long,
        cid == lost_id, is_partial, eff_dist, near_radius, max_dist,
    )
    if prior_lost_alive and lost_id != cid:
        req_thresh = min(0.92, req_thresh + 0.12)
    prox_bonus = 0.0 if is_border_exit_long else 0.04 * max(0.0, 1.0 - eff_dist / max(1.0, max_dist))
    same_id_bonus = 0.05 if (had_prior and cid == lost_id and not is_border_exit_long) else 0.0
    composite = eff_sim + prox_bonus + same_id_bonus + head_bonus
    return composite, eff_sim, lost_id, best_anchor, eff_dist, req_thresh


def score_against_waiting_pool(
    mb: Any,
    cand_feat_getter: Callable[[str], Optional[np.ndarray]],
    bbox: Tuple[int, int, int, int],
    center: Tuple[float, float],
    conf: float,
    is_interacting: bool,
    cid: int,
    had_prior: bool,
    frame_idx: int,
    max_extrap: int,
    frame_diag: float,
    current_frame_canonical_ids: Set[int],
    include_dormant: bool = False,
    head_anchor: Optional[Tuple[float, float]] = None,
    cand_parts: Optional[np.ndarray] = None,
    cand_vis: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[float, float, int, int, float, float]], List[Tuple[float, float, int, float]]]:
    """Chấm điểm ứng viên đối với `lost_tracks` (và tùy chọn `dormant_tracks`)."""
    passing: List[Tuple[float, float, int, int, float, float]] = []
    all_scores: List[Tuple[float, float, int, float]] = []
    cand_ar, attn_mode = bbox_aspect_ratio(bbox), getattr(mb, "attention_mode", "mini_attn")
    h_now = head_anchor if head_anchor is not None else ((bbox[0] + bbox[2]) * 0.5, bbox[1] + 0.175 * (bbox[3] - bbox[1]))
    pool_items: List[Tuple[int, TrackMemory]] = list(mb.lost_tracks.items())
    if include_dormant and mb.dormant_tracks:
        pool_items.extend((did, dtr) for did, dtr in mb.dormant_tracks.items() if did > 0 and did not in mb.lost_tracks)
    prior_lost_alive = bool(had_prior and (cid in mb.lost_tracks or (include_dormant and cid in mb.dormant_tracks)))

    for lost_id, lost_track in pool_items:
        if lost_id < 0 or lost_id in current_frame_canonical_ids:
            continue
        if mb.mode == "locked_only" and mb.locked_target_id is not None and lost_id != mb.locked_target_id:
            continue
        feat_aligned = cand_feat_getter(lost_track.slicing_mode)
        if feat_aligned is None or feat_aligned.size == 0:
            continue
        scored = _score_single_waiting_track(
            mb, lost_id, lost_track, feat_aligned, center, conf, cand_ar, attn_mode, h_now,
            is_interacting, cid, had_prior, prior_lost_alive, frame_idx, max_extrap, frame_diag,
            cand_parts, cand_vis,
        )
        if scored is None:
            continue
        composite, eff_sim, _, best_anchor, eff_dist, req_thresh = scored
        all_scores.append((composite, eff_sim, lost_id, req_thresh))
        if eff_sim >= req_thresh:
            passing.append((composite, eff_sim, lost_id, best_anchor, eff_dist, req_thresh))

    passing.sort(key=lambda t: t[0], reverse=True)
    all_scores.sort(key=lambda t: t[0], reverse=True)
    return passing, all_scores
