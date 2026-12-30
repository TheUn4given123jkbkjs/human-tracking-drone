"""
Tầng Model — Bộ chấm điểm Re-ID thích nghi (Border-Exit vs In-Frame Occlusion),
kiểm tra biên chênh lệch nhất–nhì (`compute_ambiguity_margin`), giải bài toán gán khớp 1-1 Hungarian
và phục hồi ngắn hạn im lặng từ vùng đệm `dormant_tracks` (`<= 0.35s`).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import numpy as np

from src.models.geometry import bbox_aspect_ratio, compute_iou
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


def solve_hungarian_reid(
    candidate_pairs: List[Tuple[float, float, int, int, int, float, float]],
) -> List[Tuple[float, float, int, int, int, float, float]]:
    """Giải bài toán gán khớp 1-1 tối ưu toàn cục bằng thuật toán Hungarian (`linear_sum_assignment`)."""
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
            if rec[2] not in used_c and rec[3] not in used_l:
                used_c.add(rec[2])
                used_l.add(rec[3])
                matched_records.append(rec)
    return matched_records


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
    cand_parts: Optional[np.ndarray] = None, cand_vis: Optional[np.ndarray] = None,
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
        max_dist = max(compute_spatial_limit(lost_track, mb.max_spatial_distance, mb.border_exit_no_prox_sec, frame_diag), 0.95 * frame_diag if getattr(lost_track, "exited_by_camera_pan", False) else 0.0)
        if eff_dist > max_dist:
            continue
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
        all_scores.append((composite, eff_sim, lost_id, req_thresh))
        if eff_sim >= req_thresh:
            passing.append((composite, eff_sim, lost_id, best_anchor, eff_dist, req_thresh))

    passing.sort(key=lambda t: t[0], reverse=True)
    all_scores.sort(key=lambda t: t[0], reverse=True)
    return passing, all_scores


def find_dormant_short_gap_match(
    mb: Any,
    frame: np.ndarray,
    cand: Dict[str, Any],
    current_frame_canonical_ids: Set[int],
    head_anchor: Optional[Tuple[float, float]] = None,
) -> Optional[int]:
    """Tìm ứng viên phục hồi im lặng trong `dormant_tracks` (`<= 0.35s`)."""
    cid, bbox, center = cand["canonical_id"], cand["bbox"], cand["center"]
    h_now = head_anchor if head_anchor is not None else cand.get("head_anchor")
    if h_now is None:
        h_now = ((bbox[0] + bbox[2]) * 0.5, bbox[1] + 0.175 * (bbox[3] - bbox[1]))
    if cid in mb.dormant_tracks and cid not in current_frame_canonical_ids:
        dtr = mb.dormant_tracks[cid]
        dist_d = float(np.hypot(center[0] - dtr.last_center[0], center[1] - dtr.last_center[1]))
        head_d, _ = _compute_head_cue(dtr, h_now, dtr.exited_border)
        if not dtr.exited_border and head_d < dist_d:
            dist_d = head_d
        if compute_iou(bbox, dtr.last_bbox) >= 0.25 or dist_d <= max(70.0, 0.85 * dtr.last_box_size):
            return cid

    best_did: Optional[int] = None
    best_score = -1.0
    min_dormant_sim = max(0.32, mb.similarity_thresh - 0.20)
    for did, dtr in mb.dormant_tracks.items():
        if did in current_frame_canonical_ids:
            continue
        iou_d = compute_iou(bbox, dtr.last_bbox)
        dist_d = float(np.hypot(center[0] - dtr.last_center[0], center[1] - dtr.last_center[1]))
        head_d, _ = _compute_head_cue(dtr, h_now, dtr.exited_border)
        if not dtr.exited_border and head_d < dist_d:
            dist_d = head_d
        if iou_d < 0.35 and dist_d > max(55.0, 0.55 * dtr.last_box_size):
            continue
        f_use = cand["feat_by_mode"].get(dtr.slicing_mode)
        if f_use is None and cand["feat"] is not None:
            if mb.extractor.uses_deep_embedding:
                f_use = cand["feat"]
            else:
                f_use = mb.extractor.extract(frame, bbox, mode_override=dtr.slicing_mode)
                cand["feat_by_mode"][dtr.slicing_mode] = f_use
        sim_d = (
            dtr.compute_similarity(
                f_use, cand_parts=cand.get("part_vecs"), cand_vis=cand.get("part_vis"),
                attention_mode=getattr(mb, "attention_mode", "mini_attn"),
            )
            if f_use is not None else 0.0
        )
        if sim_d >= min_dormant_sim and (iou_d + 0.5 * sim_d) > best_score:
            best_score = iou_d + 0.5 * sim_d
            best_did = did
    return best_did


def _commit_immediate_reid_match(
    mb: Any,
    cand: Dict[str, Any],
    idx_pos: int,
    lost_id: int,
    eff_sim: float,
    best_anchor: int,
    dist_px: float,
    req_t: float,
    frame_idx: int,
    results: List[Optional[Dict[str, Any]]],
    current_ids: Set[int],
    frame_events: List[Dict[str, Any]],
) -> None:
    reacquired_track, _ = mb._pop_waiting_track(lost_id)
    if reacquired_track is None:
        return
    raw_id = cand["raw_id"]
    prev_mapped = mb.id_remap_table.get(raw_id)
    reacquired_track.exited_border = reacquired_track.tentative_reid_active = False
    f_upd = None if cand["from_unmasked_cache"] else cand["feat_by_mode"].get(reacquired_track.slicing_mode, cand["feat"])
    other_sim = (
        mb._max_other_active_sim(lost_id, f_upd, slicing_mode=reacquired_track.slicing_mode)
        if (cand["is_clean"] and f_upd is not None)
        else 0.0
    )
    p_ev = reacquired_track.update(
        f_upd, cand["bbox"], frame_idx, allow_feature_update=cand["is_clean"],
        slicing_mode=reacquired_track.slicing_mode, other_active_max_sim=other_sim,
        inter_margin=mb.proto_inter_margin, quality_score=cand["q_score"],
        is_border_clipped=cand["is_border_clipped"],
        ema_scale=cand.get("ema_scale", 1.0), head_anchor=cand.get("head_anchor"),
        part_vectors=None if cand["from_unmasked_cache"] else cand.get("part_vecs"),
        part_vis=None if cand["from_unmasked_cache"] else cand.get("part_vis"),
    )
    if p_ev is not None:
        frame_events.append(p_ev)

    mb.active_tracks[lost_id] = reacquired_track
    mb.id_remap_table[raw_id] = lost_id
    current_ids.add(lost_id)
    mb.total_reacquired_count += 1
    mb.reacquired_events.append({"frame": frame_idx, "raw_id": raw_id, "canonical_id": lost_id, "sim": round(float(eff_sim), 4), "matched_proto_frame": best_anchor})
    if prev_mapped is not None and prev_mapped != lost_id:
        mb.total_remap_changes += 1
        frame_events.append({
            "type": "REMAP_CHANGE", "f": frame_idx, "raw_id": raw_id, "old_id": prev_mapped,
            "track_id": lost_id, "sim": round(float(eff_sim), 3), "dist": round(dist_px, 1), "matched_proto_frame": best_anchor,
            "detail": f"raw#{raw_id} đổi #{prev_mapped}→#{lost_id} (sim={eff_sim:.2f}>={req_t:.2f}, dist={dist_px:.0f}px, proto=f{best_anchor})",
        })
    else:
        frame_events.append({
            "type": "REID_OK", "f": frame_idx, "raw_id": raw_id, "track_id": lost_id,
            "sim": round(float(eff_sim), 3), "dist": round(dist_px, 1), "matched_proto_frame": best_anchor,
            "detail": f"raw#{raw_id}→#{lost_id} khớp proto f{best_anchor} (sim={eff_sim:.2f}>={req_t:.2f}, dist={dist_px:.0f}px)",
        })
    cand.update({"canonical_id": lost_id, "track_id": lost_id, "reacquired": True, "sim": float(eff_sim), "matched_proto_frame": best_anchor})
    results[idx_pos] = cand


def _try_border_same_id_rescue(
    mb: Any, cand: Dict[str, Any], idx_pos: int, frame_idx: int,
    results: List[Optional[Dict[str, Any]]], current_ids: Set[int],
) -> bool:
    cid_p = cand["canonical_id"]
    if not (cand["had_prior_remap"] and cid_p in mb.lost_tracks and cid_p not in current_ids):
        return False
    ltr_p = mb.lost_tracks[cid_p]
    dist_p = float(np.hypot(cand["center"][0] - ltr_p.last_center[0], cand["center"][1] - ltr_p.last_center[1]))
    if dist_p <= max(50.0, 0.50 * ltr_p.last_box_size) or compute_iou(cand["bbox"], ltr_p.last_bbox) >= 0.30:
        reacq_p = mb.lost_tracks.pop(cid_p)
        reacq_p.update(
            None, cand["bbox"], frame_idx, allow_feature_update=False,
            is_border_clipped=True, head_anchor=cand.get("head_anchor"),
        )
        mb.active_tracks[cid_p] = reacq_p
        current_ids.add(cid_p)
        cand["canonical_id"] = cand["track_id"] = cid_p
        results[idx_pos] = cand
        return True
    return False


def match_immediate_reid(
    mb: Any,
    frame: np.ndarray,
    frame_idx: int,
    reid_indices: List[int],
    cands: List[Dict[str, Any]],
    results: List[Optional[Dict[str, Any]]],
    current_ids: Set[int],
    frame_events: List[Dict[str, Any]],
    max_extrap: int,
    frame_diag: float,
) -> Set[int]:
    """Đối khớp Re-ID tức thời cho các ứng viên sạch bên trong khung hình bằng Hungarian."""
    defer_to_tentative: Set[int] = set()
    has_cold = bool(getattr(getattr(mb, "consolidator", None), "cold_archive", None))
    if not reid_indices or not (mb.lost_tracks or any(d > 0 for d in mb.dormant_tracks) or has_cold):
        return defer_to_tentative

    candidate_pairs: List[Tuple[float, float, int, int, int, float, float]] = []
    has_border_exited = any(
        tr.exited_border for lid, tr in list(mb.lost_tracks.items()) + list(mb.dormant_tracks.items())
        if lid > 0 and lid not in current_ids
    )

    for idx_pos in reid_indices:
        cand = cands[idx_pos]
        if cand["is_border_clipped"]:
            if not _try_border_same_id_rescue(mb, cand, idx_pos, frame_idx, results, current_ids):
                defer_to_tentative.add(idx_pos)
            continue
        if not cand["is_clean"] and has_border_exited:
            defer_to_tentative.add(idx_pos)
            continue

        def _c_getter(req_mode: str, _c=cand):
            fa = _c["feat_by_mode"].get(req_mode)
            if fa is None:
                fa = _c["feat"] if mb.extractor.uses_deep_embedding else mb.extractor.extract(frame, _c["bbox"], mode_override=req_mode)
                _c["feat_by_mode"][req_mode] = fa
            return fa

        passing, all_scores = score_against_waiting_pool(
            mb, _c_getter, cand["bbox"], cand["center"], cand["conf"], cand["is_interacting"],
            cand["canonical_id"], cand["had_prior_remap"], frame_idx, max_extrap, frame_diag, current_ids,
            include_dormant=True, head_anchor=cand.get("head_anchor"),
            cand_parts=cand.get("part_vecs"), cand_vis=cand.get("part_vis"),
        )
        if not passing:
            max_eff = max((eff_s for (_c, eff_s, _l, _rt) in all_scores), default=0.0)
            if has_border_exited and max_eff >= (mb.similarity_thresh - 0.12):
                defer_to_tentative.add(idx_pos)
            continue

        margin, second_lid, _ = compute_ambiguity_margin(passing, all_scores, mb=mb)
        best_lid = passing[0][2]
        best_tr = _lookup_waiting_track(mb, best_lid)
        if (best_tr is not None and best_tr.exited_border and mb.tentative_min_clean > 1) or (
            second_lid is not None and margin < mb.ambiguity_margin
        ):
            defer_to_tentative.add(idx_pos)
            continue
        for comp, eff_s, lid, anc, dst, rt in passing:
            if lid != best_lid and best_tr is not None and is_clone_pair(best_tr, _lookup_waiting_track(mb, lid)):
                continue
            candidate_pairs.append((comp, eff_s, idx_pos, lid, anc, dst, rt))

    for _, eff_sim, idx_pos, lost_id, best_anchor, dist_px, req_t in solve_hungarian_reid(candidate_pairs):
        _commit_immediate_reid_match(mb, cands[idx_pos], idx_pos, lost_id, eff_sim, best_anchor, dist_px, req_t, frame_idx, results, current_ids, frame_events)
    if has_cold:
        mb.consolidator.try_immediate_cold_recovery(mb, reid_indices, cands, results, current_ids, frame_idx, frame_events, defer_to_tentative)
    return defer_to_tentative
