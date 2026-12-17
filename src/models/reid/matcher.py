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
from src.models.reid.prototype_gallery import TrackMemory


def compute_ambiguity_margin(
    passing: List[Tuple[float, float, int, int, float, float]],
    all_scores: List[Tuple[float, float, int, float]],
) -> Tuple[float, Optional[int], float]:
    """Tính biên chênh lệch nhất–nhì, loại trừ chính `best_lid` (chống lỗi tự so `#58 vs #58`)."""
    best_comp, _, best_lid, *_ = passing[0]
    other_candidates: List[Tuple[float, int]] = [
        (comp, lid) for (comp, _eff, lid, _anc, _dst, _rt) in passing if lid != best_lid
    ]
    if not other_candidates:
        other_candidates = [
            (comp, lid) for (comp, eff_s, lid, rt) in all_scores if lid != best_lid and eff_s >= (rt - 0.04)
        ]
    if not other_candidates:
        return 1.0, None, 0.0
    other_candidates.sort(key=lambda x: x[0], reverse=True)
    second_score, second_lid = other_candidates[0]
    return float(best_comp - second_score), int(second_lid), float(second_score)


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
) -> Tuple[List[Tuple[float, float, int, int, float, float]], List[Tuple[float, float, int, float]]]:
    """Chấm điểm ứng viên đối với `lost_tracks` (và tùy chọn `dormant_tracks`)."""
    passing: List[Tuple[float, float, int, int, float, float]] = []
    all_scores: List[Tuple[float, float, int, float]] = []
    cand_ar = bbox_aspect_ratio(bbox)
    pool_items: List[Tuple[int, TrackMemory]] = list(mb.lost_tracks.items())
    if include_dormant and mb.dormant_tracks:
        pool_items.extend((did, dtr) for did, dtr in mb.dormant_tracks.items() if did > 0 and did not in mb.lost_tracks)
    prior_lost_alive = bool(
        had_prior and (cid in mb.lost_tracks or (include_dormant and cid in mb.dormant_tracks))
    )

    for lost_id, lost_track in pool_items:
        if lost_id < 0 or lost_id in current_frame_canonical_ids:
            continue
        if mb.mode == "locked_only" and mb.locked_target_id is not None and lost_id != mb.locked_target_id:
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
        max_dist = compute_spatial_limit(lost_track, mb.max_spatial_distance, mb.border_exit_no_prox_sec, frame_diag)
        if dist > max_dist:
            continue

        is_border_exit_long = bool(lost_track.exited_border and lost_track.lost_elapsed_sec > mb.border_exit_no_prox_sec)
        near_radius = max(90.0, 1.0 * lost_track.last_box_size)
        ar_changed = abs(cand_ar - lost_track.last_aspect_ratio) / max(0.5, lost_track.last_aspect_ratio) > 0.25
        is_partial = (not is_border_exit_long) and (dist <= near_radius) and (
            is_interacting or ar_changed or conf < 0.55 or lost_track.lost_elapsed_sec <= 3.0
        )

        eff_sim, req_thresh = _resolve_sim_and_threshold(
            mb.extractor.uses_deep_embedding, sim_global, sim_top2,
            mb.similarity_thresh, mb.partial_sim_thresh, is_border_exit_long,
            cid == lost_id, is_partial, dist, near_radius, max_dist,
        )
        if prior_lost_alive and lost_id != cid:
            req_thresh = min(0.92, req_thresh + 0.12)

        prox_bonus = 0.0 if is_border_exit_long else 0.04 * max(0.0, 1.0 - dist / max(1.0, max_dist))
        same_id_bonus = 0.05 if (had_prior and cid == lost_id and not is_border_exit_long) else 0.0
        composite = eff_sim + prox_bonus + same_id_bonus
        all_scores.append((composite, eff_sim, lost_id, req_thresh))
        if eff_sim >= req_thresh:
            passing.append((composite, eff_sim, lost_id, best_anchor, dist, req_thresh))

    passing.sort(key=lambda t: t[0], reverse=True)
    all_scores.sort(key=lambda t: t[0], reverse=True)
    return passing, all_scores


def find_dormant_short_gap_match(
    mb: Any,
    frame: np.ndarray,
    cand: Dict[str, Any],
    current_frame_canonical_ids: Set[int],
) -> Optional[int]:
    """Tìm ứng viên phục hồi im lặng trong `dormant_tracks` (`<= 0.35s`)."""
    cid, bbox, center = cand["canonical_id"], cand["bbox"], cand["center"]
    if cid in mb.dormant_tracks and cid not in current_frame_canonical_ids:
        dtr = mb.dormant_tracks[cid]
        dist_d = float(np.hypot(center[0] - dtr.last_center[0], center[1] - dtr.last_center[1]))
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
        if iou_d < 0.35 and dist_d > max(55.0, 0.55 * dtr.last_box_size):
            continue
        f_use = cand["feat_by_mode"].get(dtr.slicing_mode)
        if f_use is None and cand["feat"] is not None:
            if mb.extractor.uses_deep_embedding:
                f_use = cand["feat"]
            else:
                f_use = mb.extractor.extract(frame, bbox, mode_override=dtr.slicing_mode)
                cand["feat_by_mode"][dtr.slicing_mode] = f_use
        sim_d = dtr.compute_similarity(f_use) if f_use is not None else 0.0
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
        reacq_p.update(None, cand["bbox"], frame_idx, allow_feature_update=False, is_border_clipped=True)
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
    if not reid_indices or not (mb.lost_tracks or any(d > 0 for d in mb.dormant_tracks)):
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
            cand["canonical_id"], cand["had_prior_remap"], frame_idx, max_extrap, frame_diag, current_ids, include_dormant=True,
        )
        if not passing:
            max_eff = max((eff_s for (_c, eff_s, _l, _rt) in all_scores), default=0.0)
            if has_border_exited and max_eff >= (mb.similarity_thresh - 0.12):
                defer_to_tentative.add(idx_pos)
            continue

        best_lid = passing[0][2]
        best_tr = mb.lost_tracks.get(best_lid) or mb.dormant_tracks.get(best_lid)
        margin, second_lid, _ = compute_ambiguity_margin(passing, all_scores)
        if (best_tr is not None and best_tr.exited_border and mb.tentative_min_clean > 1) or (
            second_lid is not None and margin < mb.ambiguity_margin
        ):
            defer_to_tentative.add(idx_pos)
            continue
        candidate_pairs.extend((comp, eff_s, idx_pos, lid, anc, dst, rt) for comp, eff_s, lid, anc, dst, rt in passing)

    for _, eff_sim, idx_pos, lost_id, best_anchor, dist_px, req_t in solve_hungarian_reid(candidate_pairs):
        _commit_immediate_reid_match(mb, cands[idx_pos], idx_pos, lost_id, eff_sim, best_anchor, dist_px, req_t, frame_idx, results, current_ids, frame_events)
    return defer_to_tentative
