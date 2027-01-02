"""
Tầng Model — Bộ giải bài toán gán khớp 1-1 Hungarian, đối khớp Re-ID tức thời và
phục hồi ngắn hạn im lặng từ vùng đệm `dormant_tracks` (`<= 0.35s`).
Re-export đầy đủ các hàm chấm điểm/cụm bản sao từ `scoring.py` để bảo toàn 100% tương thích ngược.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from src.models.geometry import compute_iou
from src.models.reid.scoring import (
    _compute_head_cue,
    _lookup_waiting_track,
    _resolve_sim_and_threshold,
    _track_feature_matrix,
    compute_ambiguity_margin,
    cross_track_similarity,
    filter_clone_siblings,
    is_clone_pair,
    score_against_waiting_pool,
)

__all__ = [
    "_compute_head_cue",
    "_lookup_waiting_track",
    "_resolve_sim_and_threshold",
    "_track_feature_matrix",
    "compute_ambiguity_margin",
    "cross_track_similarity",
    "filter_clone_siblings",
    "find_dormant_short_gap_match",
    "is_clone_pair",
    "match_immediate_reid",
    "recover_dormant_short_gap",
    "score_against_waiting_pool",
    "solve_hungarian_reid",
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


def find_dormant_short_gap_match(
    mb: Any,
    frame: np.ndarray,
    cand: Dict[str, Any],
    current_frame_canonical_ids: Set[int],
    head_anchor: Optional[Tuple[float, float]] = None,
    geometry_only: bool = False,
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

    if geometry_only:
        best_geo_id: Optional[int] = None
        best_iou = 0.45
        for did, dtr in mb.dormant_tracks.items():
            if did <= 0 or did in current_frame_canonical_ids:
                continue
            iou_d = compute_iou(bbox, dtr.last_bbox)
            if iou_d >= best_iou:
                best_iou, best_geo_id = iou_d, did
        return best_geo_id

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


def recover_dormant_short_gap(
    mb: Any,
    frame: np.ndarray,
    frame_idx: int,
    reid_indices: List[int],
    cands: List[Dict[str, Any]],
    results: List[Optional[Dict[str, Any]]],
    current_ids: Set[int],
    frame_events: List[Dict[str, Any]],
    geometry_only: bool = False,
) -> List[int]:
    """Khôi phục im lặng các ứng viên vừa biến mất ngắn hạn trong `dormant_tracks`."""
    if not reid_indices or not mb.dormant_tracks:
        return reid_indices
    remaining: List[int] = []
    for idx_pos in reid_indices:
        cand = cands[idx_pos]
        matched_did = find_dormant_short_gap_match(
            mb, frame, cand, current_ids, head_anchor=cand.get("head_anchor"), geometry_only=geometry_only
        )
        if matched_did is None:
            remaining.append(idx_pos)
            continue
        dtr = mb.dormant_tracks.pop(matched_did)
        f_upd = None if (geometry_only or cand["from_unmasked_cache"]) else cand["feat_by_mode"].get(dtr.slicing_mode, cand["feat"])
        allow_upd = bool((not geometry_only) and cand["is_clean"] and mb.last_pan_mag <= 25.0)
        other_sim = (
            mb._max_other_active_sim(matched_did, f_upd, slicing_mode=dtr.slicing_mode)
            if (allow_upd and f_upd is not None)
            else 0.0
        )
        p_ev = dtr.update(
            f_upd, cand["bbox"], frame_idx, allow_feature_update=allow_upd,
            slicing_mode=dtr.slicing_mode, other_active_max_sim=other_sim,
            inter_margin=mb.proto_inter_margin, quality_score=cand["q_score"],
            is_border_clipped=cand["is_border_clipped"], conf=cand["conf"],
            ema_scale=cand.get("ema_scale", 1.0), head_anchor=cand.get("head_anchor"),
            part_vectors=None if (not allow_upd or cand["from_unmasked_cache"]) else cand.get("part_vecs"),
            part_vis=None if (not allow_upd or cand["from_unmasked_cache"]) else cand.get("part_vis"),
        )
        if p_ev is not None:
            frame_events.append(p_ev)
        mb.active_tracks[matched_did] = dtr
        mb.id_remap_table[cand["raw_id"]] = matched_did
        current_ids.add(matched_did)
        mb.total_dormant_recoveries += 1
        cand["canonical_id"] = cand["track_id"] = matched_did
        cand["reacquired"] = False
        results[idx_pos] = cand
    return remaining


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
