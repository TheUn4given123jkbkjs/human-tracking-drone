"""
Tầng Model — Vòng đời Chốt Tentative Re-ID, Khởi sinh Track Mới & Xoay vòng/Giải phóng Pool
(`Active -> Dormant -> Lost -> Expired`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from src.models.geometry import compute_iou
from src.models.reid.crop_quality import is_exiting_border
from src.models.reid.matcher import (
    compute_ambiguity_margin,
    filter_clone_siblings,
    score_against_waiting_pool,
    solve_hungarian_reid,
)
from src.models.reid.prototype_gallery import TrackMemory


def promote_provisional_to_canonical(
    mb: Any,
    prov_cid: int,
    frame_idx: int,
    raw_id: Optional[int],
    frame_events: List[Dict[str, Any]],
    det_result: Optional[Dict[str, Any]],
    current_frame_canonical_ids: Set[int],
) -> int:
    if prov_cid >= 0:
        return prov_cid
    tr = mb.active_tracks.pop(prov_cid, None)
    if tr is None:
        return prov_cid
    real_cid = mb.next_canonical_id
    mb.next_canonical_id += 1
    tr.track_id = real_cid
    tr.tentative_reid_active = False
    tr.tentative_clean_feats.clear()
    mb.active_tracks[real_cid] = tr
    current_frame_canonical_ids.discard(prov_cid)
    current_frame_canonical_ids.add(real_cid)
    for r_k, c_v in list(mb.id_remap_table.items()):
        if c_v == prov_cid:
            mb.id_remap_table[r_k] = real_cid
    if raw_id is not None:
        mb.id_remap_table[raw_id] = real_cid
    mb.last_promoted_ids.append((int(prov_cid), int(real_cid)))
    if det_result is not None:
        det_result["canonical_id"] = det_result["track_id"] = real_cid
    frame_events.append({
        "type": "NEW_ID", "f": frame_idx, "raw_id": raw_id, "track_id": real_cid,
        "anchor_frame": tr.first_seen_frame,
        "detail": f"Xác nhận #{real_cid} từ tạm {prov_cid} (raw#{raw_id}, anchor=f{tr.first_seen_frame}, protos={len(tr.prototypes)})",
    })
    return real_cid


def _commit_tentative_match(
    mb: Any,
    det_idx: int,
    lost_id: int,
    eff_sim: float,
    best_anchor: int,
    dist_px: float,
    req_t: float,
    tent_item: Tuple[int, np.ndarray, float],
    raw_id: int,
    frame_idx: int,
    results: List[Optional[Dict[str, Any]]],
    current_ids: Set[int],
    frame_events: List[Dict[str, Any]],
) -> None:
    prov_cid, q_vec, avg_q = tent_item
    reacq, was_dorm = mb._pop_waiting_track(lost_id)
    prov_tr = mb.active_tracks.pop(prov_cid, None)
    if reacq is None or prov_tr is None:
        if prov_tr is not None:
            mb.active_tracks[prov_cid] = prov_tr
        if reacq is not None:
            (mb.dormant_tracks if was_dorm else mb.lost_tracks)[lost_id] = reacq
        return
    n_clean = len(prov_tr.tentative_clean_feats)
    current_ids.discard(prov_cid)
    reacq.exited_border = reacq.exited_by_camera_pan = reacq.tentative_reid_active = False
    reacq.tentative_clean_feats.clear()
    p_ev = reacq.update(
        q_vec, prov_tr.last_bbox, frame_idx, allow_feature_update=(getattr(mb, "last_pan_mag", 0.0) <= 25.0), slicing_mode=reacq.slicing_mode,
        other_active_max_sim=mb._max_other_active_sim(lost_id, q_vec, slicing_mode=reacq.slicing_mode),
        inter_margin=mb.proto_inter_margin, quality_score=avg_q, is_border_clipped=False, head_anchor=prov_tr.last_head_anchor,
    )
    if p_ev is not None:
        frame_events.append(p_ev)

    mb.active_tracks[lost_id] = reacq
    mb.id_remap_table[raw_id] = lost_id
    mb.last_promoted_ids.append((int(prov_cid), int(lost_id)))
    for r_k, c_v in list(mb.id_remap_table.items()):
        if c_v == prov_cid:
            mb.id_remap_table[r_k] = lost_id

    current_ids.add(lost_id)
    mb.total_reacquired_count += 1
    mb.reacquired_events.append({"frame": frame_idx, "raw_id": raw_id, "canonical_id": lost_id, "sim": round(float(eff_sim), 4), "matched_proto_frame": best_anchor})
    frame_events.append({
        "type": "REID_OK", "f": frame_idx, "raw_id": raw_id, "track_id": lost_id,
        "sim": round(float(eff_sim), 3), "dist": round(dist_px, 1), "matched_proto_frame": best_anchor,
        "detail": f"raw#{raw_id}→#{lost_id} chốt sau {n_clean}f sạch (proto=f{best_anchor}, sim={eff_sim:.2f}>={req_t:.2f}, dist={dist_px:.0f}px)",
    })
    if results[det_idx] is not None:
        results[det_idx].update({"canonical_id": lost_id, "track_id": lost_id, "reacquired": True, "sim": float(eff_sim), "matched_proto_frame": best_anchor})


def confirm_tentative_reid(
    mb: Any,
    frame: np.ndarray,
    frame_idx: int,
    tentative_ready: List[Tuple[int, int]],
    raw_detections: List[Dict[str, Any]],
    interacting: List[bool],
    results: List[Optional[Dict[str, Any]]],
    current_ids: Set[int],
    frame_events: List[Dict[str, Any]],
    max_extrap: int,
    frame_diag: float,
) -> None:
    if not tentative_ready or not (mb.lost_tracks or any(d > 0 for d in mb.dormant_tracks)):
        return
    tent_pairs: List[Tuple[float, float, int, int, int, float, float]] = []
    tent_lookup: Dict[int, Tuple[int, np.ndarray, float]] = {}

    for det_idx, prov_cid in tentative_ready:
        prov_tr = mb.active_tracks.get(prov_cid)
        if prov_tr is None or not prov_tr.tentative_clean_feats:
            continue
        weights = [max(0.2, float(fq)) for _, fq in prov_tr.tentative_clean_feats]
        acc = sum(w * fv for (fv, _), w in zip(prov_tr.tentative_clean_feats, weights))
        norm = float(np.linalg.norm(acc))
        if norm <= 1e-6:
            continue
        q_vec = acc / norm
        tent_lookup[det_idx] = (prov_cid, q_vec, sum(weights) / float(len(weights)))

        def _t_getter(req_mode: str, _v=q_vec, _b=prov_tr.last_bbox, _m=prov_tr.slicing_mode):
            return _v if (mb.extractor.uses_deep_embedding or req_mode == _m) else mb.extractor.extract(frame, _b, mode_override=req_mode)

        passing, all_scores = score_against_waiting_pool(
            mb, _t_getter, prov_tr.last_bbox, prov_tr.last_center, float(raw_detections[det_idx]["conf"]),
            interacting[det_idx], -1, False, frame_idx, max_extrap, frame_diag, current_ids, include_dormant=True, head_anchor=prov_tr.last_head_anchor,
        )
        raw_id = raw_detections[det_idx]["raw_id"]
        if not passing:
            if len(prov_tr.tentative_clean_feats) >= mb.tentative_max_frames:
                prov_tr.tentative_reid_active = False
                prov_tr.tentative_clean_feats.clear()
                if prov_cid < 0:
                    promote_provisional_to_canonical(mb, prov_cid, frame_idx, raw_id, frame_events, results[det_idx], current_ids)
            continue

        margin, second_lid, second_score = compute_ambiguity_margin(passing, all_scores, mb=mb)
        n_cl, strong_amb = len(prov_tr.tentative_clean_feats), passing[0][1] >= 0.62
        if second_lid is not None and margin < mb.ambiguity_margin and not (strong_amb and n_cl >= mb.tentative_max_frames + 10 and margin >= 0.025):
            mb.total_ambiguous_skips += 1
            if not prov_tr.tentative_ambiguous_logged:
                prov_tr.tentative_ambiguous_logged = True
                frame_events.append({
                    "type": "REID_AMBIGUOUS", "f": frame_idx, "track_id": prov_cid,
                    "detail": f"Tạm giữ #{prov_cid} do mơ hồ ứng viên (#{passing[0][2]}={passing[0][0]:.2f} vs #{second_lid}={second_score:.2f}, margin={margin:.2f}<{mb.ambiguity_margin:.2f})",
                })
            if n_cl >= (mb.tentative_max_frames + 12 if strong_amb else mb.tentative_max_frames):
                prov_tr.tentative_reid_active = False
                prov_tr.tentative_clean_feats.clear()
                if prov_cid < 0:
                    promote_provisional_to_canonical(mb, prov_cid, frame_idx, raw_id, frame_events, results[det_idx], current_ids)
            continue
        tent_pairs.extend(
            (comp, eff_s, det_idx, lid, anc, dst, rt)
            for comp, eff_s, lid, anc, dst, rt in filter_clone_siblings(mb, passing)
        )

    for _, eff_sim, det_idx, lost_id, best_anchor, dist_px, req_t in solve_hungarian_reid(tent_pairs):
        _commit_tentative_match(
            mb, det_idx, lost_id, eff_sim, best_anchor, dist_px, req_t,
            tent_lookup[det_idx], raw_detections[det_idx]["raw_id"], frame_idx, results, current_ids, frame_events,
        )


def spawn_unmatched_tracks(
    mb: Any,
    frame_idx: int,
    reid_indices: List[int],
    defer_to_tentative: Set[int],
    cands: List[Dict[str, Any]],
    results: List[Optional[Dict[str, Any]]],
    current_ids: Set[int],
    frame_events: List[Dict[str, Any]],
) -> None:
    for idx_pos in reid_indices:
        if results[idx_pos] is not None:
            continue
        cand = cands[idx_pos]
        raw_id, bbox = cand["raw_id"], cand["bbox"]
        feat_init = None if cand["from_unmasked_cache"] else cand["feat"]
        has_waiting = bool(mb.lost_tracks) or any(d > 0 for d in mb.dormant_tracks) or bool(getattr(getattr(mb, "consolidator", None), "cold_archive", None))
        use_provisional = bool(
            has_waiting and ((idx_pos in defer_to_tentative) or float(getattr(mb, "last_pan_mag", 0.0)) > 25.0 or (not mb.lost_tracks and (cand["is_border_clipped"] or not cand["is_clean"])))
        )

        if use_provisional:
            assigned_id = mb._next_provisional_id
            mb._next_provisional_id -= 1
            mb.id_remap_table[raw_id] = assigned_id
        else:
            assigned_id = mb.next_canonical_id
            mb.next_canonical_id += 1
            mb.id_remap_table[raw_id] = assigned_id

        new_tr = TrackMemory(
            track_id=assigned_id,
            initial_feature=feat_init if feat_init is not None else np.array([], dtype=np.float32),
            initial_bbox=bbox, frame_idx=frame_idx, max_history=mb.max_history,
            slicing_mode=cand["slicing_mode"], proto_dup_thresh=mb.proto_dup_thresh,
            proto_min_thresh=mb.proto_min_thresh, proto_consist_sim=mb.proto_consist_sim,
            initial_quality=cand["q_score"] if cand["is_clean"] else 0.15,
            uses_deep_embedding=mb.extractor.uses_deep_embedding,
            part_vectors=None if cand["from_unmasked_cache"] else cand.get("part_vecs"), part_vis=None if cand["from_unmasked_cache"] else cand.get("part_vis"),
        )
        new_tr.recent_border_clip = bool(cand["is_border_clipped"])
        if cand.get("head_anchor") is not None:
            new_tr.last_head_anchor = cand["head_anchor"]
        if use_provisional:
            new_tr.tentative_reid_active = new_tr.was_tentative = True
            new_tr.tentative_raw_id = raw_id
            if cand["is_clean"] and feat_init is not None and feat_init.size > 0:
                new_tr.tentative_clean_feats.append((feat_init.copy(), cand["q_score"]))
            n_wait = len(mb.lost_tracks) + sum(1 for d in mb.dormant_tracks if d > 0)
            frame_events.append({
                "type": "TENTATIVE_WAIT", "f": frame_idx, "raw_id": raw_id, "track_id": assigned_id,
                "detail": f"Tạm giữ {assigned_id} (raw#{raw_id}) chờ {mb.tentative_min_clean}f sạch trước khi đối khớp {n_wait} track lost/dormant",
            })
        else:
            frame_events.append({
                "type": "NEW_ID", "f": frame_idx, "raw_id": raw_id, "track_id": assigned_id, "anchor_frame": frame_idx,
                "detail": f"Tạo #{assigned_id} (raw#{raw_id}, anchor=f{frame_idx}, mode={cand['slicing_mode']})",
            })
        mb.active_tracks[assigned_id] = new_tr
        current_ids.add(assigned_id)
        cand["canonical_id"] = cand["track_id"] = assigned_id
        results[idx_pos] = cand


def _rotate_active_and_dormant(
    mb: Any, frame_idx: int, step_dt: float, w_img: int, h_img: int,
    current_ids: Set[int], frame_events: List[Dict[str, Any]],
) -> Set[int]:
    newly_moved: Set[int] = set()
    for aid in list(mb.active_tracks.keys()):
        if aid in current_ids:
            continue
        tr = mb.active_tracks.pop(aid)
        tr.lost_frames += 1
        tr.lost_elapsed_sec += step_dt
        tr.exited_by_camera_pan = float(getattr(mb, "last_pan_mag", 0.0)) >= 8.0
        tr.exited_border = False if tr.exited_by_camera_pan else is_exiting_border(tr, w_img, h_img, mb.border_margin_px)
        if mb.dormant_grace_sec > 0.0:
            mb.dormant_tracks[aid] = tr
            newly_moved.add(aid)
        elif aid > 0:
            mb.lost_tracks[aid] = tr
            mb._lost_pool_dirty = True
            newly_moved.add(aid)
        else:
            for rid in [r for r, c in mb.id_remap_table.items() if c == aid]:
                del mb.id_remap_table[rid]

    for did in list(mb.dormant_tracks.keys()):
        if did in newly_moved:
            continue
        dtr = mb.dormant_tracks[did]
        dtr.lost_frames += 1
        dtr.lost_elapsed_sec += step_dt
        if dtr.lost_elapsed_sec <= mb.dormant_grace_sec + 1e-6:
            continue
        mb.dormant_tracks.pop(did, None)
        has_clean = any(p.quality_score >= 0.35 for p in dtr.prototypes)
        is_mature_tent = (dtr.hits >= 15) or (len(dtr.prototypes) >= 2 and dtr.hits >= 10)
        is_glitch = (did < 0 or dtr.was_tentative) and (
            (not is_mature_tent)
            or (dtr.tentative_reid_active and len(dtr.tentative_clean_feats) < mb.tentative_min_clean)
            or not has_clean
        )
        if (not dtr.is_locked) and (is_glitch or (dtr.tentative_reid_active and not has_clean)):
            for rid in [r for r, c in mb.id_remap_table.items() if c == did]:
                del mb.id_remap_table[rid]
            continue
        target_lid = did
        if did < 0:
            target_lid = mb.next_canonical_id
            mb.next_canonical_id += 1
            dtr.track_id = target_lid
            if hasattr(mb, "consolidator"):
                mb.consolidator.register_id(target_lid)
            for rid in [r for r, c in mb.id_remap_table.items() if c == did]:
                mb.id_remap_table[rid] = target_lid
            frame_events.append({
                "type": "NEW_ID", "f": frame_idx, "raw_id": dtr.tentative_raw_id,
                "track_id": target_lid, "anchor_frame": dtr.first_seen_frame,
                "detail": f"Chốt #{target_lid} từ tạm {did} trước khi vào lost ({dtr.hits} hits)",
            })
        dtr.tentative_reid_active = False
        dtr.tentative_clean_feats.clear()
        mb.lost_tracks[target_lid] = dtr
        mb._lost_pool_dirty = True
        newly_moved.add(target_lid)
    return newly_moved


def rotate_and_expire_pools(
    mb: Any, frame_idx: int, step_dt: float, w_img: int, h_img: int,
    current_ids: Set[int], frame_events: List[Dict[str, Any]],
) -> None:
    newly_moved = _rotate_active_and_dormant(mb, frame_idx, step_dt, w_img, h_img, current_ids, frame_events)
    if mb._lost_pool_dirty and len(mb.lost_tracks) >= 2:
        mb._deduplicate_lost_pool(frame_idx, frame_events)

    for lid in list(mb.lost_tracks.keys()):
        if lid in current_ids:
            continue
        if lid not in newly_moved:
            mb.lost_tracks[lid].lost_frames += 1
            mb.lost_tracks[lid].lost_elapsed_sec += step_dt
        tr = mb.lost_tracks[lid]
        if mb.max_lost_sec is not None:
            max_sec = mb.locked_lost_sec if (tr.is_locked and mb.locked_lost_sec is not None) else mb.max_lost_sec
            expired = tr.lost_elapsed_sec > max_sec + 1e-6
        else:
            expired = tr.lost_frames > (mb.max_lost_frames * 3 if tr.is_locked else mb.max_lost_frames)
        if expired:
            frame_events.append({
                "type": "LOST_EXPIRED", "f": frame_idx, "track_id": lid,
                "detail": f"Giải phóng #{lid} sau {tr.lost_elapsed_sec:.1f}s ({len(tr.prototypes)} góc nhìn, exit_border={tr.exited_border})",
            })
            del mb.lost_tracks[lid]
            mb.consolidator.archive_expired_track(lid, tr)
            for rid in [r for r, c in mb.id_remap_table.items() if c == lid]:
                del mb.id_remap_table[rid]
    mb.consolidator.tick_cold_archive(step_dt)


def _extract_shadow_feature(
    mb: Any, frame: np.ndarray, cand: Dict[str, Any], slicing_mode: str, need_fallback: bool
) -> Optional[np.ndarray]:
    f_use = cand["feat_by_mode"].get(slicing_mode)
    if f_use is None and cand["feat"] is not None:
        if mb.extractor.uses_deep_embedding:
            f_use = cand["feat"]
        else:
            f_use = mb.extractor.extract(frame, cand["bbox"], mode_override=slicing_mode)
            cand["feat_by_mode"][slicing_mode] = f_use
    if f_use is None and need_fallback:
        f_use = mb.extractor.extract(frame, cand["bbox"], mode_override=slicing_mode)
    return f_use


def _commit_shadow_bridge(
    mb: Any,
    tr: TrackMemory,
    mapped_cid: int,
    in_dormant: bool,
    idx_pos: int,
    cand: Dict[str, Any],
    frame_idx: int,
    elapsed_sec: float,
    dist: float,
    sim: float,
    results: List[Optional[Dict[str, Any]]],
    current_ids: Set[int],
    frame_events: List[Dict[str, Any]],
) -> None:
    (mb.dormant_tracks if in_dormant else mb.lost_tracks).pop(mapped_cid, None)
    tr.exited_border = tr.exited_by_camera_pan = tr.tentative_reid_active = False
    tr.tentative_clean_feats.clear()
    f_upd = None if cand["from_unmasked_cache"] else cand["feat_by_mode"].get(tr.slicing_mode, cand["feat"])
    other_sim = (
        mb._max_other_active_sim(mapped_cid, f_upd, slicing_mode=tr.slicing_mode)
        if (cand["is_clean"] and f_upd is not None)
        else 0.0
    )
    p_ev = tr.update(
        f_upd, cand["bbox"], frame_idx, allow_feature_update=bool(cand["is_clean"] and getattr(mb, "last_pan_mag", 0.0) <= 25.0),
        slicing_mode=tr.slicing_mode, other_active_max_sim=other_sim,
        inter_margin=mb.proto_inter_margin, quality_score=cand["q_score"],
        is_border_clipped=cand["is_border_clipped"], conf=cand["conf"],
        ema_scale=cand.get("ema_scale", 1.0), head_anchor=cand.get("head_anchor"),
        part_vectors=None if cand["from_unmasked_cache"] else cand.get("part_vecs"), part_vis=None if cand["from_unmasked_cache"] else cand.get("part_vis"),
    )
    if p_ev is not None:
        frame_events.append(p_ev)

    mb.active_tracks[mapped_cid] = tr
    current_ids.add(mapped_cid)
    if in_dormant:
        mb.total_dormant_recoveries += 1
    mb.total_shadow_bridges = getattr(mb, "total_shadow_bridges", 0) + 1
    cand.update({"canonical_id": mapped_cid, "track_id": mapped_cid, "reacquired": False})
    results[idx_pos] = cand
    pool_lbl = "dormant" if in_dormant else "lost"
    frame_events.append({
        "type": "SHADOW_BRIDGE", "f": frame_idx, "raw_id": cand["raw_id"], "track_id": mapped_cid,
        "sim": round(sim, 3) if sim >= 0.0 else None, "dist": round(dist, 1),
        "elapsed_sec": round(elapsed_sec, 3), "from_pool": pool_lbl,
        "detail": (
            f"raw#{cand['raw_id']}→#{mapped_cid} Shadow Bridge "
            f"({pool_lbl}, gap={elapsed_sec:.2f}s, dist={dist:.0f}px, sim={sim:.2f})"
        ),
    })


def try_shadow_bridge_recovery(
    mb: Any,
    frame: np.ndarray,
    frame_idx: int,
    reid_indices: List[int],
    cands: List[Dict[str, Any]],
    results: List[Optional[Dict[str, Any]]],
    current_ids: Set[int],
    frame_events: List[Dict[str, Any]],
    frame_diag: float,
) -> List[int]:
    """Khôi phục trực tiếp qua Shadow Bridge (<= shadow_window_sec) với 4 cổng chống hijack."""
    shadow_win = float(getattr(mb, "shadow_window_sec", 2.0))
    if not reid_indices or shadow_win <= 0.0 or not (mb.dormant_tracks or mb.lost_tracks):
        return reid_indices

    remaining: List[int] = []
    for idx_pos in reid_indices:
        if results[idx_pos] is not None:
            continue
        cand = cands[idx_pos]
        raw_id = cand["raw_id"]
        mapped_cid = mb.id_remap_table.get(raw_id)
        if mapped_cid is None or mapped_cid <= 0 or mapped_cid in mb.active_tracks or mapped_cid in current_ids:
            remaining.append(idx_pos)
            continue

        in_dormant = mapped_cid in mb.dormant_tracks
        tr = mb.dormant_tracks.get(mapped_cid) if in_dormant else mb.lost_tracks.get(mapped_cid)
        if tr is None:
            remaining.append(idx_pos)
            continue

        elapsed_sec = (
            float(tr.lost_elapsed_sec)
            if tr.lost_elapsed_sec > 0.0
            else max(0.0, float(frame_idx - tr.last_seen_frame) / max(1.0, float(mb.assumed_fps)))
        )
        dist = float(np.hypot(cand["center"][0] - tr.last_center[0], cand["center"][1] - tr.last_center[1]))
        r_shadow = max(120.0, 2.2 * float(tr.last_box_size), 0.30 * float(frame_diag))
        spatial_ok = (dist <= r_shadow) or (compute_iou(cand["bbox"], tr.last_bbox) >= 0.15)
        time_ok = elapsed_sec <= (shadow_win + 1e-6)

        if not (time_ok and spatial_ok):
            mb.id_remap_table.pop(raw_id, None)
            cand["had_prior_remap"] = False
            cand["canonical_id"] = cand["track_id"] = -1
            remaining.append(idx_pos)
            continue

        has_proto = bool(tr.prototypes) or (tr.mean_feature.size > 0)
        f_use = _extract_shadow_feature(mb, frame, cand, tr.slicing_mode, need_fallback=has_proto)
        has_feat = (f_use is not None) and (f_use.size > 0) and (float(np.linalg.norm(f_use)) > 1e-6)
        sim_t = float(mb.similarity_thresh)
        req_sanity = max(0.58, sim_t) if (tr.exited_border and elapsed_sec > 0.6) else max(0.42, sim_t - 0.16)
        if has_proto and has_feat:
            sim = float(tr.compute_similarity(f_use, cand_parts=cand.get("part_vecs"), cand_vis=cand.get("part_vis"), attention_mode=getattr(mb, "attention_mode", "mini_attn")))
            app_ok = sim >= req_sanity
        else:
            sim = -1.0
            app_ok = not (tr.exited_border and elapsed_sec > 0.6)

        if not app_ok:
            mb.id_remap_table.pop(raw_id, None)
            cand["had_prior_remap"] = False
            cand["canonical_id"] = cand["track_id"] = -1
            remaining.append(idx_pos)
            continue

        _commit_shadow_bridge(
            mb, tr, mapped_cid, in_dormant, idx_pos, cand, frame_idx,
            elapsed_sec, dist, sim, results, current_ids, frame_events,
        )
    return remaining
