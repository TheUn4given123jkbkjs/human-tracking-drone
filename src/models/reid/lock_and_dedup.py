"""
Tầng Model — Bảo vệ Mục tiêu Đang Khóa (`Target-Lock Active Swap Guard` & `Lock-Anchor Gallery`)
và Khử Bản sao Song sinh trong `lost_tracks` có Bảo vệ Quan hệ Đồng Hiện Diện (`coexisted_ids`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set
import numpy as np

from src.models.geometry import bbox_side_length
from src.models.reid.prototype_gallery import TrackMemory


def refresh_lock_anchors_from_track(lock_anchors: List[np.ndarray], track: TrackMemory) -> None:
    """Khởi tạo Lock-Anchor Gallery từ tối đa 6 prototype sạch nhất của mục tiêu vừa khóa."""
    sorted_p = sorted(track.prototypes, key=lambda p: (p.quality_score, p.count), reverse=True)
    for p in sorted_p:
        if p.vector.size == 0:
            continue
        if len(lock_anchors) >= 6:
            break
        if not any(float(np.dot(p.vector, a)) >= 0.88 for a in lock_anchors if a.size == p.vector.size):
            lock_anchors.append(p.vector.copy())
    if not lock_anchors and track.mean_feature.size > 0:
        lock_anchors.append(track.mean_feature.copy())


def lock_anchor_similarity(lock_anchors: List[np.ndarray], feat: Optional[np.ndarray]) -> float:
    if feat is None or feat.size == 0 or not lock_anchors:
        return 0.0
    best = max((float(np.dot(feat, anc)) for anc in lock_anchors if anc.size == feat.size), default=0.0)
    return max(0.0, min(1.0, best))


def maybe_append_clean_lock_anchor(
    lock_anchors: List[np.ndarray],
    post_overlap_watch: int,
    is_clean: bool,
    q_score: float,
    feat: Optional[np.ndarray],
) -> None:
    """Chỉ bổ sung Lock-Anchor từ frame cô lập cực sạch, không sau giao cắt và khớp anchor hiện hữu >= 0.65."""
    if (
        post_overlap_watch == 0
        and is_clean
        and q_score >= 0.70
        and feat is not None
        and feat.size > 0
        and len(lock_anchors) < 6
    ):
        anc_sim = lock_anchor_similarity(lock_anchors, feat) if lock_anchors else 1.0
        if 0.65 <= anc_sim < 0.88:
            lock_anchors.append(feat.copy())


def _apply_lock_swap_recovery(
    mb: Any,
    frame_idx: int,
    locked_det_idx: int,
    best_o_idx: int,
    sim_locked: float,
    best_o_sim: float,
    results: List[Optional[Dict[str, Any]]],
    frame_events: List[Dict[str, Any]],
) -> None:
    locked_cid = int(mb.locked_target_id)
    l_res, o_res = results[locked_det_idx], results[best_o_idx]
    assert l_res is not None and o_res is not None
    o_cid = int(o_res["track_id"])
    mb.id_remap_table[int(o_res["raw_id"])] = locked_cid
    mb.id_remap_table[int(l_res["raw_id"])] = o_cid

    tr_l, tr_o = mb.active_tracks.get(locked_cid), mb.active_tracks.get(o_cid)
    if tr_l is not None and tr_o is not None:
        tr_l.last_bbox, tr_l.last_center = o_res["bbox"], o_res["center"]
        tr_o.last_bbox, tr_o.last_center = l_res["bbox"], l_res["center"]

    o_res["canonical_id"] = o_res["track_id"] = locked_cid
    o_res["reacquired"] = True
    o_res["sim"] = float(best_o_sim)
    l_res["canonical_id"] = l_res["track_id"] = o_cid
    mb._lock_swap_streak.clear()
    mb.total_lock_swap_recoveries += 1
    frame_events.append({
        "type": "LOCK_SWAP_RECOVERED", "f": frame_idx, "track_id": locked_cid, "other_id": o_cid,
        "sim": round(float(best_o_sim), 3),
        "detail": (
            f"Phát hiện đảo khóa #{locked_cid}↔#{o_cid} "
            f"(sim_locked={sim_locked:.2f} vs sim_other={best_o_sim:.2f}) -> kéo khóa về đúng chủ!"
        ),
    })


def _find_best_swap_neighbor(
    mb: Any,
    frame: np.ndarray,
    neighbor_indices: List[int],
    results: List[Optional[Dict[str, Any]]],
) -> Tuple[Optional[int], float]:
    """Trích xuất OSNet (nếu thiếu) và tìm người lân cận giống Lock-Anchor nhất khi nghi ngờ đảo khóa."""
    miss_idx = [ci for ci in neighbor_indices if results[ci] is not None and results[ci].get("feat") is None]
    if miss_idx:
        miss_boxes = [results[ci]["bbox"] for ci in miss_idx if results[ci] is not None]
        miss_masks = [results[ci].get("mask") for ci in miss_idx if results[ci] is not None]
        has_m = any(m is not None for m in miss_masks)
        miss_feats = mb.extractor.extract_batch(frame, miss_boxes, masks=miss_masks if has_m else None)
        for ci, fv in zip(miss_idx, miss_feats):
            if results[ci] is not None:
                results[ci]["feat"] = fv

    best_o_idx, best_o_sim = None, 0.0
    for ci in neighbor_indices:
        so = lock_anchor_similarity(mb._lock_anchor_protos, results[ci].get("feat") if results[ci] else None)
        if so > best_o_sim:
            best_o_sim, best_o_idx = so, ci
    return best_o_idx, best_o_sim


def run_target_lock_swap_guard(
    mb: Any,
    frame: np.ndarray,
    frame_idx: int,
    results: List[Optional[Dict[str, Any]]],
    interacting: List[bool],
    current_frame_canonical_ids: Set[int],
    frame_events: List[Dict[str, Any]],
) -> None:
    """Phát hiện và tự động kéo khóa về đúng chủ khi tracker đảo ID thầm lặng lúc 2 người giao cắt."""
    if (
        mb.locked_target_id is None
        or mb.locked_target_id not in current_frame_canonical_ids
        or not mb._lock_anchor_protos
    ):
        return
    locked_det_idx = next(
        (idx for idx, r in enumerate(results) if r is not None and r["track_id"] == mb.locked_target_id), None
    )
    if locked_det_idx is None:
        return

    locked_is_inter = bool(interacting[locked_det_idx])
    if locked_is_inter:
        mb._lock_post_overlap_watch = 6
    elif mb._lock_post_overlap_watch > 0:
        mb._lock_post_overlap_watch -= 1
    if not (locked_is_inter or mb._lock_post_overlap_watch > 0 or (frame_idx % 10 == 0)):
        return
    if (
        getattr(mb, "is_focused_lock_active", lambda: False)()
        and (locked_is_inter or mb._lock_post_overlap_watch > 0)
        and (frame_idx % 3 != 0)
        and results[locked_det_idx] is not None
        and results[locked_det_idx].get("feat") is None
    ):
        return

    l_res = results[locked_det_idx]
    assert l_res is not None
    l_size, l_c = bbox_side_length(l_res["bbox"]), l_res["center"]
    neighbors = [
        o_idx for o_idx, o_res in enumerate(results)
        if o_idx != locked_det_idx and o_res is not None and o_res["track_id"] > 0
        and float(np.hypot(o_res["center"][0] - l_c[0], o_res["center"][1] - l_c[1])) <= max(180.0, 2.8 * l_size)
    ]
    if not neighbors:
        return

    if l_res.get("feat") is None:
        l_mask = l_res.get("mask")
        l_res["feat"] = mb.extractor.extract_batch(frame, [l_res["bbox"]], masks=[l_mask] if l_mask is not None else None)[0]
    sim_locked = lock_anchor_similarity(mb._lock_anchor_protos, l_res.get("feat"))
    low_gate, high_gate = max(0.52, mb.similarity_thresh - 0.06), max(0.62, mb.similarity_thresh + 0.02)
    if sim_locked >= low_gate:
        mb._lock_swap_streak.clear()
        return

    best_o_idx, best_o_sim = _find_best_swap_neighbor(mb, frame, neighbors, results)
    if best_o_idx is not None and best_o_sim >= high_gate and (best_o_sim - sim_locked) >= 0.12:
        assert results[best_o_idx] is not None
        o_cid = int(results[best_o_idx]["track_id"])
        streak = mb._lock_swap_streak.get(o_cid, 0) + 1
        mb._lock_swap_streak = {o_cid: streak}
        if streak >= 2 or (best_o_sim - sim_locked) >= 0.22:
            _apply_lock_swap_recovery(mb, frame_idx, locked_det_idx, best_o_idx, sim_locked, best_o_sim, results, frame_events)
    else:
        mb._lock_swap_streak.clear()


def _merge_clone_tracks(mb: Any, keep_id: int, drop_id: int) -> None:
    keep_tr = mb.lost_tracks[keep_id]
    drop_tr = mb.lost_tracks.pop(drop_id)
    for pb in drop_tr.prototypes:
        if len(keep_tr.prototypes) < keep_tr.max_prototypes:
            if not any(
                float(np.dot(pb.vector, pa.vector)) >= keep_tr.proto_dup_thresh
                for pa in keep_tr.prototypes if pa.vector.size == pb.vector.size
            ):
                keep_tr.prototypes.append(pb)
    keep_tr.coexisted_ids.update(drop_tr.coexisted_ids)
    keep_tr.coexisted_ids.discard(keep_id)
    keep_tr.coexisted_ids.discard(drop_id)
    if drop_tr.last_seen_frame > keep_tr.last_seen_frame:
        keep_tr.last_seen_frame = drop_tr.last_seen_frame
        keep_tr.last_bbox = drop_tr.last_bbox
        keep_tr.last_center = drop_tr.last_center
        keep_tr.last_head_anchor = drop_tr.last_head_anchor
        keep_tr.last_box_size = drop_tr.last_box_size
        keep_tr.last_aspect_ratio = drop_tr.last_aspect_ratio
        keep_tr.exited_border = drop_tr.exited_border
    keep_tr.lost_elapsed_sec = min(keep_tr.lost_elapsed_sec, drop_tr.lost_elapsed_sec)
    keep_tr.lost_frames = min(keep_tr.lost_frames, drop_tr.lost_frames)
    keep_tr.hits += drop_tr.hits
    for r_k, c_v in list(mb.id_remap_table.items()):
        if c_v == drop_id:
            mb.id_remap_table[r_k] = keep_id
    for pool in (mb.active_tracks, mb.dormant_tracks, mb.lost_tracks):
        for oth in pool.values():
            if drop_id in oth.coexisted_ids:
                oth.coexisted_ids.discard(drop_id)
                if oth.track_id != keep_id:
                    oth.coexisted_ids.add(keep_id)


def deduplicate_lost_clones(mb: Any, frame_idx: int, frame_events: List[Dict[str, Any]]) -> int:
    """Gộp các bản sao của CÙNG 1 người trong `lost_tracks`, tuyệt đối bảo vệ cặp `coexisted_ids`."""
    if len(mb.lost_tracks) < 2:
        return 0
    clone_thresh = 0.85 if mb.extractor.uses_deep_embedding else 0.90
    merged_count = 0
    changed = True
    while changed and len(mb.lost_tracks) >= 2:
        changed = False
        ids = sorted(mb.lost_tracks.keys())
        for i, id_a in enumerate(ids):
            tr_a = mb.lost_tracks.get(id_a)
            if tr_a is None or not tr_a.prototypes:
                continue
            for id_b in ids[i + 1 :]:
                tr_b = mb.lost_tracks.get(id_b)
                if tr_b is None or not tr_b.prototypes:
                    continue
                if (id_b in tr_a.coexisted_ids) or (id_a in tr_b.coexisted_ids):
                    continue
                if (not mb.extractor.uses_deep_embedding) and tr_a.slicing_mode != tr_b.slicing_mode:
                    continue
                max_p_sim = max(
                    (
                        float(np.dot(pa.vector, pb.vector))
                        for pa in tr_a.prototypes for pb in tr_b.prototypes
                        if pa.vector.size == pb.vector.size and pa.vector.size > 0
                    ),
                    default=-1.0,
                )
                mean_sim = (
                    float(np.dot(tr_a.mean_feature, tr_b.mean_feature))
                    if (tr_a.mean_feature.size > 0 and tr_a.mean_feature.size == tr_b.mean_feature.size)
                    else max_p_sim
                )
                if max_p_sim >= clone_thresh and mean_sim >= (clone_thresh - 0.06):
                    keep_id, drop_id = (id_b, id_a) if (tr_b.is_locked and not tr_a.is_locked) else (id_a, id_b)
                    _merge_clone_tracks(mb, keep_id, drop_id)
                    mb.total_clone_merges += 1
                    merged_count += 1
                    frame_events.append({
                        "type": "CLONE_MERGED", "f": frame_idx, "track_id": keep_id,
                        "dropped_id": drop_id, "sim": round(max_p_sim, 3),
                        "detail": f"Gộp bản sao #{drop_id}→#{keep_id} trong lost_tracks (max_sim={max_p_sim:.2f}, mean={mean_sim:.2f})",
                    })
                    changed = True
                    break
            if changed:
                break
    return merged_count


def update_coexistence_graph(active_tracks: Dict[int, TrackMemory], current_ids: Set[int]) -> None:
    """Ghi nhận quan hệ đồng hiện diện giữa các canonical ID > 0 và track tạm `< 0` đang active cùng khung."""
    confirmed = [cid for cid in current_ids if cid > 0 and cid in active_tracks]
    for i_c, ca in enumerate(confirmed):
        ta = active_tracks[ca]
        for cb in confirmed[i_c + 1 :]:
            ta.coexisted_ids.add(cb)
            active_tracks[cb].coexisted_ids.add(ca)
    for pid in current_ids:
        if pid < 0 and pid in active_tracks and confirmed:
            active_tracks[pid].coexisted_ids.update(confirmed)
