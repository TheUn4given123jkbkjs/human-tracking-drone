"""
Tầng Model — Helper trạng thái, khóa mục tiêu, snapshot/telemetry cho `AppearanceMemoryBank`
và phục hồi Shadow Bridge 4 cổng chống hijack (`try_shadow_bridge_recovery`).
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from src.models.geometry import compute_iou
from src.models.reid.identity_consolidator import OnlineIdentityConsolidator
from src.models.reid.lock_and_dedup import refresh_lock_anchors_from_track
from src.models.reid.prototype_gallery import TrackMemory


def init_bank_mutable_state(mb: Any) -> None:
    """Khởi tạo hoặc đặt lại toàn bộ trạng thái khả biến & bộ đếm telemetry của MemoryBank."""
    mb.id_remap_table: Dict[int, int] = {}
    mb.next_canonical_id: int = 1
    mb._next_provisional_id: int = -1
    mb.active_tracks: Dict[int, TrackMemory] = {}
    mb.dormant_tracks: Dict[int, TrackMemory] = {}
    mb.lost_tracks: Dict[int, TrackMemory] = {}
    mb._lost_pool_dirty: bool = False
    mb._last_lost_keys: Tuple[int, ...] = ()
    mb.consolidator = OnlineIdentityConsolidator()
    mb._last_frame_diag, mb.last_pan_mag = 1469.0, 0.0

    mb.locked_target_id: Optional[int] = None
    mb._lock_anchor_protos: List[np.ndarray] = []
    mb._lock_post_overlap_watch: int = 0
    mb._lock_swap_streak: Dict[int, int] = {}
    mb._vip_reentry_streak: Dict[int, int] = {}
    mb.total_lock_swap_recoveries: int = 0
    mb.total_vip_fast_recoveries: int = 0

    mb.reacquired_events: deque = deque(maxlen=2000)
    mb.last_frame_events: List[Dict[str, Any]] = []
    mb.last_promoted_ids: List[Tuple[int, int]] = []
    mb.last_reid_ms: float = 0.0
    mb.total_reacquired_count = mb.total_extractions_performed = mb.total_extractions_skipped = 0
    mb.total_remap_changes = mb.total_ema_locked_frames = mb.ema_locked_this_frame = 0
    mb.total_border_clip_skips = mb.total_dormant_recoveries = mb.total_shadow_bridges = 0
    mb.total_ambiguous_skips = mb.total_clone_merges = 0
    mb.total_lost_pruned = mb.total_lost_cap_evicts = 0


def max_other_active_sim(
    mb: Any, self_cid: int, feat: np.ndarray, slicing_mode: Optional[str] = None
) -> float:
    """Tính độ tương đồng tối đa giữa `feat` và các track active khác (chống lẫn prototype)."""
    if feat is None or feat.size == 0 or len(mb.active_tracks) <= 1:
        return 0.0
    best = 0.0
    is_unified = mb.extractor.uses_deep_embedding or (slicing_mode == "unified")
    for other_id, other_tr in mb.active_tracks.items():
        if other_id == self_cid or other_id < 0 or other_tr.mean_feature.size != feat.size:
            continue
        if (not is_unified) and slicing_mode is not None and other_tr.slicing_mode != slicing_mode:
            continue
        s = float(np.dot(feat, other_tr.mean_feature))
        if s > best:
            best = s
    return max(0.0, min(1.0, best))


def lock_bank_target(mb: Any, target_id: int) -> bool:
    """Khóa mục tiêu theo `target_id` (ưu tiên khớp trực tiếp canonical trước khi tra remap) và nạp Lock-Anchor Gallery."""
    pools = (("Active", mb.active_tracks), ("Dormant", mb.dormant_tracks), ("Lost", mb.lost_tracks))
    direct_hit = target_id > 0 and any(target_id in p for _, p in pools)
    canonical_id = target_id if direct_hit else mb.id_remap_table.get(target_id, target_id)
    if canonical_id <= 0:
        return False
    for pool_name, pool in pools:
        if canonical_id not in pool:
            continue
        if mb.locked_target_id is not None and mb.locked_target_id != canonical_id:
            for p_old in (mb.active_tracks, mb.dormant_tracks, mb.lost_tracks):
                if mb.locked_target_id in p_old:
                    p_old[mb.locked_target_id].is_locked = False
        mb.locked_target_id = canonical_id
        if getattr(mb, "lock_focus_mode", "focused") == "focused":
            mb.mode = "locked_only"
        tr = pool[canonical_id]
        tr.is_locked = True
        tr.tentative_reid_active = False
        mb._lock_anchor_protos.clear()
        mb._lock_swap_streak.clear()
        mb._vip_reentry_streak.clear()
        mb._lock_post_overlap_watch = 0
        refresh_lock_anchors_from_track(mb._lock_anchor_protos, tr)
        print(f"[*] [MemoryBank] ĐÃ KHÓA MỤC TIÊU ({pool_name}): ID #{canonical_id} (anchors={len(mb._lock_anchor_protos)})")
        return True
    print(f"[!] [MemoryBank] Không tìm thấy ID #{target_id} để khóa mục tiêu.")
    return False


def unlock_bank_target(mb: Any) -> None:
    """Hủy khóa mục tiêu hiện hành và xóa Lock-Anchor Gallery."""
    if mb.locked_target_id is None:
        return
    for pool in (mb.active_tracks, mb.dormant_tracks, mb.lost_tracks):
        if mb.locked_target_id in pool:
            pool[mb.locked_target_id].is_locked = False
    print(f"[*] [MemoryBank] Đã hủy khóa mục tiêu ID #{mb.locked_target_id}")
    mb.locked_target_id = None
    if getattr(mb, "mode", "all") == "locked_only":
        mb.mode = "all"
    mb._lock_anchor_protos.clear()
    mb._lock_swap_streak.clear()
    mb._vip_reentry_streak.clear()
    mb._lock_post_overlap_watch = 0


def build_prototype_bank_snapshot(mb: Any, max_tracks: int = 20) -> Dict[str, Any]:
    """Tạo ảnh chụp tóm tắt Prototype Bank theo thứ tự ưu tiên Active -> Dormant -> Lost."""
    snap: Dict[str, Any] = {str(tid): tr.get_prototype_summary("active") for tid, tr in sorted(mb.active_tracks.items())}
    for status_lbl, pool in (("dormant", mb.dormant_tracks), ("lost", mb.lost_tracks)):
        for tid, tr in sorted(pool.items(), key=lambda kv: kv[1].lost_elapsed_sec):
            if len(snap) >= max_tracks:
                break
            snap[str(tid)] = tr.get_prototype_summary(status_lbl)
    return snap


def build_bank_summary(mb: Any) -> Dict[str, Any]:
    """Tổng hợp từ điển thống kê telemetry chuẩn của `AppearanceMemoryBank`."""
    total_ops = mb.total_extractions_performed + mb.total_extractions_skipped
    skip_pct = (mb.total_extractions_skipped / total_ops * 100.0) if total_ops > 0 else 0.0
    total_protos = sum(
        len(t.prototypes)
        for pool in (mb.active_tracks, mb.dormant_tracks, mb.lost_tracks)
        for t in pool.values()
    )
    return {
        "reid_backend": mb.extractor.backend_info,
        "attention_mode": mb.attention_mode,
        "total_reacquired": mb.total_reacquired_count,
        "total_remap_changes": mb.total_remap_changes,
        "total_dormant_recoveries": mb.total_dormant_recoveries,
        "total_shadow_bridges": mb.total_shadow_bridges,
        "total_border_clip_skips": mb.total_border_clip_skips,
        "total_ambiguous_skips": mb.total_ambiguous_skips,
        "total_clone_merges": mb.total_clone_merges,
        "total_lost_pruned": mb.total_lost_pruned,
        "total_lost_cap_evicts": mb.total_lost_cap_evicts,
        "total_lock_swap_recoveries": mb.total_lock_swap_recoveries,
        "active_tracks_count": sum(1 for k in mb.active_tracks if k > 0),
        "dormant_tracks_count": len(mb.dormant_tracks),
        "lost_tracks_count": len(mb.lost_tracks),
        "cold_archive_count": len(mb.consolidator.cold_archive),
        "total_cold_recoveries": mb.consolidator.total_cold_recoveries,
        "total_prototypes": total_protos,
        "unique_canonical_ids": max(0, mb.next_canonical_id - 1),
        "consolidated_unique_people": mb.consolidated_unique_people,
        "extractions_performed": mb.total_extractions_performed,
        "extractions_skipped": mb.total_extractions_skipped,
        "extractions_skipped_percent": skip_pct,
        "events": list(mb.reacquired_events),
    }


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
        part_vectors=None if cand["from_unmasked_cache"] else cand.get("part_vecs"),
        part_vis=None if cand["from_unmasked_cache"] else cand.get("part_vis"),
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
