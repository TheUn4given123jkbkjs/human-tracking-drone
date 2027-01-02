"""
Tầng Model — Làn VIP Fast-Recovery 2 Tầng cho Mục tiêu Đang Khóa (`LOCK`),
Điều kiện Truy vấn An toàn Mép cho `TENT` và Chặn Hộp Phụ Lồng lên Người Active (Issue #3).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from src.models.geometry import compute_iou
from src.models.reid.lock_and_dedup import lock_anchor_similarity

VIP_TIER1_SIM_THRESH = 0.72
VIP_TIER2_SIM_THRESH = 0.65
VIP_MIN_CONF = 0.45


def is_border_query_safe(
    frame_shape: Tuple[int, int],
    bbox: Tuple[int, int, int, int],
    conf: float,
    is_interacting: bool,
) -> bool:
    """Cho phép hộp chạm mép đã lộ rõ phần thân được TÍCH LŨY truy vấn Re-ID (chỉ đọc, không nạp prototype)."""
    if is_interacting or conf < 0.72:
        return False
    h_img, w_img = int(frame_shape[0]), int(frame_shape[1])
    if h_img <= 0 or w_img <= 0:
        return False
    x1, y1, x2, y2 = map(float, bbox)
    bw = max(0.0, min(float(w_img), x2) - max(0.0, x1))
    bh = max(0.0, min(float(h_img), y2) - max(0.0, y1))
    if bw < max(56.0, 0.10 * float(w_img)) or bh < 48.0:
        return False
    return (bh / max(1.0, bw)) <= 4.3


def is_nested_in_active_track(
    mb: Any,
    bbox: Tuple[int, int, int, int],
    self_cid: Optional[int] = None,
    iomin_thresh: float = 0.80,
    iou_thresh: float = 0.65,
) -> bool:
    """Kiểm tra hộp `bbox` có bị chứa lồng (`IoMin>=0.80`) hoặc trùng khít (`IoU>=0.65`) với track dương đang active."""
    x1, y1, x2, y2 = map(float, bbox)
    area_b = max(1.0, (x2 - x1) * (y2 - y1))
    for aid, tr in mb.active_tracks.items():
        if aid <= 0 or aid == self_cid:
            continue
        ox1, oy1, ox2, oy2 = map(float, tr.last_bbox)
        ix1, iy1 = max(x1, ox1), max(y1, oy1)
        ix2, iy2 = min(x2, ox2), min(y2, oy2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        inter = (ix2 - ix1) * (iy2 - iy1)
        area_o = max(1.0, (ox2 - ox1) * (oy2 - oy1))
        iomin = inter / min(area_b, area_o)
        if iomin >= iomin_thresh or compute_iou(bbox, tr.last_bbox) >= iou_thresh:
            return True
    return False


def _max_other_track_sim(
    mb: Any, locked_id: int, feat: np.ndarray, cand: Dict[str, Any]
) -> float:
    """Điểm tương đồng cao nhất của `feat` với các track khác `locked_id` (chống cướp nhầm khóa)."""
    best = 0.0
    attn = getattr(mb, "attention_mode", "mini_attn")
    for pool in (mb.lost_tracks, mb.dormant_tracks, mb.active_tracks):
        for oid, otr in pool.items():
            if oid <= 0 or oid == locked_id:
                continue
            s = float(
                otr.compute_similarity(
                    feat, cand_parts=cand.get("part_vecs"), cand_vis=cand.get("part_vis"), attention_mode=attn
                )
            )
            if s > best:
                best = s
    return best


def _commit_vip_recovery(
    mb: Any,
    locked_id: int,
    det_idx: int,
    cand: Dict[str, Any],
    prov_cid: Optional[int],
    vip_sim: float,
    margin: float,
    tier_tag: str,
    frame_idx: int,
    results: List[Optional[Dict[str, Any]]],
    current_ids: Set[int],
    frame_events: List[Dict[str, Any]],
) -> None:
    reacq, _ = mb._pop_waiting_track(locked_id)
    if reacq is None:
        return
    if prov_cid is not None and prov_cid < 0:
        mb.active_tracks.pop(prov_cid, None)
        current_ids.discard(prov_cid)
        mb.last_promoted_ids.append((int(prov_cid), int(locked_id)))
        for r_k, c_v in list(mb.id_remap_table.items()):
            if c_v == prov_cid:
                mb.id_remap_table[r_k] = locked_id

    raw_id = cand["raw_id"]
    allow_upd = bool(cand["is_clean"] and (not cand["is_border_clipped"]) and getattr(mb, "last_pan_mag", 0.0) <= 25.0)
    f_upd = None if (cand["from_unmasked_cache"] or not allow_upd) else cand["feat"]
    reacq.exited_border = reacq.exited_by_camera_pan = reacq.tentative_reid_active = False
    reacq.tentative_clean_feats.clear()
    reacq.update(
        f_upd, cand["bbox"], frame_idx, allow_feature_update=allow_upd,
        slicing_mode=reacq.slicing_mode, quality_score=cand["q_score"],
        is_border_clipped=bool(cand["is_border_clipped"]), conf=cand["conf"],
        ema_scale=cand.get("ema_scale", 1.0), head_anchor=cand.get("head_anchor"),
        part_vectors=None if (cand["from_unmasked_cache"] or not allow_upd) else cand.get("part_vecs"),
        part_vis=None if (cand["from_unmasked_cache"] or not allow_upd) else cand.get("part_vis"),
    )
    mb.active_tracks[locked_id] = reacq
    mb.id_remap_table[raw_id] = locked_id
    current_ids.add(locked_id)
    mb._vip_reentry_streak.clear()
    mb.total_reacquired_count += 1
    mb.total_vip_fast_recoveries += 1
    mb.reacquired_events.append({
        "frame": frame_idx, "raw_id": raw_id, "canonical_id": locked_id,
        "sim": round(float(vip_sim), 4), "matched_proto_frame": reacq.first_seen_frame,
    })
    frame_events.append({
        "type": "REID_OK", "f": frame_idx, "raw_id": raw_id, "track_id": locked_id,
        "sim": round(float(vip_sim), 3), "matched_proto_frame": reacq.first_seen_frame,
        "detail": f"[VIP-FAST {tier_tag}] raw#{raw_id}→#{locked_id} (sim={vip_sim:.2f}, margin={margin:.2f}, clip={cand['is_border_clipped']})",
    })
    cand.update({"canonical_id": locked_id, "track_id": locked_id, "reacquired": True, "sim": float(vip_sim)})
    results[det_idx] = cand


def try_vip_locked_fast_recovery(
    mb: Any,
    frame: np.ndarray,
    frame_idx: int,
    reid_indices: List[int],
    cands: List[Dict[str, Any]],
    results: List[Optional[Dict[str, Any]]],
    current_ids: Set[int],
    frame_events: List[Dict[str, Any]],
) -> List[int]:
    """Làn VIP 2 tầng: phục hồi `locked_target_id` trong 1–2f kể cả khi chạm mép, 0% bẩn prototype & 0% cướp khóa."""
    locked_id = mb.locked_target_id
    if locked_id is None or locked_id in current_ids:
        mb._vip_reentry_streak.clear()
        return reid_indices
    locked_tr = mb.dormant_tracks.get(locked_id) or mb.lost_tracks.get(locked_id)
    if locked_tr is None:
        mb._vip_reentry_streak.clear()
        return reid_indices

    eval_items: List[Tuple[int, Optional[int]]] = [(idx, None) for idx in reid_indices]
    for idx, res in enumerate(results):
        if res is not None and int(res["track_id"]) < 0:
            eval_items.append((idx, int(res["track_id"])))
    if not eval_items:
        mb._vip_reentry_streak.clear()
        return reid_indices

    attn = getattr(mb, "attention_mode", "mini_attn")
    best_pick: Optional[Tuple[float, float, int, Optional[int], str]] = None
    seen_tier2_raws: Set[int] = set()

    for det_idx, prov_cid in eval_items:
        cand = cands[det_idx]
        if float(cand["conf"]) < VIP_MIN_CONF:
            continue
        feat = cand.get("feat")
        if feat is None or getattr(feat, "size", 0) == 0:
            feat = mb.extractor.extract(frame, cand["bbox"], mode_override=locked_tr.slicing_mode)
            cand["feat"] = feat
        if feat is None or getattr(feat, "size", 0) == 0:
            continue
        sim_proto = float(
            locked_tr.compute_similarity(
                feat, cand_parts=cand.get("part_vecs"), cand_vis=cand.get("part_vis"), attention_mode=attn
            )
        )
        sim_anc = lock_anchor_similarity(mb._lock_anchor_protos, feat)
        vip_sim = max(sim_proto, sim_anc)
        margin = vip_sim - _max_other_track_sim(mb, locked_id, feat, cand)
        if margin < mb.ambiguity_margin:
            continue
        raw_id = int(cand["raw_id"])
        if vip_sim >= VIP_TIER1_SIM_THRESH:
            if best_pick is None or vip_sim > best_pick[0]:
                best_pick = (vip_sim, margin, det_idx, prov_cid, "1f")
        elif vip_sim >= VIP_TIER2_SIM_THRESH:
            seen_tier2_raws.add(raw_id)
            streak = mb._vip_reentry_streak.get(raw_id, 0) + 1
            mb._vip_reentry_streak[raw_id] = streak
            if streak >= 2 and (best_pick is None or vip_sim > best_pick[0]):
                best_pick = (vip_sim, margin, det_idx, prov_cid, "2f")

    for rk in list(mb._vip_reentry_streak.keys()):
        if rk not in seen_tier2_raws:
            mb._vip_reentry_streak.pop(rk, None)

    if best_pick is None:
        return reid_indices
    vip_sim, margin, det_idx, prov_cid, tier_tag = best_pick
    _commit_vip_recovery(
        mb, locked_id, det_idx, cands[det_idx], prov_cid, vip_sim, margin, tier_tag,
        frame_idx, results, current_ids, frame_events,
    )
    return [i for i in reid_indices if i != det_idx]
