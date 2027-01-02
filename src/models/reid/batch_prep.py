"""
Tầng Model — Tuyển chọn Active Winner, Chấm điểm Chất lượng Crop & Trích xuất Batch Đặc trưng Re-ID.
Chứa chốt bảo vệ `from_unmasked_cache` chặn vector không mask từ BoT-SORT lọt vào Prototype Bank.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.models.geometry import bbox_center
from src.models.reid.crop_quality import (
    compute_crop_quality,
    compute_exclusive_mask_clean_ratio,
    compute_head_anchor,
    is_large_border_safe_foreground,
)
from src.models.reid.vip_and_probation import is_border_query_safe
from src.models.reid.features import AppearanceFeatureExtractor
from src.models.reid.prototype_gallery import TrackMemory


def select_active_winners(mb: Any, raw_detections: List[Dict[str, Any]]) -> Dict[int, int]:
    """Chặn tuyệt đối 2 `raw_id` cùng ánh xạ về 1 `canonical_id` trong cùng 1 frame."""
    winners: Dict[int, int] = {}
    for i, det in enumerate(raw_detections):
        cid = mb.id_remap_table.get(det["raw_id"], det["raw_id"])
        if cid not in mb.active_tracks:
            continue
        if cid not in winners:
            winners[cid] = i
            continue
        tr = mb.active_tracks[cid]
        prev_i = winners[cid]
        c_prev, c_cur = bbox_center(raw_detections[prev_i]["bbox"]), bbox_center(det["bbox"])
        d_prev = float(np.hypot(c_prev[0] - tr.last_center[0], c_prev[1] - tr.last_center[1]))
        d_cur = float(np.hypot(c_cur[0] - tr.last_center[0], c_cur[1] - tr.last_center[1]))
        if (d_cur < d_prev - 1e-3) or (
            abs(d_cur - d_prev) <= 1e-3 and float(det["conf"]) > float(raw_detections[prev_i]["conf"])
        ):
            winners[cid] = i
    return winners


def is_near_locked_target(mb: Any, bbox: Tuple[int, int, int, int], radius_scale: float = 2.5) -> bool:
    """Kiểm tra hộp `bbox` có nằm trong vùng nguy cơ giao cắt `<= radius_scale * L` quanh mục tiêu khóa không."""
    lid = getattr(mb, "locked_target_id", None)
    if lid is None or lid not in mb.active_tracks:
        return True
    ltr = mb.active_tracks[lid]
    lc = ltr.last_center
    bc = bbox_center(bbox)
    radius = max(180.0, float(radius_scale) * max(1.0, float(ltr.last_box_size)))
    return float(np.hypot(bc[0] - lc[0], bc[1] - lc[1])) <= radius


def should_extract_active(
    mb: Any,
    cid: int,
    track: TrackMemory,
    frame_idx: int,
    is_clean: bool,
    ema_locked: bool,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    is_interacting: bool = False,
) -> bool:
    if getattr(mb, "is_focused_lock_active", lambda: False)():
        if cid == mb.locked_target_id:
            if ema_locked:
                return False
            return (frame_idx - track.last_feat_frame) >= max(1, mb.feature_update_interval // 2)
        if not is_near_locked_target(mb, bbox or track.last_bbox, radius_scale=2.5):
            return False
        # Vùng gần (<= 2.5*L): chỉ trích 1 mẫu sạch ban đầu cho DRM chống tráo áo giống, không lặp mỗi 5f
        return bool((not ema_locked) and is_clean and len(track.prototypes) == 0)

    has_cold = bool(getattr(getattr(mb, "consolidator", None), "cold_archive", None))
    if cid < 0 and getattr(mb, "is_locked_target_waiting", lambda: False)():
        return True
    if track.tentative_reid_active and (len(mb.lost_tracks) > 0 or len(mb.dormant_tracks) > 0 or has_cold):
        if is_clean:
            return True
        if bbox is not None and not is_interacting:
            return True
    if ema_locked:
        return False
    if not mb.adaptive_extraction:
        return True
    if cid == mb.locked_target_id:
        return (frame_idx - track.last_feat_frame) >= max(1, mb.feature_update_interval // 2)
    if track.hits < 3 or track._pending_proto is not None:
        return True
    if (frame_idx % mb.feature_update_interval == 0) and (
        (frame_idx - track.last_feat_frame) >= max(1, mb.feature_update_interval - 1)
    ):
        return True
    return (frame_idx - track.last_feat_frame) >= (mb.feature_update_interval * 2)


def lookup_precomputed_feat(
    precomputed_feats: Dict[Tuple[int, int, int, int], np.ndarray],
    bbox: Tuple[int, int, int, int],
) -> Optional[np.ndarray]:
    vec = precomputed_feats.get(bbox)
    if vec is not None:
        return vec
    for k_box, k_vec in precomputed_feats.items():
        if isinstance(k_box, (tuple, list)) and len(k_box) >= 4 and all(abs(k_box[k] - bbox[k]) <= 2 for k in range(4)):
            return k_vec
    return None


def _evaluate_quality_and_ema(
    mb: Any,
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    conf: float,
    is_interacting: bool,
    prev_size: float,
    det_mask: Optional[np.ndarray],
    vis_ratio: Optional[float],
    clean_mask_ratio: float,
    exclusive_mask: Optional[np.ndarray],
) -> Tuple[float, bool, bool, float, Optional[np.ndarray], bool]:
    """Đánh giá `q_score`, cờ `is_clean`, trọng số `ema_scale` và chọn mặt nạ độc quyền (0% pixel lân cận)."""
    mask_dynamic_ok = bool(
        is_interacting and (exclusive_mask is not None) and (clean_mask_ratio >= 0.65) and (conf >= 0.55)
    )
    border_safe_ok = (not mask_dynamic_ok) and is_large_border_safe_foreground(
        frame.shape[:2], bbox, conf, is_interacting, det_mask
    )
    q_score, is_clipped, _ = compute_crop_quality(
        frame, bbox, conf=conf, is_interacting=is_interacting,
        min_conf=mb.proto_clean_conf, border_margin_px=mb.border_margin_px,
        prev_box_size=prev_size, ignore_interacting=mask_dynamic_ok, ignore_border=border_safe_ok,
    )
    if vis_ratio is not None and vis_ratio < 0.22:
        q_score = min(q_score, 0.30)

    mask_for_extract = det_mask
    if mask_dynamic_ok and not is_clipped:
        q_score = float(q_score * clean_mask_ratio)
        is_clean = (conf >= 0.55) and (q_score >= mb.min_quality_score)
        mask_for_extract = exclusive_mask
        ema_scale = float(max(0.25, min(0.85, conf * clean_mask_ratio))) if is_clean else 0.0
    elif is_clipped and border_safe_ok:
        q_score = float(0.80 * q_score)
        is_clean = (conf >= 0.60) and (q_score >= mb.min_quality_score)
        ema_scale = float(max(0.35, min(0.65, 0.65 * conf))) if is_clean else 0.0
    else:
        is_clean = (
            (not is_interacting)
            and (not is_clipped)
            and (conf >= mb.proto_clean_conf)
            and (q_score >= mb.min_quality_score)
        )
        ema_scale = 1.0 if is_clean else 0.0

    return q_score, is_clipped, is_clean, ema_scale, mask_for_extract, bool(mask_dynamic_ok and is_clean)


def _decide_extraction_need(
    mb: Any,
    frame_hw: Tuple[int, int],
    frame_idx: int,
    cid: int,
    is_active_win: bool,
    bbox: Tuple[int, int, int, int],
    conf: float,
    is_clipped: bool,
    is_clean: bool,
    is_interacting: bool,
    cand_mode: str,
) -> Tuple[bool, bool, str]:
    if is_active_win:
        tr = mb.active_tracks[cid]
        ema_locked = (not is_clean) and (tr.mean_feature.size > 0)
        border_q_ok = bool(
            cid < 0 and tr.tentative_reid_active and is_clipped
            and is_border_query_safe(frame_hw, bbox, conf, is_interacting)
        )
        need_extract = (
            (cid < 0 and getattr(mb, "is_locked_target_waiting", lambda: False)() and conf >= 0.45)
            or border_q_ok
            or should_extract_active(
                mb, cid, tr, frame_idx, is_clean, ema_locked, bbox=bbox, is_interacting=is_interacting
            )
        )
        extract_mode = "unified" if mb.extractor.uses_deep_embedding else (tr.slicing_mode if tr.hits >= 3 else cand_mode)
        return ema_locked, need_extract, extract_mode
    if getattr(mb, "is_focused_lock_active", lambda: False)():
        return False, is_near_locked_target(mb, bbox, radius_scale=2.5), cand_mode
    if getattr(mb, "is_locked_target_waiting", lambda: False)() and conf >= 0.45:
        return False, True, cand_mode
    return False, not (is_clipped and len(mb.lost_tracks) > 0 and len(mb.dormant_tracks) == 0), cand_mode


def _build_single_candidate(
    mb: Any,
    frame: np.ndarray,
    frame_idx: int,
    idx: int,
    det: Dict[str, Any],
    is_interacting: bool,
    active_winners: Dict[int, int],
    precomputed_feats: Optional[Dict[Tuple[int, int, int, int], np.ndarray]],
    clean_mask_ratio: float = 1.0,
    exclusive_mask: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], bool]:
    raw_id, bbox, conf = det["raw_id"], det["bbox"], float(det["conf"])
    det_mask, vis_ratio = det.get("mask"), det.get("mask_vis_ratio")
    cid = mb.id_remap_table.get(raw_id, raw_id)
    is_active_win = (cid in mb.active_tracks) and (active_winners.get(cid) == idx)
    prev_size = mb.active_tracks[cid].last_box_size if is_active_win else 0.0

    q_score, is_clipped, is_clean, ema_scale, mask_for_extract, mask_dynamic_unlocked = _evaluate_quality_and_ema(
        mb, frame, bbox, conf, is_interacting, prev_size, det_mask, vis_ratio, clean_mask_ratio, exclusive_mask
    )

    cand_mode = mb.extractor.infer_slicing_mode(bbox)
    ema_locked, need_extract, extract_mode = _decide_extraction_need(
        mb, frame.shape[:2], frame_idx, cid, is_active_win, bbox, conf, is_clipped, is_clean, is_interacting, cand_mode
    )

    pre_vec = None
    from_unmasked_cache = False
    if (
        precomputed_feats
        and (mask_for_extract is None or not need_extract)
        and not (mask_for_extract is None and is_interacting and need_extract)
        and (mb.extractor.uses_deep_embedding or extract_mode == "unified")
    ):
        pre_vec = lookup_precomputed_feat(precomputed_feats, bbox)
        if pre_vec is not None and mask_for_extract is not None:
            from_unmasked_cache = True

    head_anchor = compute_head_anchor(bbox, exclusive_mask if exclusive_mask is not None else det_mask)
    is_dup_active = (not is_active_win) and (cid in mb.active_tracks)
    cand = {
        "idx": idx, "raw_id": raw_id, "bbox": bbox, "conf": conf,
        "canonical_id": -1 if is_dup_active else cid,
        "track_id": -1 if is_dup_active else cid,
        "had_prior_remap": False if is_dup_active else (raw_id in mb.id_remap_table),
        "center": bbox_center(bbox), "head_anchor": head_anchor,
        "slicing_mode": cand_mode, "extract_mode": extract_mode,
        "is_active_win": is_active_win, "q_score": q_score, "is_border_clipped": is_clipped,
        "is_clean": is_clean, "is_interacting": is_interacting, "ema_locked_now": ema_locked,
        "clean_mask_ratio": clean_mask_ratio, "ema_scale": ema_scale,
        "mask_dynamic_unlocked": mask_dynamic_unlocked,
        "feat": pre_vec, "part_vecs": None, "part_vis": None, "from_unmasked_cache": from_unmasked_cache,
        "feat_by_mode": {cand_mode: pre_vec} if pre_vec is not None else {},
        "reacquired": False, "sim": 0.0,
        "feat_extracted": (need_extract or pre_vec is not None) if is_active_win else True,
        "mask": mask_for_extract,
    }
    return cand, (need_extract and pre_vec is None)


def prepare_and_extract_batch(
    mb: Any,
    frame: np.ndarray,
    frame_idx: int,
    raw_detections: List[Dict[str, Any]],
    interacting: List[bool],
    active_winners: Dict[int, int],
    precomputed_feats: Optional[Dict[Tuple[int, int, int, int], np.ndarray]],
) -> List[Dict[str, Any]]:
    cands: List[Dict[str, Any]] = []
    req_idx: List[int] = []
    req_boxes: List[Tuple[int, int, int, int]] = []
    req_modes: List[Optional[str]] = []
    req_masks: List[Optional[np.ndarray]] = []
    all_boxes = [d["bbox"] for d in raw_detections]

    exclusive_info: List[Tuple[float, Optional[np.ndarray]]] = [
        compute_exclusive_mask_clean_ratio(i, raw_detections)
        if (interacting[i] and det.get("mask") is not None)
        else ((0.0, None) if interacting[i] else (1.0, det.get("mask")))
        for i, det in enumerate(raw_detections)
    ]

    for i, det in enumerate(raw_detections):
        clean_ratio, excl_mask = exclusive_info[i]
        cand, should_queue = _build_single_candidate(
            mb, frame, frame_idx, i, det, interacting[i], active_winners, precomputed_feats,
            clean_mask_ratio=clean_ratio, exclusive_mask=excl_mask,
        )
        cands.append(cand)
        if should_queue:
            req_idx.append(i)
            req_boxes.append(cand["bbox"])
            req_modes.append(cand["extract_mode"])
            req_masks.append(cand["mask"])

    if req_boxes:
        has_masks = any(m_item is not None for m_item in req_masks)
        ext = mb.extractor
        base_parts_fn = getattr(AppearanceFeatureExtractor, "extract_batch_with_parts", None)
        use_parts = hasattr(ext, "extract_batch_with_parts") and not (
            isinstance(ext, AppearanceFeatureExtractor)
            and type(ext).extract_batch is not AppearanceFeatureExtractor.extract_batch
            and type(ext).extract_batch_with_parts is base_parts_fn
        )
        if use_parts:
            batch_feats, batch_parts, batch_vis = ext.extract_batch_with_parts(
                frame, req_boxes, mode_overrides=req_modes,
                masks=req_masks if has_masks else None, all_frame_bboxes=all_boxes,
            )
        else:
            batch_feats = ext.extract_batch(
                frame, req_boxes, mode_overrides=req_modes,
                masks=req_masks if has_masks else None, all_frame_bboxes=all_boxes,
            )
            batch_parts = [None] * len(req_boxes)
            batch_vis = [None] * len(req_boxes)
        for idx_det, vec, pv, vis in zip(req_idx, batch_feats, batch_parts, batch_vis):
            cands[idx_det]["feat"] = vec
            cands[idx_det]["part_vecs"] = pv
            cands[idx_det]["part_vis"] = vis
            cands[idx_det]["from_unmasked_cache"] = False
            cands[idx_det]["feat_by_mode"][cands[idx_det]["slicing_mode"]] = vec
        mb.total_extractions_performed += len(req_boxes)
    mb.total_extractions_skipped += max(0, len(raw_detections) - len(req_boxes))
    return cands
