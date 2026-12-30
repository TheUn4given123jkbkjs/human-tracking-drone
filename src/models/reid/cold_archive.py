"""
Tầng Model — Cold Archive 10 Phút & Thu Hồi Cuối (`cold_archive.py`, Pha 9).
Tách rời khỏi `OnlineIdentityConsolidator` nhằm giữ ranh giới lưu trữ/đối khớp
Cold Archive và lượt đối khớp cuối (`final-chance`) gọn nhẹ, 100% thuần hành vi.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import numpy as np

from src.models.reid.matcher import is_clone_pair
from src.models.reid.memory_attention import collect_drm_vectors


def _unit_vec(vec: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if vec is None or vec.size == 0:
        return None
    flat = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    return (flat / norm).astype(np.float32) if norm > 1e-6 else None


def _compress_stale_track(tr: Any, stale_max_protos: int) -> int:
    """Định lý 4a: Giữ top `stale_max_protos` prototype (luôn giữ anchor có `count` lớn nhất)."""
    protos = tr.prototypes
    if len(protos) <= stale_max_protos:
        return 0
    anchor_idx = max(range(len(protos)), key=lambda i: (int(protos[i].count), float(protos[i].quality_score)))
    ranked = sorted(
        (i for i in range(len(protos)) if i != anchor_idx),
        key=lambda i: (float(protos[i].quality_score) * math.log1p(max(0, int(protos[i].count))), int(protos[i].count)),
        reverse=True,
    )
    kept = [protos[i] for i in ([anchor_idx] + ranked[: max(0, stale_max_protos - 1)])]
    removed, tr.prototypes = len(protos) - len(kept), kept
    mf = getattr(tr, "mean_feature", None)
    mf_norm = float(np.linalg.norm(mf)) if (mf is not None and mf.size > 0) else 0.0
    if mf is None or mf.size == 0 or mf_norm <= 1e-6:
        valid = [p for p in kept if p.vector is not None and p.vector.size > 0]
        if valid and (
            rb := _unit_vec(
                np.sum([max(0.2, float(p.quality_score)) * math.log1p(max(1, int(p.count))) * p.vector for p in valid], axis=0)
            )
        ) is not None:
            tr.mean_feature = rb
    elif abs(mf_norm - 1.0) > 1e-4:
        tr.mean_feature = (np.asarray(mf, dtype=np.float32) / mf_norm).astype(np.float32)
    return removed


def _extract_best_query(prov_tr: Any, feat_gallery: Optional[np.ndarray], cand: Dict[str, Any]) -> Tuple[Optional[np.ndarray], float]:
    """Lấy vector đặc trưng tốt nhất của track tạm (trung bình sạch -> prototype -> feat_gallery)."""
    clean_feats = getattr(prov_tr, "tentative_clean_feats", None) or []
    if clean_feats:
        ws = [max(0.2, float(fq)) for _, fq in clean_feats]
        if (q := _unit_vec(sum(w * fv for (fv, _), w in zip(clean_feats, ws)))) is not None:
            return q, sum(ws) / float(len(ws))
    protos = getattr(prov_tr, "prototypes", None) or []
    if protos:
        bp = max(protos, key=lambda p: (float(getattr(p, "quality_score", 0.0)), int(getattr(p, "count", 0))))
        if (q := _unit_vec(getattr(bp, "vector", None))) is not None:
            return q, float(getattr(bp, "quality_score", 0.6))
    for vec in (feat_gallery, cand.get("feat")):
        if (q := _unit_vec(vec)) is not None:
            return q, float(cand.get("q_score", 0.5))
    return None, 0.5


def archive_expired_track_entry(
    cold_archive: Dict[int, Any], tid: int, tr: Any, cold_archive_sec: float, max_cold_archive_size: int
) -> bool:
    """Định lý 9-1: Lưu track trưởng thành (`hits>=25`/locked) với <=3 prototype vàng vào Cold Archive 10 phút."""
    tid = int(tid)
    if tid <= 0 or tr is None or cold_archive_sec <= 0.0 or not getattr(tr, "prototypes", None):
        return False
    if not (getattr(tr, "is_locked", False) or int(getattr(tr, "hits", 0)) >= 25):
        return False
    _compress_stale_track(tr, 3)
    tr.cold_elapsed_sec = 0.0
    cold_archive[tid] = tr
    while len(cold_archive) > max_cold_archive_size:
        victims = [
            (float(getattr(t, "cold_elapsed_sec", 0.0)), -int(getattr(t, "hits", 0)), k)
            for k, t in cold_archive.items()
            if not getattr(t, "is_locked", False)
        ]
        if not victims:
            break
        cold_archive.pop(max(victims)[2], None)
    return True


def tick_cold_archive_entries(cold_archive: Dict[int, Any], step_dt: float, cold_archive_sec: float) -> int:
    """Cập nhật đồng hồ `cold_elapsed_sec` và xóa track vượt `cold_archive_sec`."""
    dt, expired = max(0.0, float(step_dt)), []
    for tid, tr in cold_archive.items():
        tr.cold_elapsed_sec = float(getattr(tr, "cold_elapsed_sec", 0.0)) + dt
        if tr.cold_elapsed_sec > cold_archive_sec + 1e-6:
            expired.append(tid)
    for tid in expired:
        cold_archive.pop(tid, None)
    return len(expired)


def violates_provisional_cl(consolidator: Any, tid: int, prov_cid: int, prov_tr: Any, tr: Any) -> bool:
    prov_coex = getattr(prov_tr, "coexisted_ids", ())
    if tid in prov_coex or prov_cid in getattr(tr, "coexisted_ids", ()) or (prov_cid > 0 and not consolidator.can_merge(tid, prov_cid)):
        return True
    tid_root = consolidator.find(tid)
    return any(int(oid) > 0 and consolidator.find(int(oid)) == tid_root for oid in prov_coex)


def score_pool_pure(
    consolidator: Any, mb: Any, pool_items: Iterable[Tuple[int, Any]], q_vec: np.ndarray,
    cand_parts: Optional[np.ndarray], cand_vis: Optional[np.ndarray],
    current_ids: Set[int], prov_cid: Optional[int] = None, prov_tr: Any = None,
) -> List[Tuple[float, int, int, Any]]:
    attn_mode, active = getattr(mb, "attention_mode", "mini_attn"), getattr(mb, "active_tracks", {})
    locked_only = getattr(mb, "mode", "all") == "locked_only" and getattr(mb, "locked_target_id", None) is not None
    scored: List[Tuple[float, int, int, Any]] = []
    for tid, tr in pool_items:
        if tid <= 0 or tid in current_ids or tid in active or (locked_only and tid != mb.locked_target_id):
            continue
        if prov_tr is not None and consolidator._violates_provisional_cl(tid, int(prov_cid or 0), prov_tr, tr):
            continue
        drm_vecs = collect_drm_vectors(mb, tr, q_vec.size) if attn_mode == "mini_attn" else None
        sim_g, _, anchor = tr.compute_part_similarity_detailed(
            q_vec, cand_parts=cand_parts, cand_vis=cand_vis, drm_vectors=drm_vecs, attention_mode=attn_mode
        )
        scored.append((float(sim_g), int(tid), int(anchor), tr))
    scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    return scored


def match_cold_archive_entries(
    consolidator: Any, mb: Any, query: np.ndarray, cand_parts: Optional[np.ndarray],
    cand_vis: Optional[np.ndarray], current_ids: Set[int],
) -> Optional[Tuple[int, float, int]]:
    """Định lý 9-1: Đối khớp ngoại hình thuần trên Cold Archive (không prox/head bonus, ngưỡng cao + biên >=0.05)."""
    q_vec = _unit_vec(query) if consolidator.cold_archive else None
    if q_vec is None:
        return None
    scored = consolidator._score_pool_pure(mb, consolidator.cold_archive.items(), q_vec, cand_parts, cand_vis, current_ids)
    if not scored:
        return None
    req_cold = max(0.66, float(getattr(mb, "similarity_thresh", 0.58)) + 0.08)
    req_margin = max(0.05, float(getattr(mb, "ambiguity_margin", 0.05)))
    best_s, best_id, best_anc, _ = scored[0]
    if best_s < req_cold or (len(scored) >= 2 and (best_s - scored[1][0]) < req_margin):
        return None
    return best_id, best_s, best_anc


def commit_recovered_track(
    mb: Any, matched_id: int, reacq: Any, prov_cid: Optional[int], cand: Dict[str, Any],
    q_vec: np.ndarray, avg_q: float, sim: float, best_anc: int, req_used: float,
    frame_idx: int, current_ids: Set[int], frame_events: List[Dict[str, Any]], tag: str,
) -> int:
    if prov_cid is not None:
        mb.active_tracks.pop(prov_cid, None)
        current_ids.discard(prov_cid)
    reacq.exited_border = reacq.exited_by_camera_pan = reacq.tentative_reid_active = False
    reacq.tentative_clean_feats.clear()
    unmasked = bool(cand.get("from_unmasked_cache", False))
    allow_upd = bool(cand.get("is_clean", False) and float(getattr(mb, "last_pan_mag", 0.0)) <= 25.0)
    f_upd = None if unmasked else q_vec
    other_sim = mb._max_other_active_sim(matched_id, f_upd, slicing_mode=reacq.slicing_mode) if (allow_upd and f_upd is not None) else 0.0
    p_ev = reacq.update(
        f_upd, cand["bbox"], frame_idx, allow_feature_update=allow_upd, slicing_mode=reacq.slicing_mode,
        other_active_max_sim=other_sim, inter_margin=mb.proto_inter_margin, quality_score=avg_q,
        is_border_clipped=bool(cand.get("is_border_clipped", False)), conf=float(cand.get("conf", 1.0)),
        ema_scale=cand.get("ema_scale", 1.0), head_anchor=cand.get("head_anchor"),
        part_vectors=None if unmasked else cand.get("part_vecs"), part_vis=None if unmasked else cand.get("part_vis"),
    )
    if p_ev is not None:
        frame_events.append(p_ev)
    raw_id = cand["raw_id"]
    mb.active_tracks[matched_id], mb.id_remap_table[raw_id] = reacq, matched_id
    if prov_cid is not None:
        mb.last_promoted_ids.append((int(prov_cid), int(matched_id)))
        for r_k, c_v in list(mb.id_remap_table.items()):
            if c_v == prov_cid:
                mb.id_remap_table[r_k] = matched_id
    current_ids.add(matched_id)
    mb.total_reacquired_count += 1
    mb.reacquired_events.append(
        {"frame": frame_idx, "raw_id": raw_id, "canonical_id": matched_id, "sim": round(float(sim), 4), "matched_proto_frame": best_anc}
    )
    src_str = f" từ {prov_cid}" if prov_cid is not None else ""
    frame_events.append({
        "type": "REID_OK", "f": frame_idx, "raw_id": raw_id, "track_id": matched_id, "sim": round(float(sim), 3),
        "matched_proto_frame": best_anc,
        "detail": f"raw#{raw_id}→#{matched_id} [{tag}] thu hồi{src_str} (proto=f{best_anc}, sim={sim:.2f}>={req_used:.2f})",
    })
    cand.update({"canonical_id": matched_id, "track_id": matched_id, "reacquired": True, "sim": float(sim), "matched_proto_frame": best_anc})
    return matched_id


def run_final_chance_reid(
    consolidator: Any, mb: Any, det_idx: int, prov_cid: int, prov_tr: Any, cand: Dict[str, Any],
    feat_gallery: Optional[np.ndarray], frame_idx: int, frame_diag: float,
    current_ids: Set[int], frame_events: List[Dict[str, Any]],
) -> Optional[int]:
    """Định lý 9-2: Lượt đối khớp cuối trước mốc ép promote >=36f để thu hồi bản sao về ID gốc."""
    _ = (det_idx, frame_diag)
    q_vec, avg_q = _extract_best_query(prov_tr, feat_gallery, cand)
    if q_vec is None:
        return None
    req_fc = max(0.62, float(mb.similarity_thresh) + 0.04)
    c_parts = cand.get("part_vecs") if cand.get("is_clean", False) else None
    c_vis = cand.get("part_vis") if cand.get("is_clean", False) else None
    pool = list(mb.lost_tracks.items()) + [(d, t) for d, t in mb.dormant_tracks.items() if d > 0 and d not in mb.lost_tracks]
    scored = consolidator._score_pool_pure(mb, pool, q_vec, c_parts, c_vis, current_ids, prov_cid=prov_cid, prov_tr=prov_tr)
    if scored:
        best_s, best_id, best_anc, best_tr = scored[0]
        for cs, cid, canc, ctr in scored[1:]:
            if (best_s - cs) <= 0.03 + 1e-9 and cid < best_id and is_clone_pair(best_tr, ctr):
                best_id, best_anc, best_tr = cid, canc, ctr
        non_clones = [s for s, oid, _, otr in scored if oid != best_id and not is_clone_pair(best_tr, otr)]
        if best_s >= req_fc and (not non_clones or (best_s - non_clones[0]) >= float(mb.ambiguity_margin)):
            reacq, _ = mb._pop_waiting_track(best_id)
            if reacq is not None:
                return consolidator._commit_recovered_track(
                    mb, best_id, reacq, prov_cid, cand, q_vec, avg_q, best_s, best_anc, req_fc, frame_idx, current_ids, frame_events, "final-chance"
                )
    cold_hit = consolidator.match_cold_archive(mb, q_vec, c_parts, c_vis, current_ids)
    if cold_hit is not None:
        cold_id, cold_s, cold_anc = cold_hit
        cold_tr = consolidator.cold_archive.get(cold_id)
        if cold_tr is not None and not consolidator._violates_provisional_cl(cold_id, prov_cid, prov_tr, cold_tr):
            reacq = consolidator.cold_archive.pop(cold_id)
            consolidator.total_cold_recoveries += 1
            return consolidator._commit_recovered_track(
                mb, cold_id, reacq, prov_cid, cand, q_vec, avg_q, cold_s, cold_anc,
                max(0.66, float(mb.similarity_thresh) + 0.08), frame_idx, current_ids, frame_events, "cold-archive",
            )
    return None


def run_immediate_cold_recovery(
    consolidator: Any, mb: Any, reid_indices: List[int], cands: List[Dict[str, Any]],
    results: List[Optional[Dict[str, Any]]], current_ids: Set[int],
    frame_idx: int, frame_events: List[Dict[str, Any]], defer_to_tentative: Set[int],
) -> int:
    """Hồi sinh tức thời từ Cold Archive cho các detection sạch chưa khớp `lost_tracks`."""
    if not consolidator.cold_archive:
        return 0
    recovered, req_cold = 0, max(0.66, float(mb.similarity_thresh) + 0.08)
    for idx_pos in reid_indices:
        cand = cands[idx_pos]
        feat = cand.get("feat")
        if results[idx_pos] is not None or not cand.get("is_clean", False) or cand.get("is_border_clipped", False) or feat is None or feat.size == 0:
            continue
        hit = consolidator.match_cold_archive(mb, feat, cand.get("part_vecs"), cand.get("part_vis"), current_ids)
        if hit is None or (reacq := consolidator.cold_archive.pop(hit[0], None)) is None:
            continue
        consolidator.total_cold_recoveries += 1
        defer_to_tentative.discard(idx_pos)
        consolidator._commit_recovered_track(
            mb, hit[0], reacq, None, cand, feat, float(cand.get("q_score", 0.7)), hit[1], hit[2], req_cold, frame_idx, current_ids, frame_events, "cold-archive"
        )
        results[idx_pos] = cand
        recovered += 1
    return recovered


def estimate_memory_bank_kb_with_cold(mb: Any, cold_archive: Dict[int, Any]) -> float:
    """Ước lượng dung lượng bộ nhớ NumPy thực (KB) của `active + dormant + lost + cold_archive`."""
    arrs = list(getattr(mb, "_lock_anchor_protos", ()))
    for pool in (getattr(mb, "active_tracks", {}), getattr(mb, "dormant_tracks", {}), getattr(mb, "lost_tracks", {}), cold_archive):
        for tr in pool.values():
            arrs.append(getattr(tr, "mean_feature", None))
            arrs.extend(getattr(p, a, None) for p in getattr(tr, "prototypes", ()) for a in ("vector", "part_vectors", "part_vis"))
            arrs.extend(fv for fv, _ in getattr(tr, "tentative_clean_feats", ()))
    return round(sum(int(a.nbytes) for a in arrs if isinstance(a, np.ndarray)) / 1024.0, 3)
