"""
Tầng Model — Bộ Hợp Nhất Định Danh Trực Tuyến Tầng 4c (`OnlineIdentityConsolidator`)
với DSU Cannot-Link bất biến (Anti-Transitive-Hijack), Cổng Không-Thời Gian và Trần `lost_tracks`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import numpy as np

from src.models.reid.lock_and_dedup import _merge_clone_tracks
from src.models.reid.matcher import _track_feature_matrix, is_clone_pair
from src.models.reid.memory_attention import collect_drm_vectors


def _track_box_size(tr: Any) -> float:
    size = float(getattr(tr, "last_box_size", 0.0))
    if size > 0.0:
        return size
    b = getattr(tr, "last_bbox", None)
    return math.sqrt(max(1.0, float(b[2]) - float(b[0])) * max(1.0, float(b[3]) - float(b[1]))) if (b is not None and len(b) >= 4) else 30.0


def _unit_vec(vec: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if vec is None or vec.size == 0:
        return None
    flat = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    return (flat / norm).astype(np.float32) if norm > 1e-6 else None


def _unit_mean_feature(tr: Any) -> Optional[np.ndarray]:
    return _unit_vec(getattr(tr, "mean_feature", None))


def _spatio_temporal_plausible(tr_a: Any, tr_b: Any, max_p_sim: float, fps: float, frame_diag: float) -> bool:
    """Định lý 2: Cổng không-thời gian chặn gộp nhầm 2 người lạ ở xa."""
    if max_p_sim >= 0.88 or getattr(tr_a, "exited_border", False) or getattr(tr_b, "exited_border", False):
        return True
    la, lb = int(getattr(tr_a, "last_seen_frame", 0)), int(getattr(tr_b, "last_seen_frame", 0))
    t_early, t_late = (tr_a, tr_b) if la <= lb else (tr_b, tr_a)
    dt_sep = max(0, int(getattr(t_late, "first_seen_frame", 0)) - int(getattr(t_early, "last_seen_frame", 0))) / max(1.0, float(fps))
    ca, cb = getattr(tr_a, "last_center", (0.0, 0.0)), getattr(tr_b, "last_center", (0.0, 0.0))
    dist = math.hypot(float(ca[0]) - float(cb[0]), float(ca[1]) - float(cb[1]))
    l_avg = max(30.0, 0.5 * (_track_box_size(tr_a) + _track_box_size(tr_b)))
    return dist <= max(2.5 * l_avg, float(frame_diag) * min(0.85, 0.30 + 0.08 * dt_sep))


def _select_keep_drop(id_a: int, tr_a: Any, id_b: int, tr_b: Any) -> Tuple[int, int]:
    """Định lý 3: Bảo toàn mục tiêu đang khóa; nếu cùng trạng thái giữ ID nhỏ nhất."""
    a_lock, b_lock = bool(getattr(tr_a, "is_locked", False)), bool(getattr(tr_b, "is_locked", False))
    if b_lock and not a_lock:
        return id_b, id_a
    if a_lock and not b_lock:
        return id_a, id_b
    return (id_a, id_b) if id_a < id_b else (id_b, id_a)


def _compress_stale_track(tr: Any, stale_max_protos: int) -> int:
    """Định lý 4a: Giữ top `stale_max_protos` prototype (luôn giữ anchor có `count` lớn nhất)."""
    protos = tr.prototypes
    if len(protos) <= stale_max_protos:
        return 0
    anchor_idx = max(range(len(protos)), key=lambda i: (int(protos[i].count), float(protos[i].quality_score)))
    ranked = sorted((i for i in range(len(protos)) if i != anchor_idx), key=lambda i: (float(protos[i].quality_score) * math.log1p(max(0, int(protos[i].count))), int(protos[i].count)), reverse=True)
    kept = [protos[i] for i in ([anchor_idx] + ranked[: max(0, stale_max_protos - 1)])]
    removed, tr.prototypes = len(protos) - len(kept), kept
    mf = getattr(tr, "mean_feature", None)
    mf_norm = float(np.linalg.norm(mf)) if (mf is not None and mf.size > 0) else 0.0
    if mf is None or mf.size == 0 or mf_norm <= 1e-6:
        valid = [p for p in kept if p.vector is not None and p.vector.size > 0]
        if valid and (rb := _unit_vec(np.sum([max(0.2, float(p.quality_score)) * math.log1p(max(1, int(p.count))) * p.vector for p in valid], axis=0))) is not None:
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


def _build_mean_sim_cache(lost_tracks: Dict[int, Any], ids: List[int]) -> Tuple[Dict[int, Optional[np.ndarray]], Dict[int, int], Optional[np.ndarray]]:
    mean_vecs, idx_of, rows, base_dim = {tid: _unit_mean_feature(lost_tracks[tid]) for tid in ids}, {}, [], None
    for tid in ids:
        if (mv := mean_vecs[tid]) is not None:
            base_dim = int(mv.size) if base_dim is None else base_dim
            if int(mv.size) == base_dim:
                idx_of[tid] = len(rows)
                rows.append(mv)
    mat = np.stack(rows, axis=0) if len(rows) >= 2 else None
    return mean_vecs, idx_of, (mat @ mat.T) if mat is not None else None


class OnlineIdentityConsolidator:
    """Bộ hợp nhất bản sao trực tuyến Tầng 4c với DSU Cannot-Link & trần bộ nhớ `lost_tracks`."""

    def __init__(
        self, must_link_sim_deep: float = 0.82, must_link_sim_hsv: float = 0.90,
        mean_sim_slack: float = 0.06, stale_prune_sec: float = 15.0,
        stale_max_protos: int = 3, max_lost_pool_size: int = 24,
        cold_archive_sec: float = 600.0, max_cold_archive_size: int = 32,
    ):
        self.must_link_sim_deep, self.must_link_sim_hsv = float(must_link_sim_deep), float(must_link_sim_hsv)
        self.mean_sim_slack, self.stale_prune_sec = max(0.0, float(mean_sim_slack)), max(0.0, float(stale_prune_sec))
        self.stale_max_protos, self.max_lost_pool_size = max(1, int(stale_max_protos)), max(1, int(max_lost_pool_size))
        self.cold_archive_sec, self.max_cold_archive_size = max(0.0, float(cold_archive_sec)), max(1, int(max_cold_archive_size))
        self._parent: Dict[int, int] = {}
        self._cannot_link: Dict[int, Set[int]] = {}
        self.cold_archive: Dict[int, Any] = {}
        self.total_cold_recoveries: int = 0

    def reset(self) -> None:
        self._parent.clear()
        self._cannot_link.clear()
        self.cold_archive.clear()
        self.total_cold_recoveries = 0

    def register_id(self, tid: int) -> None:
        tid = int(tid)
        if tid > 0 and tid not in self._parent:
            self._parent[tid] = tid
            self._cannot_link.setdefault(tid, set())

    def find(self, tid: int) -> int:
        tid = int(tid)
        if tid not in self._parent:
            return tid
        root = tid
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[tid] != root:
            self._parent[tid], tid = root, self._parent[tid]
        return root

    def record_coexistence(self, ids: Iterable[int]) -> None:
        valid = [int(x) for x in ids if int(x) > 0]
        for tid in valid:
            self.register_id(tid)
        roots = sorted({self.find(tid) for tid in valid})
        for i, ra in enumerate(roots):
            cl_a = self._cannot_link.setdefault(ra, set())
            for rb in roots[i + 1 :]:
                cl_a.add(rb)
                self._cannot_link.setdefault(rb, set()).add(ra)

    def can_merge(self, id_a: int, id_b: int) -> bool:
        ra, rb = self.find(id_a), self.find(id_b)
        return ra > 0 and rb > 0 and ra != rb and rb not in self._cannot_link.get(ra, ()) and ra not in self._cannot_link.get(rb, ())

    def _union_roots(self, keep_id: int, drop_id: int) -> bool:
        """Hợp nhất `r_drop -> r_keep` và kế thừa hai chiều tập `cannot_link` (Định lý 1)."""
        self.register_id(keep_id)
        self.register_id(drop_id)
        r_keep, r_drop = self.find(keep_id), self.find(drop_id)
        if r_keep == r_drop or r_drop in self._cannot_link.get(r_keep, ()) or r_keep in self._cannot_link.get(r_drop, ()):
            return False
        self._parent[r_drop] = r_keep
        keep_cl = self._cannot_link.setdefault(r_keep, set())
        for w in self._cannot_link.pop(r_drop, set()):
            rw = self.find(w)
            if rw != r_keep:
                keep_cl.add(rw)
                w_cl = self._cannot_link.setdefault(rw, set())
                w_cl.discard(r_drop)
                w_cl.add(r_keep)
        keep_cl.difference_update((r_keep, r_drop))
        return True

    def sync_track_coexistence(self, mb: Any) -> None:
        """Đồng bộ mọi ID > 0 và `coexisted_ids` từ 3 bể vào DSU trước khi hợp nhất."""
        for pool in (getattr(mb, "active_tracks", {}), getattr(mb, "dormant_tracks", {}), getattr(mb, "lost_tracks", {})):
            for tid, tr in pool.items():
                if int(tid) > 0:
                    self.register_id(int(tid))
                    for oid in getattr(tr, "coexisted_ids", ()):
                        if int(oid) > 0 and int(oid) != int(tid):
                            self.record_coexistence((int(tid), int(oid)))

    def _collect_merge_candidates(
        self, mb: Any, ids: List[int], uses_deep: bool, must_link_thresh: float, fps: float, frame_diag: float
    ) -> List[Tuple[float, float, int, int]]:
        """Tìm cặp Must-Link thỏa mãn CL 2 tầng + Không-Thời gian, sắp xếp `max_p_sim` giảm dần."""
        mean_thresh = must_link_thresh - self.mean_sim_slack
        mean_vecs, idx_of, s_mean = _build_mean_sim_cache(mb.lost_tracks, ids)
        feat_mats: Dict[int, Optional[np.ndarray]] = {}
        candidates: List[Tuple[float, float, int, int]] = []
        for i, id_a in enumerate(ids):
            tr_a = mb.lost_tracks[id_a]
            for id_b in ids[i + 1 :]:
                tr_b = mb.lost_tracks[id_b]
                if id_b in tr_a.coexisted_ids or id_a in tr_b.coexisted_ids or not self.can_merge(id_a, id_b):
                    continue
                if (not uses_deep) and tr_a.slicing_mode != tr_b.slicing_mode:
                    continue
                mean_sim: Optional[float] = None
                if s_mean is not None and id_a in idx_of and id_b in idx_of:
                    mean_sim = max(0.0, min(1.0, float(s_mean[idx_of[id_a], idx_of[id_b]])))
                elif mean_vecs[id_a] is not None and mean_vecs[id_b] is not None and mean_vecs[id_a].size == mean_vecs[id_b].size:
                    mean_sim = max(0.0, min(1.0, float(np.dot(mean_vecs[id_a], mean_vecs[id_b]))))
                if mean_sim is not None and mean_sim < mean_thresh:
                    continue
                mat_a = feat_mats[id_a] if id_a in feat_mats else feat_mats.setdefault(id_a, _track_feature_matrix(tr_a))
                mat_b = feat_mats[id_b] if id_b in feat_mats else feat_mats.setdefault(id_b, _track_feature_matrix(tr_b))
                if mat_a is None or mat_b is None or mat_a.shape[1] != mat_b.shape[1]:
                    continue
                max_p_sim = max(0.0, min(1.0, float(np.max(mat_a @ mat_b.T))))
                eff_mean = max_p_sim if mean_sim is None else mean_sim
                if max_p_sim >= must_link_thresh and eff_mean >= mean_thresh and _spatio_temporal_plausible(tr_a, tr_b, max_p_sim, fps, frame_diag):
                    candidates.append((max_p_sim, eff_mean, id_a, id_b))
        candidates.sort(key=lambda item: (item[0], item[1], -item[2], -item[3]), reverse=True)
        return candidates

    def consolidate_lost_pool(
        self, mb: Any, frame_idx: int, frame_events: List[Dict[str, Any]], frame_diag: float = 1469.0
    ) -> int:
        """Hợp nhất tham lam theo `max_p_sim` giảm dần trong `lost_tracks` với bảo vệ CL truyền bắc cầu."""
        self.sync_track_coexistence(mb)
        if len(mb.lost_tracks) < 2:
            return 0
        ext = getattr(mb, "extractor", None)
        uses_deep = bool(ext.uses_deep_embedding) if (ext is not None and hasattr(ext, "uses_deep_embedding")) else True
        must_link_thresh = self.must_link_sim_deep if uses_deep else self.must_link_sim_hsv
        fps = max(1.0, float(getattr(mb, "assumed_fps", 30.0)))
        merged_total = 0
        while len(mb.lost_tracks) >= 2:
            ids = sorted(tid for tid in mb.lost_tracks if int(tid) > 0)
            candidates = self._collect_merge_candidates(mb, ids, uses_deep, must_link_thresh, fps, frame_diag) if len(ids) >= 2 else []
            if not candidates:
                break
            touched: Set[int] = set()
            merged_in_pass = 0
            for max_p_sim, mean_sim, id_a, id_b in candidates:
                if id_a in touched or id_b in touched:
                    continue
                tr_a, tr_b = mb.lost_tracks.get(id_a), mb.lost_tracks.get(id_b)
                if tr_a is None or tr_b is None or id_b in tr_a.coexisted_ids or id_a in tr_b.coexisted_ids or not self.can_merge(id_a, id_b):
                    continue
                keep_id, drop_id = _select_keep_drop(id_a, tr_a, id_b, tr_b)
                if not self._union_roots(keep_id, drop_id):
                    continue
                drop_first = int(mb.lost_tracks[drop_id].first_seen_frame)
                _merge_clone_tracks(mb, keep_id, drop_id)
                mb.lost_tracks[keep_id].first_seen_frame = min(int(mb.lost_tracks[keep_id].first_seen_frame), drop_first)
                mb.total_clone_merges = int(getattr(mb, "total_clone_merges", 0)) + 1
                frame_events.append({
                    "type": "CLONE_MERGED", "layer": "4c", "f": frame_idx,
                    "track_id": keep_id, "dropped_id": drop_id, "sim": round(max_p_sim, 3),
                    "detail": f"[L4c] Gộp bản sao #{drop_id}→#{keep_id} (max_sim={max_p_sim:.2f}, mean={mean_sim:.2f})",
                })
                touched.update((id_a, id_b))
                merged_in_pass += 1
                merged_total += 1
            if merged_in_pass == 0:
                break
        return merged_total

    @staticmethod
    def _select_eviction_victim(lost_tracks: Dict[int, Any]) -> Optional[Tuple[int, float]]:
        best: Optional[Tuple[Tuple[float, float, int], int, float]] = None
        for tid, tr in lost_tracks.items():
            if getattr(tr, "is_locked", False):
                continue
            lost_sec = max(0.0, float(getattr(tr, "lost_elapsed_sec", 0.0)))
            prio = (float(getattr(tr, "hits", 0)) + 5.0 * float(len(tr.prototypes))) / (1.0 + lost_sec)
            key = (prio, -lost_sec, -int(tid))
            if best is None or key < best[0]:
                best = (key, tid, prio)
        return (best[1], best[2]) if best is not None else None

    def prune_and_cap_lost_pool(self, mb: Any, frame_idx: int, frame_events: List[Dict[str, Any]], frame_diag: float = 1469.0) -> Tuple[int, int]:
        """Định lý 4: Nén prototype track cũ (`> stale_prune_sec`) và giới hạn trần `max_lost_pool_size`."""
        pruned_protos = sum(
            _compress_stale_track(tr, self.stale_max_protos) for tr in mb.lost_tracks.values()
            if not getattr(tr, "is_locked", False) and float(getattr(tr, "lost_elapsed_sec", 0.0)) > self.stale_prune_sec and len(tr.prototypes) > self.stale_max_protos
        )
        evicted_tracks = 0
        if len(mb.lost_tracks) > self.max_lost_pool_size:
            self.consolidate_lost_pool(mb, frame_idx, frame_events, frame_diag=frame_diag)
            remap = getattr(mb, "id_remap_table", None)
            while len(mb.lost_tracks) > self.max_lost_pool_size and (victim := self._select_eviction_victim(mb.lost_tracks)) is not None:
                evict_id, min_prio = victim
                evicted_tr = mb.lost_tracks.pop(evict_id)
                if isinstance(remap, dict):
                    for r_k in [k for k, v in remap.items() if v == evict_id]:
                        remap.pop(r_k, None)
                evicted_tracks += 1
                frame_events.append({
                    "type": "LOST_CAP_EVICT", "layer": "4c", "f": frame_idx, "track_id": evict_id, "prio": round(min_prio, 3), "lost_sec": round(float(evicted_tr.lost_elapsed_sec), 2),
                    "detail": f"[L4c] Đẩy #{evict_id} khỏi lost_tracks do vượt trần {self.max_lost_pool_size} (prio={min_prio:.2f}, lost={evicted_tr.lost_elapsed_sec:.1f}s)",
                })
        return pruned_protos, evicted_tracks

    def archive_expired_track(self, tid: int, tr: Any) -> bool:
        """Định lý 9-1: Lưu track trưởng thành (`hits>=25`/locked) với <=3 prototype vàng vào Cold Archive 10 phút."""
        tid = int(tid)
        if tid <= 0 or tr is None or self.cold_archive_sec <= 0.0 or not getattr(tr, "prototypes", None):
            return False
        if not (getattr(tr, "is_locked", False) or int(getattr(tr, "hits", 0)) >= 25):
            return False
        _compress_stale_track(tr, 3)
        tr.cold_elapsed_sec = 0.0
        self.cold_archive[tid] = tr
        while len(self.cold_archive) > self.max_cold_archive_size:
            victims = [(float(getattr(t, "cold_elapsed_sec", 0.0)), -int(getattr(t, "hits", 0)), k) for k, t in self.cold_archive.items() if not getattr(t, "is_locked", False)]
            if not victims:
                break
            self.cold_archive.pop(max(victims)[2], None)
        return True

    def tick_cold_archive(self, step_dt: float) -> int:
        """Cập nhật đồng hồ `cold_elapsed_sec` và xóa track vượt `cold_archive_sec`."""
        dt, expired = max(0.0, float(step_dt)), []
        for tid, tr in self.cold_archive.items():
            tr.cold_elapsed_sec = float(getattr(tr, "cold_elapsed_sec", 0.0)) + dt
            if tr.cold_elapsed_sec > self.cold_archive_sec + 1e-6:
                expired.append(tid)
        for tid in expired:
            self.cold_archive.pop(tid, None)
        return len(expired)

    def _score_pool_pure(
        self, mb: Any, pool_items: Iterable[Tuple[int, Any]], q_vec: np.ndarray,
        cand_parts: Optional[np.ndarray], cand_vis: Optional[np.ndarray],
        current_ids: Set[int], prov_cid: Optional[int] = None, prov_tr: Any = None,
    ) -> List[Tuple[float, int, int, Any]]:
        attn_mode, active = getattr(mb, "attention_mode", "mini_attn"), getattr(mb, "active_tracks", {})
        locked_only = getattr(mb, "mode", "all") == "locked_only" and getattr(mb, "locked_target_id", None) is not None
        scored: List[Tuple[float, int, int, Any]] = []
        for tid, tr in pool_items:
            if tid <= 0 or tid in current_ids or tid in active or (locked_only and tid != mb.locked_target_id):
                continue
            if prov_tr is not None and self._violates_provisional_cl(tid, int(prov_cid or 0), prov_tr, tr):
                continue
            drm_vecs = collect_drm_vectors(mb, tr, q_vec.size) if attn_mode == "mini_attn" else None
            sim_g, _, anchor = tr.compute_part_similarity_detailed(q_vec, cand_parts=cand_parts, cand_vis=cand_vis, drm_vectors=drm_vecs, attention_mode=attn_mode)
            scored.append((float(sim_g), int(tid), int(anchor), tr))
        scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        return scored

    def match_cold_archive(
        self, mb: Any, query: np.ndarray, cand_parts: Optional[np.ndarray],
        cand_vis: Optional[np.ndarray], current_ids: Set[int],
    ) -> Optional[Tuple[int, float, int]]:
        """Định lý 9-1: Đối khớp ngoại hình thuần trên Cold Archive (không prox/head bonus, ngưỡng cao + biên >=0.05)."""
        q_vec = _unit_vec(query) if self.cold_archive else None
        if q_vec is None:
            return None
        scored = self._score_pool_pure(mb, self.cold_archive.items(), q_vec, cand_parts, cand_vis, current_ids)
        if not scored:
            return None
        req_cold = max(0.66, float(getattr(mb, "similarity_thresh", 0.58)) + 0.08)
        req_margin = max(0.05, float(getattr(mb, "ambiguity_margin", 0.05)))
        best_s, best_id, best_anc, _ = scored[0]
        if best_s < req_cold or (len(scored) >= 2 and (best_s - scored[1][0]) < req_margin):
            return None
        return best_id, best_s, best_anc

    def _violates_provisional_cl(self, tid: int, prov_cid: int, prov_tr: Any, tr: Any) -> bool:
        prov_coex = getattr(prov_tr, "coexisted_ids", ())
        if tid in prov_coex or prov_cid in getattr(tr, "coexisted_ids", ()) or (prov_cid > 0 and not self.can_merge(tid, prov_cid)):
            return True
        tid_root = self.find(tid)
        return any(int(oid) > 0 and self.find(int(oid)) == tid_root for oid in prov_coex)

    def _commit_recovered_track(
        self, mb: Any, matched_id: int, reacq: Any, prov_cid: Optional[int], cand: Dict[str, Any],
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
            f_upd, cand["bbox"], frame_idx, allow_feature_update=allow_upd, slicing_mode=reacq.slicing_mode, other_active_max_sim=other_sim, inter_margin=mb.proto_inter_margin,
            quality_score=avg_q, is_border_clipped=bool(cand.get("is_border_clipped", False)), conf=float(cand.get("conf", 1.0)), ema_scale=cand.get("ema_scale", 1.0),
            head_anchor=cand.get("head_anchor"), part_vectors=None if unmasked else cand.get("part_vecs"), part_vis=None if unmasked else cand.get("part_vis"),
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
        mb.reacquired_events.append({"frame": frame_idx, "raw_id": raw_id, "canonical_id": matched_id, "sim": round(float(sim), 4), "matched_proto_frame": best_anc})
        src_str = f" từ {prov_cid}" if prov_cid is not None else ""
        frame_events.append({
            "type": "REID_OK", "f": frame_idx, "raw_id": raw_id, "track_id": matched_id, "sim": round(float(sim), 3), "matched_proto_frame": best_anc,
            "detail": f"raw#{raw_id}→#{matched_id} [{tag}] thu hồi{src_str} (proto=f{best_anc}, sim={sim:.2f}>={req_used:.2f})",
        })
        cand.update({"canonical_id": matched_id, "track_id": matched_id, "reacquired": True, "sim": float(sim), "matched_proto_frame": best_anc})
        return matched_id

    def try_final_chance_reid(
        self, mb: Any, det_idx: int, prov_cid: int, prov_tr: Any, cand: Dict[str, Any],
        feat_gallery: Optional[np.ndarray], frame_idx: int, frame_diag: float,
        current_ids: Set[int], frame_events: List[Dict[str, Any]],
    ) -> Optional[int]:
        """Định lý 9-2: Lượt đối khớp cuối trước mốc ép promote >=36f để thu hồi bản sao về ID gốc."""
        q_vec, avg_q = _extract_best_query(prov_tr, feat_gallery, cand)
        if q_vec is None:
            return None
        req_fc = max(0.62, float(mb.similarity_thresh) + 0.04)
        c_parts = cand.get("part_vecs") if cand.get("is_clean", False) else None
        c_vis = cand.get("part_vis") if cand.get("is_clean", False) else None
        pool = list(mb.lost_tracks.items()) + [(d, t) for d, t in mb.dormant_tracks.items() if d > 0 and d not in mb.lost_tracks]
        scored = self._score_pool_pure(mb, pool, q_vec, c_parts, c_vis, current_ids, prov_cid=prov_cid, prov_tr=prov_tr)
        if scored:
            best_s, best_id, best_anc, best_tr = scored[0]
            for cs, cid, canc, ctr in scored[1:]:
                if (best_s - cs) <= 0.03 + 1e-9 and cid < best_id and is_clone_pair(best_tr, ctr):
                    best_id, best_anc, best_tr = cid, canc, ctr
            non_clones = [s for s, oid, _, otr in scored if oid != best_id and not is_clone_pair(best_tr, otr)]
            if best_s >= req_fc and (not non_clones or (best_s - non_clones[0]) >= float(mb.ambiguity_margin)):
                reacq, _ = mb._pop_waiting_track(best_id)
                if reacq is not None:
                    return self._commit_recovered_track(mb, best_id, reacq, prov_cid, cand, q_vec, avg_q, best_s, best_anc, req_fc, frame_idx, current_ids, frame_events, "final-chance")
        cold_hit = self.match_cold_archive(mb, q_vec, c_parts, c_vis, current_ids)
        if cold_hit is not None:
            cold_id, cold_s, cold_anc = cold_hit
            cold_tr = self.cold_archive.get(cold_id)
            if cold_tr is not None and not self._violates_provisional_cl(cold_id, prov_cid, prov_tr, cold_tr):
                reacq = self.cold_archive.pop(cold_id)
                self.total_cold_recoveries += 1
                return self._commit_recovered_track(mb, cold_id, reacq, prov_cid, cand, q_vec, avg_q, cold_s, cold_anc, max(0.66, float(mb.similarity_thresh) + 0.08), frame_idx, current_ids, frame_events, "cold-archive")
        return None

    def try_immediate_cold_recovery(
        self, mb: Any, reid_indices: List[int], cands: List[Dict[str, Any]],
        results: List[Optional[Dict[str, Any]]], current_ids: Set[int],
        frame_idx: int, frame_events: List[Dict[str, Any]], defer_to_tentative: Set[int],
    ) -> int:
        """Hồi sinh tức thời từ Cold Archive cho các detection sạch chưa khớp `lost_tracks`."""
        if not self.cold_archive:
            return 0
        recovered, req_cold = 0, max(0.66, float(mb.similarity_thresh) + 0.08)
        for idx_pos in reid_indices:
            cand = cands[idx_pos]
            feat = cand.get("feat")
            if results[idx_pos] is not None or not cand.get("is_clean", False) or cand.get("is_border_clipped", False) or feat is None or feat.size == 0:
                continue
            hit = self.match_cold_archive(mb, feat, cand.get("part_vecs"), cand.get("part_vis"), current_ids)
            if hit is None or (reacq := self.cold_archive.pop(hit[0], None)) is None:
                continue
            self.total_cold_recoveries += 1
            defer_to_tentative.discard(idx_pos)
            self._commit_recovered_track(mb, hit[0], reacq, None, cand, feat, float(cand.get("q_score", 0.7)), hit[1], hit[2], req_cold, frame_idx, current_ids, frame_events, "cold-archive")
            results[idx_pos] = cand
            recovered += 1
        return recovered

    def estimate_memory_bank_kb(self, mb: Any) -> float:
        """Ước lượng dung lượng bộ nhớ NumPy thực (KB) của `active + dormant + lost + cold_archive`."""
        arrs = list(getattr(mb, "_lock_anchor_protos", ()))
        for pool in (getattr(mb, "active_tracks", {}), getattr(mb, "dormant_tracks", {}), getattr(mb, "lost_tracks", {}), self.cold_archive):
            for tr in pool.values():
                arrs.append(getattr(tr, "mean_feature", None))
                arrs.extend(getattr(p, a, None) for p in getattr(tr, "prototypes", ()) for a in ("vector", "part_vectors", "part_vis"))
                arrs.extend(fv for fv, _ in getattr(tr, "tentative_clean_feats", ()))
        return round(sum(int(a.nbytes) for a in arrs if isinstance(a, np.ndarray)) / 1024.0, 3)

    @property
    def consolidated_unique_people(self) -> int:
        return sum(1 for tid, parent in self._parent.items() if tid == parent)

    def get_alias_map(self) -> Dict[int, int]:
        return {tid: root for tid in sorted(self._parent) if (root := self.find(tid)) != tid}
