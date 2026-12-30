"""
Tầng Model — Orchestrator Ngân hàng Bộ nhớ Ngoại hình 5 Tầng (`AppearanceMemoryBank`).
Đóng gói chu trình 7 pha tinh gọn (mỗi tệp <= 450 SLOC, mỗi hàm <= 65 dòng), chống rò cache không mask
của BoT-SORT, cờ bẩn `_last_lost_keys` chống quét thừa `O(L²·K²)` và an toàn đa luồng `RLock`.
"""

from __future__ import annotations

from collections import deque
import math
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from src.config import (
    DEFAULT_ADAPTIVE_EXTRACTION, DEFAULT_AMBIGUITY_MARGIN, DEFAULT_BORDER_EXIT_NO_PROX_SEC,
    DEFAULT_BORDER_MARGIN_PX, DEFAULT_DEEP_PARTIAL_SIM_THRESH, DEFAULT_DEEP_PROTO_CONSIST_SIM,
    DEFAULT_DEEP_PROTO_DUP_THRESH, DEFAULT_DEEP_PROTO_MIN_THRESH, DEFAULT_DEEP_SIM_THRESH,
    DEFAULT_DORMANT_GRACE_SEC, DEFAULT_FEATURE_UPDATE_INTERVAL, DEFAULT_LOCKED_LOST_SEC,
    DEFAULT_MAX_LOST_FRAMES, DEFAULT_MAX_LOST_SEC, DEFAULT_MAX_PROTOTYPES, DEFAULT_MIN_QUALITY_SCORE,
    DEFAULT_PARTIAL_SIM_THRESH, DEFAULT_PROTO_CLEAN_CONF, DEFAULT_PROTO_CONSIST_SIM,
    DEFAULT_PROTO_DUP_THRESH, DEFAULT_PROTO_INTER_MARGIN, DEFAULT_PROTO_MIN_THRESH,
    DEFAULT_REID_BACKEND, DEFAULT_REID_UPDATE_INTERVAL, DEFAULT_SIM_THRESH,
    DEFAULT_TENTATIVE_MAX_FRAMES, DEFAULT_TENTATIVE_MIN_CLEAN,
)
from src.models.reid.batch_prep import prepare_and_extract_batch, select_active_winners
from src.models.reid.crop_quality import find_interacting_detections
from src.models.reid.features import AppearanceFeatureExtractor
from src.models.reid.identity_consolidator import OnlineIdentityConsolidator
from src.models.reid.lock_and_dedup import (
    lock_anchor_similarity, maybe_append_clean_lock_anchor,
    refresh_lock_anchors_from_track, run_target_lock_swap_guard, update_coexistence_graph,
)
from src.models.reid.matcher import (
    compute_ambiguity_margin, find_dormant_short_gap_match, match_immediate_reid,
)
from src.models.reid.memory_attention import DEFAULT_ATTENTION_MODE, VALID_ATTENTION_MODES
from src.models.reid.pool_lifecycle import (
    confirm_tentative_reid, promote_provisional_to_canonical,
    rotate_and_expire_pools, spawn_unmatched_tracks, try_shadow_bridge_recovery,
)
from src.models.reid.prototype_gallery import TrackMemory


class AppearanceMemoryBank:
    """Hệ thống Ngân hàng Bộ nhớ Ngoại hình 5 Tầng thời gian thực theo giây."""

    _compute_ambiguity_margin = staticmethod(compute_ambiguity_margin)
    _find_interacting_detections = staticmethod(find_interacting_detections)
    DEFAULT_SHADOW_WINDOW_SEC: float = 2.0

    def __init__(
        self,
        feature_extractor: Optional[AppearanceFeatureExtractor] = None,
        similarity_thresh: Optional[float] = None,
        partial_sim_thresh: Optional[float] = None,
        max_lost_frames: int = DEFAULT_MAX_LOST_FRAMES,
        max_lost_sec: Optional[float] = DEFAULT_MAX_LOST_SEC,
        locked_lost_sec: Optional[float] = DEFAULT_LOCKED_LOST_SEC,
        max_spatial_distance: float = 450.0,
        max_history: int = DEFAULT_MAX_PROTOTYPES,
        mode: str = "all",
        adaptive_extraction: bool = DEFAULT_ADAPTIVE_EXTRACTION,
        feature_update_interval: Optional[int] = None,
        assumed_fps: float = 30.0,
        proto_dup_thresh: Optional[float] = None,
        proto_min_thresh: Optional[float] = None,
        proto_clean_conf: float = DEFAULT_PROTO_CLEAN_CONF,
        proto_inter_margin: float = DEFAULT_PROTO_INTER_MARGIN,
        proto_consist_sim: Optional[float] = None,
        reid_backend: str = DEFAULT_REID_BACKEND,
        reid_arch: Optional[str] = None,
        naive_rgb_black_mask: bool = False,
        border_margin_px: int = DEFAULT_BORDER_MARGIN_PX,
        min_quality_score: float = DEFAULT_MIN_QUALITY_SCORE,
        dormant_grace_sec: float = DEFAULT_DORMANT_GRACE_SEC,
        border_exit_no_prox_sec: float = DEFAULT_BORDER_EXIT_NO_PROX_SEC,
        tentative_min_clean: int = DEFAULT_TENTATIVE_MIN_CLEAN,
        tentative_max_frames: int = DEFAULT_TENTATIVE_MAX_FRAMES,
        ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
        shadow_window_sec: float = DEFAULT_SHADOW_WINDOW_SEC,
        attention_mode: str = DEFAULT_ATTENTION_MODE,
    ):
        self.extractor = feature_extractor or AppearanceFeatureExtractor(
            backend=reid_backend, reid_arch=reid_arch, naive_rgb_black_mask=naive_rgb_black_mask
        )
        is_deep = bool(self.extractor.uses_deep_embedding)
        self.similarity_thresh = float(
            similarity_thresh if similarity_thresh is not None else (DEFAULT_DEEP_SIM_THRESH if is_deep else DEFAULT_SIM_THRESH)
        )
        self.partial_sim_thresh = float(
            partial_sim_thresh if partial_sim_thresh is not None else (DEFAULT_DEEP_PARTIAL_SIM_THRESH if is_deep else DEFAULT_PARTIAL_SIM_THRESH)
        )
        self.max_lost_frames = int(max_lost_frames)
        self.max_lost_sec = None if max_lost_sec is None else max(0.0, float(max_lost_sec))
        self.locked_lost_sec = None if locked_lost_sec is None else max(0.0, float(locked_lost_sec))
        self.max_spatial_distance, self.max_history = float(max_spatial_distance), max(1, int(max_history))
        self.mode, self.adaptive_extraction, self.assumed_fps = mode.lower(), adaptive_extraction, max(1.0, float(assumed_fps))
        self.feature_update_interval = max(
            1,
            int(feature_update_interval if feature_update_interval is not None else (DEFAULT_REID_UPDATE_INTERVAL if is_deep else DEFAULT_FEATURE_UPDATE_INTERVAL)),
        )
        self.proto_dup_thresh = float(
            proto_dup_thresh if proto_dup_thresh is not None else (DEFAULT_DEEP_PROTO_DUP_THRESH if is_deep else DEFAULT_PROTO_DUP_THRESH)
        )
        self.proto_min_thresh = float(
            proto_min_thresh if proto_min_thresh is not None else (DEFAULT_DEEP_PROTO_MIN_THRESH if is_deep else DEFAULT_PROTO_MIN_THRESH)
        )
        self.proto_clean_conf, self.proto_inter_margin = max(0.35, float(proto_clean_conf)), float(proto_inter_margin)
        self.proto_consist_sim = float(
            proto_consist_sim if proto_consist_sim is not None else (DEFAULT_DEEP_PROTO_CONSIST_SIM if is_deep else DEFAULT_PROTO_CONSIST_SIM)
        )
        self.border_margin_px, self.min_quality_score = max(2, int(border_margin_px)), float(min_quality_score)
        self.dormant_grace_sec, self.border_exit_no_prox_sec = max(0.0, float(dormant_grace_sec)), max(0.0, float(border_exit_no_prox_sec))
        self.tentative_min_clean = max(1, int(tentative_min_clean))
        self.tentative_max_frames = max(self.tentative_min_clean, int(tentative_max_frames))
        self.ambiguity_margin, self.shadow_window_sec = max(0.0, float(ambiguity_margin)), max(0.0, float(shadow_window_sec))
        self.attention_mode = attention_mode if attention_mode in VALID_ATTENTION_MODES else DEFAULT_ATTENTION_MODE
        self._lock = threading.RLock()
        self._init_mutable_state()

    def _init_mutable_state(self) -> None:
        self.id_remap_table: Dict[int, int] = {}
        self.next_canonical_id: int = 1
        self._next_provisional_id: int = -1
        self.active_tracks: Dict[int, TrackMemory] = {}
        self.dormant_tracks: Dict[int, TrackMemory] = {}
        self.lost_tracks: Dict[int, TrackMemory] = {}
        self._lost_pool_dirty: bool = False
        self._last_lost_keys: Tuple[int, ...] = ()
        self.consolidator = OnlineIdentityConsolidator()
        self._last_frame_diag, self.last_pan_mag = 1469.0, 0.0

        self.locked_target_id: Optional[int] = None
        self._lock_anchor_protos: List[np.ndarray] = []
        self._lock_post_overlap_watch: int = 0
        self._lock_swap_streak: Dict[int, int] = {}
        self.total_lock_swap_recoveries: int = 0

        self.reacquired_events: deque = deque(maxlen=2000)
        self.last_frame_events: List[Dict[str, Any]] = []
        self.last_promoted_ids: List[Tuple[int, int]] = []
        self.last_reid_ms: float = 0.0
        self.total_reacquired_count = self.total_extractions_performed = self.total_extractions_skipped = 0
        self.total_remap_changes = self.total_ema_locked_frames = self.ema_locked_this_frame = 0
        self.total_border_clip_skips = self.total_dormant_recoveries = self.total_shadow_bridges = 0
        self.total_ambiguous_skips = self.total_clone_merges = 0
        self.total_lost_pruned = self.total_lost_cap_evicts = 0

    def _max_other_active_sim(self, self_cid: int, feat: np.ndarray, slicing_mode: Optional[str] = None) -> float:
        if feat is None or feat.size == 0 or len(self.active_tracks) <= 1:
            return 0.0
        best = 0.0
        is_unified = self.extractor.uses_deep_embedding or (slicing_mode == "unified")
        for other_id, other_tr in self.active_tracks.items():
            if other_id == self_cid or other_id < 0 or other_tr.mean_feature.size != feat.size:
                continue
            if (not is_unified) and slicing_mode is not None and other_tr.slicing_mode != slicing_mode:
                continue
            s = float(np.dot(feat, other_tr.mean_feature))
            if s > best:
                best = s
        return max(0.0, min(1.0, best))

    def _lock_anchor_sim(self, feat: Optional[np.ndarray]) -> float:
        return lock_anchor_similarity(self._lock_anchor_protos, feat)

    def lock_target(self, target_id: int) -> bool:
        with self._lock:
            canonical_id = self.id_remap_table.get(target_id, target_id)
            if canonical_id <= 0:
                return False
            for pool_name, pool in (("Active", self.active_tracks), ("Dormant", self.dormant_tracks), ("Lost", self.lost_tracks)):
                if canonical_id not in pool:
                    continue
                if self.locked_target_id is not None and self.locked_target_id != canonical_id:
                    for p_old in (self.active_tracks, self.dormant_tracks, self.lost_tracks):
                        if self.locked_target_id in p_old:
                            p_old[self.locked_target_id].is_locked = False
                self.locked_target_id = canonical_id
                tr = pool[canonical_id]
                tr.is_locked = True
                tr.tentative_reid_active = False
                self._lock_anchor_protos.clear()
                self._lock_swap_streak.clear()
                self._lock_post_overlap_watch = 0
                refresh_lock_anchors_from_track(self._lock_anchor_protos, tr)
                print(f"[*] [MemoryBank] ĐÃ KHÓA MỤC TIÊU ({pool_name}): ID #{canonical_id} (anchors={len(self._lock_anchor_protos)})")
                return True
            print(f"[!] [MemoryBank] Không tìm thấy ID #{target_id} để khóa mục tiêu.")
            return False

    def unlock_target(self) -> None:
        with self._lock:
            if self.locked_target_id is None:
                return
            for pool in (self.active_tracks, self.dormant_tracks, self.lost_tracks):
                if self.locked_target_id in pool:
                    pool[self.locked_target_id].is_locked = False
            print(f"[*] [MemoryBank] Đã hủy khóa mục tiêu ID #{self.locked_target_id}")
            self.locked_target_id = None
            self._lock_anchor_protos.clear()
            self._lock_swap_streak.clear()
            self._lock_post_overlap_watch = 0

    def _deduplicate_lost_pool(self, frame_idx: int, frame_events: List[Dict[str, Any]]) -> int:
        merged = self.consolidator.consolidate_lost_pool(self, frame_idx, frame_events, frame_diag=self._last_frame_diag)
        self._lost_pool_dirty = False
        self._last_lost_keys = tuple(self.lost_tracks.keys())
        return merged

    def _pop_waiting_track(self, cid: int) -> Tuple[Optional[TrackMemory], bool]:
        tr = self.lost_tracks.pop(cid, None)
        if tr is not None:
            return tr, False
        tr = self.dormant_tracks.pop(cid, None)
        return (tr, True) if tr is not None else (None, False)

    def _step_update_active_tracks(
        self,
        frame_idx: int,
        cands: List[Dict[str, Any]],
        results: List[Optional[Dict[str, Any]]],
        current_ids: Set[int],
        frame_events: List[Dict[str, Any]],
    ) -> Tuple[List[int], List[Tuple[int, int]]]:
        reid_indices: List[int] = []
        tentative_ready: List[Tuple[int, int]] = []
        for i, c in enumerate(cands):
            if not c["is_active_win"]:
                reid_indices.append(i)
                continue
            cid = c["canonical_id"]
            track = self.active_tracks[cid]
            if c["ema_locked_now"]:
                self.total_ema_locked_frames += 1
                self.ema_locked_this_frame += 1
                if c["is_interacting"] and not track.was_ema_locked:
                    frame_events.append({
                        "type": "EMA_LOCKED", "f": frame_idx, "track_id": cid,
                        "detail": f"#{cid} bắt đầu khóa cập nhật góc nhìn (đang chồng lấn, conf={c['conf']:.2f})",
                    })
                elif c["is_border_clipped"] and not track.recent_border_clip:
                    self.total_border_clip_skips += 1
                    frame_events.append({
                        "type": "BORDER_CLIP_SKIP", "f": frame_idx, "track_id": cid,
                        "detail": f"#{cid} bỏ qua cập nhật góc nhìn (cắt mép khung hình)",
                    })
            track.was_ema_locked = bool(c["ema_locked_now"] and c["is_interacting"])

            feat_gallery = None if c["from_unmasked_cache"] else c["feat"]
            other_sim = (
                self._max_other_active_sim(cid, feat_gallery, slicing_mode=c["extract_mode"])
                if (feat_gallery is not None and c["is_clean"])
                else 0.0
            )
            p_ev = track.update(
                feat_gallery, c["bbox"], frame_idx, allow_feature_update=bool(c["is_clean"] and self.last_pan_mag <= 25.0),
                slicing_mode=c["extract_mode"], other_active_max_sim=other_sim,
                inter_margin=self.proto_inter_margin, quality_score=c["q_score"],
                is_border_clipped=c["is_border_clipped"], conf=c["conf"],
                ema_scale=c.get("ema_scale", 1.0), head_anchor=c.get("head_anchor"),
                part_vectors=None if c["from_unmasked_cache"] else c.get("part_vecs"),
                part_vis=None if c["from_unmasked_cache"] else c.get("part_vis"),
            )
            if p_ev is not None:
                frame_events.append(p_ev)

            cid = self._advance_tentative_state(i, cid, c, track, feat_gallery, frame_idx, current_ids, frame_events, tentative_ready)
            current_ids.add(cid)
            if cid == self.locked_target_id:
                maybe_append_clean_lock_anchor(
                    self._lock_anchor_protos, self._lock_post_overlap_watch, bool(c["is_clean"] and not c["is_interacting"]), c["q_score"], feat_gallery
                )
            c["canonical_id"] = c["track_id"] = cid
            results[i] = c
        return reid_indices, tentative_ready

    def _advance_tentative_state(
        self,
        det_idx: int,
        cid: int,
        cand: Dict[str, Any],
        track: TrackMemory,
        feat_gallery: Optional[np.ndarray],
        frame_idx: int,
        current_ids: Set[int],
        frame_events: List[Dict[str, Any]],
        tentative_ready: List[Tuple[int, int]],
    ) -> int:
        has_clean_proto = any(p.quality_score >= 0.35 for p in track.prototypes) or bool(track.tentative_clean_feats)
        if not track.tentative_reid_active:
            if cid < 0 and (has_clean_proto or track.hits >= 15):
                return promote_provisional_to_canonical(self, cid, frame_idx, cand["raw_id"], frame_events, None, current_ids)
            return cid
        has_waiting = bool(self.lost_tracks) or any(d > 0 for d in self.dormant_tracks) or bool(self.consolidator.cold_archive)
        if track.is_locked or not has_waiting:
            track.tentative_reid_active = False
            track.tentative_clean_feats.clear()
            if cid < 0 and (has_clean_proto or track.hits >= 15):
                return promote_provisional_to_canonical(self, cid, frame_idx, cand["raw_id"], frame_events, None, current_ids)
            return cid

        track.tentative_age_frames += 1
        if cand["is_clean"] and feat_gallery is not None and feat_gallery.size > 0:
            track.tentative_clean_feats.append((feat_gallery.copy(), cand["q_score"]))
            has_clean_proto = True
        if track.tentative_age_frames >= max(36, self.tentative_max_frames * 4):
            if cid < 0 and (fc_id := self.consolidator.try_final_chance_reid(self, det_idx, cid, track, cand, feat_gallery, frame_idx, self._last_frame_diag, current_ids, frame_events)) is not None:
                return fc_id
            track.tentative_reid_active = False
            track.tentative_clean_feats.clear()
            if cid < 0 and (has_clean_proto or track.hits >= 15):
                return promote_provisional_to_canonical(self, cid, frame_idx, cand["raw_id"], frame_events, None, current_ids)
            return cid
        if len(track.tentative_clean_feats) >= self.tentative_min_clean and has_waiting:
            tentative_ready.append((det_idx, cid))
        return cid

    def _step_recover_dormant(
        self,
        frame: np.ndarray,
        frame_idx: int,
        reid_indices: List[int],
        cands: List[Dict[str, Any]],
        results: List[Optional[Dict[str, Any]]],
        current_ids: Set[int],
        frame_events: List[Dict[str, Any]],
    ) -> List[int]:
        if not reid_indices or not self.dormant_tracks:
            return reid_indices
        remaining: List[int] = []
        for idx_pos in reid_indices:
            cand = cands[idx_pos]
            matched_did = find_dormant_short_gap_match(self, frame, cand, current_ids, head_anchor=cand.get("head_anchor"))
            if matched_did is None:
                remaining.append(idx_pos)
                continue
            dtr = self.dormant_tracks.pop(matched_did)
            f_upd = None if cand["from_unmasked_cache"] else cand["feat_by_mode"].get(dtr.slicing_mode, cand["feat"])
            other_sim = (
                self._max_other_active_sim(matched_did, f_upd, slicing_mode=dtr.slicing_mode)
                if (cand["is_clean"] and f_upd is not None)
                else 0.0
            )
            p_ev = dtr.update(
                f_upd, cand["bbox"], frame_idx, allow_feature_update=bool(cand["is_clean"] and self.last_pan_mag <= 25.0),
                slicing_mode=dtr.slicing_mode, other_active_max_sim=other_sim,
                inter_margin=self.proto_inter_margin, quality_score=cand["q_score"],
                is_border_clipped=cand["is_border_clipped"], conf=cand["conf"],
                ema_scale=cand.get("ema_scale", 1.0), head_anchor=cand.get("head_anchor"),
                part_vectors=None if cand["from_unmasked_cache"] else cand.get("part_vecs"),
                part_vis=None if cand["from_unmasked_cache"] else cand.get("part_vis"),
            )
            if p_ev is not None:
                frame_events.append(p_ev)
            self.active_tracks[matched_did] = dtr
            self.id_remap_table[cand["raw_id"]] = matched_did
            current_ids.add(matched_did)
            self.total_dormant_recoveries += 1
            cand["canonical_id"] = cand["track_id"] = matched_did
            cand["reacquired"] = False
            results[idx_pos] = cand
        return remaining

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        raw_detections: List[Dict[str, Any]],
        dt: Optional[float] = None,
        precomputed_feats: Optional[Dict[Tuple[int, int, int, int], np.ndarray]] = None, pan_mag: float = 0.0,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            return self._process_frame_locked(frame, frame_idx, raw_detections, dt=dt, precomputed_feats=precomputed_feats, pan_mag=pan_mag)

    def _process_frame_locked(
        self,
        frame: np.ndarray,
        frame_idx: int,
        raw_detections: List[Dict[str, Any]],
        dt: Optional[float] = None,
        precomputed_feats: Optional[Dict[Tuple[int, int, int, int], np.ndarray]] = None, pan_mag: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """Chu trình xử lý 7 pha tinh gọn trên từng khung hình (~35 dòng)."""
        t0 = time.perf_counter()
        self.last_pan_mag = float(pan_mag)
        step_dt = float(dt) if (dt is not None and dt > 0.0) else (1.0 / self.assumed_fps)
        h_img, w_img = frame.shape[:2]
        frame_diag = float(math.hypot(w_img, h_img))
        self._last_frame_diag = frame_diag
        max_extrap = max(15, int(round(1.5 / max(step_dt, 1e-3))))
        results: List[Optional[Dict[str, Any]]] = [None] * len(raw_detections)
        current_ids: Set[int] = set()
        frame_events: List[Dict[str, Any]] = []
        self.last_promoted_ids = []
        self.ema_locked_this_frame = 0

        interacting = find_interacting_detections(raw_detections)
        winners = select_active_winners(self, raw_detections)
        cands = prepare_and_extract_batch(self, frame, frame_idx, raw_detections, interacting, winners, precomputed_feats)

        reid_indices, tentative_ready = self._step_update_active_tracks(frame_idx, cands, results, current_ids, frame_events)
        run_target_lock_swap_guard(self, frame, frame_idx, results, interacting, current_ids, frame_events)
        reid_indices = try_shadow_bridge_recovery(
            self, frame, frame_idx, reid_indices, cands, results, current_ids, frame_events, frame_diag
        )
        reid_indices = self._step_recover_dormant(frame, frame_idx, reid_indices, cands, results, current_ids, frame_events)

        if len(self.lost_tracks) >= 2 and (self._lost_pool_dirty or tuple(self.lost_tracks.keys()) != self._last_lost_keys):
            self._deduplicate_lost_pool(frame_idx, frame_events)

        confirm_tentative_reid(
            self, frame, frame_idx, tentative_ready, raw_detections, interacting, results, current_ids, frame_events, max_extrap, frame_diag
        )
        defer_set = match_immediate_reid(
            self, frame, frame_idx, reid_indices, cands, results, current_ids, frame_events, max_extrap, frame_diag
        )
        spawn_unmatched_tracks(self, frame_idx, reid_indices, defer_set, cands, results, current_ids, frame_events)
        update_coexistence_graph(self.active_tracks, current_ids)
        pos_ids = [cid for cid in current_ids if cid > 0]
        for cid in pos_ids:
            self.consolidator.register_id(cid)
        self.consolidator.record_coexistence(pos_ids)
        rotate_and_expire_pools(self, frame_idx, step_dt, w_img, h_img, current_ids, frame_events)
        pruned, evicted = self.consolidator.prune_and_cap_lost_pool(self, frame_idx, frame_events, frame_diag=frame_diag)
        self.total_lost_pruned += pruned
        self.total_lost_cap_evicts += evicted
        if evicted > 0:
            self._last_lost_keys = tuple(self.lost_tracks.keys())

        self.last_reid_ms = (time.perf_counter() - t0) * 1000.0
        self.last_frame_events = frame_events
        return [r for r in results if r is not None]

    def get_prototype_bank_snapshot(self, max_tracks: int = 20) -> Dict[str, Any]:
        with self._lock:
            snap: Dict[str, Any] = {str(tid): tr.get_prototype_summary("active") for tid, tr in sorted(self.active_tracks.items())}
            for status_lbl, pool in (("dormant", self.dormant_tracks), ("lost", self.lost_tracks)):
                for tid, tr in sorted(pool.items(), key=lambda kv: kv[1].lost_elapsed_sec):
                    if len(snap) >= max_tracks:
                        break
                    snap[str(tid)] = tr.get_prototype_summary(status_lbl)
            return snap

    @property
    def consolidated_unique_people(self) -> int:
        n = self.consolidator.consolidated_unique_people
        return n if n > 0 else max(0, self.next_canonical_id - 1 - self.total_clone_merges)

    def reset(self) -> None:
        with self._lock:
            self._init_mutable_state()

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            total_ops = self.total_extractions_performed + self.total_extractions_skipped
            skip_pct = (self.total_extractions_skipped / total_ops * 100.0) if total_ops > 0 else 0.0
            total_protos = sum(
                len(t.prototypes)
                for pool in (self.active_tracks, self.dormant_tracks, self.lost_tracks)
                for t in pool.values()
            )
            return {
                "reid_backend": self.extractor.backend_info,
                "attention_mode": self.attention_mode,
                "total_reacquired": self.total_reacquired_count,
                "total_remap_changes": self.total_remap_changes,
                "total_dormant_recoveries": self.total_dormant_recoveries,
                "total_shadow_bridges": self.total_shadow_bridges,
                "total_border_clip_skips": self.total_border_clip_skips,
                "total_ambiguous_skips": self.total_ambiguous_skips,
                "total_clone_merges": self.total_clone_merges,
                "total_lost_pruned": self.total_lost_pruned,
                "total_lost_cap_evicts": self.total_lost_cap_evicts,
                "total_lock_swap_recoveries": self.total_lock_swap_recoveries,
                "active_tracks_count": sum(1 for k in self.active_tracks if k > 0),
                "dormant_tracks_count": len(self.dormant_tracks),
                "lost_tracks_count": len(self.lost_tracks),
                "cold_archive_count": len(self.consolidator.cold_archive), "total_cold_recoveries": self.consolidator.total_cold_recoveries,
                "total_prototypes": total_protos,
                "unique_canonical_ids": max(0, self.next_canonical_id - 1),
                "consolidated_unique_people": self.consolidated_unique_people,
                "extractions_performed": self.total_extractions_performed,
                "extractions_skipped": self.total_extractions_skipped,
                "extractions_skipped_percent": skip_pct,
                "events": list(self.reacquired_events),
            }
