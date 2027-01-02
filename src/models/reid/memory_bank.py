"""
Tầng Model — Orchestrator Ngân hàng Bộ nhớ Ngoại hình 5 Tầng (`AppearanceMemoryBank`).
Đóng gói chu trình 7 pha tinh gọn (mỗi tệp <= 360 SLOC, mỗi hàm <= 75 dòng), chống rò cache không mask
của BoT-SORT, cờ bẩn `_last_lost_keys` chống quét thừa `O(L²·K²)` và an toàn đa luồng `RLock`.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from src.config import (
    DEFAULT_ADAPTIVE_EXTRACTION, DEFAULT_AMBIGUITY_MARGIN, DEFAULT_BORDER_EXIT_NO_PROX_SEC,
    DEFAULT_BORDER_MARGIN_PX, DEFAULT_DEEP_PARTIAL_SIM_THRESH, DEFAULT_DEEP_PROTO_CONSIST_SIM,
    DEFAULT_DEEP_PROTO_DUP_THRESH, DEFAULT_DEEP_PROTO_MIN_THRESH, DEFAULT_DEEP_SIM_THRESH,
    DEFAULT_DORMANT_GRACE_SEC, DEFAULT_FEATURE_UPDATE_INTERVAL, DEFAULT_LOCK_FOCUS_MODE,
    DEFAULT_LOCKED_LOST_SEC, DEFAULT_MAX_LOST_FRAMES, DEFAULT_MAX_LOST_SEC, DEFAULT_MAX_PROTOTYPES,
    DEFAULT_MIN_QUALITY_SCORE, DEFAULT_NEW_TRACK_INIT_FRAMES, DEFAULT_PARTIAL_SIM_THRESH,
    DEFAULT_PROTO_CLEAN_CONF,
    DEFAULT_PROTO_CONSIST_SIM, DEFAULT_PROTO_DUP_THRESH, DEFAULT_PROTO_INTER_MARGIN,
    DEFAULT_PROTO_MIN_THRESH, DEFAULT_REID_BACKEND, DEFAULT_REID_UPDATE_INTERVAL,
    DEFAULT_SIM_THRESH, DEFAULT_TENTATIVE_MAX_FRAMES, DEFAULT_TENTATIVE_MIN_CLEAN,
    VALID_LOCK_FOCUS_MODES,
)
from src.models.reid.bank_helpers import (
    build_bank_summary,
    build_prototype_bank_snapshot,
    init_bank_mutable_state,
    lock_bank_target,
    max_other_active_sim,
    unlock_bank_target,
)
from src.models.reid.batch_prep import prepare_and_extract_batch, select_active_winners
from src.models.reid.crop_quality import find_interacting_detections
from src.models.reid.features import AppearanceFeatureExtractor
from src.models.reid.lock_and_dedup import (
    lock_anchor_similarity,
    maybe_append_clean_lock_anchor,
    run_target_lock_swap_guard,
    update_coexistence_graph,
)
from src.models.reid.matcher import (
    compute_ambiguity_margin,
    match_immediate_reid,
    recover_dormant_short_gap,
)
from src.models.reid.memory_attention import DEFAULT_ATTENTION_MODE, VALID_ATTENTION_MODES
from src.models.reid.pool_lifecycle import (
    confirm_tentative_reid,
    promote_provisional_to_canonical,
    rotate_and_expire_pools,
    spawn_unmatched_tracks,
    try_shadow_bridge_recovery,
)
from src.models.reid.prototype_gallery import TrackMemory
from src.models.reid.vip_and_probation import (
    is_border_query_safe,
    is_nested_in_active_track,
    try_vip_locked_fast_recovery,
)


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
        lock_focus_mode: str = DEFAULT_LOCK_FOCUS_MODE,
        new_track_init_frames: int = DEFAULT_NEW_TRACK_INIT_FRAMES,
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
        lf = str(lock_focus_mode or DEFAULT_LOCK_FOCUS_MODE).strip().lower()
        self.lock_focus_mode = lf if lf in VALID_LOCK_FOCUS_MODES else DEFAULT_LOCK_FOCUS_MODE
        self.new_track_init_frames = max(1, int(new_track_init_frames))
        self._lock = threading.RLock()
        self._init_mutable_state()

    def _init_mutable_state(self) -> None:
        init_bank_mutable_state(self)

    def _max_other_active_sim(self, self_cid: int, feat: np.ndarray, slicing_mode: Optional[str] = None) -> float:
        return max_other_active_sim(self, self_cid, feat, slicing_mode=slicing_mode)

    def _lock_anchor_sim(self, feat: Optional[np.ndarray]) -> float:
        return lock_anchor_similarity(self._lock_anchor_protos, feat)

    def is_focused_lock_mode(self) -> bool:
        """Đang bật chế độ tập trung khóa (`locked_only`) với 1 mục tiêu cụ thể."""
        return bool(self.mode == "locked_only" and self.locked_target_id is not None)

    def is_focused_lock_active(self) -> bool:
        """Đang ở chế độ tập trung khóa VÀ mục tiêu khóa đang hiện rõ trong `active_tracks`."""
        return bool(self.is_focused_lock_mode() and self.locked_target_id in self.active_tracks)

    def is_locked_target_waiting(self) -> bool:
        """Đang có mục tiêu khóa (`locked_target_id`) tạm mất dấu trong `dormant_tracks` hoặc `lost_tracks`."""
        lid = self.locked_target_id
        return bool(lid is not None and lid not in self.active_tracks and (lid in self.dormant_tracks or lid in self.lost_tracks))

    def lock_target(self, target_id: int) -> bool:
        with self._lock:
            return lock_bank_target(self, target_id)

    def unlock_target(self) -> None:
        with self._lock:
            unlock_bank_target(self)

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
        is_nested = cid < 0 and is_nested_in_active_track(self, cand["bbox"], self_cid=cid)
        if not track.tentative_reid_active:
            if cid < 0 and (not is_nested) and (track.hits >= self.new_track_init_frames):
                return promote_provisional_to_canonical(self, cid, frame_idx, cand["raw_id"], frame_events, None, current_ids)
            return cid
        has_waiting = bool(self.lost_tracks) or any(d > 0 for d in self.dormant_tracks) or bool(self.consolidator.cold_archive)
        if track.is_locked or not has_waiting:
            track.tentative_reid_active = False
            track.tentative_clean_feats.clear()
            if cid < 0 and (not is_nested) and (track.hits >= self.new_track_init_frames):
                return promote_provisional_to_canonical(self, cid, frame_idx, cand["raw_id"], frame_events, None, current_ids)
            return cid

        track.tentative_age_frames += 1
        border_q_ok = bool(
            cand["is_border_clipped"]
            and is_border_query_safe(self._last_frame_hw, cand["bbox"], float(cand["conf"]), bool(cand["is_interacting"]))
        )
        if (cand["is_clean"] or border_q_ok) and feat_gallery is not None and feat_gallery.size > 0:
            q_val = cand["q_score"] if cand["is_clean"] else max(0.50, min(0.60, float(cand["conf"]) * 0.65))
            track.tentative_clean_feats.append((feat_gallery.copy(), q_val))
            has_clean_proto = True
        if track.tentative_age_frames >= max(36, self.tentative_max_frames * 4):
            if cid < 0 and (fc_id := self.consolidator.try_final_chance_reid(self, det_idx, cid, track, cand, feat_gallery, frame_idx, self._last_frame_diag, current_ids, frame_events)) is not None:
                return fc_id
            track.tentative_reid_active = False
            track.tentative_clean_feats.clear()
            if cid < 0 and (not is_nested) and (has_clean_proto or track.hits >= 15):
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
        return recover_dormant_short_gap(self, frame, frame_idx, reid_indices, cands, results, current_ids, frame_events)

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        raw_detections: List[Dict[str, Any]],
        dt: Optional[float] = None,
        precomputed_feats: Optional[Dict[Tuple[int, int, int, int], np.ndarray]] = None,
        pan_mag: float = 0.0,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            return self._process_frame_locked(frame, frame_idx, raw_detections, dt=dt, precomputed_feats=precomputed_feats, pan_mag=pan_mag)

    def _process_frame_locked(
        self,
        frame: np.ndarray,
        frame_idx: int,
        raw_detections: List[Dict[str, Any]],
        dt: Optional[float] = None,
        precomputed_feats: Optional[Dict[Tuple[int, int, int, int], np.ndarray]] = None,
        pan_mag: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """Chu trình xử lý 7 pha tinh gọn trên từng khung hình (~35 dòng)."""
        t0 = time.perf_counter()
        self.last_pan_mag = float(pan_mag)
        step_dt = float(dt) if (dt is not None and dt > 0.0) else (1.0 / self.assumed_fps)
        h_img, w_img = frame.shape[:2]
        frame_diag = float(math.hypot(w_img, h_img))
        self._last_frame_hw = (h_img, w_img)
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
        if self.is_focused_lock_active():
            if self.dormant_tracks and reid_indices:
                reid_indices = recover_dormant_short_gap(
                    self, frame, frame_idx, reid_indices, cands, results, current_ids, frame_events, geometry_only=True
                )
            defer_set: Set[int] = set()
        else:
            reid_indices = try_shadow_bridge_recovery(
                self, frame, frame_idx, reid_indices, cands, results, current_ids, frame_events, frame_diag
            )
            reid_indices = self._step_recover_dormant(frame, frame_idx, reid_indices, cands, results, current_ids, frame_events)
            if self.is_locked_target_waiting():
                reid_indices = try_vip_locked_fast_recovery(
                    self, frame, frame_idx, reid_indices, cands, results, current_ids, frame_events
                )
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
            return build_prototype_bank_snapshot(self, max_tracks=max_tracks)

    @property
    def consolidated_unique_people(self) -> int:
        n = self.consolidator.consolidated_unique_people
        return n if n > 0 else max(0, self.next_canonical_id - 1 - self.total_clone_merges)

    def reset(self) -> None:
        with self._lock:
            self._init_mutable_state()

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            return build_bank_summary(self)
