"""
Bộ Kiểm Thử Đối Kháng & Chứng Minh Toán Học Pha 9 (WP88 — WP93):
Crowd-ReID Cold Archive, Final-Chance Re-ID, Smart Tie-Breaker, Pan-Aware & PhaseCorrelate GMC,
Edge Resource Monitor 0-Dependency & Kiến Trúc Sạch 1-File 8 Tầng.

Cấu trúc 5 cụm kiểm thử tất định (100% deterministic, không phụ thuộc GPU hay video thật):
  - Cụm 1 (Định lý 9-1): Cold Archive 10 phút (`600s`, trần `32 × 3 protos`), chặn kẻ lạ & cặp mơ hồ.
  - Cụm 2 (Định lý 9-2): Final-Chance Re-ID trước mốc ép promote `36f` (kèm đối chứng Stranger & Cannot-Link)
                          và Smart Tie-Breaker mở rộng cửa sổ mơ hồ thay vì đẻ ID thứ 3.
  - Cụm 3 (Định lý 9-3): Pan-Aware `exited_border` vs khóa cửa đứng yên `215029`, Blur/Pan Freeze (`>25px`),
                          và `GlobalMotionEstimator` fallback `cv2.phaseCorrelate` có bảo vệ nền `bg_ratio < 0.25`.
  - Cụm 4 (WP90):        `EdgeResourceMonitor` 0-dependency, cảnh báo ngân sách RAM, nối `BBoxTelemetryStore`
                          và benchmark tốc độ `< 0.10 ms/call` tại `1 Hz`.
  - Cụm 5 (WP91 + WP92): 0 tệp facade tồn dư ở `src/`, cấu trúc 1 file 8 tầng tuần tự tại
                          `src/controllers/tracking_workflow.py` và cấu hình `configs/botsort_uav.yaml`.
"""

from __future__ import annotations

import math
import os
import re
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pytest
import yaml

from src.config import PROJECT_ROOT
from src.models.reid.matcher import compute_ambiguity_margin, score_against_waiting_pool
from src.models.reid.memory_bank import AppearanceMemoryBank
from src.models.reid.prototype_gallery import TrackMemory, _Prototype
from src.models.stabilizer.gmc import GlobalMotionEstimator
from src.models.system_monitor import DEFAULT_STAGE_KEYS, EdgeResourceMonitor
from src.models.telemetry import BBoxTelemetryStore

_DIM = 16


# ---------------------------------------------------------------------------
# Tiện ích Toán học Tất định & Stub Extractor
# ---------------------------------------------------------------------------


def _basis(idx: int, dim: int = _DIM) -> np.ndarray:
    """Trả về vector cơ sở đơn vị e_idx trong R^dim."""
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v


def _vec_with_cos(u: np.ndarray, v_orth: np.ndarray, target_cos: float) -> np.ndarray:
    """Sinh vector đơn vị w = cos*u + sin*v_orth thỏa <u, w> == target_cos."""
    assert abs(float(np.dot(u, v_orth))) < 1e-6
    assert -1.0 <= target_cos <= 1.0
    sin_v = math.sqrt(max(0.0, 1.0 - target_cos * target_cos))
    w = (target_cos * u + sin_v * v_orth).astype(np.float32)
    w /= float(np.linalg.norm(w))
    return w


def _vec_with_two_cos(
    u1: np.ndarray, u2: np.ndarray, v_orth: np.ndarray, c1: float, c2: float
) -> np.ndarray:
    """
    Sinh vector đơn vị q thỏa chính xác <q, u1> == c1 và <q, u2> == c2.
    Hỗ trợ cả cặp trực giao lẫn cặp có góc nhọn `rho = <u1, u2> ∈ [0, 0.8)` (2 người mặc đồ hơi giống nhau).
    """
    rho = float(np.dot(u1, u2))
    assert abs(rho) < 0.99
    e1 = u1
    e2_raw = u2 - rho * e1
    e2_norm = float(np.linalg.norm(e2_raw))
    assert e2_norm > 1e-5
    e2 = (e2_raw / e2_norm).astype(np.float32)
    e3_raw = v_orth - float(np.dot(v_orth, e1)) * e1 - float(np.dot(v_orth, e2)) * e2
    e3_norm = float(np.linalg.norm(e3_raw))
    assert e3_norm > 1e-5
    e3 = (e3_raw / e3_norm).astype(np.float32)

    a1 = float(c1)
    a2 = (float(c2) - rho * a1) / e2_norm
    rem_sq = 1.0 - a1 * a1 - a2 * a2
    assert rem_sq >= 0.0, f"Không tồn tại vector đơn vị với rho={rho:.2f}, c1={c1}, c2={c2}"
    q = (a1 * e1 + a2 * e2 + math.sqrt(rem_sq) * e3).astype(np.float32)
    q /= float(np.linalg.norm(q))
    assert abs(float(np.dot(q, u1)) - c1) < 1e-5
    assert abs(float(np.dot(q, u2)) - c2) < 1e-5
    return q


def _make_hd_textured_frame(w: int = 1280, h: int = 720, seed: int = 202609) -> np.ndarray:
    """Khung hình HD sắc nét đều khắp khung để không bị phạt độ nét Laplacian."""
    rng = np.random.default_rng(seed)
    img = rng.integers(45, 210, size=(h, w, 3), dtype=np.uint8)
    img[::8, :, :] = 235
    img[:, ::8, :] = 25
    return img


class _DeterministicDeepExtractor:
    """Stub Deep Extractor 16-D tất định hoàn toàn (không phụ thuộc GPU/weights)."""

    uses_deep_embedding: bool = True
    backend: str = "stub_deep_phase9"
    backend_info: str = "stub_deep_phase9 (16-D)"
    feature_dim: int = _DIM

    def __init__(self, vec_fn: Callable[[Tuple[int, int, int, int]], np.ndarray]):
        self._vec_fn = vec_fn

    def infer_slicing_mode(self, bbox: Tuple[int, int, int, int]) -> str:
        return "unified"

    def extract_batch(
        self,
        frame: np.ndarray,
        bboxes: Sequence[Tuple[int, int, int, int]],
        mode_overrides: Optional[Sequence[Optional[str]]] = None,
        masks: Optional[Sequence[Optional[np.ndarray]]] = None,
        all_frame_bboxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
        **kwargs,
    ) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for b in bboxes:
            v = np.asarray(self._vec_fn(tuple(b)), dtype=np.float32).copy()
            n = float(np.linalg.norm(v))
            out.append(v / n if n > 1e-6 else v)
        return out

    def extract(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        mode_override: Optional[str] = None,
        **kwargs,
    ) -> np.ndarray:
        return self.extract_batch(frame, [bbox], mode_overrides=[mode_override], **kwargs)[0]


def _make_bank(
    vec_fn: Callable[[Tuple[int, int, int, int]], np.ndarray],
    **overrides,
) -> AppearanceMemoryBank:
    defaults = dict(
        feature_extractor=_DeterministicDeepExtractor(vec_fn),
        similarity_thresh=0.58,
        partial_sim_thresh=0.52,
        dormant_grace_sec=0.35,
        border_exit_no_prox_sec=1.5,
        tentative_min_clean=3,
        tentative_max_frames=8,
        ambiguity_margin=0.05,
        adaptive_extraction=False,
        max_lost_sec=60.0,
        locked_lost_sec=60.0,
    )
    defaults.update(overrides)
    return AppearanceMemoryBank(**defaults)


def _make_track_with_protos(
    tid: int,
    base_vec: np.ndarray,
    n_protos: int = 1,
    hits: int = 30,
    bbox: Tuple[int, int, int, int] = (140, 180, 260, 480),
    is_locked: bool = False,
    lost_elapsed_sec: float = 0.0,
    exited_border: bool = False,
    frame_idx: int = 1,
) -> TrackMemory:
    """Tạo `TrackMemory` tùy biến số prototype, hits và trạng thái khóa tất định."""
    tr = TrackMemory(
        track_id=tid,
        initial_feature=base_vec,
        initial_bbox=bbox,
        frame_idx=frame_idx,
        max_history=max(10, n_protos),
        slicing_mode="unified",
        initial_quality=0.90,
        uses_deep_embedding=True,
    )
    tr.prototypes.clear()
    orth = _basis((tid + 7) % _DIM)
    if abs(float(np.dot(base_vec, orth))) > 0.1:
        orth = _basis((tid + 11) % _DIM)
    for k in range(n_protos):
        # Prototype đầu là anchor count lớn nhất, giữ chuẩn đơn vị sát `base_vec`
        cos_k = 1.0 if k == 0 else max(0.92, 0.995 - 0.008 * k)
        v_k = base_vec.copy() if k == 0 else _vec_with_cos(base_vec, orth, cos_k)
        tr.prototypes.append(
            _Prototype(
                vector=v_k,
                anchor_frame_idx=frame_idx + k * 5,
                last_seen_frame=frame_idx + k * 5,
                count=20 if k == 0 else (10 - min(9, k)),
                slicing_mode="unified",
                quality_score=0.95 if k == 0 else max(0.50, 0.90 - 0.04 * k),
            )
        )
    tr.mean_feature = base_vec.copy()
    tr.hits = int(hits)
    tr.is_locked = bool(is_locked)
    tr.lost_elapsed_sec = float(lost_elapsed_sec)
    tr.exited_border = bool(exited_border)
    return tr


# ===========================================================================
# CỤM 1 — ĐỊNH LÝ 9-1: COLD ARCHIVE 10 PHÚT (`600s`, CAP `32 × 3 PROTOS`)
# ===========================================================================


def test_cluster1_cold_archive_preserves_mature_track_over_60s_and_rejects_glitches() -> None:
    """
    Định lý 9-1 (Positive + Expiry + Cap + Lock Protection):
      1. Track #1 trưởng thành (`hits>=25`, 8 prototypes) hết hạn `60s` -> lưu vào `cold_archive`
         và bị nén còn `<= 3` prototype vàng; track rác #2 (`hits<25`, unlocked) hết hạn `60s` -> BỊ LOẠI.
      2. Sau `300s` (5 phút), #1 quay lại góc đối diện khung (`dist >= 1000 px`) với ngoại hình khớp `0.85 >= 0.66`
         -> hồi sinh đúng `#1`, `total_cold_recoveries >= 1`, `1 not in cold_archive`.
      3. `tick_cold_archive` xóa sạch track vượt `600s`; trần `32` bảo vệ track đang khóa `is_locked=True`.
    """
    frame = _make_hd_textured_frame(1280, 720)
    u1, u2, u_orth = _basis(0), _basis(1), _basis(2)
    q_return_1 = _vec_with_cos(u1, u_orth, 0.85)

    current_vec: Dict[str, np.ndarray] = {"v": q_return_1}
    mb = _make_bank(lambda _bbox: current_vec["v"], max_lost_sec=60.0)
    mb.next_canonical_id = 3

    # Gài track #1 trưởng thành (hits=35, 8 prototypes) & track rác #2 (hits=12 < 25) ở mốc 59.5s
    box_orig_1 = (80, 120, 180, 320)  # center = (130, 220)
    tr1 = _make_track_with_protos(
        tid=1, base_vec=u1, n_protos=8, hits=35, bbox=box_orig_1, lost_elapsed_sec=59.5
    )
    tr2_glitch = _make_track_with_protos(
        tid=2, base_vec=u2, n_protos=4, hits=12, bbox=(400, 200, 500, 400), lost_elapsed_sec=59.5
    )
    mb.lost_tracks[1] = tr1
    mb.lost_tracks[2] = tr2_glitch

    # Nhích dt=1.0s -> vượt quá max_lost_sec=60.0s -> kích hoạt rotate_and_expire_pools
    mb.process_frame(frame, frame_idx=100, raw_detections=[], dt=1.0)

    assert 1 not in mb.lost_tracks
    assert 2 not in mb.lost_tracks
    assert 1 in mb.consolidator.cold_archive, "Track trưởng thành #1 (hits>=25) phải được chuyển sang cold_archive"
    assert 2 not in mb.consolidator.cold_archive, "Track rác #2 (hits<25, unlocked) tuyệt đối không được vào cold_archive"
    assert len(mb.consolidator.cold_archive[1].prototypes) <= 3, "Cold Archive phải nén còn <= 3 prototype vàng"
    assert mb.consolidator.cold_archive[1].prototypes[0].count == 20, "Phải giữ lại anchor có count lớn nhất"

    # Tua đồng hồ thêm 300s (5 phút < 600s) -> #1 vẫn sống trong cold_archive
    expired_300 = mb.consolidator.tick_cold_archive(300.0)
    assert expired_300 == 0
    assert 1 in mb.consolidator.cold_archive

    # #1 xuất hiện lại ở góc đối diện khung hình (dist >= 1000 px) với sim = 0.85 >= 0.66
    box_far_1 = (1060, 420, 1180, 660)  # center = (1120, 540), dist = hypot(990, 320) ≈ 1040.4 px
    dist_px = math.hypot(1120.0 - 130.0, 540.0 - 220.0)
    assert dist_px >= 1000.0

    current_vec["v"] = q_return_1
    out = mb.process_frame(
        frame,
        frame_idx=200,
        raw_detections=[{"raw_id": 901, "bbox": box_far_1, "conf": 0.92}],
        dt=0.04,
    )
    assert len(out) == 1
    assert out[0]["track_id"] == 1, f"Kỳ vọng hồi sinh #1 từ Cold Archive sau 5 phút, nhận #{out[0]['track_id']}"
    assert out[0]["reacquired"] is True
    assert mb.consolidator.total_cold_recoveries >= 1
    assert 1 not in mb.consolidator.cold_archive
    assert 1 in mb.active_tracks

    # Kiểm chứng giới hạn thời gian 600s & trần 32 bảo vệ track khóa is_locked=True
    cons = mb.consolidator
    cons.cold_archive.clear()

    # Đưa 1 track khóa (#500, hits=5 nhưng is_locked=True) + 40 track thường vào cold_archive
    locked_tr = _make_track_with_protos(tid=500, base_vec=_basis(3), n_protos=5, hits=5, is_locked=True)
    assert cons.archive_expired_track(500, locked_tr) is True
    # Cho track khóa già nhất (cold_elapsed_sec=500s) để thử thách cơ chế chọn nạn nhân
    cons.cold_archive[500].cold_elapsed_sec = 500.0

    for k in range(1, 41):
        tid_k = 100 + k
        tr_k = _make_track_with_protos(tid=tid_k, base_vec=_basis(k % _DIM), n_protos=6, hits=25 + k)
        assert cons.archive_expired_track(tid_k, tr_k) is True
        cons.cold_archive[tid_k].cold_elapsed_sec = float(40 - k)

    assert len(cons.cold_archive) == 32, f"Trần Cold Archive phải giữ đúng 32, thực tế {len(cons.cold_archive)}"
    assert 500 in cons.cold_archive, "Track đang khóa is_locked=True tuyệt đối không được bị đẩy khi tràn trần 32"
    assert all(len(t.prototypes) <= 3 for t in cons.cold_archive.values())

    # Tua thêm 605s -> xóa sạch toàn bộ track quá hạn 600s
    removed = cons.tick_cold_archive(605.0)
    assert removed == 32
    assert len(cons.cold_archive) == 0


def test_cluster1_cold_archive_attack_blocks_stranger_and_ambiguous_pair() -> None:
    """
    Định lý 9-1 (Adversarial Attack):
      1. Kẻ lạ khớp 0.58 < 0.66 dù đứng ĐÚNG tọa độ cũ (`dist = 0 px`, 0 `prox_bonus`) -> BỊ CHẶN (`None`).
      2. 2 track trong `cold_archive` khớp sát nhau (`0.74 vs 0.72`, `margin = 0.02 < 0.05`) -> BỊ CHẶN (`None`).
    """
    frame = _make_hd_textured_frame(1280, 720)
    u1 = _basis(0)
    # 2 người mặc đồ có nét tương đồng vừa phải (<u1, u2> = 0.50 < 0.82) để tồn tại query khớp 0.74 vs 0.72
    u2 = _vec_with_cos(u1, _basis(1), 0.50)
    u_orth = _basis(2)

    q_stranger = _vec_with_cos(u1, u_orth, 0.58)
    q_ambig = _vec_with_two_cos(u1, u2, u_orth, 0.74, 0.72)

    active_q: Dict[str, np.ndarray] = {"v": q_stranger}
    mb = _make_bank(lambda _bbox: active_q["v"], similarity_thresh=0.58, ambiguity_margin=0.05)
    mb.next_canonical_id = 3

    box_exact = (420, 180, 540, 460)
    tr1 = _make_track_with_protos(tid=1, base_vec=u1, n_protos=1, hits=30, bbox=box_exact)
    assert mb.consolidator.archive_expired_track(1, tr1) is True

    # Attack 1: Kẻ lạ khớp 0.58 < 0.66 tại đúng tọa độ cũ (dist = 0 px)
    direct_stranger = mb.consolidator.match_cold_archive(mb, q_stranger, None, None, set())
    assert direct_stranger is None, "Kẻ lạ 0.58 < 0.66 phải bị chặn tuyệt đối (0 prox_bonus)"

    # Kiểm chứng thêm end-to-end qua process_frame tại đúng box_exact (dist = 0 px)
    out = mb.process_frame(
        frame,
        frame_idx=50,
        raw_detections=[{"raw_id": 701, "bbox": box_exact, "conf": 0.92}],
        dt=0.04,
    )
    assert len(out) == 1
    assert out[0]["track_id"] != 1, "Kẻ lạ 0.58 đứng đúng vị trí cũ không được cướp #1 từ Cold Archive"
    assert 1 in mb.consolidator.cold_archive
    assert mb.consolidator.total_cold_recoveries == 0

    # Attack 2: Cặp mơ hồ (0.74 vs 0.72, margin = 0.02 < 0.05)
    mb2 = _make_bank(lambda _bbox: q_ambig, similarity_thresh=0.58, ambiguity_margin=0.05)
    assert mb2.consolidator.archive_expired_track(1, _make_track_with_protos(1, u1, n_protos=1, hits=30))
    assert mb2.consolidator.archive_expired_track(2, _make_track_with_protos(2, u2, n_protos=1, hits=30))

    direct_ambig = mb2.consolidator.match_cold_archive(mb2, q_ambig, None, None, set())
    assert direct_ambig is None, "Cặp mơ hồ 0.74 vs 0.72 (margin=0.02 < 0.05) phải bị chặn"

    # Đối chứng tích cực: khi biên mở đủ (>= 0.05: 0.80 vs 0.72 -> margin 0.08) thì chốt đúng #1
    q_clear = _vec_with_two_cos(u1, u2, u_orth, 0.80, 0.72)
    hit_clear = mb2.consolidator.match_cold_archive(mb2, q_clear, None, None, set())
    assert hit_clear is not None and hit_clear[0] == 1 and abs(hit_clear[1] - 0.80) < 1e-3


# ===========================================================================
# CỤM 2 — ĐỊNH LÝ 9-2: FINAL-CHANCE RE-ID TRƯỚC PROMOTE 36f & SMART TIE-BREAKER
# ===========================================================================


def test_cluster2_final_chance_reid_recovers_097_clone_at_age_36_and_blocks_stranger() -> None:
    """
    Định lý 9-2a:
      1. Tái hiện lỗi `#17/#19 -> #8 (0.97)`: #1 ở `lost_tracks`; detection mới cắt mép suốt 36 frame
         (`0` frame sạch) có vector khớp `#1` mức `0.95` -> tại tuổi `36`, `try_final_chance_reid`
         thu hồi về `#1`, `next_canonical_id` KHÔNG tăng (0 `NEW_ID` giả).
      2. Đối chứng Stranger: kẻ lạ cắt mép 36 frame chỉ khớp `#1` mức `0.42 < 0.62` -> KHÔNG cướp `#1`,
         promote thành ID mới `#2` an toàn.
      3. Đối chứng Cannot-Link: track tạm có quan hệ đồng hiện diện với `#1` (hoặc `#1` đang `active`)
         -> tuyệt đối KHÔNG thu hồi nhầm về `#1`.
    """
    frame = _make_hd_textured_frame(1280, 720)
    u1, u_orth = _basis(0), _basis(3)
    v_clone_95 = _vec_with_cos(u1, u_orth, 0.95)
    v_stranger_42 = _vec_with_cos(u1, u_orth, 0.42)

    # Box sát mép trái (x1=2 <= margin_x) -> bị đánh dấu is_border_clipped=True, is_clean=False suốt 36 frame!
    clipped_box = (2, 200, 110, 500)

    # --- Pha 1: Bản sao cắt mép 0.95 -> thu hồi về #1 tại tuổi 36 ---
    mb1 = _make_bank(lambda _b: v_clone_95, max_lost_sec=120.0, tentative_max_frames=8)
    mb1.next_canonical_id = 2
    mb1.lost_tracks[1] = _make_track_with_protos(
        tid=1, base_vec=u1, n_protos=2, hits=30, bbox=(900, 200, 1020, 500), lost_elapsed_sec=3.0
    )

    # Frame 10: spawn track tạm âm (-1) vì is_border_clipped=True
    out0 = mb1.process_frame(
        frame, 10, [{"raw_id": 50, "bbox": clipped_box, "conf": 0.90}], dt=0.04
    )
    assert len(out0) == 1 and out0[0]["track_id"] < 0
    prov_id = out0[0]["track_id"]
    assert len(mb1.active_tracks[prov_id].tentative_clean_feats) == 0

    # Chạy 35 frame cắt mép liên tiếp (tentative_age_frames = 1..35): vẫn giữ tạm âm, 0 frame sạch
    for step in range(1, 36):
        out_s = mb1.process_frame(
            frame, 10 + step, [{"raw_id": 50, "bbox": clipped_box, "conf": 0.90}], dt=0.04
        )
        assert out_s[0]["track_id"] == prov_id
        assert len(mb1.active_tracks[prov_id].tentative_clean_feats) == 0

    # Frame tuổi 36: kích hoạt try_final_chance_reid -> thu hồi thẳng về #1, KHÔNG tăng next_canonical_id!
    out_36 = mb1.process_frame(
        frame, 46, [{"raw_id": 50, "bbox": clipped_box, "conf": 0.90}], dt=0.04
    )
    assert len(out_36) == 1
    assert out_36[0]["track_id"] == 1, f"Kỳ vọng final-chance thu hồi về #1 ở tuổi 36, nhận #{out_36[0]['track_id']}"
    assert out_36[0]["reacquired"] is True
    assert mb1.next_canonical_id == 2, "Không được đẻ NEW_ID giả khi final-chance thu hồi thành công"
    assert not any(ev.get("type") == "NEW_ID" for ev in mb1.last_frame_events)
    assert any(ev.get("type") == "REID_OK" and "final-chance" in ev.get("detail", "") for ev in mb1.last_frame_events)

    # --- Pha 2: Đối chứng Stranger (0.42 < 0.62) -> không cướp #1, promote thành #2 ---
    mb2 = _make_bank(lambda _b: v_stranger_42, max_lost_sec=120.0, tentative_max_frames=8)
    mb2.next_canonical_id = 2
    mb2.lost_tracks[1] = _make_track_with_protos(
        tid=1, base_vec=u1, n_protos=2, hits=30, bbox=(900, 200, 1020, 500), lost_elapsed_sec=3.0
    )

    out_s0 = mb2.process_frame(
        frame, 10, [{"raw_id": 60, "bbox": clipped_box, "conf": 0.90}], dt=0.04
    )
    prov_s = out_s0[0]["track_id"]
    assert prov_s < 0
    for step in range(1, 36):
        out_st = mb2.process_frame(
            frame, 10 + step, [{"raw_id": 60, "bbox": clipped_box, "conf": 0.90}], dt=0.04
        )
        assert out_st[0]["track_id"] == prov_s

    out_s36 = mb2.process_frame(
        frame, 46, [{"raw_id": 60, "bbox": clipped_box, "conf": 0.90}], dt=0.04
    )
    assert out_s36[0]["track_id"] == 2, "Kẻ lạ 0.42 < 0.62 phải được promote thành #2, tuyệt đối không cướp #1"
    assert 1 in mb2.lost_tracks
    assert mb2.next_canonical_id == 3

    # --- Pha 3: Đối chứng Cannot-Link (track tạm từng đồng hiện diện với #1 & khi #1 đang active) ---
    # 3a) `coexisted_ids` chứa #1 dù ngoại hình khớp 0.99
    mb3 = _make_bank(lambda _b: v_clone_95, max_lost_sec=120.0, tentative_max_frames=8)
    mb3.next_canonical_id = 2
    mb3.lost_tracks[1] = _make_track_with_protos(
        tid=1, base_vec=u1, n_protos=2, hits=30, bbox=(900, 200, 1020, 500), lost_elapsed_sec=3.0
    )
    prov_tr_cl = _make_track_with_protos(
        tid=-1, base_vec=v_clone_95, n_protos=1, hits=36, bbox=clipped_box
    )
    prov_tr_cl.coexisted_ids.add(1)
    mb3.active_tracks[-1] = prov_tr_cl
    cand_stub = {
        "raw_id": 70, "bbox": clipped_box, "conf": 0.90, "is_clean": False,
        "is_border_clipped": True, "feat": v_clone_95, "q_score": 0.15,
    }
    ev_cl: List[Dict] = []
    fc_cl = mb3.consolidator.try_final_chance_reid(
        mb3, 0, -1, prov_tr_cl, cand_stub, v_clone_95, 50, 1469.0, {-1}, ev_cl
    )
    assert fc_cl is None, "Track tạm từng đồng hiện diện với #1 (Cannot-Link) tuyệt đối không được thu hồi về #1"
    assert 1 in mb3.lost_tracks

    # 3b) #1 đang active trên cùng khung hình (end-to-end 36 frame) -> không thể cướp #1, promote thành #2
    mb4 = _make_bank(lambda _b: v_clone_95, max_lost_sec=120.0, tentative_max_frames=8)
    box_active_1 = (700, 180, 820, 480)
    # Khởi tạo #1 active + 1 lost track #2 để giữ chế độ tentative cho detection cắt mép
    for f in range(1, 4):
        mb4.process_frame(frame, f, [{"raw_id": 1, "bbox": box_active_1, "conf": 0.92}], dt=0.04)
    assert 1 in mb4.active_tracks
    mb4.lost_tracks[9] = _make_track_with_protos(
        tid=9, base_vec=_basis(12), n_protos=1, hits=30, bbox=(400, 180, 520, 480), lost_elapsed_sec=3.0
    )
    mb4.next_canonical_id = 10

    out_act0 = mb4.process_frame(
        frame,
        10,
        [
            {"raw_id": 1, "bbox": box_active_1, "conf": 0.92},
            {"raw_id": 88, "bbox": clipped_box, "conf": 0.90},
        ],
        dt=0.04,
    )
    by_raw = {d["raw_id"]: d["track_id"] for d in out_act0}
    assert by_raw[1] == 1 and by_raw[88] < 0

    final_88 = by_raw[88]
    for step in range(1, 37):
        out_step = mb4.process_frame(
            frame,
            10 + step,
            [
                {"raw_id": 1, "bbox": box_active_1, "conf": 0.92},
                {"raw_id": 88, "bbox": clipped_box, "conf": 0.90},
            ],
            dt=0.04,
        )
        m_raw = {d["raw_id"]: d["track_id"] for d in out_step}
        assert m_raw[1] == 1
        final_88 = m_raw[88]
    assert final_88 == 10, "Khi #1 đang active, track tạm tuổi 36 không được thu hồi về #1 mà phải promote ID mới"


def test_cluster2_smart_tie_breaker_extends_ambiguity_window_instead_of_spawning_third_id() -> None:
    """
    Định lý 9-2b (Smart Tie-Breaker trên `AppearanceMemoryBank` & `confirm_tentative_reid`):
      - 2 ứng viên lost (#1, #2, đã coexisted -> không phải clone) đều mạnh (>= 0.62) với biên mơ hồ
        `margin ≈ 0.01 < 0.05` tại frame sạch thứ 8 (`tentative_max_frames = 8`).
      - Hệ thống KHÔNG đẻ ID thứ 3 (#3) ở frame 8 mà kéo dài cửa sổ tạm giữ.
      - Kiểm chứng cả 2 nhánh chốt:
          (A) Biên mở ra `>= 0.05` sau frame 8 -> chốt ngay đúng `#1` (0 ID thứ 3).
          (B) Biên giữ ở vùng trung gian `[0.025, 0.05)` đến đúng `tentative_max_frames + 10 = 18` frame sạch
              -> giữ tạm tới frame 17 và chốt đúng `#1` ở frame 18 (0 ID thứ 3).
    """
    frame = _make_hd_textured_frame(1280, 720)
    u1 = _basis(0)
    # 2 người đã đồng hiện diện với độ tương đồng nền 0.50 (< 0.82) để hỗ trợ query 0.75 vs 0.74
    u2 = _vec_with_cos(u1, _basis(1), 0.50)
    u_orth = _basis(2)
    box_mid = (520, 180, 640, 480)

    def _setup_ambiguous_bank(vec_holder: Dict[str, np.ndarray]) -> AppearanceMemoryBank:
        # Dùng legacy_top2 để kiểm soát biên cosine hình học chính xác tới 1e-4 (không bị DRM cộng/trừ thêm)
        mb = _make_bank(
            lambda _b: vec_holder["v"],
            similarity_thresh=0.58,
            ambiguity_margin=0.05,
            tentative_min_clean=3,
            tentative_max_frames=8,
            attention_mode="legacy_top2",
        )
        mb.next_canonical_id = 3
        tr1 = _make_track_with_protos(
            tid=1, base_vec=u1, n_protos=1, hits=30, bbox=box_mid, lost_elapsed_sec=3.0, exited_border=True
        )
        tr2 = _make_track_with_protos(
            tid=2, base_vec=u2, n_protos=1, hits=30, bbox=box_mid, lost_elapsed_sec=3.0, exited_border=True
        )
        tr1.coexisted_ids.add(2)
        tr2.coexisted_ids.add(1)
        mb.consolidator.record_coexistence([1, 2])
        mb.lost_tracks[1] = tr1
        mb.lost_tracks[2] = tr2
        return mb

    # --- Nhánh A: Mơ hồ margin = 0.01 tại frame 1..8 -> giữ tạm (không đẻ #3), rồi mở biên >= 0.05 -> chốt #1 ---
    q_tie = _vec_with_two_cos(u1, u2, u_orth, 0.75, 0.74)  # margin = 0.01 < 0.05, strong (>= 0.62)
    q_open = _vec_with_two_cos(u1, u2, u_orth, 0.96, 0.40)  # kéo trung bình sạch vượt margin >= 0.05

    holder_a = {"v": q_tie}
    mb_a = _setup_ambiguous_bank(holder_a)

    # Kiểm chứng trực tiếp toán học biên mơ hồ = 0.01 < 0.05
    passing_chk, all_chk = score_against_waiting_pool(
        mb_a, lambda _m: q_tie, box_mid, (580.0, 330.0), 0.92, False, -1, False, 10, 30, 1469.0, set()
    )
    margin_chk, second_chk, _ = compute_ambiguity_margin(passing_chk, all_chk, mb=mb_a)
    assert second_chk == 2 and abs(margin_chk - 0.01) < 1e-3

    # Chạy đủ 8 frame sạch (`tentative_max_frames = 8`) với biên mơ hồ 0.01: tuyệt đối KHÔNG đẻ #3!
    prov_a = 0
    for f in range(1, 9):
        out_f = mb_a.process_frame(frame, f, [{"raw_id": 301, "bbox": box_mid, "conf": 0.92}], dt=0.04)
        assert len(out_f) == 1
        prov_a = out_f[0]["track_id"]
        assert prov_a < 0, f"Ở frame sạch thứ {f} (<=8), Smart Tie-Breaker phải giữ tạm âm thay vì đẻ #{prov_a}"
    assert mb_a.next_canonical_id == 3, "Không được đẻ ID thứ 3 (#3) ở frame thứ 8 khi 2 ứng viên đều mạnh!"
    assert mb_a.total_ambiguous_skips >= 1
    assert len(mb_a.active_tracks[prov_a].tentative_clean_feats) == 8

    # Mở biên ngoại hình về #1 -> chốt đúng #1 trong vài frame sạch tiếp theo (0 ID thứ 3)
    holder_a["v"] = q_open
    resolved_a = prov_a
    for f in range(9, 14):
        out_f = mb_a.process_frame(frame, f, [{"raw_id": 301, "bbox": box_mid, "conf": 0.92}], dt=0.04)
        resolved_a = out_f[0]["track_id"]
        if resolved_a == 1:
            break
    assert resolved_a == 1, f"Sau khi mở biên >= 0.05 phải chốt đúng #1, nhận #{resolved_a}"
    assert mb_a.next_canonical_id == 3

    # --- Nhánh B: Biên trung gian 0.030 ∈ [0.025, 0.05) -> giữ tạm qua frame 17 và chốt đúng #1 ở frame 18 ---
    # 8 frame đầu margin = 0.01, 10 frame sau tạo trung bình tại n_cl=18 có margin ≈ 0.032 ∈ [0.025, 0.05)
    q_slight_1 = _vec_with_two_cos(u1, u2, u_orth, 0.77, 0.72)  # margin = 0.05; trung bình 8*0.01 + 10*0.05 -> ~0.032
    holder_b = {"v": q_tie}
    mb_b = _setup_ambiguous_bank(holder_b)

    for f in range(1, 9):
        out_f = mb_b.process_frame(frame, f, [{"raw_id": 401, "bbox": box_mid, "conf": 0.92}], dt=0.04)
        assert out_f[0]["track_id"] < 0
    assert mb_b.next_canonical_id == 3

    holder_b["v"] = q_slight_1
    for f in range(9, 18):
        out_f = mb_b.process_frame(frame, f, [{"raw_id": 401, "bbox": box_mid, "conf": 0.92}], dt=0.04)
        assert out_f[0]["track_id"] < 0, f"Ở n_cl={f} < 18 với margin < 0.05 vẫn phải giữ tạm"

    # Đúng frame sạch thứ 18 (`tentative_max_frames + 10`): biên >= 0.025 -> phá hòa về #1!
    out_18 = mb_b.process_frame(frame, 18, [{"raw_id": 401, "bbox": box_mid, "conf": 0.92}], dt=0.04)
    assert out_18[0]["track_id"] == 1, f"Ở n_cl=18 với margin>=0.025 phải phá hòa chốt #1, nhận #{out_18[0]['track_id']}"
    assert mb_b.next_canonical_id == 3


# ===========================================================================
# CỤM 3 — ĐỊNH LÝ 9-3: PAN-AWARE `exited_border`, BLUR/PAN FREEZE & GMC FALLBACK
# ===========================================================================


def test_cluster3_pan_aware_exited_border_vs_stationary_doorway_215029() -> None:
    """
    Định lý 9-3a:
      1. Camera xoay (`pan_mag = 18.0 >= 8.0`): track #1 rời sát mép phải -> `exited_by_camera_pan is True`
         và `exited_border is False`; sau 3s quay lại ở góc xa (`dist >= 900 px`), đối khớp thành công
         nhờ cổng không gian mở rộng `>= 0.95 * frame_diag`.
      2. Đối chứng `215029` camera đứng yên (`pan_mag = 0.3 < 8.0`): track #1 đi ra mép trái
         -> `exited_by_camera_pan is False` và `exited_border is True` (bảo toàn 100% khóa cửa).
      3. Blur/Pan Freeze (`pan_mag = 35.0 > 25.0`): khóa `allow_feature_update` (prototype & `mean_feature`
         bất biến dù detection sạch) VÀ ép detection chưa khớp vào `TENTATIVE` (`track_id < 0`) khi có waiting tracks.
    """
    frame = _make_hd_textured_frame(1280, 720)
    u1, u2, u_orth = _basis(0), _basis(1), _basis(2)

    # --- 1. Camera xoay pan_mag = 18.0 >= 8.0 ---
    vec_map: Dict[str, np.ndarray] = {"v": u1}
    mb_pan = _make_bank(lambda _b: vec_map["v"], max_spatial_distance=450.0, max_lost_sec=60.0)
    box_center = (560, 180, 680, 480)
    box_right_edge = (1155, 180, 1276, 480)  # sát mép phải, center = (1215.5, 330)
    box_far_left = (180, 180, 300, 480)  # center = (240, 330) -> dist = 975.5 px > 900 px

    mb_pan.process_frame(frame, 1, [{"raw_id": 10, "bbox": box_center, "conf": 0.92}], dt=0.04, pan_mag=0.0)
    mb_pan.process_frame(frame, 2, [{"raw_id": 10, "bbox": box_right_edge, "conf": 0.92}], dt=0.04, pan_mag=18.0)
    # Biến mất ở sát mép phải khi camera đang pan mạnh 18.0 px/f
    mb_pan.process_frame(frame, 3, [], dt=0.04, pan_mag=18.0)

    tr_dorm = mb_pan.dormant_tracks.get(1)
    assert tr_dorm is not None
    assert tr_dorm.exited_by_camera_pan is True
    assert tr_dorm.exited_border is False

    # Tua 3.0s sang lost_tracks
    for k in range(1, 11):
        mb_pan.process_frame(frame, 3 + k, [], dt=0.30, pan_mag=0.0)
    assert 1 in mb_pan.lost_tracks
    tr_lost = mb_pan.lost_tracks[1]
    assert tr_lost.exited_by_camera_pan is True
    assert tr_lost.exited_border is False
    assert tr_lost.lost_elapsed_sec >= 3.0

    # #1 xuất hiện lại ở góc xa (dist ≈ 975.5 px > max_spatial_distance=450, <= 0.95*frame_diag ≈ 1395 px)
    dist_pan = math.hypot(240.0 - tr_lost.last_center[0], 330.0 - tr_lost.last_center[1])
    assert dist_pan >= 900.0
    out_pan = mb_pan.process_frame(
        frame, 20, [{"raw_id": 99, "bbox": box_far_left, "conf": 0.92}], dt=0.04, pan_mag=2.0
    )
    assert len(out_pan) == 1
    assert out_pan[0]["track_id"] == 1, f"Track rời khung do camera pan phải đối khớp ở dist={dist_pan:.0f}px"
    assert out_pan[0]["reacquired"] is True

    # --- 2. Đối chứng 215029 camera đứng yên (pan_mag = 0.3 < 8.0) ---
    mb_static = _make_bank(lambda _b: u1, max_lost_sec=60.0)
    box_left_edge = (4, 180, 120, 480)
    mb_static.process_frame(frame, 1, [{"raw_id": 11, "bbox": box_center, "conf": 0.92}], dt=0.04, pan_mag=0.3)
    mb_static.process_frame(frame, 2, [{"raw_id": 11, "bbox": box_left_edge, "conf": 0.92}], dt=0.04, pan_mag=0.3)
    mb_static.process_frame(frame, 3, [], dt=0.04, pan_mag=0.3)
    tr_static = mb_static.dormant_tracks.get(1)
    assert tr_static is not None
    assert tr_static.exited_by_camera_pan is False
    assert tr_static.exited_border is True, "Camera đứng yên đi ra mép trái phải giữ nguyên exited_border=True"

    # --- 3. Blur/Pan Freeze (pan_mag = 35.0 > 25.0) ---
    v_shifted_blur = _vec_with_cos(u1, u_orth, 0.88)  # >= proto_dup_thresh (0.86) -> bình thường sẽ blend EMA
    v_stranger_clean = _basis(7)

    def _freeze_vec_fn(bbox: Tuple[int, int, int, int]) -> np.ndarray:
        if bbox[0] < 400:
            return u1 if not freeze_phase["blur"] else v_shifted_blur
        return v_stranger_clean

    freeze_phase = {"blur": False}
    mb_freeze = _make_bank(_freeze_vec_fn, max_lost_sec=60.0)
    box_p1 = (220, 180, 340, 480)
    box_unmatched = (720, 180, 840, 480)

    mb_freeze.process_frame(frame, 1, [{"raw_id": 1, "bbox": box_p1, "conf": 0.92}], dt=0.04, pan_mag=0.0)
    assert 1 in mb_freeze.active_tracks
    proto_vec_before = mb_freeze.active_tracks[1].prototypes[0].vector.copy()
    proto_cnt_before = mb_freeze.active_tracks[1].prototypes[0].count
    mean_before = mb_freeze.active_tracks[1].mean_feature.copy()

    # Đặt 1 waiting track (#2) trong lost_tracks để kiểm tra ép TENTATIVE khi pan_mag = 35.0 > 25.0
    mb_freeze.lost_tracks[2] = _make_track_with_protos(
        tid=2, base_vec=u2, n_protos=1, hits=30, bbox=(900, 180, 1020, 480), lost_elapsed_sec=2.0
    )
    mb_freeze.next_canonical_id = 3

    freeze_phase["blur"] = True
    out_freeze = mb_freeze.process_frame(
        frame,
        2,
        [
            {"raw_id": 1, "bbox": box_p1, "conf": 0.92},
            {"raw_id": 77, "bbox": box_unmatched, "conf": 0.92},
        ],
        dt=0.04,
        pan_mag=35.0,
    )
    # 3a) Prototype & mean_feature của #1 phải bất biến tuyệt đối dưới Blur/Pan Freeze
    tr_f1 = mb_freeze.active_tracks[1]
    assert np.allclose(tr_f1.prototypes[0].vector, proto_vec_before, atol=1e-7)
    assert tr_f1.prototypes[0].count == proto_cnt_before
    assert np.allclose(tr_f1.mean_feature, mean_before, atol=1e-7)

    # 3b) Detection sạch chưa khớp (raw#77) phải bị ép vào TENTATIVE (track_id < 0), không sinh NEW_ID trực tiếp
    by_raw_f = {d["raw_id"]: d["track_id"] for d in out_freeze}
    assert by_raw_f[77] < 0, f"Dưới pan_mag=35.0 > 25.0 phải ép vào TENTATIVE (<0), nhận #{by_raw_f[77]}"
    assert mb_freeze.next_canonical_id == 3


def test_cluster3_gmc_fast_pan_phase_correlate_fallback_and_fg_guard() -> None:
    """
    Định lý 9-3b (`GlobalMotionEstimator` + `cv2.phaseCorrelate` fallback):
      1. Ảnh tổng hợp kết cấu dịch chuyển mạnh `(+120, -15)` px kèm làm mờ Gaussian khiến LK thưa trượt
         -> tự kích hoạt `last_method == "phase_fallback"`, khôi phục đúng dấu (`dx > 90`, `dy < -8`),
         `last_pan_mag > 90.0`.
      2. Đối chứng `bg_ratio < 0.25` (nền bị che kín bởi hộp người cận cảnh)
         -> từ chối fallback an toàn, trả `(0.0, 0.0)`, `last_method == "identity"`.
    """
    h, w = 720, 1280
    # Tạo ảnh tổng hợp có kết cấu đa tần số rõ (dịch chuyển mạnh +120, -15 px khi camera xoay gắt):
    # frame0 sắc nét (nền vân mượt + điểm mốc sắc 2x2); frame1 là CHÍNH frame0 dịch (+120, -15) px kèm
    # làm mờ Gaussian (mô phỏng motion blur + thay đổi phơi sáng khi xoay gắt) khiến LK thưa trượt,
    # buộc `GlobalMotionEstimator` tự chuyển sang `phase_fallback` (`cv2.phaseCorrelate`).
    rng = np.random.default_rng(903)
    base_low = cv2.GaussianBlur(rng.uniform(0.0, 255.0, size=(h, w)).astype(np.float32), (31, 31), 10.0)
    base_low = (base_low - float(base_low.min())) / max(1e-5, float(base_low.max() - base_low.min())) * 180.0 + 35.0
    frame0_gray = base_low.copy()
    frame0_gray[0::32, 0::32] = 255.0
    frame0_gray[1::32, 0::32] = 255.0
    frame0_gray[0::32, 1::32] = 255.0
    frame0_gray[1::32, 1::32] = 255.0
    frame0 = cv2.cvtColor(np.clip(frame0_gray, 0.0, 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    shift_x, shift_y = 120, -15
    shifted_gray = np.roll(np.roll(frame0_gray, shift_x, axis=1), shift_y, axis=0)
    blurred_gray = cv2.GaussianBlur(shifted_gray, (65, 65), 18.0) * 0.75 + 25.0
    frame1 = cv2.cvtColor(np.clip(blurred_gray, 0.0, 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # --- 1. Fast Pan -> kích hoạt phase_fallback ---
    gme = GlobalMotionEstimator(work_size=(320, 180))
    dx0, dy0, _ = gme.estimate(frame0)
    assert (dx0, dy0) == (0.0, 0.0)

    dx1, dy1, resp1 = gme.estimate(frame1)
    assert gme.last_method == "phase_fallback", f"Kỳ vọng phase_fallback khi LK trượt, nhận {gme.last_method!r}"
    assert dx1 > 90.0, f"Kỳ vọng dx > 90 (dịch +120px), nhận {dx1:.2f}"
    assert dy1 < -8.0, f"Kỳ vọng dy < -8 (dịch -15px), nhận {dy1:.2f}"
    assert gme.last_pan_mag > 90.0
    assert resp1 >= 0.18

    # --- 2. Đối chứng FG guard `0.05 <= bg_ratio < 0.25` (nền bị che ~81% bởi người cận cảnh) ---
    gme_guard = GlobalMotionEstimator(work_size=(320, 180))
    gme_guard.estimate(frame0)
    # fg_box = (160, 90, 1120, 630) sau đệm 10% che 1152x648 / 1280x720 = 81% -> bg_ratio ≈ 0.19 < 0.25
    fg_closeup = [(160.0, 90.0, 1120.0, 630.0)]
    bg_mask, fg_sat = gme_guard._build_bg_mask(w, h, fg_closeup)
    assert fg_sat is False and bg_mask is not None
    bg_ratio = float(np.count_nonzero(bg_mask)) / float(bg_mask.size)
    assert 0.05 <= bg_ratio < 0.25, f"Kỳ vọng bg_ratio ∈ [0.05, 0.25), thực tế {bg_ratio:.3f}"

    dx_g, dy_g, _ = gme_guard.estimate(frame1, fg_boxes=fg_closeup)
    assert (dx_g, dy_g) == (0.0, 0.0), "Khi bg_ratio < 0.25 phải từ chối phase_fallback an toàn"
    assert gme_guard.last_method == "identity"
    assert gme_guard.last_pan_mag == 0.0


# ===========================================================================
# CỤM 4 — EDGE RESOURCE & PROCESS PROFILER (`WP90`)
# ===========================================================================


def test_cluster4_edge_resource_monitor_zero_dep_metrics_budget_and_telemetry() -> None:
    """
    WP90 — `EdgeResourceMonitor` 0-dependency, cảnh báo ngân sách, tích hợp `BBoxTelemetryStore`
    và kiểm định overhead `< 0.10 ms/call` ở chế độ lấy mẫu `1 Hz`.
    """
    frame = _make_hd_textured_frame(640, 360)
    mb = _make_bank(lambda _b: _basis(0))
    # Tạo dữ liệu thực trong Memory Bank (active + lost + cold_archive) để `memory_bank_kb > 0.0`
    mb.process_frame(frame, 1, [{"raw_id": 1, "bbox": (180, 80, 300, 300), "conf": 0.92}], dt=0.04)
    mb.lost_tracks[2] = _make_track_with_protos(2, _basis(1), n_protos=3, hits=30)
    mb.consolidator.archive_expired_track(3, _make_track_with_protos(3, _basis(2), n_protos=3, hits=30))

    mon = EdgeResourceMonitor(ram_budget_mb=4096.0, sample_interval_sec=0.0, log_interval_sec=999.0)
    last_snap: Dict = {}
    for step in range(1, 26):
        timings = {
            "inf_ms": 10.0 + 0.2 * step,
            "post_ms": 1.2 + 0.05 * step,
            "gme_ms": 1.8 + 0.04 * step,
            "track_ms": 2.0 + 0.03 * step,
            "reid_ms": 3.5 + 0.1 * step,
            "stab_ms": 0.6 + 0.02 * step,
            "encode_ms": 2.5 + 0.05 * step,
            "ai_work_ms": 21.6 + 0.49 * step,
        }
        last_snap = mon.record_step(timings, memory_bank=mb)

    # Xác nhận bộ chỉ số tiến trình & Memory Bank trên snapshot và summary đầy đủ 25 bước
    summary = mon.get_summary()
    for view in (last_snap, summary):
        assert view["rss_mb"] > 0.0
        assert view["peak_rss_mb"] >= view["rss_mb"]
        assert view["pid"] == os.getpid()
        assert view["active_threads"] >= 1
        assert view["cpu_count"] >= 1
        assert view["memory_bank_kb"] > 0.0
        assert view["ram_pressure"] in ("OK", "WARN", "CRITICAL")

    assert summary["steps"] == 25
    stages = summary["stage_latency_ms"]
    for key in DEFAULT_STAGE_KEYS:
        assert key in stages, f"Thiếu thống kê tầng {key}"
        st = stages[key]
        for stat_name in ("mean", "p50", "p95", "max"):
            assert stat_name in st and st[stat_name] >= 0.0
        assert st["p50"] <= st["p95"] <= st["max"]

    # Kiểm chứng cảnh báo ngân sách CRITICAL khi ram_budget_mb = 1.0 MB
    mon_tight = EdgeResourceMonitor(ram_budget_mb=1.0, sample_interval_sec=0.0, log_interval_sec=999.0)
    tight_snap = mon_tight.record_step({"ai_work_ms": 15.0}, memory_bank=mb)
    assert tight_snap["ram_pressure"] == "CRITICAL"
    assert tight_snap["ram_budget_pct"] >= 90.0

    # Kiểm chứng tích hợp vào BBoxTelemetryStore -> get_snapshot()["edge_resources"] khớp 100%
    store = BBoxTelemetryStore(maxlen=60)
    store.start_session("wp90_test", model="yolo26n-seg", source_type="file")
    store.record_frame(
        frame_idx=25,
        raw_detections=[{"track_id": 1, "bbox": (180.0, 80.0, 300.0, 300.0), "conf": 0.92}],
        stabilized=[{"track_id": 1, "bbox": (180.0, 80.0, 300.0, 300.0), "conf": 0.92}],
        status_meta={"state": "live", "fps": 30.0, "frame_w": 640, "frame_h": 360},
        edge_resources=summary,
    )
    tel_snap = store.get_snapshot()
    assert tel_snap["edge_resources"] == summary

    # Kiểm chứng tốc độ trung bình `record_step` < 0.10 ms/call ở chế độ lấy mẫu 1 Hz
    mon_1hz = EdgeResourceMonitor(ram_budget_mb=4096.0, sample_interval_sec=1.0, log_interval_sec=0.0)
    sample_timings = {k: 2.5 for k in DEFAULT_STAGE_KEYS}
    mon_1hz.record_step(sample_timings, memory_bank=mb)  # warm-up lần probe đầu tiên

    n_calls = 500
    t0 = time.perf_counter()
    for _ in range(n_calls):
        mon_1hz.record_step(sample_timings, memory_bank=mb)
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / float(n_calls)
    assert avg_ms < 0.10, f"Overhead record_step ở 1 Hz vượt chuẩn 0.10 ms/call: {avg_ms:.4f} ms/call"


# ===========================================================================
# CỤM 5 — KIẾN TRÚC SẠCH KHÔNG FACADE & 1 FILE WORKFLOW 8 TẦNG (`WP91` + `WP92`)
# ===========================================================================


def test_cluster5_zero_legacy_facades_and_single_file_8_layer_workflow_structure() -> None:
    """
    WP91 + WP92:
      1. `src/*.py` chỉ còn đúng `["__init__.py", "config.py"]` (0 tệp facade tồn dư).
      2. `src/controllers/tracking_workflow.py` chứa đầy đủ cả 8 vùng tầng (`TẦNG 1` .. `TẦNG 8`)
         theo đúng thứ tự tăng dần trong 1 tệp duy nhất, không phụ thuộc Web/View.
      3. `configs/botsort_uav.yaml` cấu hình `track_buffer: 90` và `match_thresh: 0.85`.
    """
    src_root_files = sorted(p.name for p in (PROJECT_ROOT / "src").glob("*.py"))
    assert src_root_files == ["__init__.py", "config.py"], (
        f"Phát hiện tệp facade tồn dư tại src/: {src_root_files}"
    )

    workflow_path = PROJECT_ROOT / "src" / "controllers" / "tracking_workflow.py"
    assert workflow_path.is_file()
    workflow_src = workflow_path.read_text(encoding="utf-8")

    positions: List[int] = []
    for layer_num in range(1, 9):
        m = re.search(rf"===\s*TẦNG\s+{layer_num}\s*:", workflow_src)
        assert m is not None, f"Thiếu tiêu đề vùng TẦNG {layer_num} trong tracking_workflow.py"
        positions.append(m.start())

    assert positions == sorted(positions) and len(set(positions)) == 8, (
        f"Thứ tự 8 tầng trong tracking_workflow.py không tăng nghiêm ngặt: {positions}"
    )
    # Kiểm chứng 0 phụ thuộc tầng View/Web trong TrackingWorkflow
    for forbidden in ("import http.server", "import webbrowser", "import matplotlib", "from src.views"):
        assert forbidden not in workflow_src

    botsort_cfg_path = PROJECT_ROOT / "configs" / "botsort_uav.yaml"
    assert botsort_cfg_path.is_file()
    botsort_cfg = yaml.safe_load(botsort_cfg_path.read_text(encoding="utf-8"))
    assert int(botsort_cfg["track_buffer"]) == 90
    assert float(botsort_cfg["match_thresh"]) == pytest.approx(0.85, abs=1e-6)
