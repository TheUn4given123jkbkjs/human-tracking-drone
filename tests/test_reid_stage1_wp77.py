"""
Bộ kiểm thử đối kháng & phản biện toán học cho Pha 7 / GĐ1 (WP77 & WP78):
1. Cụm 1 — Shadow Bridge (2.0s) & 5 Ca Tấn Công Đối Kháng (Anti-Hijack Attacks):
   - Positive: Đứng yên chớp mất 1.5s (> dormant 0.35s, <= 2.0s) quay lại cùng raw_id -> nối thẳng #1,
     0 TENTATIVE_WAIT, 0 tăng reacquired_total, 0 NEW_ID.
   - Attack 1 (Raw-ID Hijack by Stranger): Cùng raw_id sau 0.8s ở dist=8px nhưng sim ∈ {0.0, -0.4, 0.38} < 0.42 -> TỪ CHỐI.
   - Attack 2 (Spatial Teleport): Cùng raw_id sau 0.5s, sim=1.0 nhưng teleport 700px (IoU=0.0) -> TỪ CHỐI.
   - Attack 3 (Expired Window > 2.0s): Sau 2.4s tại đúng chỗ cũ -> KHÔNG đi tắt Shadow Bridge (cả ca sim=0.90 lẫn sim=0.48).
   - Attack 4 (Active Occupancy Conflict): #1 đang active qua raw#11, raw#10 cũ quay lại cùng frame (và ca tranh chấp đồng thời) -> 0 trùng track_id.
   - Attack 5 (Border Exit Guard): #1 rời mép (exited_border=True) 1.2s, raw#10 quay lại vùng mép với sim=0.48 < 0.58 -> TỪ CHỐI (bảo vệ 215029).
2. Cụm 2 — Strict Monotonic ID Allocator Under Stress:
   - Chuỗi hỗn loạn: người thật + kích hoạt nhánh rollback cũ (promote sớm rồi mất <10 hits) + 10 đợt nhiễu ngắn
     + tentative promotion + dormant/lost + Re-ID -> bất biến next_canonical_id không bao giờ giảm, NEW_ID tăng nghiêm ngặt không trùng.
   - Ca đối kháng trực tiếp nhánh merge tentative dương vào lost cũ: không bao giờ rollback next_canonical_id.
3. Cụm 3 — Cluster-Aware Ambiguity Margin vs. Adversarial Look-Alike Attacks:
   - Positive (3-Way Clone Tie): #2, #5, #9 chưa coexisted, cross_sim >= 0.90, điểm #9=0.93/#5=0.93/#2=0.92 -> margin >= 0.05 & đẩy #2 lên passing[0].
   - Attack 1 (Uniform Twins Coexisted): #1 & #2 từng đồng hiện diện, cross_sim=0.96, điểm 0.93/0.92 -> margin < 0.05 & second_lid == 2.
   - Attack 2 (Non-Coexisted Below 0.82 + Knife-Edge 0.81 vs 0.83): cross_sim=0.68 -> margin=0.02 < 0.05, second_lid == 2; chốt ranh giới 0.82.
   - Attack 3 (Clone Pair + Real 3rd Rival Close Behind): #2/#9 clone (0.90/0.89), #4 coexisted đạt 0.87 (cả trong passing lẫn fallback all_scores) -> margin < 0.05, second_lid == 4.
   - End-to-End Integration (`process_frame`): 2 bản sao #1 và #3 (cả khe [0.82, 0.85) né dedup lẫn 0.93, cả immediate lẫn tentative border-exit) -> Re-ID chuẩn về #1 lâu đời hơn.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pytest

from src.models.reid.matcher import compute_ambiguity_margin
from src.models.reid.memory_bank import AppearanceMemoryBank
from src.models.reid.prototype_gallery import TrackMemory

_DIM = 16


# ---------------------------------------------------------------------------
# Công cụ Toán học Tất định (Exact Cosine Construction & Deterministic Extractor)
# ---------------------------------------------------------------------------

def _basis(idx: int, dim: int = _DIM) -> np.ndarray:
    """Trả về vector đơn vị cơ sở chuẩn e_idx trong R^dim."""
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v


def _vec_with_cos(u: np.ndarray, v_orth: np.ndarray, target_cos: float) -> np.ndarray:
    """Sinh vector đơn vị w = cos(theta)*u + sin(theta)*v_orth đạt đúng u·w == target_cos (sai số < 1e-6)."""
    assert abs(float(np.dot(u, v_orth))) < 1e-6, "u và v_orth phải trực giao"
    assert -1.0 <= target_cos <= 1.0
    sin_val = math.sqrt(max(0.0, 1.0 - target_cos * target_cos))
    w = (target_cos * u + sin_val * v_orth).astype(np.float32)
    w /= float(np.linalg.norm(w))
    assert abs(float(np.dot(u, w)) - target_cos) < 1e-5
    assert abs(float(np.linalg.norm(w)) - 1.0) < 1e-5
    return w


def _solve_unit_query(
    targets: Sequence[np.ndarray],
    desired_cosines: Sequence[float],
    free_orth: np.ndarray,
) -> np.ndarray:
    """
    Giải hệ Gram G*a = c để tạo vector đơn vị q thỏa mãn ĐÚNG q·targets[i] == desired_cosines[i]
    tới chữ số thập phân thứ 5 bằng cách chiếu phần dư lên phương trực giao `free_orth`.
    """
    t_mat = np.stack([np.asarray(t, dtype=np.float64) for t in targets], axis=0)
    gram = t_mat @ t_mat.T
    coeffs = np.linalg.solve(gram, np.asarray(desired_cosines, dtype=np.float64))
    q_par = coeffs @ t_mat
    par_norm_sq = float(np.dot(q_par, q_par))
    assert par_norm_sq <= 1.0 + 1e-9, f"Tập cosine mục tiêu không khả thi về mặt hình học (||q_par||^2={par_norm_sq:.6f})"
    f_vec = np.asarray(free_orth, dtype=np.float64)
    assert all(abs(float(np.dot(t, f_vec))) < 1e-6 for t in t_mat), "free_orth phải trực giao với mọi target"
    q = (q_par + math.sqrt(max(0.0, 1.0 - par_norm_sq)) * f_vec).astype(np.float32)
    q /= float(np.linalg.norm(q))
    for t_vec, c_exp in zip(targets, desired_cosines):
        assert abs(float(np.dot(q, t_vec)) - c_exp) < 1e-4, f"Sai lệch cosine: got {float(np.dot(q, t_vec)):.5f} vs {c_exp:.5f}"
    return q


class _DeterministicDeepExtractor:
    """Extractor giả lập tất định hoàn toàn (không phụ thuộc trọng số mạng) tuân thủ giao diện Re-ID."""

    uses_deep_embedding: bool = True
    backend: str = "stub_deep_wp77"
    backend_info: str = "stub_deep_wp77 (16-D)"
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


def _make_hd_textured_frame(w: int = 1280, h: int = 720) -> np.ndarray:
    """Tạo khung hình HD 1280x720 sắc nét (Laplacian cao đều khắp khung để không bị loại vì blur)."""
    rng = np.random.default_rng(2026)
    img = rng.integers(45, 210, size=(h, w, 3), dtype=np.uint8)
    img[::8, :, :] = 235
    img[:, ::8, :] = 25
    return img


def _make_bank(vec_fn: Callable[[Tuple[int, int, int, int]], np.ndarray], **overrides) -> AppearanceMemoryBank:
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
    )
    defaults.update(overrides)
    return AppearanceMemoryBank(**defaults)


def _seed_track(
    mb: AppearanceMemoryBank,
    frame: np.ndarray,
    raw_id: int,
    bbox: Tuple[int, int, int, int],
    start_f: int = 1,
    n_frames: int = 5,
    dt: float = 0.1,
) -> int:
    """Chạy n_frames ổn định để thiết lập 1 canonical track sạch."""
    cid = -1
    for f in range(start_f, start_f + n_frames):
        out = mb.process_frame(frame, f, [{"raw_id": raw_id, "bbox": bbox, "conf": 0.92}], dt=dt)
        assert len(out) == 1
        cid = out[0]["track_id"]
    return cid


def _advance_empty(mb: AppearanceMemoryBank, frame: np.ndarray, start_f: int, n_frames: int, dt: float = 0.1) -> None:
    for f in range(start_f, start_f + n_frames):
        mb.process_frame(frame, f, [], dt=dt)


# ===========================================================================
# CỤM 1 — SHADOW BRIDGE (2.0s) & ANTI-HIJACK ADVERSARIAL ATTACKS
# ===========================================================================

def test_cluster1_positive_shadow_bridge_stationary_1_5s_direct_recovery() -> None:
    """
    [Positive] Track #1 (raw#10) đứng yên, chớp mất 1.5s (> dormant 0.35s nên đã vào lost_tracks,
    nhưng <= 2.0s) rồi quay lại với chính raw#10 cách cũ 12px và ngoại hình khớp (sim=0.90):
    -> PHẢI nối thẳng #1 ngay frame đầu, 0 TENTATIVE_WAIT, 0 tăng reacquired_total, 0 NEW_ID.
    """
    frame = _make_hd_textured_frame()
    e0, e1 = _basis(0), _basis(1)
    v_init = e0
    v_return = _vec_with_cos(e0, e1, 0.90)
    state = {"vec": v_init}

    mb = _make_bank(lambda _b: state["vec"])
    dt = 0.1
    box0 = (400, 160, 520, 480)
    box_shift_12 = (412, 160, 532, 480)

    cid = _seed_track(mb, frame, raw_id=10, bbox=box0, start_f=1, n_frames=5, dt=dt)
    assert cid == 1 and mb.id_remap_table.get(10) == 1

    # Chớp mất 1.5s (15 frame @ 10Hz) -> đã vượt dormant 0.35s sang lost_tracks nhưng còn trong cửa sổ 2.0s
    _advance_empty(mb, frame, start_f=6, n_frames=15, dt=dt)
    assert 1 in mb.lost_tracks and 1 not in mb.dormant_tracks and 1 not in mb.active_tracks
    assert mb.lost_tracks[1].exited_border is False
    assert 1.45 <= mb.lost_tracks[1].lost_elapsed_sec <= 1.55

    # Frame 21: raw#10 xuất hiện lại cách đúng 12px với ngoại hình khớp (sim=0.90)
    state["vec"] = v_return
    out = mb.process_frame(frame, 21, [{"raw_id": 10, "bbox": box_shift_12, "conf": 0.90}], dt=dt)

    assert len(out) == 1
    assert out[0]["track_id"] == 1, f"Shadow Bridge phải nối thẳng #1 ngay frame đầu, got {out[0]}"
    assert out[0]["reacquired"] is False, "Shadow Bridge là nối liền im lặng, không phải Re-ID dài hạn"
    assert mb.total_reacquired_count == 0, f"Không được tăng total_reacquired_count: {mb.total_reacquired_count}"
    assert not any(ev["type"] == "TENTATIVE_WAIT" for ev in mb.last_frame_events), f"Cấm phát TENTATIVE_WAIT: {mb.last_frame_events}"
    assert not any(ev["type"] == "NEW_ID" for ev in mb.last_frame_events), f"Cấm sinh NEW_ID: {mb.last_frame_events}"
    assert mb.next_canonical_id == 2
    assert 1 in mb.active_tracks and 1 not in mb.lost_tracks


@pytest.mark.parametrize("attack_sim", [0.0, -0.40, 0.38])
def test_cluster1_attack1_raw_id_hijack_by_stranger_rejected(attack_sim: float) -> None:
    """
    [Attack 1 — Raw-ID Hijack by Stranger] Cùng raw#10 quay lại chỉ sau 0.8s tại dist=8px,
    NHƯNG mang vector kẻ lạ mặt (trực giao 0.0 / ngược dấu -0.40 / sát ngưỡng dưới 0.38 < 0.42):
    -> PHẢI TỪ CHỐI Shadow Bridge, tuyệt đối không gán #1 cho kẻ lạ mặt và giữ nguyên #1 trong lost_tracks.
    """
    frame = _make_hd_textured_frame()
    e0, e1 = _basis(0), _basis(1)
    state = {"vec": e0}

    mb = _make_bank(lambda _b: state["vec"])
    dt = 0.1
    box0 = (400, 160, 520, 480)
    box_near_8 = (408, 160, 528, 480)

    assert _seed_track(mb, frame, raw_id=10, bbox=box0, start_f=1, n_frames=5, dt=dt) == 1
    _advance_empty(mb, frame, start_f=6, n_frames=8, dt=dt)  # 0.8s -> lost_tracks
    assert 1 in mb.lost_tracks and 0.75 <= mb.lost_tracks[1].lost_elapsed_sec <= 0.85

    # Kẻ lạ mặt chiếm đúng raw#10 ngay cạnh vị trí cũ (dist=8px)
    state["vec"] = _vec_with_cos(e0, e1, attack_sim)
    out = mb.process_frame(frame, 14, [{"raw_id": 10, "bbox": box_near_8, "conf": 0.92}], dt=dt)
    assert out[0]["track_id"] != 1, f"HIJACK! Shadow Bridge gán nhầm #1 cho kẻ lạ mặt sim={attack_sim}"
    assert 1 in mb.lost_tracks and 1 not in mb.active_tracks

    # Tiếp tục duy trì 3 frame sạch nữa -> vẫn không bao giờ được cướp #1
    for f in range(15, 18):
        out_next = mb.process_frame(frame, f, [{"raw_id": 10, "bbox": box_near_8, "conf": 0.92}], dt=dt)
        assert out_next[0]["track_id"] != 1
    assert 1 in mb.lost_tracks


def test_cluster1_attack2_spatial_teleport_700px_rejected() -> None:
    """
    [Attack 2 — Spatial Teleport] Cùng raw#10 quay lại sau 0.5s với ngoại hình giống hệt (sim=1.0),
    nhưng dịch chuyển tức thời sang đầu kia khung (dist=700px, IoU=0.0):
    -> PHẢI TỪ CHỐI Shadow Bridge và giữ nguyên #1 trong lost_tracks.
    """
    frame = _make_hd_textured_frame()
    e0 = _basis(0)
    mb = _make_bank(lambda _b: e0)
    dt = 0.1
    box_left = (180, 160, 300, 480)   # center x = 240
    box_right = (880, 160, 1000, 480)  # center x = 940 -> dist = 700.0 px, IoU = 0.0

    assert _seed_track(mb, frame, raw_id=10, bbox=box_left, start_f=1, n_frames=5, dt=dt) == 1
    _advance_empty(mb, frame, start_f=6, n_frames=5, dt=dt)  # 0.5s -> lost_tracks
    assert 1 in mb.lost_tracks and mb.lost_tracks[1].exited_border is False

    out = mb.process_frame(frame, 11, [{"raw_id": 10, "bbox": box_right, "conf": 0.92}], dt=dt)
    assert out[0]["track_id"] != 1, f"TELEPORT HIJACK! Shadow Bridge nối vượt 700px: {out[0]}"
    assert 1 in mb.lost_tracks and 1 not in mb.active_tracks


def test_cluster1_attack3_expired_shadow_window_over_2s_disables_shortcut() -> None:
    """
    [Attack 3 — Expired Shadow Window > 2.0s] Cùng raw#10 quay lại sau 2.4s (> 2.0s) tại ĐÚNG vị trí cũ:
    - Sub-case A (sim=0.90): KHÔNG được đi tắt im lặng qua Shadow Bridge; phải đi qua quy trình Re-ID chuẩn
      (reacquired=True, total_reacquired_count == 1) hoặc TENTATIVE_WAIT.
    - Sub-case B (sim=0.48 ∈ [0.42, 0.52)): Vượt sanity 0.42 của Shadow Bridge nhưng dưới ngưỡng Re-ID 0.52;
      vì cửa sổ 2.0s đã hết hạn nên PHẢI TỪ CHỐI nối #1 (chứng minh mốc 2.0s thực sự được đóng!).
    """
    frame = _make_hd_textured_frame()
    e0, e1 = _basis(0), _basis(1)
    box0 = (400, 160, 520, 480)
    dt = 0.1

    # Sub-case A: sim=0.90 sau 2.4s -> phải qua Re-ID chuẩn, KHÔNG được đi tắt im lặng
    state_a = {"vec": e0}
    mb_a = _make_bank(lambda _b: state_a["vec"])
    assert _seed_track(mb_a, frame, raw_id=10, bbox=box0, start_f=1, n_frames=5, dt=dt) == 1
    _advance_empty(mb_a, frame, start_f=6, n_frames=24, dt=dt)  # 2.4s > 2.0s
    assert 1 in mb_a.lost_tracks and mb_a.lost_tracks[1].lost_elapsed_sec > 2.0

    state_a["vec"] = _vec_with_cos(e0, e1, 0.90)
    out_a = mb_a.process_frame(frame, 30, [{"raw_id": 10, "bbox": box0, "conf": 0.92}], dt=dt)
    went_silent_shortcut = (
        out_a[0]["track_id"] == 1 and (not out_a[0]["reacquired"]) and mb_a.total_reacquired_count == 0
    )
    assert not went_silent_shortcut, f"Cửa sổ Shadow Bridge 2.0s đã hết (2.4s) nhưng vẫn đi tắt im lặng: {out_a[0]}"

    # Sub-case B: sim=0.48 sau 2.4s -> không được phép nối #1 vì Shadow Bridge đã hết hạn và 0.48 < partial_sim_thresh (0.52)
    state_b = {"vec": e0}
    mb_b = _make_bank(lambda _b: state_b["vec"])
    assert _seed_track(mb_b, frame, raw_id=10, bbox=box0, start_f=1, n_frames=5, dt=dt) == 1
    _advance_empty(mb_b, frame, start_f=6, n_frames=24, dt=dt)  # 2.4s > 2.0s
    assert 1 in mb_b.lost_tracks and mb_b.lost_tracks[1].lost_elapsed_sec > 2.0

    state_b["vec"] = _vec_with_cos(e0, e1, 0.48)
    out_b = mb_b.process_frame(frame, 30, [{"raw_id": 10, "bbox": box0, "conf": 0.92}], dt=dt)
    assert out_b[0]["track_id"] != 1, f"Shadow Bridge không hết hạn sau 2.4s nên đã nối nhầm sim=0.48 về #1: {out_b[0]}"
    assert 1 in mb_b.lost_tracks


def test_cluster1_attack4_active_occupancy_conflict_never_duplicates_id() -> None:
    """
    [Attack 4 — Active Occupancy Conflict]
    - Sub-case A: #1 đang active qua raw#11, đột nhiên raw#10 (từng map #1) quay lại trong cùng 1 frame
      -> TUYỆT ĐỐI không bao giờ xuất ra 2 detection cùng track_id == 1.
    - Sub-case B: #1 đang ở lost_tracks (0.8s), cả raw#10 và raw#11 (đều từng map #1) cùng xuất hiện
      trong 1 frame -> tối đa 1 detection nhận #1, 0 trùng lặp track_id.
    """
    frame = _make_hd_textured_frame()
    e0 = _basis(0)
    dt = 0.1

    # Sub-case A: #1 đang active qua raw#11, raw#10 quay lại cùng frame
    mb = _make_bank(lambda _b: e0)
    assert _seed_track(mb, frame, raw_id=10, bbox=(400, 160, 520, 480), start_f=1, n_frames=5, dt=dt) == 1
    _advance_empty(mb, frame, start_f=6, n_frames=6, dt=dt)  # 0.6s -> lost_tracks
    assert 1 in mb.lost_tracks

    # raw#11 Re-ID thành công về #1 -> #1 đang active qua raw#11
    out12 = mb.process_frame(frame, 12, [{"raw_id": 11, "bbox": (405, 160, 525, 480), "conf": 0.92}], dt=dt)
    assert out12[0]["track_id"] == 1 and 1 in mb.active_tracks
    mb.id_remap_table[10] = 1  # Mô phỏng ánh xạ bóng cũ của raw#10 vẫn trỏ #1

    for f, box10 in ((13, (680, 160, 800, 480)), (14, (460, 160, 580, 480))):
        out_dual = mb.process_frame(
            frame,
            f,
            [
                {"raw_id": 11, "bbox": (405, 160, 525, 480), "conf": 0.92},
                {"raw_id": 10, "bbox": box10, "conf": 0.90},
            ],
            dt=dt,
        )
        ids = [d["track_id"] for d in out_dual]
        assert len(ids) == 2
        assert len(set(ids)) == 2, f"DUPLICATE TRACK_ID trong cùng 1 frame f={f}: {ids}"
        assert ids.count(1) == 1, f"Phải có đúng 1 detection mang track_id==1: {ids}"

    # Sub-case B: #1 nằm trong lost_tracks (0.8s), cả raw#10 và raw#11 cùng bắn vào 1 frame
    mb2 = _make_bank(lambda _b: e0)
    assert _seed_track(mb2, frame, raw_id=10, bbox=(400, 160, 520, 480), start_f=1, n_frames=5, dt=dt) == 1
    _advance_empty(mb2, frame, start_f=6, n_frames=8, dt=dt)
    assert 1 in mb2.lost_tracks
    mb2.id_remap_table[10] = 1
    mb2.id_remap_table[11] = 1

    out_race = mb2.process_frame(
        frame,
        14,
        [
            {"raw_id": 10, "bbox": (404, 160, 524, 480), "conf": 0.91},
            {"raw_id": 11, "bbox": (412, 160, 532, 480), "conf": 0.90},
        ],
        dt=dt,
    )
    race_ids = [d["track_id"] for d in out_race]
    assert len(race_ids) == 2
    assert len(set(race_ids)) == 2, f"DUPLICATE TRACK_ID khi 2 raw_id tranh Shadow Bridge cùng frame: {race_ids}"
    assert race_ids.count(1) <= 1


@pytest.mark.parametrize(
    "scenario,reenter_bbox",
    [
        ("near_border_clean", (70, 160, 210, 480)),  # sạch sát cửa trái, dist=66px, feat được trích trực tiếp
        ("at_border_clipped", (6, 160, 146, 480)),   # cắt mép trái tại đúng chỗ thoát, dist=2px (lỗ hổng cửa 215029)
    ],
)
def test_cluster1_attack5_border_exit_guard_blocks_low_sim_doorway_hijack(
    scenario: str,
    reenter_bbox: Tuple[int, int, int, int],
) -> None:
    """
    [Attack 5 — Border Exit Guard] #1 rời qua mép khung (exited_border=True), mất 1.2s (<= 2.0s),
    rồi raw#10 xuất hiện lại ở vùng mép khung với ngoại hình trung bình thấp (sim = 0.48 < 0.58):
    -> PHẢI TỪ CHỐI Shadow Bridge (không phá hủy lớp chống cướp ID mép cửa 215029!),
       giữ nguyên #1 trong lost_tracks.
    """
    frame = _make_hd_textured_frame()
    e0, e1 = _basis(0), _basis(1)
    state = {"vec": e0}

    mb = _make_bank(lambda _b: state["vec"])
    dt = 0.1

    # #1 đứng giữa sạch 4 frame rồi bước ra mép trái ở frame 5
    assert _seed_track(mb, frame, raw_id=10, bbox=(400, 160, 520, 480), start_f=1, n_frames=4, dt=dt) == 1
    out5 = mb.process_frame(frame, 5, [{"raw_id": 10, "bbox": (4, 160, 144, 480), "conf": 0.88}], dt=dt)
    assert out5[0]["track_id"] == 1

    # Rời khung 1.2s (12 frame) -> vào lost_tracks với exited_border=True
    _advance_empty(mb, frame, start_f=6, n_frames=12, dt=dt)
    assert 1 in mb.lost_tracks
    assert mb.lost_tracks[1].exited_border is True
    assert 1.15 <= mb.lost_tracks[1].lost_elapsed_sec <= 1.25

    # Frame 18: raw#10 quay lại vùng mép với sim = 0.48 (>= 0.42 sanity thường, nhưng < 0.58 ngưỡng bảo vệ mép!)
    state["vec"] = _vec_with_cos(e0, e1, 0.48)
    out18 = mb.process_frame(frame, 18, [{"raw_id": 10, "bbox": reenter_bbox, "conf": 0.88}], dt=dt)
    assert out18[0]["track_id"] != 1, (
        f"DOORWAY HIJACK ({scenario})! Track rời mép 1.2s bị nối nhầm với sim=0.48 < 0.58: {out18[0]}"
    )
    assert 1 in mb.lost_tracks and 1 not in mb.active_tracks


# ===========================================================================
# CỤM 2 — STRICT MONOTONIC ID ALLOCATOR UNDER CHAOS STRESS
# ===========================================================================

def test_cluster2_monotonic_id_allocator_under_chaos_stress() -> None:
    """
    Mô phỏng chuỗi hỗn loạn:
    - Tạo người thật (#1, #2).
    - Kích hoạt đúng kịch bản rollback cũ: track tạm promote sang ID dương khi waiting pool vừa trống,
      sau đó biến mất ở < 10 hits (trước WP77 từng gọi next_canonical_id -= 1 gây trùng NEW_ID!).
    - Xen kẽ 10 đợt nhiễu ngắn (< 10 hits: cả cắt mép lẫn giữa khung), promotion từ tentative,
      mất dấu sang dormant/lost và Re-ID khôi phục.
    Kiểm chứng tại MỌI frame t: next_canonical_id[t] >= next_canonical_id[t-1],
    và toàn bộ NEW_ID phát sinh tăng nghiêm ngặt không bao giờ trùng lặp.
    """
    frame = _make_hd_textured_frame()
    # Chuẩn bị ngân hàng vector trực giao cho nhiều người/nhiễu phân biệt tuyệt đối
    vecs = [_basis(i) for i in range(_DIM)]
    box_vec_map: Dict[Tuple[int, int, int, int], np.ndarray] = {}

    def _lookup_vec(b: Tuple[int, int, int, int]) -> np.ndarray:
        return box_vec_map.get(b, vecs[15])

    mb = _make_bank(_lookup_vec, dormant_grace_sec=0.35, tentative_min_clean=3, tentative_max_frames=5)
    dt = 0.1

    prev_next_cid = mb.next_canonical_id
    all_new_ids: List[int] = []
    f_cur = 1

    def _step(dets: List[Dict]) -> List[Dict]:
        nonlocal prev_next_cid, f_cur
        out = mb.process_frame(frame, f_cur, dets, dt=dt)
        assert mb.next_canonical_id >= prev_next_cid, (
            f"VI PHẠM ĐƠN ĐIỆU tại f={f_cur}: next_canonical_id giảm {prev_next_cid} -> {mb.next_canonical_id}"
        )
        prev_next_cid = mb.next_canonical_id
        for ev in mb.last_frame_events:
            if ev["type"] == "NEW_ID":
                all_new_ids.append(int(ev["track_id"]))
        f_cur += 1
        return out

    box_p1 = (240, 160, 360, 480)
    box_p2 = (560, 160, 680, 480)
    box_edge = (4, 160, 130, 480)
    box_mid = (840, 160, 960, 480)
    box_vec_map[box_p1] = vecs[0]
    box_vec_map[box_p2] = vecs[1]

    # Pha 1: Tạo người thật #1 và cho vào lost_tracks
    for _ in range(5):
        _step([{"raw_id": 1, "bbox": box_p1, "conf": 0.92}])
    for _ in range(6):
        _step([])
    assert 1 in mb.lost_tracks

    # Pha 2: KÍCH HOẠT ĐÚNG LỖ HỔNG ROLLBACK CŨ (`was_tentative=True`, promote sớm khi waiting trống, rồi mất ở 3 hits < 10)
    box_vec_map[box_edge] = vecs[2]
    box_vec_map[box_mid] = vecs[2]
    _step([{"raw_id": 20, "bbox": box_edge, "conf": 0.85}])  # -> provisional âm (-1), was_tentative=True
    _step([
        {"raw_id": 20, "bbox": box_mid, "conf": 0.90},   # 1 clean proto, hits=2
        {"raw_id": 30, "bbox": box_p1, "conf": 0.92},    # Re-ID #1 -> lost_tracks trống!
    ])
    # Frame kế: has_waiting == False -> provisional -1 bị promote sang #2 (NEW_ID #2) với hits=3 < 10!
    _step([
        {"raw_id": 20, "bbox": box_mid, "conf": 0.90},
        {"raw_id": 30, "bbox": box_p1, "conf": 0.92},
    ])
    # raw#20 biến mất (> 0.35s) -> nhánh is_glitch từng gọi `next_canonical_id -= 1`!
    for _ in range(6):
        _step([{"raw_id": 30, "bbox": box_p1, "conf": 0.92}])

    # Pha 3: Tạo thêm người thật #2 (thực tế là #3 nếu không bị rollback), sau đó cho cả hai đi qua dormant/lost
    for _ in range(5):
        _step([
            {"raw_id": 30, "bbox": box_p1, "conf": 0.92},
            {"raw_id": 2, "bbox": box_p2, "conf": 0.92},
        ])
    for _ in range(6):
        _step([])  # Đẩy cả 2 vào lost_tracks

    # Pha 4: 10 đợt nhiễu ngắn (< 10 hits) xen kẽ promotion từ tentative và Re-ID khôi phục
    for burst in range(10):
        g_vec = vecs[3 + (burst % 10)]
        g_box = box_edge if (burst % 2 == 0) else (880 + burst * 2, 160, 1000 + burst * 2, 480)
        box_vec_map[g_box] = g_vec
        raw_g = 100 + burst
        n_hits = 2 + (burst % 6)  # 2..7 hits (< 10 hits)

        for k in range(n_hits):
            dets = [{"raw_id": raw_g, "bbox": g_box, "conf": 0.85}]
            # Xen kẽ chớp hồi phục và mất dấu của người thật #1 ở các đợt chẵn
            if burst % 3 == 0 and k == 0:
                dets.append({"raw_id": 300 + burst, "bbox": box_p1, "conf": 0.92})
            _step(dets)

        # Để nhiễu trôi qua dormant -> bị loại (hoặc promote nếu đủ sạch 6 hits)
        for _ in range(5):
            _step([])

    # Pha 5: Người mới sạch bước vào đủ tentative_max_frames -> promote NEW_ID, rồi Re-ID khôi phục người #1
    box_new = (420, 160, 540, 480)
    box_vec_map[box_new] = vecs[14]
    for _ in range(8):
        _step([{"raw_id": 500, "bbox": box_new, "conf": 0.92}])
    out_reid = _step([
        {"raw_id": 500, "bbox": box_new, "conf": 0.92},
        {"raw_id": 600, "bbox": box_p1, "conf": 0.92},
    ])
    assert any(d["track_id"] == 1 for d in out_reid), "Người #1 vẫn phải Re-ID khôi phục được sau bão nhiễu"

    # Khẳng định bất biến toàn cục trên toàn bộ lịch sử NEW_ID
    assert len(all_new_ids) >= 4, f"Chuỗi stress phải sinh đủ sự kiện NEW_ID để kiểm chứng: {all_new_ids}"
    assert all(tid > 0 for tid in all_new_ids)
    assert len(all_new_ids) == len(set(all_new_ids)), f"PHÁT HIỆN TRÙNG LẶP NEW_ID: {all_new_ids}"
    assert all_new_ids == sorted(all_new_ids), f"NEW_ID không tăng đơn điệu: {all_new_ids}"
    assert all(all_new_ids[i] < all_new_ids[i + 1] for i in range(len(all_new_ids) - 1))


def test_cluster2_no_decrement_when_positive_tentative_merges_into_older_lost() -> None:
    """
    [Attack — Direct Commit-Tentative Rollback Path]
    Kiểm thử trực tiếp nhánh cũ `if prov_cid > 0 and prov_cid == mb.next_canonical_id - 1 and prov_cid > lost_id: next_canonical_id -= 1`
    trong `_commit_tentative_match`: dù track dương #2 hợp nhất về #1, next_canonical_id PHẢI giữ nguyên 3.
    """
    frame = _make_hd_textured_frame()
    e0 = _basis(0)
    mb = _make_bank(lambda _b: e0, tentative_min_clean=3)
    dt = 0.1
    box = (400, 160, 520, 480)

    # Dựng trạng thái: #1 trong lost_tracks, #2 là active track dương còn cờ tentative_reid_active=True
    tr1 = TrackMemory(1, e0, box, frame_idx=1, uses_deep_embedding=True)
    tr1.lost_elapsed_sec = 3.0
    tr2 = TrackMemory(2, e0, box, frame_idx=30, uses_deep_embedding=True)
    tr2.tentative_reid_active = True
    tr2.was_tentative = True
    tr2.tentative_clean_feats = [(e0.copy(), 0.85), (e0.copy(), 0.85)]

    mb.lost_tracks = {1: tr1}
    mb.active_tracks = {2: tr2}
    mb.id_remap_table = {20: 2}
    mb.next_canonical_id = 3

    out = mb.process_frame(frame, 35, [{"raw_id": 20, "bbox": (404, 160, 524, 480), "conf": 0.92}], dt=dt)
    assert out[0]["track_id"] == 1 and out[0]["reacquired"] is True
    assert mb.next_canonical_id == 3, (
        f"ROLLBACK BUG! next_canonical_id bị trừ từ 3 xuống {mb.next_canonical_id} sau khi hợp nhất #2->#1"
    )


# ===========================================================================
# CỤM 3 — CLUSTER-AWARE AMBIGUITY MARGIN VS. ADVERSARIAL LOOK-ALIKE ATTACKS
# ===========================================================================

def _make_lost_track(
    tid: int,
    vec: np.ndarray,
    first_frame: int,
    bbox: Tuple[int, int, int, int] = (400, 160, 520, 480),
    exited_border: bool = False,
    lost_elapsed_sec: float = 3.0,
) -> TrackMemory:
    tr = TrackMemory(
        track_id=tid,
        initial_feature=vec,
        initial_bbox=bbox,
        frame_idx=first_frame,
        slicing_mode="unified",
        initial_quality=0.85,
        uses_deep_embedding=True,
    )
    tr.exited_border = exited_border
    tr.lost_elapsed_sec = lost_elapsed_sec
    return tr


def test_cluster3_positive_3way_clone_tie_ignores_clones_and_promotes_oldest_id() -> None:
    """
    [Positive — 3-Way Clone Tie] 3 bản sao #2, #5, #9 của cùng 1 người trong lost_tracks
    (chưa từng coexisted, mọi cặp cross_sim >= 0.90), truy vấn cho điểm #9=0.93, #5=0.93, #2=0.92
    (margin=0.00 < 0.05 theo công thức cũ):
    -> compute_ambiguity_margin(..., mb=mb) PHẢI bỏ qua bản sao, trả margin >= 0.05
       và đẩy ID lâu đời nhất #2 lên đầu passing[0].
    """
    e0, e1, e2 = _basis(0), _basis(1), _basis(2)
    v2 = e0
    v5 = _vec_with_cos(e0, e1, 0.95)
    v9 = _vec_with_cos(e0, e2, 0.95)
    # Kiểm chứng hình học: mọi cặp đều >= 0.90 (0.95, 0.95, 0.9025)
    assert float(np.dot(v2, v5)) >= 0.90
    assert float(np.dot(v2, v9)) >= 0.90
    assert float(np.dot(v5, v9)) >= 0.90

    mb = _make_bank(lambda _b: e0)
    mb.lost_tracks = {
        2: _make_lost_track(2, v2, first_frame=10),
        5: _make_lost_track(5, v5, first_frame=50),
        9: _make_lost_track(9, v9, first_frame=90),
    }

    passing = [
        (0.93, 0.93, 9, 90, 20.0, 0.58),
        (0.93, 0.93, 5, 50, 20.0, 0.58),
        (0.92, 0.92, 2, 10, 20.0, 0.58),
    ]
    all_scores = [
        (0.93, 0.93, 9, 0.58),
        (0.93, 0.93, 5, 0.58),
        (0.92, 0.92, 2, 0.58),
    ]

    # Đối chứng công thức cũ (mb=None): chắc chắn bị kẹt margin=0.0 < 0.05
    old_margin, old_sec, _ = compute_ambiguity_margin(list(passing), all_scores)
    assert old_margin < 0.05 and old_sec == 5

    # Công thức Cluster-Aware mới (mb=mb): bỏ qua bản sao, không mơ hồ, đẩy #2 lên passing[0]
    margin, second_lid, _ = compute_ambiguity_margin(passing, all_scores, mb=mb, clone_sim_thresh=0.82)
    assert margin >= 0.05, f"3 bản sao cùng 1 người không được báo mơ hồ: margin={margin}, second={second_lid}"
    assert second_lid is None
    assert passing[0][2] == 2, f"Phải đẩy ID gốc lâu đời nhất #2 lên passing[0], got #{passing[0][2]}"


def test_cluster3_attack1_uniform_twins_who_coexisted_must_remain_ambiguous() -> None:
    """
    [Attack 1 — Uniform Twins Who Coexisted] #1 và #2 từng xuất hiện cùng frame
    (2 in tr1.coexisted_ids, 1 in tr2.coexisted_ids), mặc đồng phục giống hệt (cross_sim=0.96 >= 0.82),
    truy vấn chấm #1=0.93, #2=0.92:
    -> PHẢI trả margin < 0.05 và second_lid == 2 (TUYỆT ĐỐI KHÔNG gộp 2 người thật từng đứng cạnh nhau!).
    """
    e0, e1, e2 = _basis(0), _basis(1), _basis(2)
    v1 = e0
    v2 = _vec_with_cos(e0, e1, 0.96)
    q = _solve_unit_query([v1, v2], [0.93, 0.92], e2)

    tr1 = _make_lost_track(1, v1, first_frame=1)
    tr2 = _make_lost_track(2, v2, first_frame=1)
    tr1.coexisted_ids.add(2)
    tr2.coexisted_ids.add(1)

    s1 = tr1.compute_similarity(q)
    s2 = tr2.compute_similarity(q)
    assert s1 == pytest.approx(0.93, abs=1e-4) and s2 == pytest.approx(0.92, abs=1e-4)

    mb = _make_bank(lambda _b: q)
    mb.lost_tracks = {1: tr1, 2: tr2}

    passing = [
        (s1, s1, 1, 1, 25.0, 0.58),
        (s2, s2, 2, 1, 25.0, 0.58),
    ]
    all_scores = [(s1, s1, 1, 0.58), (s2, s2, 2, 0.58)]

    margin, second_lid, second_score = compute_ambiguity_margin(passing, all_scores, mb=mb, clone_sim_thresh=0.82)
    assert second_lid == 2, f"Cấm bỏ qua anh em đồng phục từng coexisted! got second_lid={second_lid}"
    assert margin < 0.05 and margin == pytest.approx(0.01, abs=1e-4)
    assert second_score == pytest.approx(0.92, abs=1e-4)
    assert passing[0][2] == 1


def test_cluster3_attack2_non_coexisted_distinct_people_below_082_and_exact_boundary() -> None:
    """
    [Attack 2 — Non-Coexisted Distinct People Below 0.82 + Knife-Edge Boundary]
    - Phần A: #1 và #2 chưa từng đứng chung nhưng cross_sim(#1, #2) = 0.68 < 0.82,
      truy vấn nằm giữa cho #1=0.73, #2=0.71 -> PHẢI trả margin = 0.02 < 0.05 và second_lid == 2.
    - Phần B (Knife-Edge quanh 0.82): cross_sim=0.81 -> VẪN CHẶN (second_lid == 2);
      cross_sim=0.83 -> ĐƯỢC COI LÀ BẢN SAO (margin >= 0.05, second_lid is None).
    """
    e0, e1, e2 = _basis(0), _basis(1), _basis(2)

    # Phần A: cross_sim = 0.68 < 0.82, query = (0.73, 0.71)
    v1 = e0
    v2 = _vec_with_cos(e0, e1, 0.68)
    q = _solve_unit_query([v1, v2], [0.73, 0.71], e2)
    tr1 = _make_lost_track(1, v1, first_frame=1)
    tr2 = _make_lost_track(2, v2, first_frame=40)
    s1, s2 = tr1.compute_similarity(q), tr2.compute_similarity(q)
    assert s1 == pytest.approx(0.73, abs=1e-4) and s2 == pytest.approx(0.71, abs=1e-4)

    mb = _make_bank(lambda _b: q)
    mb.lost_tracks = {1: tr1, 2: tr2}
    passing = [(s1, s1, 1, 1, 30.0, 0.58), (s2, s2, 2, 40, 30.0, 0.58)]
    all_scores = [(s1, s1, 1, 0.58), (s2, s2, 2, 0.58)]

    margin, second_lid, second_score = compute_ambiguity_margin(passing, all_scores, mb=mb, clone_sim_thresh=0.82)
    assert second_lid == 2, f"2 người khác nhau (cross_sim=0.68 < 0.82) không được gộp cụm: second_lid={second_lid}"
    assert margin == pytest.approx(0.02, abs=1e-4) and margin < 0.05
    assert second_score == pytest.approx(0.71, abs=1e-4)

    # Phần B: Kiểm định ranh giới dao cạo 0.81 (< 0.82) vs 0.83 (>= 0.82)
    for cross_sim, expect_blocked in ((0.81, True), (0.83, False)):
        vb = _vec_with_cos(e0, e1, cross_sim)
        qb = _solve_unit_query([e0, vb], [0.86, 0.84], e2)
        mb_b = _make_bank(lambda _b: qb)
        mb_b.lost_tracks = {
            1: _make_lost_track(1, e0, first_frame=1),
            2: _make_lost_track(2, vb, first_frame=40),
        }
        p_b = [(0.86, 0.86, 1, 1, 20.0, 0.58), (0.84, 0.84, 2, 40, 20.0, 0.58)]
        a_b = [(0.86, 0.86, 1, 0.58), (0.84, 0.84, 2, 0.58)]
        m_b, sec_b, _ = compute_ambiguity_margin(p_b, a_b, mb=mb_b, clone_sim_thresh=0.82)
        if expect_blocked:
            assert sec_b == 2 and m_b < 0.05, f"Ranh giới 0.81 < 0.82 phải bị chặn, got margin={m_b}, sec={sec_b}"
        else:
            assert sec_b is None and m_b >= 0.05, f"Ranh giới 0.83 >= 0.82 phải bỏ qua clone, got margin={m_b}, sec={sec_b}"


def test_cluster3_attack3_clone_pair_plus_real_3rd_rival_close_behind() -> None:
    """
    [Attack 3 — Clone Pair + Real 3rd Rival Close Behind]
    - Phần A (trong passing): #2 và #9 là bản sao (not coexisted, cross_sim=0.95, điểm 0.90 & 0.89),
      NHƯNG #4 là người thật từng coexisted với #2 (thậm chí mặc đồ giống hệt cross_sim=0.95!) đạt điểm 0.87
      (0.90 - 0.87 = 0.03 < 0.05) -> sau khi bỏ qua bản sao #9, hàm PHẢI bắt được đối thủ thật #4
      và trả margin = 0.03 < 0.05, second_lid == 4.
    - Phần B (fallback all_scores): #2 (0.61) và #9 (0.60) là bản sao vượt ngưỡng 0.58, còn đối thủ thật #4
      (coexisted với #2) đứng sát ngay dưới ngưỡng trong all_scores (comp=0.57, eff=0.56 >= 0.58 - 0.04)
      -> sau khi lọc bản sao #9 khỏi passing, PHẢI quét tiếp all_scores và bắt #4 (margin=0.04 < 0.05, second_lid == 4).
    """
    e0, e1, e2, e3 = _basis(0), _basis(1), _basis(2), _basis(3)
    v2 = e0
    v9 = _vec_with_cos(e0, e1, 0.95)
    v4 = _vec_with_cos(e0, e2, 0.95)  # Cố tình đặt cross_sim=0.95 để CHỈ có coexisted_ids phân biệt #4 là người thật!
    q = _solve_unit_query([v2, v9, v4], [0.90, 0.89, 0.87], e3)

    tr2 = _make_lost_track(2, v2, first_frame=10)
    tr9 = _make_lost_track(9, v9, first_frame=90)
    tr4 = _make_lost_track(4, v4, first_frame=10)
    tr2.coexisted_ids.add(4)
    tr4.coexisted_ids.add(2)

    s2, s9, s4 = tr2.compute_similarity(q), tr9.compute_similarity(q), tr4.compute_similarity(q)
    assert s2 == pytest.approx(0.90, abs=1e-4)
    assert s9 == pytest.approx(0.89, abs=1e-4)
    assert s4 == pytest.approx(0.87, abs=1e-4)

    mb = _make_bank(lambda _b: q)
    mb.lost_tracks = {2: tr2, 9: tr9, 4: tr4}

    # Phần A: #4 nằm trong passing
    passing = [
        (s2, s2, 2, 10, 20.0, 0.58),
        (s9, s9, 9, 90, 20.0, 0.58),
        (s4, s4, 4, 10, 20.0, 0.58),
    ]
    all_scores = [(s2, s2, 2, 0.58), (s9, s9, 9, 0.58), (s4, s4, 4, 0.58)]

    margin, second_lid, second_score = compute_ambiguity_margin(passing, all_scores, mb=mb, clone_sim_thresh=0.82)
    assert second_lid == 4, f"Phải bỏ qua clone #9 nhưng vẫn bắt đối thủ thật #4! got second_lid={second_lid}"
    assert margin == pytest.approx(0.03, abs=1e-4) and margin < 0.05
    assert second_score == pytest.approx(0.87, abs=1e-4)

    # Phần B: #4 chỉ nằm trong all_scores (sát ngưỡng eff=0.56 >= 0.58 - 0.04)
    passing_b = [
        (0.61, 0.61, 2, 10, 20.0, 0.58),
        (0.60, 0.60, 9, 90, 20.0, 0.58),
    ]
    all_scores_b = [
        (0.61, 0.61, 2, 0.58),
        (0.60, 0.60, 9, 0.58),
        (0.57, 0.56, 4, 0.58),
    ]
    margin_b, second_lid_b, second_score_b = compute_ambiguity_margin(passing_b, all_scores_b, mb=mb, clone_sim_thresh=0.82)
    assert second_lid_b == 4, f"Sau khi lọc clone #9 khỏi passing, phải fallback sang all_scores bắt #4! got {second_lid_b}"
    assert margin_b == pytest.approx(0.04, abs=1e-4) and margin_b < 0.05
    assert second_score_b == pytest.approx(0.57, abs=1e-4)


@pytest.mark.parametrize(
    "cross_sim,exited_border",
    [
        # Khe [0.82, 0.85): né deduplicate_lost_clones (ngưỡng 0.85) để BẮT BUỘC đi qua Cluster-Aware Margin!
        (0.835, False),  # Nhánh match_immediate_reid
        (0.835, True),   # Nhánh confirm_tentative_reid (pool_lifecycle.py)
        # Bản sao độ tương đồng cao 0.93: kiểm chứng end-to-end toàn chu trình process_frame
        (0.93, False),
    ],
)
def test_cluster3_end_to_end_process_frame_reids_oldest_clone_not_new_id(
    cross_sim: float,
    exited_border: bool,
) -> None:
    """
    [End-to-End Integration] Mô phỏng đầy đủ `AppearanceMemoryBank.process_frame()` với 2 bản sao
    (#1 lâu đời hơn và #3 mới hơn, not coexisted) trong `lost_tracks`, trong đó vector truy vấn q
    cố tình nghiêng nhẹ về #3 (sim(q,#3)=0.93 > sim(q,#1)=0.92):
    - Hệ thống PHẢI Re-ID thành công về đúng ID lâu đời hơn **#1** (không phải #3, không REID_AMBIGUOUS, không đẻ #4!).
    - Đặc biệt: ca cross_sim=0.835 ∈ [0.82, 0.85) né được `deduplicate_lost_clones` (0.85) nên kiểm chứng
      trực tiếp rằng cả `match_immediate_reid`, `confirm_tentative_reid` lẫn bộ giải Hungarian đều chọn đúng #1!
    """
    frame = _make_hd_textured_frame()
    e0, e1, e2 = _basis(0), _basis(1), _basis(2)
    v1 = e0
    v3 = _vec_with_cos(e0, e1, cross_sim)
    q = _solve_unit_query([v1, v3], [0.92, 0.93], e2)

    box = (400, 160, 520, 480)
    mb = _make_bank(lambda _b: q, tentative_min_clean=3, ambiguity_margin=0.05)
    mb.lost_tracks = {
        1: _make_lost_track(1, v1, first_frame=1, bbox=box, exited_border=exited_border, lost_elapsed_sec=3.0),
        3: _make_lost_track(3, v3, first_frame=25, bbox=box, exited_border=exited_border, lost_elapsed_sec=3.0),
    }
    mb.next_canonical_id = 4

    dt = 0.1
    if not exited_border:
        out = mb.process_frame(frame, 40, [{"raw_id": 77, "bbox": (404, 160, 524, 480), "conf": 0.92}], dt=dt)
        assert out[0]["track_id"] == 1, f"End-to-end immediate phải Re-ID về ID gốc #1 (got #{out[0]['track_id']})"
        assert out[0]["reacquired"] is True
    else:
        # Track rời mép -> qua 3 frame sạch TENTATIVE_WAIT rồi confirm_tentative_reid phải chốt về #1
        last_out = None
        for idx in range(3):
            out = mb.process_frame(
                frame,
                40 + idx,
                [{"raw_id": 77, "bbox": (404 + idx * 4, 160, 524 + idx * 4, 480), "conf": 0.92}],
                dt=dt,
            )
            if idx < 2:
                assert out[0]["track_id"] < 0, f"Frame {idx + 1}/3 của track rời mép phải chờ tentative: {out[0]}"
            last_out = out
        assert last_out is not None
        assert last_out[0]["track_id"] == 1, (
            f"End-to-end tentative (confirm_tentative_reid) phải Re-ID về ID gốc #1 (got #{last_out[0]['track_id']})"
        )
        assert last_out[0]["reacquired"] is True

    assert mb.total_ambiguous_skips == 0, f"Bản sao cùng 1 người không được phát REID_AMBIGUOUS: {mb.total_ambiguous_skips}"
    assert mb.next_canonical_id == 4, f"Không được đẻ thêm ID #4 khi 2 bản sao #1/#3 đã khớp: next={mb.next_canonical_id}"
