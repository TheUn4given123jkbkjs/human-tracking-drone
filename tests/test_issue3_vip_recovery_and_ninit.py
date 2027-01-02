"""
Kiểm thử thực chiến 3 lớp (`system-qa`) cho Issue #3:
  1. Làn VIP Fast-Recovery 2 tầng (`sim>=0.72` 1f / `>=0.65` 2f) cho mục tiêu đang khóa `LOCK`,
     khóa cập nhật prototype khi chạm mép (`0%` bẩn bộ nhớ), và `0%` cướp nhầm khóa bởi người lạ.
  2. Thử việc toàn cục (`new_track_init_frames`), chặn hộp phụ lồng lên người đang active,
     và ẩn khung vẽ `TENT` độ tin cậy thấp (`conf < 0.65`).
  3. Real-Video Failure Replay (không mock) trên 2 video thật `142913` & `135313`.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.reid.memory_bank import AppearanceMemoryBank
from src.views.overlay_view import TrackingVisualizer
from uaveyes import UAVEyesConfig, UAVEyesEngine

VID_142913 = ROOT / "outputs" / "videos" / "gcs_yolo26n_seg_uav_v2_camera_20270102_142913.mp4"
VID_135313 = ROOT / "outputs" / "videos" / "gcs_yolo26n_seg_uav_v2_camera_20270102_135313.mp4"


def _unit_vec(dim: int, seed_vals: Dict[int, float]) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for k, val in seed_vals.items():
        v[k] = float(val)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def _vec_with_cosine(base: np.ndarray, target_cos: float, ortho_idx: int) -> np.ndarray:
    """Tạo vector đơn vị có cosine chính xác bằng `target_cos` với `base`."""
    c = max(-1.0, min(1.0, float(target_cos)))
    ortho = np.zeros_like(base)
    ortho[ortho_idx] = 1.0
    ortho = ortho - float(np.dot(ortho, base)) * base
    ortho = ortho / float(np.linalg.norm(ortho))
    out = c * base + float(np.sqrt(max(0.0, 1.0 - c * c))) * ortho
    return (out / float(np.linalg.norm(out))).astype(np.float32)


class _StubDeepExtractor:
    """Bộ trích xuất giả lập có kiểm soát vector cosine cho test hợp đồng toán học (Lớp 1)."""

    uses_deep_embedding = True
    backend_info = "stub_deep_512"

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.vec_by_raw: Dict[int, np.ndarray] = {}
        self.default_vec = _unit_vec(dim, {0: 1.0})

    def infer_slicing_mode(self, bbox: Tuple[int, int, int, int]) -> str:
        return "unified"

    def extract(self, frame: np.ndarray, bbox: Tuple[int, int, int, int], **kwargs) -> np.ndarray:
        return self.default_vec.copy()

    def extract_batch_with_parts(self, frame: np.ndarray, bboxes: List[Tuple[int, int, int, int]], **kwargs):
        vecs = [self.default_vec.copy() for _ in bboxes]
        return vecs, [None] * len(bboxes), [None] * len(bboxes)


def _make_bank(new_track_init_frames: int = 3, lock_focus_mode: str = "focused") -> Tuple[AppearanceMemoryBank, _StubDeepExtractor]:
    mb = AppearanceMemoryBank(
        reid_backend="hsv_legacy",
        lock_focus_mode=lock_focus_mode,
        new_track_init_frames=new_track_init_frames,
    )
    stub = _StubDeepExtractor(dim=64)
    mb.extractor = stub
    return mb, stub


def test_vip_fast_recovery_2tier_and_no_border_proto_pollution() -> None:
    """Lớp 1: VIP Fast-Recovery 1f (>=0.72), 2f (>=0.65), 0% nạp prototype chạm mép, 0% cướp khóa."""
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    cv2.rectangle(frame, (220, 120), (360, 420), (40, 40, 210), -1)
    cv2.line(frame, (230, 140), (350, 400), (255, 255, 255), 3)

    v_vip = _unit_vec(64, {0: 1.0})
    v_stranger = _unit_vec(64, {10: 1.0})
    v_tier1 = _vec_with_cosine(v_vip, 0.78, ortho_idx=1)
    v_tier2 = _vec_with_cosine(v_vip, 0.68, ortho_idx=2)

    mb, stub = _make_bank(new_track_init_frames=3, lock_focus_mode="focused")
    stub.default_vec = v_vip

    # Frame 1..5: thiết lập #1 ở giữa khung và khóa LOCK #1
    for fi in range(1, 6):
        out = mb.process_frame(frame, fi, [{"raw_id": 1, "bbox": (220, 120, 360, 420), "conf": 0.92}], dt=0.033)
        assert out[0]["track_id"] == 1
    assert mb.lock_target(1) is True
    proto_cnt_before = len(mb.active_tracks[1].prototypes)

    # Frame 6..25: #1 đi ra khỏi mép trái và vào lost_tracks (> dormant 0.35s)
    mb.process_frame(frame, 6, [{"raw_id": 1, "bbox": (0, 120, 110, 420), "conf": 0.85}], dt=0.033)
    for fi in range(7, 26):
        mb.process_frame(frame, fi, [], dt=0.04)
    assert 1 in mb.lost_tracks and mb.lost_tracks[1].exited_border is True

    # Case C (Anti-False-ReLock): người lạ bước từ mép trái vào -> TUYỆT ĐỐI không cướp #1
    stub.default_vec = v_stranger
    for fi in range(26, 29):
        out = mb.process_frame(frame, fi, [{"raw_id": 50, "bbox": (0, 120, 110, 420), "conf": 0.86}], dt=0.033)
        assert out[0]["track_id"] != 1, f"Người lạ đã cướp nhầm khóa #1 tại f={fi}!"
    assert 1 in mb.lost_tracks

    # Case A (Tier 1 — 1 frame, chạm mép, sim=0.78 >= 0.72): phục hồi #1 NGAY frame 1, KHÔNG nạp prototype chạm mép
    stub.default_vec = v_tier1
    out_t1 = mb.process_frame(frame, 30, [{"raw_id": 60, "bbox": (0, 120, 115, 420), "conf": 0.85}], dt=0.033)
    assert out_t1[0]["track_id"] == 1, f"Tier 1 VIP Fast-Recovery phải nhận lại #1 ngay f=1, nhận được {out_t1[0]['track_id']}"
    assert len(mb.active_tracks[1].prototypes) == proto_cnt_before, "Không được nạp prototype khi đang chạm mép!"

    # Cho #1 thoát mép lần 2 để test Case B (Tier 2 — 2 frame liên tiếp, sim=0.68 ∈ [0.65, 0.72))
    for fi in range(31, 50):
        mb.process_frame(frame, fi, [], dt=0.04)
    assert 1 in mb.lost_tracks

    stub.default_vec = v_tier2
    out_b1 = mb.process_frame(frame, 50, [{"raw_id": 70, "bbox": (0, 120, 115, 420), "conf": 0.84}], dt=0.033)
    assert out_b1[0]["track_id"] < 0, f"Tier 2 (sim=0.68) ở f=1 phải chờ xác nhận f=2, lại nhận {out_b1[0]['track_id']}"
    out_b2 = mb.process_frame(frame, 51, [{"raw_id": 70, "bbox": (2, 120, 120, 420), "conf": 0.86}], dt=0.033)
    assert out_b2[0]["track_id"] == 1, f"Tier 2 VIP Fast-Recovery phải chốt #1 ở f=2, nhận được {out_b2[0]['track_id']}"
    assert len(mb.active_tracks[1].prototypes) == proto_cnt_before


def test_global_ninit_blocks_frame1_glitches_nested_dups_and_hides_lowconf_tent() -> None:
    """Lớp 1: Thử việc toàn cục chặn ID rác f=1, chặn hộp phụ lồng lên #1, và ẩn hộp vẽ TENT conf<0.65."""
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    v1 = _unit_vec(64, {0: 1.0})
    mb, stub = _make_bank(new_track_init_frames=3, lock_focus_mode="focused")
    stub.default_vec = v1

    # f=1: người chính rõ (conf=0.90 >= 0.75) được miễn thử việc -> nhận ngay #1
    out1 = mb.process_frame(frame, 1, [{"raw_id": 1, "bbox": (200, 100, 360, 420), "conf": 0.90}], dt=0.033)
    assert out1[0]["track_id"] == 1
    assert mb.lock_target(1) is True

    # f=2..3: hộp nhiễu góc phải chớp 2 frame (conf=0.46) khi lost_tracks RỖNG -> không được cấp #2!
    for fi in (2, 3):
        out = mb.process_frame(
            frame,
            fi,
            [
                {"raw_id": 1, "bbox": (200, 100, 360, 420), "conf": 0.90},
                {"raw_id": 3, "bbox": (560, 120, 630, 260), "conf": 0.46},
            ],
            dt=0.033,
        )
        glitch = [d for d in out if d["raw_id"] == 3][0]
        assert glitch["track_id"] < 0, f"Hộp nhiễu f={fi} bị cấp ID dương quá sớm: {glitch['track_id']}"
    # f=4: hộp nhiễu biến mất -> next_canonical_id vẫn phải là 2 (0 ID rác!)
    mb.process_frame(frame, 4, [{"raw_id": 1, "bbox": (200, 100, 360, 420), "conf": 0.90}], dt=0.033)
    assert mb.next_canonical_id == 2, f"Hộp nhiễu 2 frame đã làm rò next_canonical_id={mb.next_canonical_id}"

    # f=5..9: hộp phụ lồng lên lưng #1 (IoMin >= 0.85) -> không cấp NEW_ID, không làm #1 bị PROTO_REJECT
    for fi in range(5, 10):
        out = mb.process_frame(
            frame,
            fi,
            [
                {"raw_id": 1, "bbox": (200, 100, 360, 420), "conf": 0.92},
                {"raw_id": 36, "bbox": (210, 120, 350, 400), "conf": 0.72},
            ],
            dt=0.033,
        )
        dup = [d for d in out if d["raw_id"] == 36][0]
        assert dup["track_id"] < 0, f"Hộp phụ lồng lên #1 bị cấp ID dương tại f={fi}: {dup['track_id']}"
    assert mb.next_canonical_id == 2, f"Hộp phụ lồng đã làm tăng next_canonical_id={mb.next_canonical_id}"

    # f=10..12: người thật mới đứng riêng tách biệt 3 frame liên tiếp -> chốt đúng thành #2 ở frame thứ 3!
    mb.unlock_target()
    stub.default_vec = _unit_vec(64, {20: 1.0})
    tids_new = []
    for fi in (10, 11, 12):
        out = mb.process_frame(
            frame,
            fi,
            [
                {"raw_id": 1, "bbox": (200, 100, 360, 420), "conf": 0.91},
                {"raw_id": 99, "bbox": (420, 110, 520, 360), "conf": 0.82},
            ],
            dt=0.033,
        )
        tids_new.append([d for d in out if d["raw_id"] == 99][0]["track_id"])
    assert tids_new[:2][0] < 0 and tids_new[:2][1] < 0 and tids_new[2] == 2, f"Chuỗi thử việc 3f sai: {tids_new}"

    # Overlay filter: hộp TENT conf=0.45 phải bị ẩn trên canvas vẽ, còn conf=0.80 được vẽ
    vis = TrackingVisualizer()
    canvas_hide = np.zeros((200, 200, 3), dtype=np.uint8)
    vis.draw_stabilized_tracks(canvas_hide, [{"track_id": -1, "bbox": (40, 40, 120, 160), "conf": 0.45}])
    assert int(canvas_hide.sum()) == 0, "Hộp TENT conf < 0.65 phải bị ẩn khỏi khung vẽ video!"

    canvas_show = np.zeros((200, 200, 3), dtype=np.uint8)
    vis.draw_stabilized_tracks(canvas_show, [{"track_id": -1, "bbox": (40, 40, 120, 160), "conf": 0.80}])
    assert int(canvas_show.sum()) > 0, "Hộp TENT conf >= 0.65 vẫn phải được vẽ bình thường!"


def _run_video_slice(
    video_path: Path, start_f: int, end_f: int, lock_at_rel: Optional[int] = None
) -> Tuple[List[List[int]], int, List[Dict]]:
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Không mở được video: {video_path}"
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    cfg = UAVEyesConfig.default()
    per_frame_ids: List[List[int]] = []
    events: List[Dict] = []
    with UAVEyesEngine(cfg) as eng:
        for rel in range(end_f - start_f):
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            res = eng.process_frame(fr, dt=1.0 / 30.0)
            tids = [t.track_id for t in res.tracks]
            per_frame_ids.append(tids)
            mb = eng.get_memory_bank()
            if mb is not None:
                events.extend(mb.last_frame_events)
            if lock_at_rel is not None and rel == lock_at_rel:
                pos = [t for t in tids if t > 0]
                if pos:
                    eng.lock(pos[0])
        mb = eng.get_memory_bank()
        total_ids = int(mb.next_canonical_id - 1) if mb is not None else 0
    cap.release()
    return per_frame_ids, total_ids, events


@pytest.mark.skipif(not VID_142913.is_file(), reason="Thiếu video thật 142913")
def test_real_video_142913_no_frame1_ghosts() -> None:
    """Lớp 2 (Real-Video Replay): 120 frame đầu 142913 không được sinh ID rác #2 ở kệ góc phải."""
    _, total_ids_head, _ = _run_video_slice(VID_142913, 0, 120, lock_at_rel=10)
    assert total_ids_head == 1, f"120 frame đầu 142913 vẫn sinh ID rác: total_ids={total_ids_head} (kỳ vọng 1)"


@pytest.mark.skipif(not VID_142913.is_file(), reason="Thiếu video thật 142913")
def test_real_video_142913_vip_fast_recovery_from_border() -> None:
    """Lớp 2 (Real-Video Replay): 142913 f=4380..4530 — LOCK #1 rời mép trái rồi quay lại (trước sửa kẹt 26f) phải hồi phục <= 5f."""
    cap = cv2.VideoCapture(str(VID_142913))
    assert cap.isOpened()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 4380)
    per_f: List[List[int]] = []
    locked_ok = False
    with UAVEyesEngine(UAVEyesConfig.default()) as eng:
        for rel in range(150):
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            res = eng.process_frame(fr, dt=1.0 / 30.0)
            tids = [t.track_id for t in res.tracks]
            per_f.append(tids)
            if not locked_ok and 1 in tids and rel >= 5:
                lk = eng.lock(1)
                locked_ok = bool(lk.ok and lk.locked_id == 1)
        mb = eng.get_memory_bank()
        total_ids_re = int(mb.next_canonical_id - 1) if mb is not None else 0
    cap.release()
    assert locked_ok, "Phải khóa thành công #1 trước khi rời khung ở đoạn 4380..4530!"
    tent_streak = 0
    max_tent_streak = 0
    recovered_1 = False
    # Sau f=4460 (rel >= 80) là pha rời khung và tái nhập từ mép trái
    for tids in per_f[80:]:
        if 1 in tids:
            recovered_1 = True
            tent_streak = 0
        elif any(t < 0 for t in tids):
            tent_streak += 1
            max_tent_streak = max(max_tent_streak, tent_streak)
    assert recovered_1, "Không phục hồi được LOCK #1 ở đoạn 4380..4530 của 142913!"
    assert max_tent_streak <= 5, f"LOCK #1 vẫn bị kẹt TENT {max_tent_streak}f (> 5f) khi bước từ mép vào!"
    assert total_ids_re == 1, f"Đoạn tái nhập 142913 sinh thêm ID rác: total_ids={total_ids_re}"


@pytest.mark.skipif(not VID_135313.is_file(), reason="Thiếu video thật 135313")
def test_real_video_135313_unlocked_border_reentry_not_stuck_27f() -> None:
    """Lớp 2 (Real-Video Replay): Chưa khóa trên 135313 f=5160..5405 — không kẹt TENT tới 27 frame."""
    per_f, _, _ = _run_video_slice(VID_135313, 5160, 5405, lock_at_rel=None)
    # Tìm chuỗi TENT liên tiếp dài nhất sau khi rời mép (f >= 5350 -> rel >= 190)
    tent_streak = 0
    max_tent_streak = 0
    recovered = False
    for tids in per_f[190:]:
        if 1 in tids:
            recovered = True
            tent_streak = 0
        elif any(t < 0 for t in tids):
            tent_streak += 1
            max_tent_streak = max(max_tent_streak, tent_streak)
    assert recovered, "Không nhận lại được #1 ở đoạn 5160..5405 của 135313!"
    assert max_tent_streak <= 10, f"TENT thường trên 135313 vẫn bị kẹt quá lâu: {max_tent_streak}f (trước sửa: 27f)"
