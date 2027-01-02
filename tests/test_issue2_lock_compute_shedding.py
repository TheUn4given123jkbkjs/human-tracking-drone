"""
Kiểm thử thực chiến & tái hiện lỗi cho GitHub Issue #2 (`WP102–WP104`, tuân thủ `system-qa`):
- Lớp 1 (Contract & Logic): `lock_focus_mode` ("focused" | "full_crowd"), đồng bộ `lock()/unlock()` -> `locked_only`/`all`.
- Lớp 2 (Metamorphic — Distractor Independence): Người lạ đứng xa (> 2.5×L) bị cắt 100% OSNet / lost / cold_archive,
  người lạ đứng gần (<= 2.5×L) vẫn có mẫu cho DRM, mục tiêu khóa mất dấu lập tức mở lại quét Re-ID, `unlock()` phục hồi hoàn toàn.
- Lớp 3 (Real-Video Failure Replay): Chạy trên đoạn thật video `165655` (phòng đông) xác minh cắt mạnh lượt cắt ảnh thừa & `reid_ms`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
import pytest

from src.config import PipelineConfig
from src.models.reid.memory_bank import AppearanceMemoryBank

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_165655 = PROJECT_ROOT / "outputs" / "videos" / "gcs_yolo26n_seg_uav_v2_rtsp_20261230_165655.mp4"


class _SpyDeepExtractor:
    """Extractor giả lập nhẹ có đếm chính xác từng box bị đưa vào OSNet."""

    def __init__(self) -> None:
        self.uses_deep_embedding = True
        self.feature_dim = 512
        self.backend_info = "spy_deep"
        self.calls: List[List[Tuple[int, int, int, int]]] = []

    def infer_slicing_mode(self, bbox: Tuple[int, int, int, int]) -> str:
        return "unified"

    @staticmethod
    def _vec_for_box(bbox: Tuple[int, int, int, int]) -> np.ndarray:
        # Phân biệt rõ người theo vị trí vùng ảnh ban đầu
        rng = np.random.default_rng(int((bbox[0] // 200) + 17))
        v = rng.standard_normal(512).astype(np.float32)
        return v / max(1e-6, float(np.linalg.norm(v)))

    def extract(self, frame: np.ndarray, bbox: Tuple[int, int, int, int], **kwargs: Any) -> np.ndarray:
        self.calls.append([bbox])
        return self._vec_for_box(bbox)

    def extract_batch(self, frame: np.ndarray, bboxes: List[Tuple[int, int, int, int]], **kwargs: Any) -> List[np.ndarray]:
        self.calls.append(list(bboxes))
        return [self._vec_for_box(b) for b in bboxes]

    def extract_batch_with_parts(
        self, frame: np.ndarray, bboxes: List[Tuple[int, int, int, int]], **kwargs: Any
    ) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
        self.calls.append(list(bboxes))
        feats = [self._vec_for_box(b) for b in bboxes]
        parts = [np.stack([f, f, f], axis=0) for f in feats]
        vis = [np.array([0.8, 0.9, 0.8], dtype=np.float32) for _ in feats]
        return feats, parts, vis


def _make_textured_frame(h: int = 720, w: int = 1280) -> np.ndarray:
    rng = np.random.default_rng(2027)
    return rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)


def test_lock_focus_mode_config_validation_and_default() -> None:
    """`ReIDConfig.lock_focus_mode` mặc định là `'focused'`, hỗ trợ `'full_crowd'`, chặn giá trị rác."""
    cfg_default = PipelineConfig.default()
    assert cfg_default.reid.lock_focus_mode == "focused"

    cfg_crowd = PipelineConfig.default(lock_focus_mode="full_crowd")
    assert cfg_crowd.reid.lock_focus_mode == "full_crowd"
    assert PipelineConfig.from_dict(cfg_crowd.to_dict()).reid.lock_focus_mode == "full_crowd"

    with pytest.raises(ValueError):
        PipelineConfig.default(lock_focus_mode="invalid_focus")


def test_focused_mode_sheds_far_strangers_keeps_near_drm_and_recovers_locked() -> None:
    """Metamorphic Distractor Independence: người lạ xa (>2.5*L) = 0 OSNet & 0 lost/cold; gần (<=2.5*L) giữ DRM."""
    ext = _SpyDeepExtractor()
    mb = AppearanceMemoryBank(feature_extractor=ext, lock_focus_mode="focused")
    frame = _make_textured_frame()

    # Frame 1..3: chỉ có #1 (góc trái: x=100..200, y=200..400, L=200) -> ổn định và khóa #1
    box_locked = (100, 200, 200, 400)
    for f in range(1, 4):
        mb.process_frame(frame, f, [{"raw_id": 1, "bbox": box_locked, "conf": 0.90}], dt=1 / 30.0)
    assert mb.lock_target(1) is True
    assert mb.mode == "locked_only"

    # Thêm 1 người lạ đứng XA (x=950..1050, cách ~850px > 2.5*200=500px) và 1 người đứng GẦN (x=280..380, cách ~180px <= 500px)
    box_far = (950, 200, 1050, 400)
    box_near = (280, 200, 380, 400)
    ext.calls.clear()

    for f in range(4, 30):
        dets = [
            {"raw_id": 1, "bbox": box_locked, "conf": 0.90},
            {"raw_id": 2, "bbox": box_near, "conf": 0.88},
            {"raw_id": 3, "bbox": box_far, "conf": 0.88},
        ]
        mb.process_frame(frame, f, dets, dt=1 / 30.0)

    extracted_boxes = [b for batch in ext.calls for b in batch]
    far_hits = sum(1 for b in extracted_boxes if b == box_far)
    near_hits = sum(1 for b in extracted_boxes if b == box_near)

    assert far_hits == 0, f"Người lạ đứng xa (>2.5*L) vẫn bị cắt OSNet {far_hits} lần!"
    assert 1 <= near_hits <= 4, f"Người lạ đứng gần cần giữ mẫu tối thiểu cho DRM (1..4 lần), đo được: {near_hits}"

    # Cho người lạ đứng xa biến mất 2 giây -> KHÔNG được đưa vào lost_tracks hay cold_archive!
    for f in range(30, 65):
        dets = [
            {"raw_id": 1, "bbox": box_locked, "conf": 0.90},
            {"raw_id": 2, "bbox": box_near, "conf": 0.88},
        ]
        mb.process_frame(frame, f, dets, dt=1 / 15.0)
    assert all(lid == 1 for lid in mb.lost_tracks.keys()), f"Người lạ bị đẩy vào lost_tracks khi focused: {list(mb.lost_tracks)}"
    assert len(mb.consolidator.cold_archive) == 0, f"Người lạ bị đẩy vào cold_archive khi focused: {list(mb.consolidator.cold_archive)}"

    # Khi #1 đột ngột biến mất rồi quay lại bằng raw_id mới (#99) -> phải mở lại quét OSNet và hồi phục đúng #1!
    for f in range(65, 85):
        mb.process_frame(frame, f, [{"raw_id": 2, "bbox": box_near, "conf": 0.88}], dt=1 / 15.0)
    assert 1 in mb.lost_tracks

    recovered = False
    for f in range(85, 95):
        out = mb.process_frame(
            frame,
            f,
            [
                {"raw_id": 2, "bbox": box_near, "conf": 0.88},
                {"raw_id": 99, "bbox": box_locked, "conf": 0.90},
            ],
            dt=1 / 30.0,
        )
        if any(p["track_id"] == 1 for p in out):
            recovered = True
            break
    assert recovered, "Không phục hồi được locked_id #1 sau khi tạm mất dấu ở chế độ focused!"

    # Unlock -> phải trả mode về "all" và xử lý người lạ lại bình thường
    mb.unlock_target()
    assert mb.mode == "all"


def test_full_crowd_mode_preserves_legacy_behavior() -> None:
    """Chế độ `lock_focus_mode='full_crowd'` giữ nguyên `mode='all'` và vẫn trích đặc trưng đám đông."""
    ext = _SpyDeepExtractor()
    mb = AppearanceMemoryBank(feature_extractor=ext, lock_focus_mode="full_crowd")
    frame = _make_textured_frame()
    box_locked = (100, 200, 200, 400)
    box_far = (950, 200, 1050, 400)
    mb.process_frame(frame, 1, [{"raw_id": 1, "bbox": box_locked, "conf": 0.90}], dt=1 / 30.0)
    assert mb.lock_target(1) is True
    assert mb.mode == "all"
    ext.calls.clear()
    for f in range(2, 16):
        mb.process_frame(
            frame,
            f,
            [{"raw_id": 1, "bbox": box_locked, "conf": 0.90}, {"raw_id": 3, "bbox": box_far, "conf": 0.88}],
            dt=1 / 30.0,
        )
    far_hits = sum(1 for batch in ext.calls for b in batch if b == box_far)
    assert far_hits >= 1, "Chế độ full_crowd phải giữ nguyên trích xuất đám đông."


def test_uaveyes_lock_switches_mode_and_cuts_osnet_on_real_video_165655() -> None:
    """Real-Video Failure Replay trên `165655` (f2000..f2150): `uaveyes.lock()` cắt sâu OSNet thừa."""
    if not VIDEO_165655.is_file():
        pytest.skip(f"Không có video thực tế: {VIDEO_165655}")
    from uaveyes import UAVEyesConfig, UAVEyesEngine

    cap = cv2.VideoCapture(str(VIDEO_165655))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dt = 1.0 / max(1.0, float(fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 2000)
    frames = []
    for _ in range(150):
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        frames.append(fr)
    cap.release()
    assert len(frames) == 150

    def _run_mode(focus_mode: str) -> Tuple[str, int, int, float]:
        cfg = UAVEyesConfig.default(lock_focus_mode=focus_mode)
        with UAVEyesEngine(cfg) as eng:
            mb = eng._workflow.tracker.memory_bank
            orig_ext = mb.extractor.extract_batch_with_parts
            counts = {"calls": 0, "crops": 0}

            def _spy_p(frame, bboxes, *args, **kwargs):
                if mb.locked_target_id is not None:
                    counts["calls"] += 1
                    counts["crops"] += len(bboxes)
                return orig_ext(frame, bboxes, *args, **kwargs)

            mb.extractor.extract_batch_with_parts = _spy_p
            locked = False
            reid_ms_vals = []
            mode_while_locked = ""
            for i, fr in enumerate(frames):
                res = eng.process_frame(fr, dt=dt)
                if not locked and res.active_ids:
                    lr = eng.lock(res.active_ids[0])
                    assert lr.ok
                    locked = True
                    mode_while_locked = mb.mode
                if i >= 10:
                    reid_ms_vals.append(float(res.timings.get("reid_ms", 0.0)))
            eng.unlock()
            assert mb.mode == "all"
            return mode_while_locked, counts["calls"], counts["crops"], float(np.mean(reid_ms_vals))

    mode_full, calls_full, crops_full, ms_full = _run_mode("full_crowd")
    mode_foc, calls_foc, crops_foc, ms_foc = _run_mode("focused")

    assert mode_full == "all"
    assert mode_foc == "locked_only"
    assert crops_foc <= crops_full * 0.75, (
        f"focused phải cắt >= 25% lượt cắt OSNet thêm so với full_crowd (đã tối ưu Swap Guard): "
        f"focused={crops_foc} vs full={crops_full}"
    )
    assert crops_foc <= 120, f"focused vượt trần 120 crops/150f trên 165655: {crops_foc}"
    assert calls_foc <= len(frames), f"Không được gọi OSNet quá 1 lần/frame khi focused: {calls_foc}/{len(frames)}"
    assert ms_foc < ms_full, f"focused phải nhanh hơn full_crowd: {ms_foc:.2f}ms vs {ms_full:.2f}ms"


def test_focused_mode_preserves_unlocked_stranger_id_across_short_blinks_with_zero_osnet() -> None:
    """Người lạ không bị lock chớp mất <= 2.0s trong chế độ focused phải giữ nguyên ID ở chi phí 0 OSNet."""
    frame = _make_textured_frame()
    ext = _SpyDeepExtractor()
    mb = AppearanceMemoryBank(
        feature_extractor=ext,  # type: ignore[arg-type]
        lock_focus_mode="focused",
        new_track_init_frames=3,
        dormant_grace_sec=0.35,
    )
    box_locked = (120, 180, 220, 420)
    box_far = (980, 180, 1080, 420)

    # Khởi tạo #1 (locked) và #2 (far stranger) qua thử việc 3f
    for fi in range(1, 5):
        out = mb.process_frame(
            frame, fi,
            [
                {"raw_id": 1, "bbox": box_locked, "conf": 0.92},
                {"raw_id": 45, "bbox": box_far, "conf": 0.88},
            ],
            dt=0.033,
        )
    assert any(d["track_id"] == 2 and d["raw_id"] == 45 for d in out)
    assert mb.lock_target(1) is True

    # Người lạ raw#45 chớp mất 10 frame (~0.33s) và 30 frame (~1.0s) -> phải giữ nguyên #2, 0 OSNet thêm!
    far_calls_before = sum(1 for batch in ext.calls for b in batch if b == box_far)
    for fi in range(5, 15):
        mb.process_frame(frame, fi, [{"raw_id": 1, "bbox": box_locked, "conf": 0.92}], dt=0.033)
    out_r1 = mb.process_frame(
        frame, 15,
        [
            {"raw_id": 1, "bbox": box_locked, "conf": 0.92},
            {"raw_id": 45, "bbox": box_far, "conf": 0.88},
        ],
        dt=0.033,
    )
    assert next(d["track_id"] for d in out_r1 if d["raw_id"] == 45) == 2

    for fi in range(16, 46):
        mb.process_frame(frame, fi, [{"raw_id": 1, "bbox": box_locked, "conf": 0.92}], dt=0.033)
    out_r2 = mb.process_frame(
        frame, 46,
        [
            {"raw_id": 1, "bbox": box_locked, "conf": 0.92},
            {"raw_id": 45, "bbox": box_far, "conf": 0.88},
        ],
        dt=0.033,
    )
    assert next(d["track_id"] for d in out_r2 if d["raw_id"] == 45) == 2
    far_calls_after = sum(1 for batch in ext.calls for b in batch if b == box_far)
    assert far_calls_after == far_calls_before, "Khôi phục chớp người lạ không được gọi OSNet!"
    assert len(mb.lost_tracks) == 0, "Người lạ không được đi vào lost_tracks dài hạn khi focused!"
