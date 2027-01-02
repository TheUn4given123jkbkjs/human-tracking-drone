"""
Bộ kiểm thử tự động toàn diện cho kiến trúc Re-ID & Memory Bank 5 tầng (WP35–WP39):
1. Pluggable Extractor: OSNet-x0.25 batch, hộp UAV siêu nhỏ (< 24px), CPU fallback & missing-weights fallback.
2. Crop Quality & Border-Clipping Gate (`compute_crop_quality`).
3. Active <-> Dormant (<= 0.35s) <-> Lost Hysteresis (triệt tiêu churn 1-3 frame).
4. Border-Exit vs. In-Frame Occlusion Split (chống Doorway Hijack khi mất dấu sát mép > 1.5s).
5. Tentative Tracklet Confirmation (không chốt Re-ID ở frame 1 cắt viền, chờ >= 3 frame sạch).
6. Competitive Ambiguity Margin (từ chối cướp ID khi ứng viên nhất–nhì sát điểm nhau).
"""

import numpy as np
import pytest

from src.models.reid.crop_quality import compute_crop_quality
from src.models.reid.features import AppearanceFeatureExtractor
from src.models.reid.memory_bank import AppearanceMemoryBank


class _StubFeatureExtractor(AppearanceFeatureExtractor):
    """Extractor giả lập trả vector chuẩn hóa trực tiếp theo tọa độ hộp để kiểm thử logic Memory Bank xác định 100%."""

    def __init__(self, vec_fn):
        super().__init__(backend="hsv_legacy")
        self.uses_deep_embedding = True
        self.backend = "stub_deep"
        self.feature_dim = 8
        self._vec_fn = vec_fn

    def infer_slicing_mode(self, bbox):
        return "unified"

    def extract_batch(self, frame, bboxes, mode_overrides=None, **kwargs):
        out = []
        for b in bboxes:
            v = np.asarray(self._vec_fn(b), dtype=np.float32)
            n = float(np.linalg.norm(v))
            out.append(v / n if n > 1e-6 else v)
        return out

    def extract(self, frame, bbox, mode_override=None):
        return self.extract_batch(frame, [bbox])[0]


def _make_textured_frame(w: int = 640, h: int = 480) -> np.ndarray:
    """Tạo ảnh nền có vân sắc nét (Laplacian cao) để không bị đánh dấu blur."""
    rng = np.random.default_rng(42)
    img = rng.integers(40, 210, size=(h, w, 3), dtype=np.uint8)
    # Kẻ lưới mảnh tạo cạnh sắc nét đều khắp khung
    img[::8, :, :] = 230
    img[:, ::8, :] = 30
    return img


def test_pluggable_extractor_batch_tiny_uav_and_fallback():
    frame = _make_textured_frame(640, 480)

    # 1. Hybrid (OSNet-x0.25 + FG-CIELAB) chạy batch cả hộp thường lẫn hộp UAV siêu nhỏ (< 24px)
    ext_h = AppearanceFeatureExtractor(backend="hybrid")
    assert ext_h.uses_deep_embedding is True
    assert ext_h.feature_dim == 608
    feats = ext_h.extract_batch(frame, [(100, 80, 220, 360), (300, 200, 316, 220)])
    assert len(feats) == 2
    assert feats[0].shape == (608,) and abs(float(np.linalg.norm(feats[0])) - 1.0) < 1e-4
    assert feats[1].shape == (608,) and abs(float(np.linalg.norm(feats[1])) - 1.0) < 1e-4

    # 2. Fallback an toàn khi thiếu tệp trọng số (không crash -> fg_color 96-D)
    ext_fb = AppearanceFeatureExtractor(backend="hybrid", reid_weights="models/reid/non_existent_xyz.pth")
    assert ext_fb.uses_deep_embedding is False
    assert ext_fb.backend == "fg_color"
    v_fb = ext_fb.extract(frame, (100, 80, 220, 360))
    assert v_fb.shape == (96,) and abs(float(np.linalg.norm(v_fb)) - 1.0) < 1e-4

    # 3. Giữ nguyên tương thích ngược hsv_legacy (864-D) cho Ablation
    ext_leg = AppearanceFeatureExtractor(backend="hsv_legacy")
    assert ext_leg.uses_deep_embedding is False
    assert ext_leg.feature_dim == 864
    v_leg = ext_leg.extract(frame, (100, 80, 220, 360))
    assert v_leg.shape == (864,) and abs(float(np.linalg.norm(v_leg)) - 1.0) < 1e-4


def test_crop_quality_and_border_clipping_gate():
    frame = _make_textured_frame(640, 480)

    # Hộp sạch ở giữa (chạm mép dưới y2=476 kiểu bán thân vẫn hợp lệ)
    q_ok, clipped_ok, reason_ok = compute_crop_quality(
        frame, (220, 100, 400, 476), conf=0.88, is_interacting=False
    )
    assert not clipped_ok and reason_ok == "clean" and q_ok >= 0.65

    # Hộp bị cắt mép trái (x1=5) -> chặn tuyệt đối
    q_left, clipped_left, reason_left = compute_crop_quality(
        frame, (5, 100, 150, 475), conf=0.92, is_interacting=False
    )
    assert clipped_left and reason_left == "border_clipped" and q_left < 0.30

    # Hộp bị cắt mép phải (x2=636) -> chặn tuyệt đối
    q_right, clipped_right, _ = compute_crop_quality(
        frame, (500, 100, 636, 475), conf=0.90, is_interacting=False
    )
    assert clipped_right and q_right < 0.30

    # Hộp đang chồng lấn -> q = 0
    q_int, _, reason_int = compute_crop_quality(
        frame, (220, 100, 400, 470), conf=0.90, is_interacting=True
    )
    assert q_int == 0.0 and reason_int == "interacting"


def test_dormant_hysteresis_eliminates_short_dropout_churn():
    frame = _make_textured_frame(640, 480)
    vA = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    mb = AppearanceMemoryBank(
        feature_extractor=_StubFeatureExtractor(lambda b: vA),
        dormant_grace_sec=0.35,
        similarity_thresh=0.60,
    )
    dt = 1.0 / 30.0
    box = (240, 100, 380, 420)

    # 5 frame active bình thường -> tạo #1
    for f in range(1, 6):
        out = mb.process_frame(frame, f, [{"raw_id": 1, "bbox": box, "conf": 0.9}], dt=dt)
        assert out[0]["track_id"] == 1

    # Chớp mất dấu 2 frame (0.067s <= 0.35s) -> phải ở dormant_tracks, KHÔNG đẩy sang lost_tracks!
    mb.process_frame(frame, 6, [], dt=dt)
    mb.process_frame(frame, 7, [], dt=dt)
    assert 1 in mb.dormant_tracks and 1 not in mb.lost_tracks

    # Frame 8 xuất hiện lại (thậm chí raw_id đổi sang 99) -> nối mượt KHÔNG tăng total_reacquired!
    out8 = mb.process_frame(frame, 8, [{"raw_id": 99, "bbox": (244, 102, 384, 422), "conf": 0.88}], dt=dt)
    assert out8[0]["track_id"] == 1
    assert mb.total_dormant_recoveries == 1
    assert mb.total_reacquired_count == 0


def test_border_exit_disables_doorway_hijack_and_tentative_confirms_correct_id():
    """
    Kịch bản đối chứng thực tế của lỗi `215029`:
    - Người A (#1) và Người B (#2) lần lượt đi ra khỏi CÙNG mép trái (`x1=4`),
      trong đó Người B đi ra SAU CÙNG nên `last_center` nằm sát cửa nhất.
    - Sau 4.0 giây, Người A bước lại vào từ ĐÚNG mép trái đó (frame đầu bị cắt viền `x1=4`,
      rồi 3 frame sau bước hẳn vào trong sạch `x1=80..120`).
    - Yêu cầu: KHÔNG bị #2 cướp ID ở frame cắt viền; sau 3 frame sạch phải phục hồi ĐÚNG #1!
    """
    frame = _make_textured_frame(640, 480)
    vA = np.array([1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vB = np.array([0.0, 0.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    cur_person = {"id": "A"}

    def _vec(b):
        return vA if cur_person["id"] == "A" else vB

    mb = AppearanceMemoryBank(
        feature_extractor=_StubFeatureExtractor(_vec),
        similarity_thresh=0.60,
        partial_sim_thresh=0.50,
        dormant_grace_sec=0.20,
        border_exit_no_prox_sec=1.5,
        tentative_min_clean=3,
        ambiguity_margin=0.06,
        new_track_init_frames=1,
    )
    dt = 0.1  # 10 FPS giả lập cho gọn bước thời gian

    # Người A (#1) đứng giữa sạch 4 frame rồi đi ra mép trái
    cur_person["id"] = "A"
    for f in range(1, 5):
        out = mb.process_frame(frame, f, [{"raw_id": 1, "bbox": (260, 100, 380, 450), "conf": 0.9}], dt=dt)
        assert out[0]["track_id"] == 1
    mb.process_frame(frame, 5, [{"raw_id": 1, "bbox": (4, 100, 120, 450), "conf": 0.85}], dt=dt)
    # Rời khung qua dormant -> lost (exited_border=True)
    for f in range(6, 10):
        mb.process_frame(frame, f, [], dt=dt)
    assert 1 in mb.lost_tracks and mb.lost_tracks[1].exited_border is True

    # Người B (#2) đứng giữa 4 frame rồi đi ra ĐÚNG mép trái đó (gần cửa nhất)
    cur_person["id"] = "B"
    for f in range(10, 14):
        out = mb.process_frame(frame, f, [{"raw_id": 2, "bbox": (220, 100, 340, 450), "conf": 0.9}], dt=dt)
        assert out[0]["track_id"] == 2
    mb.process_frame(frame, 14, [{"raw_id": 2, "bbox": (3, 100, 118, 450), "conf": 0.85}], dt=dt)

    # Cả 2 người biến mất suốt 4.0 giây (40 frame)
    for f in range(15, 55):
        mb.process_frame(frame, f, [], dt=dt)
    assert 1 in mb.lost_tracks and 2 in mb.lost_tracks
    assert mb.lost_tracks[1].exited_border is True and mb.lost_tracks[2].exited_border is True

    # Người A bước trở lại từ ĐÚNG vị trí mép trái của B:
    # Frame 55 (cắt viền x1=4) -> PHẢI vào TENTATIVE_WAIT, tuyệt đối KHÔNG bị #2 cướp ID!
    cur_person["id"] = "A"
    out55 = mb.process_frame(frame, 55, [{"raw_id": 50, "bbox": (4, 100, 120, 450), "conf": 0.85}], dt=dt)
    assert out55[0]["track_id"] != 2
    assert any(ev["type"] == "TENTATIVE_WAIT" for ev in mb.last_frame_events)

    # Frame 56, 57, 58: 3 frame sạch bước hẳn vào trong phòng (x1=80..140, w=140) -> chốt chính xác về #1!
    for f, x1 in ((56, 80), (57, 110), (58, 140)):
        out = mb.process_frame(frame, f, [{"raw_id": 50, "bbox": (x1, 100, x1 + 140, 450), "conf": 0.90}], dt=dt)
    assert out[0]["track_id"] == 1 and out[0]["reacquired"] is True
    assert 2 in mb.lost_tracks  # #2 vẫn còn nguyên trong lost chờ chủ thật!


def test_competitive_ambiguity_margin_prevents_ambiguous_id_steal():
    """
    Khi 2 lost_tracks (#1 và #2) có điểm tương đồng chênh lệch < ambiguity_margin (0.08),
    hệ thống phải phát REID_AMBIGUOUS và KHÔNG cướp nhầm ID nào.
    """
    frame = _make_textured_frame(640, 480)
    # v1 và v2 rất gần nhau; v_amb nằm chính giữa hai vector này!
    v1 = np.array([0.85, 0.52, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.82, 0.57, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_amb = np.array([0.836, 0.548, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    mode = {"k": "1"}

    def _vec(b):
        cx = 0.5 * (b[0] + b[2])
        if mode["k"] == "both":
            return v1 if cx < 320 else v2
        return v_amb

    mb = AppearanceMemoryBank(
        feature_extractor=_StubFeatureExtractor(_vec),
        similarity_thresh=0.60,
        dormant_grace_sec=0.10,
        border_exit_no_prox_sec=0.5,
        tentative_min_clean=3,
        tentative_max_frames=4,
        ambiguity_margin=0.08,
    )
    dt = 0.1

    # Cả #1 (trái) và #2 (phải) cùng hiện diện độc lập rồi đồng loạt rời khung qua 2 mép
    mode["k"] = "both"
    for f in range(1, 5):
        mb.process_frame(
            frame,
            f,
            [
                {"raw_id": 1, "bbox": (120, 100, 240, 440), "conf": 0.9},
                {"raw_id": 2, "bbox": (390, 100, 510, 440), "conf": 0.9},
            ],
            dt=dt,
        )
    mb.process_frame(
        frame,
        5,
        [
            {"raw_id": 1, "bbox": (4, 100, 120, 440), "conf": 0.9},
            {"raw_id": 2, "bbox": (515, 100, 636, 440), "conf": 0.9},
        ],
        dt=dt,
    )
    for f in range(6, 18):
        mb.process_frame(frame, f, [], dt=dt)

    assert 1 in mb.lost_tracks and 2 in mb.lost_tracks

    # Ứng viên mơ hồ bước vào 5 frame sạch -> không được cướp #1 hay #2!
    mode["k"] = "amb"
    saw_amb = False
    last_id = None
    for f in range(25, 31):
        out = mb.process_frame(frame, f, [{"raw_id": 88, "bbox": (260, 100, 380, 440), "conf": 0.9}], dt=dt)
        last_id = out[0]["track_id"]
        if any(e["type"] == "REID_AMBIGUOUS" for e in mb.last_frame_events):
            saw_amb = True

    assert saw_amb is True
    assert last_id not in (1, 2)
    assert 1 in mb.lost_tracks and 2 in mb.lost_tracks


def test_tentative_promotion_clears_hold_ghost_and_dormant_boundary_recovery():
    """
    Kiểm chứng 2 điểm tinh chỉnh từ bài test live `234308`:
    1. Khi track tạm `#2` hợp nhất về `#1` (`last_promoted_ids = [(2, 1)]`), BBoxStabilizer phải
       giải phóng ngay `#2` qua `retired_ids` để không để lại bóng `#2 [HOLD]` bên cạnh `#1`.
    2. Khi người `#1` vừa vào `dormant_tracks` (<= 0.35s) mà có `raw_id` mới bước vào sát mép,
       hệ thống vẫn kích hoạt `TENTATIVE_WAIT` và phục hồi đúng `#1` sau khi `#1` lên `lost_tracks`.
    """
    from src.models.stabilizer import BBoxStabilizer

    frame = _make_textured_frame(640, 480)
    vA = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    mb = AppearanceMemoryBank(
        feature_extractor=_StubFeatureExtractor(lambda b: vA),
        similarity_thresh=0.60,
        dormant_grace_sec=0.35,
        tentative_min_clean=3,
    )
    stab = BBoxStabilizer(fps=10.0, max_hold_sec=0.50)
    dt = 0.1

    # #1 đứng sạch giữa phòng 4 frame rồi bước ra mép phải
    for f in range(1, 5):
        out = mb.process_frame(frame, f, [{"raw_id": 1, "bbox": (260, 100, 400, 450), "conf": 0.9}], dt=dt)
        stab.update(f, [{"track_id": out[0]["track_id"], "bbox": out[0]["bbox"], "conf": 0.9}], dt=dt, frame_shape=(480, 640))
    mb.process_frame(frame, 5, [{"raw_id": 1, "bbox": (510, 100, 636, 450), "conf": 0.85}], dt=dt)

    # Frame 6: #1 vừa mất dấu 1 frame -> đang nằm ở `dormant_tracks`, CHƯA sang `lost_tracks`!
    mb.process_frame(frame, 6, [], dt=dt)
    assert 1 in mb.dormant_tracks and 1 not in mb.lost_tracks

    # Frame 7: raw_id mới (#20) xuất hiện sát mép trái (cắt viền) đúng lúc #1 đang dormant -> PHẢI vào TENTATIVE_WAIT với ID tạm âm (không tăng next_canonical_id)!
    out7 = mb.process_frame(frame, 7, [{"raw_id": 20, "bbox": (4, 100, 120, 450), "conf": 0.85}], dt=dt)
    prov_id = out7[0]["track_id"]
    assert prov_id < 0
    assert mb.next_canonical_id == 2
    assert any(e["type"] == "TENTATIVE_WAIT" for e in mb.last_frame_events)
    stab.update(7, [{"track_id": prov_id, "bbox": out7[0]["bbox"], "conf": 0.85}], dt=dt, frame_shape=(480, 640))

    # Frame 8..12: bước hẳn vào giữa phòng (đủ 3f sạch + quá 0.35s để #1 sang lost_tracks) -> chốt về #1 và báo promoted_ids!
    promoted = []
    last_stab = []
    for f, x1 in ((8, 80), (9, 120), (10, 160), (11, 200), (12, 240)):
        out = mb.process_frame(frame, f, [{"raw_id": 20, "bbox": (x1, 100, x1 + 140, 450), "conf": 0.9}], dt=dt)
        retired = [old_id for old_id, _ in mb.last_promoted_ids]
        if mb.last_promoted_ids:
            promoted.extend(mb.last_promoted_ids)
        last_stab = stab.update(
            f,
            [{"track_id": out[0]["track_id"], "bbox": out[0]["bbox"], "conf": 0.9}],
            dt=dt,
            frame_shape=(480, 640),
            retired_ids=retired,
        )

    assert (prov_id, 1) in promoted, f"Phải hợp nhất track tạm {prov_id} về #1 sau khi #1 chuyển từ dormant sang lost: {promoted}"
    assert mb.next_canonical_id == 2, f"Track tạm không được làm rò next_canonical_id: {mb.next_canonical_id}"
    stab_ids = [d["track_id"] for d in last_stab]
    assert stab_ids == [1], f"Bóng [HOLD] của #2 phải biến mất hoàn toàn sau khi hợp nhất về #1: {stab_ids}"

