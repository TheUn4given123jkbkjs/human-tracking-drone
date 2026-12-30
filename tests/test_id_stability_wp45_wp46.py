"""
Bộ kiểm thử tự động cho Pha 1 (H0 — WP45 & WP46):
- WP45.1: Provisional Hidden ID (< 0) cho TENTATIVE_WAIT không rò `next_canonical_id` & không đếm vào `total_tracked_ids`.
- WP45.2: Vá bug tự so sánh `#58 vs #58` trong `_compute_ambiguity_margin` & Co-Existence-Gated Lost-Pool Clone Dedup.
- WP45.3: Bước 2B tra cứu xuyên `dormant_tracks` khi mục tiêu di chuyển xa > 0.55*box_size trong <= 0.35s.
- WP45.4: Chống đói góc nhìn (`< 3` prototypes được phép học thêm góc nhìn sạch thay vì kẹt ở 1 prototype).
"""

import numpy as np

from src.models.reid.features import AppearanceFeatureExtractor
from src.models.reid.memory_bank import AppearanceMemoryBank
from src.models.reid.prototype_gallery import TrackMemory
from src.models.telemetry import BBoxTelemetryStore


class _StubDeepExtractor(AppearanceFeatureExtractor):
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
    rng = np.random.default_rng(7)
    img = rng.integers(45, 205, size=(h, w, 3), dtype=np.uint8)
    img[::8, :, :] = 235
    img[:, ::8, :] = 25
    return img


def test_wp45_provisional_tentative_ids_never_leak_canonical_counter():
    frame = _make_textured_frame(640, 480)
    vA = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    mb = AppearanceMemoryBank(
        feature_extractor=_StubDeepExtractor(lambda b: vA),
        similarity_thresh=0.60,
        dormant_grace_sec=0.20,
        tentative_min_clean=3,
    )
    store = BBoxTelemetryStore(maxlen=100)
    dt = 0.1

    # #1 xuất hiện sạch rồi đi ra mép trái -> vào lost_tracks
    for f in range(1, 5):
        out = mb.process_frame(frame, f, [{"raw_id": 1, "bbox": (240, 100, 360, 440), "conf": 0.9}], dt=dt)
        store.record_frame(f, out, out, {}, {})
    mb.process_frame(frame, 5, [{"raw_id": 1, "bbox": (4, 100, 120, 440), "conf": 0.85}], dt=dt)
    for f in range(6, 10):
        mb.process_frame(frame, f, [], dt=dt)
    assert 1 in mb.lost_tracks and mb.next_canonical_id == 2

    # 3 tracklet cắt viền chồng chéo nhau xuất hiện chớp nhoáng 2 frame rồi biến mất (nhiễu cửa kính)
    for f in (10, 11):
        out = mb.process_frame(
            frame,
            f,
            [
                {"raw_id": 50, "bbox": (3, 100, 90, 440), "conf": 0.6},
                {"raw_id": 51, "bbox": (550, 100, 637, 440), "conf": 0.6},
                {"raw_id": 52, "bbox": (5, 120, 95, 440), "conf": 0.6},
            ],
            dt=dt,
        )
        assert all(d["track_id"] < 0 for d in out), f"Tracklet tạm phải mang ID âm: {out}"
        store.record_frame(f, out, out, {}, {})

    # Biến mất qua dormant_grace_sec
    for f in range(12, 17):
        mb.process_frame(frame, f, [], dt=dt)

    # Không rò bất kỳ canonical ID nào, không vào lost_tracks, và telemetry chỉ đếm 1 ID thật (#1)!
    assert mb.next_canonical_id == 2
    assert set(mb.lost_tracks.keys()) == {1}
    snap = store.get_snapshot(limit=50, event_limit=50)
    assert snap["total_tracked_ids"] == 1


def test_wp45_self_ambiguity_bug_fixed_and_clone_dedup_respects_coexistence():
    # Phần A: Tái hiện đúng bug `#58 vs #58` khi all_scores[0] là 1 track bị phạt không đạt ngưỡng
    passing = [(0.58, 0.58, 58, 100, 40.0, 0.58)]
    all_scores = [
        (0.64, 0.60, 99, 0.70),  # không đạt ngưỡng (0.60 < 0.70 - 0.04 = 0.66)
        (0.58, 0.58, 58, 0.58),  # chính #58!
    ]
    margin, sec_lid, sec_score = AppearanceMemoryBank._compute_ambiguity_margin(passing, all_scores)
    assert sec_lid is None and margin == 1.0 and sec_score == 0.0

    # Phần B: Clone Dedup gộp bản sao chưa từng đồng hiện diện, nhưng CẤM gộp 2 người từng cùng khung!
    v_same = np.array([0.9, 0.435, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_same /= np.linalg.norm(v_same)
    mb = AppearanceMemoryBank(feature_extractor=_StubDeepExtractor(lambda b: v_same))

    tr1 = TrackMemory(1, v_same, (100, 100, 200, 400), frame_idx=1, uses_deep_embedding=True)
    tr2 = TrackMemory(2, v_same, (350, 100, 450, 400), frame_idx=1, uses_deep_embedding=True)
    tr1.coexisted_ids.add(2)
    tr2.coexisted_ids.add(1)  # #1 và #2 là 2 người thật từng đứng cùng 1 frame!

    tr5_clone = TrackMemory(5, v_same, (110, 100, 210, 400), frame_idx=50, uses_deep_embedding=True)
    # #5 CHƯA BAO GIỜ cùng khung với #1 hay #2 -> là bản sao!
    mb.lost_tracks = {1: tr1, 2: tr2, 5: tr5_clone}

    evs = []
    merged = mb._deduplicate_lost_pool(frame_idx=60, frame_events=evs)
    assert merged == 1
    assert 1 in mb.lost_tracks and 2 in mb.lost_tracks and 5 not in mb.lost_tracks
    assert any(e["type"] == "CLONE_MERGED" and e["dropped_id"] == 5 for e in evs)


def test_wp45_step2b_searches_dormant_tracks_beyond_local_radius():
    frame = _make_textured_frame(640, 480)
    vA = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    mb = AppearanceMemoryBank(
        feature_extractor=_StubDeepExtractor(lambda b: vA),
        similarity_thresh=0.60,
        dormant_grace_sec=0.35,
    )
    dt = 0.1

    # #1 đứng bên trái 4 frame rồi mất dấu 1 frame (đang ở dormant_tracks, <= 0.35s)
    for f in range(1, 5):
        out = mb.process_frame(frame, f, [{"raw_id": 1, "bbox": (100, 100, 200, 400), "conf": 0.9}], dt=dt)
        assert out[0]["track_id"] == 1
    mb.process_frame(frame, 5, [], dt=dt)
    assert 1 in mb.dormant_tracks and 1 not in mb.lost_tracks

    # Frame 6: xuất hiện lại với raw_id mới (#77) cách > 0.55*box_size (~180 px, vượt ngưỡng Bước 1.5)
    out6 = mb.process_frame(frame, 6, [{"raw_id": 77, "bbox": (280, 100, 380, 400), "conf": 0.9}], dt=dt)
    assert out6[0]["track_id"] == 1, f"Bước 2B phải phục hồi #1 từ dormant_tracks thay vì đẻ #2: {out6}"
    assert mb.next_canonical_id == 2


def test_wp45_gallery_starvation_relaxed_for_underfilled_tracks():
    # Track #1 mới có 1 prototype (front view), quay sang góc nghiêng (s_max=0.66) trong lúc
    # có người mặc áo giống đứng active bên cạnh (other_active_max_sim=0.65) -> vẫn cho học góc nhìn thứ 2!
    v_front = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_side = np.array([0.66, 0.751, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_side /= np.linalg.norm(v_side)

    tr = TrackMemory(
        track_id=1,
        initial_feature=v_front,
        initial_bbox=(200, 100, 320, 420),
        frame_idx=1,
        uses_deep_embedding=True,
    )
    assert len(tr.prototypes) == 1
    # 2 frame nhất quán góc nhìn nghiêng sạch (q=0.78) dù other_active_max_sim=0.65 (margin=0.01 < 0.05)
    ev1 = tr._update_prototype_bank(v_side, frame_idx=5, slicing_mode="unified", quality_score=0.78, other_active_max_sim=0.65, inter_margin=0.05)
    ev2 = tr._update_prototype_bank(v_side, frame_idx=10, slicing_mode="unified", quality_score=0.78, other_active_max_sim=0.65, inter_margin=0.05)
    assert (ev1 is None or ev1["type"] != "PROTO_REJECT")
    assert ev2 is not None and ev2["type"] == "PROTO_ADD"
    assert len(tr.prototypes) == 2


def test_wp46_target_lock_active_swap_guard_recovers_silent_crossing_swap():
    """
    Mô phỏng lỗi đảo ID thầm lặng khi 2 người đi cắt nhau (giống 093023 f=201):
    - Người A (#1, ĐANG LOCK) và Người B (#2) đi ngang qua nhau.
    - Ở frame 10, tracker đầu vào âm thầm hoán đổi `raw_id=1` sang Người B và `raw_id=2` sang Người A!
    - Target-Lock Active Swap Guard phải phát hiện ngay qua Lock-Anchor Gallery và kéo #1 về đúng Người A.
    """
    frame = _make_textured_frame(640, 480)
    vA = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vB = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    swapped = {"flag": False}

    def _vec(b):
        cx = 0.5 * (b[0] + b[2])
        # Trước frame 10: Người A ở bên trái (cx<320), Người B ở bên phải (cx>=320)
        # Sau khi giao cắt (frame>=10): Người A sang phải (cx>=320), Người B sang trái (cx<320)
        if not swapped["flag"]:
            return vA if cx < 320 else vB
        return vB if cx < 320 else vA

    mb = AppearanceMemoryBank(
        feature_extractor=_StubDeepExtractor(_vec),
        similarity_thresh=0.60,
        dormant_grace_sec=0.35,
    )
    dt = 0.1

    # Frame 1..5: Người A (#1) bên trái, Người B (#2) bên phải
    for f in range(1, 6):
        out = mb.process_frame(
            frame,
            f,
            [
                {"raw_id": 1, "bbox": (120, 100, 240, 420), "conf": 0.92},
                {"raw_id": 2, "bbox": (380, 100, 500, 420), "conf": 0.92},
            ],
            dt=dt,
        )
    assert mb.lock_target(1) is True
    assert len(mb._lock_anchor_protos) >= 1

    # Frame 6..7: Giao cắt chồng lấn ở giữa -> bật cửa sổ hậu-chồng-lấn (`_lock_post_overlap_watch`)
    mb.process_frame(
        frame,
        6,
        [
            {"raw_id": 1, "bbox": (250, 100, 370, 420), "conf": 0.85},
            {"raw_id": 2, "bbox": (270, 100, 390, 420), "conf": 0.85},
        ],
        dt=dt,
    )

    # Frame 8: Tách ra — Người A thật đã sang PHẢI (x=370..490), Người B sang TRÁI (x=140..260),
    # nhưng tracker đầu vào ĐẢO NHẦM raw_id=1 gắn vào Người B (bên trái) và raw_id=2 gắn vào Người A (bên phải)!
    swapped["flag"] = True
    out8 = mb.process_frame(
        frame,
        8,
        [
            {"raw_id": 1, "bbox": (140, 100, 260, 420), "conf": 0.90},  # Người B thật
            {"raw_id": 2, "bbox": (370, 100, 490, 420), "conf": 0.90},  # Người A thật!
        ],
        dt=dt,
    )
    by_raw = {d["raw_id"]: d["track_id"] for d in out8}
    assert by_raw[2] == 1, f"Swap Guard phải kéo khóa #1 về đúng Người A (raw_id=2): {by_raw}"
    assert by_raw[1] == 2, f"raw_id=1 (Người B) phải nhận #2: {by_raw}"
    assert mb.total_lock_swap_recoveries == 1
    assert any(e["type"] == "LOCK_SWAP_RECOVERED" for e in mb.last_frame_events)


def test_wp46_botsort_shared_gmc_and_osnet_encoder_hooks():
    """Kiểm chứng BoT-SORT hợp nhất SharedGMCAdapter + OSNetBoTSORTEncoder, giữ nms_calls == 0."""
    import torchvision.ops
    from src.models.detector import UAVDetector
    from src.models.stabilizer import GlobalMotionEstimator
    from src.models.tracker import UAVTracker

    orig_nms = torchvision.ops.nms
    nms_cnt = {"n": 0}

    def _cnt_nms(*a, **k):
        nms_cnt["n"] += 1
        return orig_nms(*a, **k)

    torchvision.ops.nms = _cnt_nms
    try:
        det = UAVDetector("yolo26n_coco", use_fp16=True, end2end=True)
        trk = UAVTracker(det, tracker_type="botsort", use_memory=True, reid_backend="hybrid")
        gme = GlobalMotionEstimator()
        fr = _make_textured_frame(640, 480)
        # Warmup frame 1 (khởi tạo predictor + hook BoT-SORT)
        gme.estimate(fr)
        trk.track(fr, frame_idx=1, dt=0.033, gmc_matrix=gme.last_affine_full)
        assert trk._botsort_hooked is True
        pred = det.model.predictor
        bt = pred.trackers[0]
        assert bt.gmc.method == "shared_gme"
        # WP74: Mặc định Single-Pass Re-ID (with_reid=False, appearance_thresh=0.75) nhưng giữ sẵn hook encoder
        assert bt.args.with_reid is False and bt.encoder is trk._botsort_encoder
        assert abs(float(bt.args.appearance_thresh) - 0.75) < 1e-6

        nms_cnt["n"] = 0
        for fi in range(2, 6):
            gme.estimate(fr)
            trk.track(fr, frame_idx=fi, dt=0.033, gmc_matrix=gme.last_affine_full)
        assert nms_cnt["n"] == 0, f"BoT-SORT + YOLO26 phải giữ 0 NMS sau warmup, got {nms_cnt['n']}"

        # Kiểm chứng nhánh opt-in botsort_with_reid=True vẫn hoạt động đầy đủ
        trk_opt = UAVTracker(det, tracker_type="botsort", use_memory=True, reid_backend="hybrid", botsort_with_reid=True)
        trk_opt.reset()
        trk_opt.track(fr, frame_idx=1, dt=0.033, gmc_matrix=gme.last_affine_full)
        bt_opt = det.model.predictor.trackers[0]
        assert bt_opt.args.with_reid is True and bt_opt.encoder is trk_opt._botsort_encoder
    finally:
        torchvision.ops.nms = orig_nms

