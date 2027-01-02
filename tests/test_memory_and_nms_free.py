"""
Kiểm thử miền Memory Bank (Lưu nhớ 10s/30s, Multi-Prototype K=10, Scale-Aware Gate) & YOLO26 Native NMS-Free (`nms_calls=0`):
  1. `test_memory_time_based_part_reid_and_occlusion_hold`
  2. `test_multi_prototype_bank_and_anti_pingpong`
  3. `test_wp32_wp33_nms_free_end2end_memory_integrity_and_botsort_gmc`
"""

import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torchvision

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.models.detector import UAVDetector
from src.models.reid.memory_bank import AppearanceMemoryBank
from src.models.reid.prototype_gallery import TrackMemory
from src.models.stabilizer import BBoxStabilizer, GlobalMotionEstimator
from src.models.tracker import UAVTracker


def test_memory_time_based_part_reid_and_occlusion_hold():
    """Kiểm chứng WP13-WP15: Lưu nhớ 10s/30s theo FPS thực, Part-Based Top-2 Re-ID, khóa EMA & Occlusion Hold."""
    frame = np.full((540, 960, 3), 220, dtype=np.uint8)
    frame[100:205, 150:250] = (40, 70, 120)
    frame[205:310, 150:250] = (200, 50, 20)
    frame[310:400, 150:250] = (30, 210, 220)
    frame[100:400, 550:650] = (60, 20, 200)

    bank = AppearanceMemoryBank(max_lost_sec=10.0, locked_lost_sec=30.0, lock_focus_mode="full_crowd")
    out1 = bank.process_frame(
        frame, 1,
        [{"raw_id": 1, "bbox": (150, 100, 250, 400), "conf": 0.9}, {"raw_id": 2, "bbox": (550, 100, 650, 400), "conf": 0.9}],
        dt=1.0 / 60.0,
    )
    assert [r["track_id"] for r in out1] == [1, 2]
    bank.lock_target(2)
    feat_a_clean = bank.active_tracks[1].mean_feature.copy()

    frame_cross = frame.copy()
    frame_cross[100:400, 150:250] = (15, 15, 15)
    bank.process_frame(
        frame_cross, 2,
        [{"raw_id": 1, "bbox": (150, 100, 250, 400), "conf": 0.85}, {"raw_id": 2, "bbox": (175, 100, 275, 400), "conf": 0.85}],
        dt=1.0 / 60.0,
    )
    assert np.allclose(bank.active_tracks[1].mean_feature, feat_a_clean, atol=1e-6)

    for k in range(3, 303):
        bank.process_frame(frame, k, [], dt=1.0 / 60.0)
    assert 1 in bank.lost_tracks and 2 in bank.lost_tracks

    frame_head_occ = frame.copy()
    frame_head_occ[100:215, 150:250] = (10, 10, 10)
    out_reid = bank.process_frame(
        frame_head_occ, 303, [{"raw_id": 99, "bbox": (158, 100, 258, 400), "conf": 0.65}], dt=1.0 / 60.0
    )
    assert len(out_reid) == 1 and out_reid[0]["track_id"] == 1 and out_reid[0]["reacquired"] is True

    for step in range(165):
        bank.process_frame(frame, 304 + step, [], dt=1.0 / 15.0)
    assert 1 not in bank.lost_tracks and 2 in bank.lost_tracks

    dt_real = 1.0 / 26.3
    stab = BBoxStabilizer(fps=26.3, max_hold_sec=0.25, occluded_hold_sec=0.45, locked_hold_sec=0.50)
    stab.update(
        1,
        [
            {"track_id": 10, "bbox": (100.0, 200.0, 200.0, 400.0), "conf": 0.9},
            {"track_id": 20, "bbox": (500.0, 200.0, 600.0, 400.0), "conf": 0.9},
            {"track_id": 30, "bbox": (555.0, 200.0, 655.0, 400.0), "conf": 0.9},
        ],
        dt=dt_real, frame_shape=(540, 960),
    )
    empty_held, occ_held = 0, 0
    for f in range(2, 22):
        out_h = stab.update(f, [{"track_id": 30, "bbox": (555.0, 200.0, 655.0, 400.0), "conf": 0.9}], dt=dt_real, frame_shape=(540, 960))
        ids = {o["track_id"] for o in out_h}
        if 10 in ids:
            empty_held += 1
        if 20 in ids:
            occ_held += 1
    assert 6 <= empty_held <= 7 and 11 <= occ_held <= 12


def test_multi_prototype_bank_and_anti_pingpong():
    """Kiểm chứng WP22-WP23: Add-Merge-Evict (K + anchor_frame), 4 chốt chống trôi/cướp ID & Scale-Aware Gate."""
    def _unit(seed):
        v = np.zeros(864, dtype=np.float32)
        v[seed] = 1.0
        return v

    def _mix(a, b, alpha):
        v = (1.0 - alpha) * a + alpha * b
        return v / np.linalg.norm(v)

    v_front = _unit(0)
    v_front_dup = _mix(v_front, _unit(1), 0.15)
    v_side = _mix(v_front, _unit(2), 0.55)
    v_back = _mix(v_front, _unit(3), 0.58)
    v_crouch = _mix(v_side, _unit(4), 0.45)
    v_outlier = _unit(50)

    tr = TrackMemory(track_id=9, initial_feature=v_front, initial_bbox=(100, 100, 200, 300), frame_idx=1, max_history=3)
    assert len(tr.prototypes) == 1 and tr.prototypes[0].anchor_frame_idx == 1

    for f in range(2, 7):
        tr.update(v_front_dup, (100, 100, 200, 300), frame_idx=f)
    assert len(tr.prototypes) == 1 and tr.prototypes[0].count == 6 and tr.prototypes[0].anchor_frame_idx == 1

    ev1 = tr.update(v_side, (100, 100, 200, 300), frame_idx=10)
    assert len(tr.prototypes) == 1 and ev1 is None
    ev2 = tr.update(v_side, (100, 100, 200, 300), frame_idx=11)
    assert len(tr.prototypes) == 2 and ev2["type"] == "PROTO_ADD" and tr.prototypes[1].anchor_frame_idx == 11

    tr.update(v_back, (100, 100, 200, 300), frame_idx=20)
    ev3 = tr.update(v_back, (100, 100, 200, 300), frame_idx=21)
    assert len(tr.prototypes) == 3 and ev3["type"] == "PROTO_ADD" and tr.prototypes[2].anchor_frame_idx == 21

    ev_out = tr.update(v_outlier, (100, 100, 200, 300), frame_idx=25)
    assert ev_out["type"] == "PROTO_REJECT" and len(tr.prototypes) == 3

    ev_im = tr.update(v_crouch, (100, 100, 200, 300), frame_idx=28, other_active_max_sim=0.90)
    assert ev_im["type"] == "PROTO_REJECT" and len(tr.prototypes) == 3

    tr.update(v_crouch, (100, 100, 200, 300), frame_idx=30)
    ev4 = tr.update(v_crouch, (100, 100, 200, 300), frame_idx=31)
    assert ev4["type"] == "PROTO_MERGE" and len(tr.prototypes) == 3
    anchors = [p.anchor_frame_idx for p in tr.prototypes]
    assert 1 in anchors and 31 in anchors

    frame = np.full((540, 1200, 3), 210, dtype=np.uint8)
    for x0 in (150, 570):
        frame[150:250, x0 : x0 + 80] = (30, 30, 30)
        frame[250:320, x0 : x0 + 80] = (230, 230, 230)
    bank = AppearanceMemoryBank(max_lost_sec=10.0, new_track_init_frames=1)
    bank.process_frame(frame, 1, [{"raw_id": 1, "bbox": (150, 150, 230, 320), "conf": 0.9}], dt=0.05)
    for fi in range(2, 22):
        bank.process_frame(frame, fi, [], dt=0.05)
    out_far = bank.process_frame(frame, 22, [{"raw_id": 9, "bbox": (570, 150, 650, 320), "conf": 0.9}], dt=0.05)
    assert out_far[0]["track_id"] == 2 and out_far[0]["reacquired"] is False

    out_near = bank.process_frame(frame, 23, [{"raw_id": 10, "bbox": (165, 150, 245, 320), "conf": 0.9}], dt=0.05)
    assert out_near[0]["track_id"] == 1 and out_near[0]["reacquired"] is True
    assert out_near[0].get("matched_proto_frame") == 1


def test_wp32_wp33_nms_free_end2end_memory_integrity_and_botsort_gmc():
    """Kiểm chứng Pha 2 (WP32-WP33): YOLO26 Native NMS-Free thật (nms_calls=0), không dual-dict, reset sạch & GMC kháng foreground."""
    cap_real = cv2.VideoCapture(str(ROOT / "data" / "gettyimages-2281108543-640_adpp.mp4"))
    ok_r, dummy_img = cap_real.read()
    cap_real.release()
    assert ok_r and dummy_img is not None
    orig_nms = torchvision.ops.nms
    nms_calls = []

    def _spy_nms(*a, **kw):
        nms_calls.append(len(a[0]))
        return orig_nms(*a, **kw)

    try:
        det_e2e = UAVDetector(model_path="yolo26n_merged", use_fp16=True, end2end=True)
        _ = det_e2e.predict(dummy_img)
        torchvision.ops.nms = _spy_nms
        nms_calls.clear()
        r_e2e = det_e2e.predict(dummy_img)
        assert len(r_e2e.boxes) > 0 and len(nms_calls) == 0
        assert getattr(det_e2e.model.predictor.model, "end2end", False) is True
        tr_e2e = UAVTracker(detector=det_e2e, tracker_type="bytetrack", use_memory=True)
        _ = tr_e2e.track(dummy_img, frame_idx=1, dt=0.04)
        assert len(nms_calls) == 0

        pred = getattr(det_e2e.model, "predictor", None)
        assert pred is not None and hasattr(pred, "trackers") and len(pred.trackers) >= 1
        tr_e2e.reset()
        assert not hasattr(pred, "trackers")
        _ = tr_e2e.track(dummy_img, frame_idx=1, dt=0.04)
        assert hasattr(pred, "trackers") and len(pred.trackers) >= 1

        torchvision.ops.nms = orig_nms
        det_nms = UAVDetector(model_path="yolo26n_merged", use_fp16=True, end2end=False)
        _ = det_nms.predict(dummy_img)
        torchvision.ops.nms = _spy_nms
        nms_calls.clear()
        r_nms = det_nms.predict(dummy_img)
        assert len(r_nms.boxes) > 0 and len(nms_calls) >= 1
        assert getattr(det_nms.model.predictor.model, "end2end", True) is False
    finally:
        torchvision.ops.nms = orig_nms

    f_blue = np.full((360, 640, 3), 210, dtype=np.uint8)
    f_blue[80:280, 120:220] = (220, 40, 20)
    f_red = np.full((360, 640, 3), 210, dtype=np.uint8)
    f_red[80:280, 120:220] = (20, 30, 230)

    bank = AppearanceMemoryBank(max_lost_sec=10.0, similarity_thresh=0.95, partial_sim_thresh=0.95, new_track_init_frames=1)
    o1 = bank.process_frame(f_blue, 1, [{"raw_id": 7, "bbox": (120, 80, 220, 280), "conf": 0.9}], dt=0.04)
    assert o1[0]["track_id"] == 1
    bank.process_frame(f_blue, 2, [], dt=0.5)
    bank.process_frame(f_blue, 3, [], dt=0.5)
    assert 1 in bank.lost_tracks and 1 not in bank.active_tracks
    o3 = bank.process_frame(f_red, 4, [{"raw_id": 7, "bbox": (120, 80, 220, 280), "conf": 0.9}], dt=0.04)
    assert o3[0]["track_id"] == 2
    assert set(bank.active_tracks.keys()).isdisjoint(set(bank.lost_tracks.keys()))
    assert bank.get_summary()["unique_canonical_ids"] == 2

    rng = np.random.default_rng(42)
    bg = cv2.GaussianBlur(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8), (5, 5), 1.5)
    fg_patch = cv2.GaussianBlur(rng.integers(0, 255, (260, 240, 3), dtype=np.uint8), (5, 5), 1.0)
    f1, f2 = bg.copy(), bg.copy()
    f1[50:310, 180:420] = fg_patch
    f2[50:310, 225:465] = fg_patch
    gme = GlobalMotionEstimator()
    gme.estimate(f1)
    dx_fg, dy_fg, q_fg = gme.estimate(f2, fg_boxes=[(180.0, 50.0, 420.0, 310.0)])
    assert abs(dx_fg) < 2.0 and abs(dy_fg) < 2.0 and q_fg > 0.5
