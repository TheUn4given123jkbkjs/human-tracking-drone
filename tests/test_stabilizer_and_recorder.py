"""
Kiểm thử miền Bộ Ổn định BBox (`BBoxStabilizer`, `GlobalMotionEstimator`), Wall-Clock H.264 & Async HD JPEG:
  1. `test_g3_autocrop_and_bbox_stabilizer_60fps_spike_gating`
  2. `test_wp25_to_wp27_unique_cid_hold_suppression_and_async_jpeg`
  3. `test_nested_box_handler_protects_real_people_and_locked_target`
"""

import os
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.models.geometry import compute_iomin, xyxy_to_cxcywh
from src.models.reid.memory_bank import AppearanceMemoryBank
from src.models.stabilizer import BBoxStabilizer, GlobalMotionEstimator
from src.models.stream import G3WindowStreamReceiver, H264VideoWriter
from src.models.telemetry import BBoxTelemetryStore
from src.views.mjpeg_encoder import AsyncJpegEncoder as _AsyncJpegEncoder


def test_g3_autocrop_and_bbox_stabilizer_60fps_spike_gating():
    """Kiểm chứng WP08-WP12: G3 Auto-Crop 7.5%/11%, Time-Based Hold, Pan Compensation & Wall-Clock H.264."""
    bgra_hd = np.zeros((900, 1474, 4), dtype=np.uint8)

    class _FakeHD:
        def __init__(self, hwnd):
            self.latest = (time.monotonic(), bgra_hd)

        def ended(self):
            return False

        def close(self):
            pass

    rx = G3WindowStreamReceiver(
        source="g3",
        window_finder=lambda: 999,
        minimized_checker=lambda _: False,
        open_checker=lambda _: True,
        capture_factory=_FakeHD,
    )
    assert rx.fps == 60.0 and rx.min_interval_sec == 0.015
    assert rx.open() is True
    assert rx.width == 1474 and rx.height == 733
    rx.release()

    stab = BBoxStabilizer(fps=60.0, max_hold_frames=60, hold_drift_frames=3)
    for f in range(1, 6):
        out = stab.update(
            f, [{"track_id": 16, "bbox": (372.0 + f * 2, 557.0, 547.0 + f * 2, 732.0), "conf": 0.9}],
            frame_shape=(733, 1474),
        )
        assert len(out) == 1 and out[0]["flagged_spike"] is False

    hold_boxes = []
    for f in range(6, 16):
        out = stab.update(f, [], frame_shape=(733, 1474))
        assert len(out) == 1 and out[0]["is_forward_fill"] is True
        hold_boxes.append(out[0]["bbox"])
    assert hold_boxes[3] == hold_boxes[4] == hold_boxes[-1]

    out_sp = stab.update(
        16, [{"track_id": 16, "bbox": (400.0, 447.0, 525.0, 572.0), "conf": 0.8}],
        frame_shape=(733, 1474),
    )
    assert len(out_sp) == 1 and out_sp[0]["flagged_spike"] is True

    dt_real = 1.0 / 26.3
    stab_t = BBoxStabilizer(fps=26.3, max_hold_sec=0.25, locked_hold_sec=0.50, hold_drift_frames=2)
    stab_t.update(
        1,
        [
            {"track_id": 10, "bbox": (200.0, 200.0, 300.0, 400.0), "conf": 0.9},
            {"track_id": 20, "bbox": (700.0, 200.0, 800.0, 400.0), "conf": 0.9},
        ],
        dt=dt_real, frame_shape=(733, 1474), locked_id=20,
    )
    bg_held, lk_held = 0, 0
    for f in range(2, 25):
        out_t = stab_t.update(f, [], dt=dt_real, frame_shape=(733, 1474), locked_id=20)
        ids = {o["track_id"] for o in out_t}
        if 10 in ids:
            bg_held += 1
        if 20 in ids:
            lk_held += 1
    assert 6 <= bg_held <= 7 and 13 <= lk_held <= 14

    gme = GlobalMotionEstimator()
    rng = np.random.default_rng(7)
    f1 = cv2.GaussianBlur(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8), (7, 7), 2.0)
    M = np.float32([[1, 0, 24], [0, 1, 8]])
    f2 = cv2.warpAffine(f1, M, (640, 360), borderMode=cv2.BORDER_REFLECT)
    gme.estimate(f1)
    dx_est, dy_est, resp = gme.estimate(f2)
    assert resp > 0.3 and abs(dx_est - 24.0) < 3.0 and abs(dy_est - 8.0) < 3.0

    stab_p = BBoxStabilizer(fps=26.3, max_hold_sec=0.25, locked_hold_sec=0.50)
    stab_p.update(1, [{"track_id": 5, "bbox": (500.0, 300.0, 600.0, 460.0), "conf": 0.9}], dt=dt_real, frame_shape=(733, 1474))
    out_pan = stab_p.update(2, [], dt=dt_real, frame_shape=(733, 1474), camera_shift=(15.0, 0.0))
    assert len(out_pan) == 1 and xyxy_to_cxcywh(out_pan[0]["bbox"])[0] > 560.0
    out_whip = stab_p.update(3, [], dt=dt_real, frame_shape=(733, 1474), camera_shift=(60.0, 0.0))
    assert len(out_whip) == 0

    tmp_mp4 = ROOT / "local" / "tmp_test_true_fps.mp4"
    if tmp_mp4.exists():
        tmp_mp4.unlink()
    try:
        w = H264VideoWriter(str(tmp_mp4), fps=60.0, width=320, height=180, crf=20, use_wall_clock=True)
        dummy = np.zeros((180, 320, 3), dtype=np.uint8)
        t_sim = 100.0
        for _ in range(52):
            w.write(dummy, timestamp_sec=t_sim)
            t_sim += 1.0 / 26.0
        w.release()
        cap = cv2.VideoCapture(str(tmp_mp4))
        read_fps = cap.get(cv2.CAP_PROP_FPS)
        read_cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert read_cnt == 52 and abs(read_fps - 26.0) < 1.5
    finally:
        if tmp_mp4.exists():
            tmp_mp4.unlink()


def test_wp25_to_wp27_unique_cid_hold_suppression_and_async_jpeg():
    """Kiểm chứng WP25-WP27: Chặn trùng canonical_id/frame, Edge EMA_LOCKED, hủy ghost HOLD & Async HD JPEG."""
    frame = np.full((540, 960, 3), 210, dtype=np.uint8)
    frame[100:400, 150:250] = (40, 120, 200)
    frame[110:410, 205:305] = (200, 60, 40)
    bank = AppearanceMemoryBank(max_lost_sec=10.0)
    out1 = bank.process_frame(frame, 1, [{"raw_id": 10, "bbox": (150, 100, 250, 400), "conf": 0.9}], dt=0.04)
    assert [r["track_id"] for r in out1] == [1]

    bank.id_remap_table[11] = 1
    out2 = bank.process_frame(
        frame, 2,
        [
            {"raw_id": 10, "bbox": (152, 100, 252, 400), "conf": 0.9},
            {"raw_id": 11, "bbox": (205, 110, 305, 410), "conf": 0.85},
        ],
        dt=0.04,
    )
    assert len(out2) == 2
    cids = [r["track_id"] for r in out2]
    assert len(set(cids)) == 2 and cids[0] == 1

    bank2 = AppearanceMemoryBank(max_lost_sec=10.0)
    bank2.process_frame(
        frame, 1,
        [{"raw_id": 1, "bbox": (100, 100, 200, 400), "conf": 0.9}, {"raw_id": 2, "bbox": (600, 100, 700, 400), "conf": 0.9}],
        dt=0.04,
    )
    ema_ev_count = 0
    for fi in range(2, 7):
        bank2.process_frame(
            frame, fi,
            [{"raw_id": 1, "bbox": (150, 100, 250, 400), "conf": 0.9}, {"raw_id": 2, "bbox": (180, 100, 280, 400), "conf": 0.9}],
            dt=0.04,
        )
        assert bank2.ema_locked_this_frame == 2
        ema_ev_count += sum(1 for e in bank2.last_frame_events if e.get("type") == "EMA_LOCKED")
    assert ema_ev_count == 2 and bank2.total_ema_locked_frames == 10

    bank2.process_frame(
        frame, 7,
        [{"raw_id": 1, "bbox": (100, 100, 200, 400), "conf": 0.9}, {"raw_id": 2, "bbox": (600, 100, 700, 400), "conf": 0.9}],
        dt=0.04,
    )
    bank2.process_frame(
        frame, 8,
        [{"raw_id": 1, "bbox": (150, 100, 250, 400), "conf": 0.9}, {"raw_id": 2, "bbox": (180, 100, 280, 400), "conf": 0.9}],
        dt=0.04,
    )
    assert sum(1 for e in bank2.last_frame_events if e.get("type") == "EMA_LOCKED") == 2

    assert abs(compute_iomin((500, 200, 600, 400), (505, 205, 595, 310)) - 1.0) < 1e-6
    dt_real = 1.0 / 26.3
    stab = BBoxStabilizer(fps=26.3, max_hold_sec=0.25, occluded_hold_sec=0.45, locked_hold_sec=0.50)
    stab.update(
        1,
        [
            {"track_id": 20, "bbox": (500.0, 200.0, 600.0, 400.0), "conf": 0.9},
            {"track_id": 21, "bbox": (100.0, 200.0, 200.0, 400.0), "conf": 0.9},
            {"track_id": 22, "bbox": (750.0, 200.0, 850.0, 400.0), "conf": 0.9},
        ],
        dt=dt_real, frame_shape=(540, 960), locked_id=22,
    )
    out_sup = stab.update(
        2,
        [
            {"track_id": 50, "bbox": (510.0, 200.0, 610.0, 400.0), "conf": 0.9},
            {"track_id": 51, "bbox": (105.0, 205.0, 195.0, 310.0), "conf": 0.9},
            {"track_id": 52, "bbox": (760.0, 200.0, 860.0, 400.0), "conf": 0.9},
        ],
        dt=dt_real, frame_shape=(540, 960), locked_id=22,
    )
    sup_ids = {o["track_id"] for o in out_sup}
    assert 20 not in sup_ids and 21 not in sup_ids and 22 in sup_ids

    got_evt = threading.Event()
    captured = {}

    def _on_pub(state, jpeg, updates):
        captured["state"] = state
        captured["jpeg"] = jpeg
        captured["updates"] = updates
        got_evt.set()

    enc = _AsyncJpegEncoder(_on_pub, max_dim=1280, quality=82)
    try:
        hd_frame = np.full((732, 1474, 3), 90, dtype=np.uint8)
        cv2.rectangle(hd_frame, (100, 100), (400, 500), (0, 215, 255), 3)
        enc.submit(hd_frame, "live", {"tag": "hd_test"})
        assert got_evt.wait(timeout=3.0)
        jb = captured["jpeg"]
        assert jb.startswith(b"\xff\xd8") and len(jb) > 1000
        dec = cv2.imdecode(np.frombuffer(jb, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert dec is not None and dec.shape[1] == 1280 and dec.shape[0] == 636
        assert captured["state"] == "live" and captured["updates"]["tag"] == "hd_test"
    finally:
        enc.close()
    assert not enc._thread.is_alive()

    store = BBoxTelemetryStore()
    store.start_session("wp27_rev", model="yolo26n_merged", source_type="g3")
    for idx in range(1, 11):
        ev_type = "REID_OK" if idx % 2 == 0 else "EMA_LOCKED"
        store.record_frame(idx, [], [], {"state": "live"}, layer4_events=[{"type": ev_type, "cid": idx}])
    snap = store.get_snapshot(limit=50, event_limit=3, event_filter="REID")
    assert [e["cid"] for e in snap["session_events"]] == [6, 8, 10]


def test_nested_box_handler_protects_real_people_and_locked_target():
    """Kiểm chứng bộ xử lý lồng hộp Tầng 5: xóa hộp bán thân/trùng lặp, bảo vệ 2 người thật độc lập & locked_id."""
    stab = BBoxStabilizer(fps=30.0, suppress_nested=True)
    out1 = stab.update(
        1,
        [{"track_id": 1, "bbox": (100.0, 100.0, 280.0, 460.0), "conf": 0.85}, {"track_id": 9, "bbox": (115.0, 110.0, 265.0, 260.0), "conf": 0.65}],
        frame_shape=(720, 1280),
    )
    assert [o["track_id"] for o in out1] == [1]
    assert stab.last_nested_suppressed == 1 and stab.total_nested_suppressed == 1

    out2 = stab.update(
        2,
        [{"track_id": 1, "bbox": (100.0, 100.0, 280.0, 460.0), "conf": 0.80}, {"track_id": 12, "bbox": (104.0, 105.0, 276.0, 455.0), "conf": 0.88}],
        frame_shape=(720, 1280),
    )
    assert [o["track_id"] for o in out2] == [1]

    for f in range(3, 9):
        stab.update(
            f,
            [
                {"track_id": 1, "bbox": (100.0, 100.0, 280.0, 460.0), "conf": 0.85},
                {"track_id": 2, "bbox": (500.0 - f * 20, 220.0, 600.0 - f * 20, 455.0), "conf": 0.82},
            ],
            frame_shape=(720, 1280),
        )
    out_real2 = stab.update(
        9,
        [{"track_id": 1, "bbox": (100.0, 100.0, 280.0, 460.0), "conf": 0.85}, {"track_id": 2, "bbox": (140.0, 220.0, 240.0, 455.0), "conf": 0.82}],
        frame_shape=(720, 1280),
    )
    assert {o["track_id"] for o in out_real2} == {1, 2}

    out_bg = stab.update(
        10,
        [{"track_id": 1, "bbox": (323.0, 196.0, 1113.0, 1076.0), "conf": 0.92}, {"track_id": 3, "bbox": (502.0, 378.0, 701.0, 596.0), "conf": 0.74}],
        frame_shape=(1080, 1920),
    )
    assert {o["track_id"] for o in out_bg} == {1, 3}

    out_lk = stab.update(
        11,
        [{"track_id": 1, "bbox": (100.0, 100.0, 280.0, 460.0), "conf": 0.90}, {"track_id": 77, "bbox": (120.0, 120.0, 240.0, 260.0), "conf": 0.60}],
        frame_shape=(720, 1280), locked_id=77,
    )
    assert 77 in {o["track_id"] for o in out_lk}
