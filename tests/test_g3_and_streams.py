"""
Kiểm thử miền G3 & Stream/Concurrency:
  1. `test_g3_receiver_mock_lifecycle` (missing, minimized Frame Hold, live BGRA->BGR, closed).
  2. `test_wp29_wp30_concurrency_fragmented_mp4_leak_and_g3_reattach` (Thread-safe MemoryBank,
     Fragmented MP4, OO Matplotlib song song, RAM 8h & G3 Auto-Reattach).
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

from src.debug_dashboard import BBoxTelemetryStore
from src.memory import AppearanceMemoryBank
from src.pipeline import H264VideoWriter
from src.stream_receiver import G3WindowStreamReceiver, StreamReceiverFactory
from src.visualizer import TrackingVisualizer


def test_g3_receiver_mock_lifecycle():
    """Kiểm chứng G3WindowStreamReceiver: missing, minimized (Frame Hold), live BGRA->BGR, closed."""
    assert "g3" in StreamReceiverFactory.list_registered()

    rx_missing = StreamReceiverFactory.create("g3", stream_type="g3", window_finder=lambda: None)
    assert rx_missing.open() is False
    assert rx_missing.status == "missing"

    state = {"open": True, "min": False, "ended": False}
    bgra = np.zeros((180, 320, 4), dtype=np.uint8)
    bgra[:, :, 1] = 200

    class FakeAdapter:
        def __init__(self, hwnd):
            self.hwnd = hwnd
            self.latest = (time.monotonic(), bgra)

        def ended(self):
            return state["ended"]

        def close(self):
            state["ended"] = True

    rx = G3WindowStreamReceiver(
        source="g3",
        window_finder=lambda: 12345,
        minimized_checker=lambda hwnd: state["min"],
        open_checker=lambda hwnd: state["open"],
        capture_factory=FakeAdapter,
    )
    assert rx.open() is True
    assert rx.width == 320 and rx.height == 180 and rx.is_live is True

    rx._adapter.latest = (time.monotonic() + 0.05, bgra)
    ok, frame = rx.read()
    assert ok is True and frame is not None and frame.shape == (180, 320, 3)
    assert rx.status == "live"

    state["min"] = True
    ok, frame = rx.read()
    assert ok is False and frame is None
    assert rx.status == "minimized"
    assert rx.is_opened() is True

    state["min"] = False
    state["ended"] = True
    ok, _ = rx.read()
    assert ok is False and rx.status == "closed"
    rx.release()


def test_wp29_wp30_concurrency_fragmented_mp4_leak_and_g3_reattach():
    """Kiểm chứng Pha 1 (WP29-WP30): Thread-safe MemoryBank, Fragmented MP4, OO Matplotlib, RAM 8h & G3 Auto-Reattach."""
    frame = np.full((360, 640, 3), 180, dtype=np.uint8)
    frame[80:280, 120:220] = (40, 140, 210)
    bank = AppearanceMemoryBank(max_lost_sec=0.2)
    errors = []

    def _ai_writer():
        try:
            for i in range(1, 60):
                dets = [{"raw_id": 1, "bbox": (120, 80, 220, 280), "conf": 0.9}] if i % 3 != 0 else []
                bank.process_frame(frame, i, dets, dt=0.05)
        except Exception as exc:
            errors.append(exc)

    def _http_locker():
        try:
            for _ in range(60):
                bank.lock_target(1)
                _ = bank.get_prototype_bank_snapshot()
                bank.unlock_target()
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_ai_writer)
    t2 = threading.Thread(target=_http_locker)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert not errors, f"Data race trên AppearanceMemoryBank: {errors}"
    for k in range(61, 70):
        bank.process_frame(frame, k, [], dt=0.05)
    assert len(bank.lost_tracks) == 0 and len(bank.id_remap_table) == 0

    tmp_fmp4 = ROOT / "local" / "tmp_test_fmp4.mp4"
    if tmp_fmp4.exists():
        tmp_fmp4.unlink()
    try:
        w = H264VideoWriter(str(tmp_fmp4), fps=30.0, width=320, height=180, crf=20, use_wall_clock=True)
        dummy = np.full((180, 320, 3), 64, dtype=np.uint8)
        ts = 10.0
        for _ in range(30):
            w.write(dummy, timestamp_sec=ts)
            ts += 1.0 / 30.0
        w.release()
        w.write(dummy, timestamp_sec=ts)
        assert tmp_fmp4.is_file() and tmp_fmp4.stat().st_size > 1000
        cap = cv2.VideoCapture(str(tmp_fmp4))
        ok_f, fr = cap.read()
        cap.release()
        assert ok_f and fr is not None and fr.shape[:2] == (180, 320)
    finally:
        if tmp_fmp4.exists():
            tmp_fmp4.unlink()

    store = BBoxTelemetryStore()
    store.start_session("wp31_concurrent", model="yolo26n_merged", source_type="g3")
    for idx in range(1, 20):
        d = [{"track_id": 1, "bbox": (100.0 + idx, 100.0, 180.0 + idx, 260.0), "conf": 0.9}]
        store.record_frame(idx, d, d, {"state": "live", "fps": 30.0}, layer4_events=[{"type": "REID_OK", "cid": idx}])
    exp_results, exp_errs = [], []

    def _do_exp():
        try:
            exp_results.append(store.export(save_png=True))
        except Exception as exc:
            exp_errs.append(exc)

    te1 = threading.Thread(target=_do_exp)
    te2 = threading.Thread(target=_do_exp)
    te1.start()
    te2.start()
    te1.join(timeout=15.0)
    te2.join(timeout=15.0)
    assert not exp_errs and len(exp_results) == 2 and all(r.get("ok") for r in exp_results)
    for r in exp_results:
        for k in ("json_path", "png_path"):
            p = Path(r[k]) if r.get(k) else None
            if p and p.exists():
                p.unlink()

    store_ring = BBoxTelemetryStore()
    store_ring.start_session("wp31_ring", model="yolo26n_merged", source_type="g3")
    for idx in range(1, 10051):
        store_ring._session_events.append({"type": "REID_OK", "seq": idx})
    snap_ring = store_ring.get_snapshot(limit=20, event_limit=2, event_filter="ALL")
    assert snap_ring["session_event_total"] == 10000
    assert [e["seq"] for e in snap_ring["session_events"]] == [10049, 10050]

    vis = TrackingVisualizer(show_trail=False)
    canvas = np.zeros((180, 320, 3), dtype=np.uint8)
    for tid in range(1, 501):
        vis.draw_stabilized_tracks(canvas, [{"track_id": tid, "bbox": (10, 10, 50, 90), "conf": 0.9}])
    assert len(vis.track_history) == 0

    g3_state = {"open": True, "ended": False, "hwnd": 111, "reopens": 0}
    bgra = np.zeros((180, 320, 4), dtype=np.uint8)
    bgra[:, :, 2] = 180

    class _ReattachAdapter:
        def __init__(self, hwnd):
            g3_state["reopens"] += 1
            self.hwnd = hwnd
            self.latest = (time.monotonic(), bgra)

        def ended(self):
            return g3_state["ended"]

        def close(self):
            pass

    rx = G3WindowStreamReceiver(
        source="g3",
        window_finder=lambda: g3_state["hwnd"],
        minimized_checker=lambda _: False,
        open_checker=lambda _: g3_state["open"],
        capture_factory=_ReattachAdapter,
        reattach_interval_sec=0.05,
    )
    assert rx.open() is True
    g3_state["ended"] = True
    ok_closed, _ = rx.read()
    assert ok_closed is False and rx.status == "closed"
    time.sleep(0.06)
    g3_state["ended"] = False
    g3_state["hwnd"] = 222
    ok_re, fr_re = rx.read()
    assert ok_re is True and fr_re is not None and rx.status == "live" and rx.hwnd == 222 and g3_state["reopens"] == 2
    rx.release()
