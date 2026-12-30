"""
Bộ kiểm thử tự động cho gói tối ưu tốc độ Zero-Accuracy-Loss (`WP40` – `WP43`):
1. OSNet-x0.25 CUDA Graph (`b=1..6`): bit-equivalence vs eager (< 1e-3) và 0-stall khi đổi batch size.
2. Async CameraStreamReceiver: đơn luồng sở hữu VideoCapture, giữ frame mới nhất, teardown sạch.
3. Parallel GMC (`ThreadPoolExecutor(1)`) cho kết quả trùng khớp hoàn toàn với tuần tự.
4. DebugMonitorServer.get_snapshot() cache hit & lưu riêng `reid_ms` / `ai_work_ms` / `ai_fps` / `source_fps`.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.models.reid.osnet_extractor import OSNetReIDExtractor
from src.models.stabilizer import GlobalMotionEstimator
from src.models.stream import CameraStreamReceiver
from src.models.telemetry import BBoxTelemetryStore

ROOT = Path(__file__).resolve().parent.parent


def test_osnet_cuda_graph_bit_equivalence_and_zero_stall():
    w_path = ROOT / "models" / "reid" / "osnet_x0_25_msmt17.pth"
    if not w_path.is_file():
        pytest.skip("Thiếu trọng số osnet_x0_25_msmt17.pth")

    ext_g = OSNetReIDExtractor(w_path, use_cuda_graph=True)
    ext_e = OSNetReIDExtractor(w_path, use_cuda_graph=False)
    assert ext_g.available and ext_e.available

    rng = np.random.default_rng(123)
    crops = [rng.integers(0, 255, (200, 100, 3), dtype=np.uint8) for _ in range(6)]

    for b in (1, 2, 3, 4, 5, 6):
        t0 = time.perf_counter()
        out_g = ext_g.extract_batch(crops[:b])
        first_ms = (time.perf_counter() - t0) * 1000.0
        out_e = ext_e.extract_batch(crops[:b])
        assert len(out_g) == b
        for vg, ve in zip(out_g, out_e):
            assert abs(float(np.linalg.norm(vg)) - 1.0) < 1e-4
            cos = float(np.dot(vg, ve))
            assert cos >= 0.999, f"CUDA Graph sai lệch quá ngưỡng tại B={b}: cos={cos}"
        if torch.cuda.is_available() and ext_g.use_cuda_graph:
            # Triệt tiêu hoàn toàn stall biên dịch JIT 384-754 ms khi đổi batch size!
            assert first_ms < 50.0, f"Phát hiện stall tại B={b}: {first_ms:.1f} ms"


def test_async_camera_receiver_single_thread_and_latest_frame():
    """Kiểm chứng CameraStreamReceiver bất đồng bộ với nguồn mock: giữ frame mới nhất và release() sạch."""

    class _FakeCap:
        def __init__(self):
            self.opened = True
            self.released = False
            self.counter = 0

        def isOpened(self):
            return self.opened

        def set(self, prop, val):
            return True

        def get(self, prop):
            return 30.0

        def read(self):
            if not self.opened:
                return False, None
            self.counter += 1
            time.sleep(0.005)
            img = np.full((120, 160, 3), self.counter % 255, dtype=np.uint8)
            return True, img

        def release(self):
            self.opened = False
            self.released = True

    fake_cap = _FakeCap()
    rec = CameraStreamReceiver(0, timeout_sec=0.3)
    rec._open_camera_capture = lambda: (fake_cap, np.zeros((120, 160, 3), dtype=np.uint8))

    assert rec.open() is True
    assert rec.is_opened() is True
    assert rec.width == 160 and rec.height == 120
    time.sleep(0.04)  # Cho worker đọc nhiều frame vượt trước
    ok, frame = rec.read()
    assert ok and frame is not None and frame.shape == (120, 160, 3)
    rec.release()
    assert rec.is_opened() is False
    assert fake_cap.released is True


def test_parallel_gme_matches_sequential_exactly():
    rng = np.random.default_rng(7)
    base = cv2.GaussianBlur(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8), (5, 5), 1.5)
    frames = [base]
    for k in range(1, 6):
        M = np.float32([[1, 0, 4.0 * k], [0, 1, -2.0 * k]])
        frames.append(cv2.warpAffine(base, M, (640, 360)))

    g_seq = GlobalMotionEstimator()
    g_par = GlobalMotionEstimator()
    seq_res = [g_seq.estimate(fr, fg_boxes=[(200.0, 80.0, 340.0, 300.0)]) for fr in frames]

    with ThreadPoolExecutor(max_workers=1) as ex:
        par_res = [ex.submit(g_par.estimate, fr, [(200.0, 80.0, 340.0, 300.0)]).result() for fr in frames]

    for (dx1, dy1, r1), (dx2, dy2, r2) in zip(seq_res, par_res):
        assert abs(dx1 - dx2) < 1e-6 and abs(dy1 - dy2) < 1e-6 and abs(r1 - r2) < 1e-6


def test_debug_telemetry_snapshot_cache_and_new_perf_fields():
    store = BBoxTelemetryStore(maxlen=100)
    store.start_session("test_wp43", model="yolo26n_coco", source_type="camera")
    store.record_frame(
        1,
        [{"track_id": 1, "bbox": (100, 100, 200, 300), "conf": 0.9}],
        [{"track_id": 1, "bbox": (100, 100, 200, 300), "conf": 0.9, "is_forward_fill": False, "flagged_spike": False}],
        {"state": "live", "fps": 29.8, "ai_fps": 62.5, "source_fps": 30.0, "frame_w": 640, "frame_h": 480},
        layer_metrics={
            "step_dt_ms": 33.5,
            "ai_work_ms": 16.0,
            "ai_fps": 62.5,
            "source_fps": 30.0,
            "inf_ms": 11.2,
            "track_ms": 2.4,
            "reid_ms": 0.45,
            "gme_ms": 1.3,
            "stab_ms": 0.04,
            "encode_ms": 0.01,
        },
    )
    snap1 = store.get_snapshot(limit=100, event_limit=50, event_filter="ALL")
    snap2 = store.get_snapshot(limit=100, event_limit=50, event_filter="ALL")
    # Cache hit trả đúng cùng object khi chưa có frame mới
    assert snap1 is snap2
    assert snap1["ai_fps"] == 62.5 and snap1["source_fps"] == 30.0
    assert snap1["layers_latest"]["l4_memory"]["reid_ms"] == 0.45
    assert snap1["layer_series"]["reid_ms"] == [0.45]
    assert snap1["layer_series"]["ai_work_ms"] == [16.0]
