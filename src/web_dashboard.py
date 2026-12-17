"""
Backend Web GCS Dashboard Hợp Nhất (Unified Ground Control Station Server).

Tích hợp trực tiếp lõi AI của dự án (YOLO26 Native NMS-Free + ByteTrack/BoT-SORT
+ Appearance Memory Bank + OCM + Frame Hold/Auto-Reconnect) cùng:
- Đa nguồn Video Downlink: DJI Goggles 3 ('g3'), Webcam ('camera'), Wi-Fi RTSP ('rtsp'), Video File ('file').
- Luồng hiển thị Web MJPEG real-time (/api/stream, ~25-30 FPS) kèm fallback (/api/frame).
- Kênh Tín hiệu C2 2 chiều độc lập (src/drone_link.py): UDP JSON (ESP32/Pi) & Local Mock Drone.
- Tương tác Click-to-Lock trực tiếp trên khung video (/api/target/click -> LockTargetCommand -> ACK).
"""

import argparse
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import queue
import subprocess
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler, build_opener

_DIRECT_OPENER = build_opener(ProxyHandler({}))

import cv2
import numpy as np

from src.bbox_stabilizer import BBoxStabilizer, GlobalMotionEstimator
from src.config import (
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_TRACKER,
    DEFAULT_REID_ARCH,
    REID_WEIGHTS_REGISTRY,
)
from src.detector import UAVDetector
from src.drone_link import (
    BaseDroneLink,
    DroneLinkFactory,
    connect_wifi_ssid,
    discover_udp_drones,
    scan_wifi_networks,
)
from src.pipeline import H264VideoWriter
from src.stream_receiver import BaseStreamReceiver, StreamReceiverFactory
from src.target_protocol import DroneFlightState
from src.tracker import UAVTracker
from src.visualizer import TrackingVisualizer

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
DATA_DIR = ROOT / "data"
RUNTIME_DIR = ROOT / "runtime"

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "Ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


class _AsyncVideoRecorder:
    """Bọc H264VideoWriter trên luồng nền không đồng bộ để không chặn vòng lặp AI và đồng bộ FPS thực."""

    def __init__(
        self,
        path: str,
        fps: float,
        width: int,
        height: int,
        crf: int = 18,
        max_queue: int = 32,
        use_wall_clock: bool = False,
    ):
        self._writer = H264VideoWriter(
            path, fps=fps, width=width, height=height, crf=crf, use_wall_clock=use_wall_clock
        )
        self._q: "queue.Queue[Optional[Tuple[np.ndarray, Optional[float]]]]" = queue.Queue(
            maxsize=max(4, int(max_queue))
        )
        self._closed = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        # Nguyên tắc đơn luồng sở hữu PyAV: chỉ gọi write() và release() bên trong luồng này
        try:
            while not self._stop.is_set() or not self._q.empty():
                try:
                    item = self._q.get(timeout=0.2)
                except queue.Empty:
                    continue
                if item is None:
                    break
                frame, ts = item
                try:
                    self._writer.write(frame, timestamp_sec=ts)
                except Exception:
                    logging.exception("Async H264 write error")
        finally:
            try:
                self._writer.release()
            except Exception:
                logging.exception("Async H264 release error")

    def write(self, frame: np.ndarray, timestamp_sec: Optional[float] = None, copy: bool = False):
        if self._closed:
            return
        payload = (frame.copy() if copy else frame, timestamp_sec)
        try:
            self._q.put_nowait(payload)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(payload)
            except queue.Full:
                pass

    def queue_size(self) -> int:
        return self._q.qsize()

    def release(self):
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(None)
            except queue.Full:
                pass
        self._thread.join(timeout=8.0)


class _AsyncJpegEncoder:
    """Nén MJPEG chuẩn HD (1280px, quality=82) trên luồng nền riêng (slot 1 phần tử mới nhất).
    Giải phóng vòng lặp AI chính khỏi nút thắt nén JPEG (~5.9ms -> ~0.05ms) mà vẫn giữ độ nét triển lãm."""

    def __init__(
        self,
        publish_fn: Any,
        max_dim: int = 1280,
        quality: int = 82,
    ):
        self._publish_fn = publish_fn
        self.max_dim = int(max_dim)
        self.quality = int(quality)
        self._cond = threading.Condition()
        self._pending: Optional[Tuple[np.ndarray, str, Dict[str, Any]]] = None
        self._closed = False
        self.last_encode_ms: float = 0.0
        self.dropped_frames: int = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def encode_frame(frame: np.ndarray, max_dim: int = 1280, quality: int = 82) -> bytes:
        h, w = frame.shape[:2]
        scale = min(1.0, max_dim / float(max(w, h)))
        if scale < 1.0:
            frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LINEAR)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else b""

    def submit(self, frame: np.ndarray, state: str = "live", updates: Optional[Dict[str, Any]] = None):
        with self._cond:
            if self._closed:
                return
            if self._pending is not None:
                self.dropped_frames += 1
            self._pending = (frame, state, updates or {})
            self._cond.notify()

    def _loop(self):
        while True:
            with self._cond:
                while self._pending is None and not self._closed:
                    self._cond.wait(timeout=0.5)
                if self._closed and self._pending is None:
                    break
                item = self._pending
                self._pending = None
            if item is None:
                continue
            frame, state, updates = item
            try:
                t0 = time.perf_counter()
                jpeg = self.encode_frame(frame, max_dim=self.max_dim, quality=self.quality)
                self.last_encode_ms = (time.perf_counter() - t0) * 1000.0
                if not self._closed:
                    self._publish_fn(state, jpeg, updates)
            except Exception:
                logging.exception("Async JPEG encode error")

    def close(self):
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._pending = None
            self._cond.notify_all()
        self._thread.join(timeout=2.0)


class GCSPipelineWorker:
    """
    Điều phối luồng xử lý AI thời gian thực + Kênh C2 cho Web GCS Dashboard.
    Giữ nguyên Memory Bank & Frame Hold khi mất khung hình tạm thời.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._drone_lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._stop_event = threading.Event()
        self._run_gen: int = 0
        self._thread: Optional[threading.Thread] = None
        self._active_stream_clients: int = 0

        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0
        self._last_detections: List[Dict[str, Any]] = []
        self._frame_size: Tuple[int, int] = (0, 0)  # (width, height)

        self._tracker: Optional[UAVTracker] = None
        self._drone_link: Optional[BaseDroneLink] = None
        self._telemetry_sink: Any = None

        self._config: Dict[str, Any] = {
            "source_type": "g3",
            "source": "g3",
            "model": DEFAULT_MODEL,
            "tracker": DEFAULT_TRACKER,
            "use_memory": True,
            "reid_arch": DEFAULT_REID_ARCH,
            "record": False,
        }
        self._status: Dict[str, Any] = {
            "state": "idle",
            "people": 0,
            "fps": 0.0,
            "inf_ms": 0.0,
            "post_ms": 0.0,
            "reid_count": 0,
            "model": DEFAULT_MODEL,
            "backend": "",
            "source_type": "g3",
            "source": "g3",
            "frame_w": 0,
            "frame_h": 0,
            "locked_id": None,
            "fsm_state": DroneFlightState.SEARCH_ALL_IDS.value,
            "center_offset": None,
            "recording": False,
            "record_path": None,
            "message": "",
        }

    def attach_telemetry_sink(self, sink: Any):
        """Gắn module Debug Dashboard bên ngoài (src/debug_dashboard.py) để nhận dữ liệu khung hình."""
        with self._lock:
            self._telemetry_sink = sink

    # --- Quản lý Video & AI Pipeline ---

    def start_camera(self, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._lifecycle_lock:
            self._stop_camera_locked()
            with self._lock:
                merged = dict(self._config)
                if cfg:
                    for k in ("source_type", "source", "model", "tracker", "use_memory", "reid_arch", "record"):
                        if k in cfg and cfg[k] is not None:
                            merged[k] = cfg[k]
                st = str(merged.get("source_type", "g3")).strip().lower()
                src = str(merged.get("source", "")).strip()
                if st == "g3":
                    src = "g3"
                elif st == "camera" and not src:
                    src = "0"
                elif st == "file" and not src:
                    vids = list_sample_videos()
                    src = vids[0] if vids else "data/gettyimages-2281108543-640_adpp.mp4"
                merged["source_type"] = st
                merged["source"] = src
                self._config = merged

                run_stop = threading.Event()
                self._stop_event = run_stop
                self._run_gen += 1
                run_gen = self._run_gen
                self._latest_jpeg = None
                self._last_detections = []
                self._status.update({
                    "state": "starting",
                    "people": 0,
                    "fps": 0.0,
                    "inf_ms": 0.0,
                    "post_ms": 0.0,
                    "reid_count": 0,
                    "model": merged["model"],
                    "source_type": st,
                    "source": src,
                    "recording": bool(merged.get("record", False)),
                    "record_path": None,
                    "message": "",
                })
                self._thread = threading.Thread(
                    target=self._run_loop, args=(dict(merged), run_stop, run_gen), daemon=True
                )
                self._thread.start()
                return dict(self._status)

    def stop_camera(self):
        with self._lifecycle_lock:
            self._stop_camera_locked()

    def _stop_camera_locked(self):
        with self._lock:
            ev = self._stop_event
            t = self._thread
        ev.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if t is not None and t.is_alive():
            t.join(timeout=4.0)
        with self._lock:
            self._thread = None
            self._tracker = None
            self._last_detections = []
            link = self._drone_link
            self._status.update({
                "state": "idle",
                "people": 0,
                "fps": 0.0,
                "recording": False,
                "message": "",
            })
        if link is not None:
            try:
                link.attach_memory_bank(None)
            except Exception:
                pass
        with self._frame_cond:
            self._latest_jpeg = None
            self._frame_cond.notify_all()

    def mjpeg_enter(self):
        with self._lock:
            self._active_stream_clients += 1

    def mjpeg_exit(self):
        with self._lock:
            self._active_stream_clients = max(0, self._active_stream_clients - 1)

    def is_live_or_busy(self) -> bool:
        with self._lock:
            st = self._status.get("state", "idle")
            rec = bool(self._status.get("recording", False))
            clients = self._active_stream_clients
        return rec or clients > 0 or st in ("starting", "live", "hold", "minimized", "waiting")

    def _publish_frame(
        self,
        state: str,
        jpeg_bytes: Optional[bytes],
        updates: Dict[str, Any],
        run_gen: Optional[int] = None,
        stop_event: Optional[threading.Event] = None,
    ):
        ev = stop_event if stop_event is not None else self._stop_event
        if ev.is_set() or (run_gen is not None and run_gen != self._run_gen):
            return
        if updates or self._status.get("state") != state:
            with self._lock:
                if ev.is_set() or (run_gen is not None and run_gen != self._run_gen):
                    return
                self._status["state"] = state
                if updates:
                    self._status.update(updates)
        if jpeg_bytes is not None:
            with self._frame_cond:
                self._latest_jpeg = jpeg_bytes
                self._frame_seq += 1
                self._frame_cond.notify_all()

    @staticmethod
    def _encode_jpeg(frame: np.ndarray, max_dim: int = 1280, quality: int = 82) -> bytes:
        return _AsyncJpegEncoder.encode_frame(frame, max_dim=max_dim, quality=quality)

    def _draw_hold_banner(self, frame: np.ndarray, reason: str, elapsed_s: float) -> np.ndarray:
        overlay = (frame.astype(np.float32) * 0.65).astype(np.uint8)
        h, w = overlay.shape[:2]
        banner_h = 46
        cv2.rectangle(overlay, (0, h // 2 - banner_h // 2), (w, h // 2 + banner_h // 2), (18, 22, 160), -1)
        msg = f"[!] {reason} - FRAME HOLD ({elapsed_s:.1f}s)"
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.putText(
            overlay, msg, (max(12, (w - tw) // 2), h // 2 + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA
        )
        return overlay

    def _run_loop(self, cfg: Dict[str, Any], stop_event: threading.Event, run_gen: int):
        receiver: Optional[BaseStreamReceiver] = None
        writer: Optional[_AsyncVideoRecorder] = None
        jpeg_encoder: Optional[_AsyncJpegEncoder] = None
        gme_executor: Optional[ThreadPoolExecutor] = None

        def _pub(state: str, jpeg_bytes: Optional[bytes], updates: Dict[str, Any]):
            self._publish_frame(state, jpeg_bytes, updates, run_gen=run_gen, stop_event=stop_event)

        try:
            # Giới hạn OpenCV threadpool về 2 luồng chống tranh core WDDM với YOLO (WP42)
            try:
                cv2.setNumThreads(2)
            except Exception:
                pass
            gme_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="GMEWorker")
            st = cfg["source_type"]
            src = cfg["source"]
            if st == "file" and not Path(src).is_absolute():
                src = str((ROOT / src).resolve())

            receiver = StreamReceiverFactory.create(src, stream_type=st)
            if not receiver.open():
                err_state = getattr(receiver, "status", "error")
                if err_state in ("missing", "minimized", "dependencies", "closed"):
                    _pub(err_state, None, {"message": f"Nguồn {st}: {err_state}"})
                else:
                    _pub("error", None, {"message": f"Không mở được nguồn {st}: {src}"})
                return

            if stop_event.is_set():
                return

            detector = UAVDetector(model_path=cfg["model"], use_fp16=True)
            tracker = UAVTracker(
                detector=detector,
                tracker_type=cfg.get("tracker", DEFAULT_TRACKER),
                use_memory=bool(cfg.get("use_memory", True)),
                reid_backend=str(cfg.get("reid_backend", "hybrid")),
                reid_arch=cfg.get("reid_arch", DEFAULT_REID_ARCH),
            )
            visualizer = TrackingVisualizer(show_trail=False)
            motion_est = GlobalMotionEstimator()
            stabilizer = BBoxStabilizer(
                fps=receiver.fps or 30.0,
                min_cutoff=1.2,
                beta=0.012,
                max_hold_sec=0.25,
                occluded_hold_sec=0.45,
                locked_hold_sec=0.50,
                hold_drift_frames=2,
            )

            with self._lock:
                if stop_event.is_set() or run_gen != self._run_gen:
                    return
                self._tracker = tracker
                if self._drone_link is not None:
                    self._drone_link.attach_memory_bank(tracker.memory_bank)

            record_path = None
            ts_tag = time.strftime("%Y%m%d_%H%M%S")
            session_tag = f"{detector.model_name}_{st}_{ts_tag}"
            want_record = bool(cfg.get("record"))
            if want_record:
                videos_dir = ROOT / DEFAULT_OUTPUT_DIR
                videos_dir.mkdir(parents=True, exist_ok=True)
                record_path = str(videos_dir / f"gcs_{session_tag}.mp4")

            with self._lock:
                sink = self._telemetry_sink
            if sink is not None:
                sink.start_session(session_tag, model=detector.model_name, source_type=st, record_path=record_path)

            jpeg_encoder = _AsyncJpegEncoder(_pub, max_dim=1280, quality=82)

            last_valid_frame: Optional[np.ndarray] = None
            prev_fg_boxes: List[Tuple[float, float, float, float]] = []
            lost_start: Optional[float] = None
            prev_frame_ts: Optional[float] = None
            frame_idx = 0
            unique_ids: set = set()
            total_reid = 0
            fps_ema = 0.0
            dt_ema = 0.0
            ai_ms_ema = 0.0
            last_idle_jpeg_ts: float = 0.0
            cached_proto_snap: Optional[Dict[str, Any]] = None
            cached_proto_total: int = 0
            first_frame_sent: bool = False

            while not stop_event.is_set():
                t0 = time.perf_counter()
                ok, frame = receiver.read()

                if not ok or frame is None:
                    if not receiver.is_live:
                        # Video file: tự động quay vòng mượt & reset bộ lọc để không sinh spike/ID giả
                        if hasattr(receiver, "cap") and receiver.cap is not None:
                            receiver.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok2, frame2 = receiver.read()
                            if ok2 and frame2 is not None:
                                frame = frame2
                                motion_est.reset()
                                stabilizer.reset()
                                tracker.reset()
                                visualizer.reset()
                                prev_fg_boxes = []
                                prev_frame_ts = None
                            else:
                                break
                        else:
                            break
                    else:
                        # Luồng live (G3 / RTSP / Camera): Frame Hold bất tử — KHÔNG tự thoát khi G3 tạm đóng/mất!
                        g3_status = getattr(receiver, "status", "waiting")
                        if lost_start is None:
                            lost_start = time.perf_counter()
                        elapsed_lost = time.perf_counter() - lost_start
                        if last_valid_frame is not None:
                            if elapsed_lost < 1.5 and g3_status not in ("minimized", "closed", "missing"):
                                pub_state = "live"
                                hold_img = last_valid_frame
                            else:
                                if g3_status == "minimized":
                                    banner_txt = "G3 MINIMIZED"
                                    pub_state = "minimized"
                                elif g3_status in ("closed", "missing"):
                                    banner_txt = "G3 RECONNECTING..."
                                    pub_state = "hold"
                                else:
                                    banner_txt = "SIGNAL HOLD - RECONNECTING"
                                    pub_state = "hold"
                                hold_img = self._draw_hold_banner(last_valid_frame, banner_txt, elapsed_lost)
                            # Đi qua duy nhất jpeg_encoder để không bao giờ bị frame cũ ghi đè banner Hold
                            jpeg_encoder.submit(hold_img, pub_state, {"message": f"Frame Hold ({elapsed_lost:.1f}s)"})
                        else:
                            pub_state = g3_status if g3_status in ("minimized", "missing", "closed") else "waiting"
                            _pub(pub_state, None, {"message": f"Đang chờ tín hiệu ({elapsed_lost:.1f}s)..."})
                        stop_event.wait(0.06)
                        continue

                # Khởi tạo trễ _AsyncVideoRecorder ở frame hợp lệ đầu tiên để khớp 100% kích thước thật
                if want_record and writer is None and record_path is not None:
                    rec_fps = min(receiver.fps or 30.0, 30.0) if receiver.is_live else min(receiver.fps or 60.0, 60.0)
                    writer = _AsyncVideoRecorder(
                        record_path,
                        fps=rec_fps,
                        width=frame.shape[1],
                        height=frame.shape[0],
                        crf=18,
                        use_wall_clock=bool(receiver.is_live),
                    )

                if lost_start is not None and (time.perf_counter() - lost_start) > 0.5:
                    prev_frame_ts = None
                    motion_est.reset()
                lost_start = None
                frame_ts = time.perf_counter()
                if receiver.is_live and prev_frame_ts is not None:
                    step_dt = max(1.0 / 120.0, min(0.25, frame_ts - prev_frame_ts))
                else:
                    step_dt = 1.0 / max(1.0, receiver.fps or 30.0)
                prev_frame_ts = frame_ts

                frame_idx += 1
                t_ai0 = time.perf_counter()

                # WP42+WP46: Chạy GlobalMotionEstimator song song GPU YOLO trong ThreadPoolExecutor(1)
                # và chia sẻ luôn ma trận affine 2x3 cho BoT-SORT (0 ms chạy trùng Optical Flow)
                def _run_gme(fr_in, fg_in):
                    tg0 = time.perf_counter()
                    dx_g, dy_g, resp_g = motion_est.estimate(fr_in, fg_boxes=fg_in)
                    return dx_g, dy_g, resp_g, (time.perf_counter() - tg0) * 1000.0, motion_est.last_affine_full

                fg_snapshot = list(prev_fg_boxes)
                gme_future = gme_executor.submit(_run_gme, frame, fg_snapshot) if gme_executor is not None else None

                t_trk0 = time.perf_counter()
                res = tracker.track(frame, frame_idx=frame_idx, dt=step_dt, gmc_future=gme_future)
                track_total_ms = (time.perf_counter() - t_trk0) * 1000.0

                if gme_future is not None:
                    cam_dx, cam_dy, cam_resp, gme_ms, _ = gme_future.result()
                else:
                    cam_dx, cam_dy, cam_resp, gme_ms, _ = _run_gme(frame, fg_snapshot)

                speed = getattr(res, "speed", {}) or {}
                inf_ms = float(speed.get("inference", 0.0))
                post_ms = float(speed.get("postprocess", 0.0))
                pre_ms = float(speed.get("preprocess", 0.0))
                mem_track_ms = max(0.0, track_total_ms - inf_ms - post_ms - pre_ms)
                reacq_list = getattr(res, "reacquired_this_frame", []) or []
                reacq_ids = [item["track_id"] for item in reacq_list]
                total_reid += len(reacq_ids)

                # WP42 Zero-Double-Sync: đọc trực tiếp res.memory_processed (đã ở CPU), bỏ lần .cpu() thứ 2
                raw_detections: List[Dict[str, Any]] = []
                mask_by_tid: Dict[int, Any] = {}
                mem_proc = getattr(res, "memory_processed", None)
                if mem_proc:
                    for item in mem_proc:
                        bx = item["bbox"]
                        tid_i = int(item["track_id"])
                        if item.get("mask") is not None:
                            mask_by_tid[tid_i] = item["mask"]
                        raw_detections.append({
                            "track_id": tid_i,
                            "bbox": (float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])),
                            "conf": float(item.get("conf", 0.0)),
                        })
                elif res.boxes is not None and res.boxes.id is not None and len(res.boxes.id) > 0:
                    tids = res.boxes.id.int().cpu().tolist()
                    xyxys = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else [0.0] * len(tids)
                    for tid, xyxy, cf in zip(tids, xyxys, confs):
                        raw_detections.append({
                            "track_id": int(tid),
                            "bbox": tuple(float(v) for v in xyxy),
                            "conf": float(cf),
                        })

                with self._lock:
                    link = self._drone_link
                    locked_id = link.locked_target_id if (link is not None and link.connected) else None

                promoted_pairs = getattr(res, "promoted_track_ids", None) or []
                retired_ids = [int(old_id) for old_id, _ in promoted_pairs]
                t_stb0 = time.perf_counter()
                stabilized = stabilizer.update(
                    frame_idx=frame_idx,
                    detections=raw_detections,
                    dt=step_dt,
                    frame_shape=frame.shape[:2],
                    is_keyframe=True,
                    camera_shift=(cam_dx, cam_dy),
                    locked_id=locked_id,
                    retired_ids=retired_ids,
                )
                stab_ms = (time.perf_counter() - t_stb0) * 1000.0

                detections_meta: List[Dict[str, Any]] = []
                active_ids: List[int] = []
                prev_fg_boxes = []
                locked_bbox = None

                for sd in stabilized:
                    tid = int(sd["track_id"])
                    if locked_id is not None and tid == locked_id and tid in mask_by_tid:
                        sd["mask"] = mask_by_tid[tid]
                    b = tuple(int(round(v)) for v in sd["bbox"])
                    detections_meta.append({"track_id": tid, "bbox": b, "conf": float(sd["conf"])})
                    if not sd.get("is_forward_fill", False):
                        prev_fg_boxes.append(tuple(float(v) for v in sd["bbox"]))
                    active_ids.append(tid)
                    if tid > 0:
                        unique_ids.add(tid)
                    if locked_id is not None and tid == locked_id:
                        locked_bbox = b

                # Cập nhật FSM & vector sai lệch tâm trên kênh Drone C2
                fsm_state = DroneFlightState.SEARCH_ALL_IDS.value
                center_offset = None
                if link is not None and link.connected:
                    fsm_info = link.update_fsm(
                        active_ids, frame_idx, locked_bbox=locked_bbox, frame_shape=frame.shape[:2]
                    )
                    fsm_state = fsm_info["state"]
                    locked_id = fsm_info["locked_target_id"]
                    center_offset = fsm_info["center_offset"]

                # Vẽ trực tiếp lên frame mới đọc (zero-copy: rendered bất biến sau bước draw_hud)
                rendered, _ = visualizer.draw_stabilized_tracks(
                    frame, stabilized, reacquired_ids=reacq_ids, locked_id=locked_id
                )

                # WP43: True Output FPS không thiên lệch Jensen (`1 / dt_ema` từ wall-clock `step_dt`)
                # + tách rõ năng lực AI (`ai_work_ms`, `ai_fps`) và tốc độ cảm biến (`source_fps`)
                dt_ema = step_dt if dt_ema == 0.0 else (0.85 * dt_ema + 0.15 * step_dt)
                fps_ema = 1.0 / max(1e-4, dt_ema)

                rendered = visualizer.draw_hud(
                    rendered,
                    model_name=detector.model_name,
                    tracker_name=tracker.tracker_type,
                    fps=fps_ema,
                    inference_ms=inf_ms,
                    postprocess_ms=post_ms,
                    active_count=len(active_ids),
                    unique_total=len(unique_ids),
                    reacquired_total=total_reid,
                    locked_id=locked_id,
                )

                rendered.flags.writeable = False
                last_valid_frame = rendered
                if writer is not None:
                    writer.write(rendered, timestamp_sec=frame_ts)

                t_enc0 = time.perf_counter()
                now_enc = t_enc0
                # WP43 Lazy JPEG: nén mỗi frame khi có client MJPEG; giữ 4 Hz cho /api/frame khi 0 client
                need_jpeg = (
                    (self._active_stream_clients > 0)
                    or (not first_frame_sent)
                    or ((now_enc - last_idle_jpeg_ts) >= 0.25)
                )
                if need_jpeg:
                    jpeg_encoder.submit(rendered, "live", {})
                    first_frame_sent = True
                    last_idle_jpeg_ts = now_enc
                encode_ms = (time.perf_counter() - t_enc0) * 1000.0

                ai_work_ms = (time.perf_counter() - t_ai0) * 1000.0
                ai_ms_ema = ai_work_ms if ai_ms_ema == 0.0 else (0.85 * ai_ms_ema + 0.15 * ai_work_ms)
                ai_fps = 1000.0 / max(0.5, ai_ms_ema)
                raw_src_fps = float(getattr(receiver, "measured_fps", 0.0) or 0.0)
                source_fps = raw_src_fps if raw_src_fps >= 1.0 else fps_ema

                status_updates = {
                    "people": len(active_ids),
                    "fps": round(fps_ema, 1),
                    "ai_fps": round(ai_fps, 1),
                    "source_fps": round(source_fps, 1),
                    "ai_work_ms": round(ai_work_ms, 2),
                    "inf_ms": round(inf_ms, 2),
                    "post_ms": round(post_ms, 2),
                    "reid_count": total_reid,
                    "model": detector.model_name,
                    "backend": detector.backend_label,
                    "frame_w": frame.shape[1],
                    "frame_h": frame.shape[0],
                    "locked_id": locked_id,
                    "fsm_state": fsm_state,
                    "center_offset": center_offset,
                    "recording": writer is not None,
                    "record_path": record_path,
                    "message": "",
                }
                with self._lock:
                    if not (stop_event.is_set() or run_gen != self._run_gen):
                        self._status["state"] = "live"
                        self._status.update(status_updates)
                    self._last_detections = detections_meta
                    self._frame_size = (frame.shape[1], frame.shape[0])
                    sink = self._telemetry_sink

                # WP43 Stop-Teardown Guard: bỏ qua frame bị đóng băng khi người dùng bấm Stop/đóng app
                if sink is not None and not stop_event.is_set():
                    mb = tracker.memory_bank
                    mem_evs = getattr(res, "memory_events", None)
                    if mb is not None and hasattr(mb, "get_prototype_bank_snapshot"):
                        if (cached_proto_snap is None) or bool(mem_evs) or (frame_idx % 5 == 0):
                            cached_proto_snap = mb.get_prototype_bank_snapshot()
                            cached_proto_total = (
                                sum(v.get("count", 0) for v in cached_proto_snap.values())
                                if isinstance(cached_proto_snap, dict)
                                else 0
                            )
                    proto_snap = cached_proto_snap
                    proto_total = cached_proto_total
                    ema_locked_this = int(getattr(mb, "ema_locked_this_frame", 0)) if mb is not None else 0
                    sink.record_frame(
                        frame_idx,
                        raw_detections,
                        stabilized,
                        {
                            "state": "live",
                            "model": detector.model_name,
                            "source_type": st,
                            "fps": round(fps_ema, 1),
                            "ai_fps": round(ai_fps, 1),
                            "source_fps": round(source_fps, 1),
                            "locked_id": locked_id,
                            "frame_w": frame.shape[1],
                            "frame_h": frame.shape[0],
                            "record_path": record_path,
                        },
                        layer_metrics={
                            "step_dt_ms": step_dt * 1000.0,
                            "ai_work_ms": ai_work_ms,
                            "ai_fps": ai_fps,
                            "source_fps": source_fps,
                            "cam_dx": cam_dx,
                            "cam_dy": cam_dy,
                            "pan_mag": float(np.hypot(cam_dx, cam_dy)),
                            "pan_resp": cam_resp,
                            "gme_ms": gme_ms,
                            "inf_ms": inf_ms,
                            "post_ms": post_ms,
                            "track_ms": mem_track_ms,
                            "reid_ms": float(getattr(mb, "last_reid_ms", 0.0)) if mb is not None else 0.0,
                            "stab_ms": stab_ms,
                            "encode_ms": encode_ms,
                            "mem_active": len(mb.active_tracks) if mb is not None else len(raw_detections),
                            "mem_dormant": len(getattr(mb, "dormant_tracks", {})) if mb is not None else 0,
                            "mem_lost": len(mb.lost_tracks) if mb is not None else 0,
                            "proto_total": proto_total,
                            "ema_locked_this": ema_locked_this,
                            "reid_total": total_reid,
                            "fsm_state": fsm_state,
                            "center_offset": center_offset,
                            "h264_q": writer.queue_size() if writer is not None else 0,
                            "recording": writer is not None,
                        },
                        layer4_events=mem_evs,
                        prototype_bank=proto_snap,
                    )

                # Điều tiết nhẹ tốc độ file mẫu lên tới 60 FPS
                if not receiver.is_live:
                    target_dt = 1.0 / min(receiver.fps or 60.0, 60.0)
                    remain = target_dt - (time.perf_counter() - t0)
                    if remain > 0:
                        stop_event.wait(min(remain, 0.02))

        except ImportError:
            logging.exception("Missing dependency in GCSPipelineWorker")
            _pub("dependencies", None, {"message": "Thiếu thư viện phụ thuộc (windows-capture/ultralytics)."})
        except Exception as e:
            logging.exception("GCSPipelineWorker error")
            _pub("error", None, {"message": str(e)})
        finally:
            # Ưu tiên giải phóng phần cứng thu (Webcam/G3/RTSP) ĐẦU TIÊN để phiên mới không bị xung đột
            if receiver is not None:
                try:
                    receiver.release()
                except Exception:
                    pass
            if gme_executor is not None:
                try:
                    gme_executor.shutdown(wait=True)
                except Exception:
                    pass
            if jpeg_encoder is not None:
                try:
                    jpeg_encoder.close()
                except Exception:
                    pass
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
            with self._lock:
                sink = self._telemetry_sink
                is_current = (run_gen == self._run_gen)
            if sink is not None and is_current:
                sink.on_session_end(auto_export=(writer is not None))

    def get_camera_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def get_latest_frame(self) -> Optional[bytes]:
        with self._frame_cond:
            return self._latest_jpeg

    def wait_next_frame(self, last_seq: int, timeout: float = 1.0) -> Tuple[int, Optional[bytes]]:
        with self._frame_cond:
            self._frame_cond.wait_for(
                lambda: self._frame_seq > last_seq or self._stop_event.is_set(),
                timeout=timeout,
            )
            return self._frame_seq, self._latest_jpeg

    # --- Quản lý Kênh Tín hiệu C2 & Click-to-Lock ---

    def connect_drone(self, mode: str = "mock", host: str = "192.168.4.1", port: int = 14555) -> Dict[str, Any]:
        with self._drone_lock:
            self.disconnect_drone()
            with self._lock:
                mem = self._tracker.memory_bank if self._tracker is not None else None
            link = DroneLinkFactory.create(mode=mode, host=host, port=port, memory_bank=mem)
            res = link.connect()
            with self._lock:
                self._drone_link = link if res.get("connected") else None
                self._status["locked_id"] = None
                self._status["fsm_state"] = link.fsm_state if res.get("connected") else DroneFlightState.SEARCH_ALL_IDS.value
            res["status"] = link.get_status()
            return res

    def disconnect_drone(self) -> Dict[str, Any]:
        with self._lock:
            link = self._drone_link
            self._drone_link = None
            self._status["locked_id"] = None
            self._status["fsm_state"] = DroneFlightState.SEARCH_ALL_IDS.value
            self._status["center_offset"] = None
        if link is not None:
            link.disconnect()
        return self.get_drone_status()

    def ping_drone(self) -> Dict[str, Any]:
        with self._lock:
            link = self._drone_link
        if link is None or not link.connected:
            return {"ok": False, "rtt_ms": None, "message": "Chưa kết nối Drone C2."}
        ok, rtt = link.ping()
        return {"ok": ok, "rtt_ms": rtt, "status": link.get_status()}

    def get_drone_status(self) -> Dict[str, Any]:
        with self._lock:
            link = self._drone_link
        if link is None:
            return {
                "connected": False,
                "link_state": "DISCONNECTED",
                "mode": None,
                "endpoint": "",
                "rtt_ms": None,
                "last_rx_age_sec": None,
                "tx_count": 0,
                "rx_count": 0,
                "fsm_state": DroneFlightState.SEARCH_ALL_IDS.value,
                "locked_target_id": None,
                "center_offset": None,
                "last_action": "MANUAL_PILOT_FLIGHT",
                "last_ack": None,
            }
        return link.get_status()

    def _find_target_at_norm_point(self, norm_x: float, norm_y: float) -> Optional[int]:
        with self._lock:
            w, h = self._frame_size
            dets = list(self._last_detections)
        if w <= 0 or h <= 0 or not dets:
            return None
        px = norm_x * w
        py = norm_y * h

        # Ưu tiên BBox chứa chính xác điểm click (chọn hộp nhỏ nhất nếu lồng nhau; bỏ qua ID tạm < 0)
        containing = []
        for d in dets:
            if int(d["track_id"]) <= 0:
                continue
            x1, y1, x2, y2 = d["bbox"]
            if x1 <= px <= x2 and y1 <= py <= y2:
                area = max(1, (x2 - x1) * (y2 - y1))
                containing.append((area, d["track_id"]))
        if containing:
            containing.sort(key=lambda item: item[0])
            return containing[0][1]

        # Nếu click hơi lệch mép, tìm tâm BBox gần nhất trong bán kính 40px
        best_id = None
        best_dist = 40.0
        for d in dets:
            if int(d["track_id"]) <= 0:
                continue
            x1, y1, x2, y2 = d["bbox"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            dist = float(np.hypot(px - cx, py - cy))
            if dist < best_dist:
                best_dist = dist
                best_id = d["track_id"]
        return best_id

    def lock_target_by_click(
        self, norm_x: Optional[float] = None, norm_y: Optional[float] = None, target_id: Optional[int] = None
    ) -> Dict[str, Any]:
        with self._lock:
            link = self._drone_link
        if link is None or not link.connected:
            return {
                "ok": False,
                "status": "NOT_CONNECTED",
                "message": "Chưa kết nối kênh tín hiệu Drone C2. Hãy bấm 'Kết nối Drone' trước khi khóa mục tiêu.",
            }
        tid = int(target_id) if target_id is not None else self._find_target_at_norm_point(
            float(norm_x or 0.0), float(norm_y or 0.0)
        )
        if tid is None:
            return {
                "ok": False,
                "status": "NO_TARGET_AT_POINT",
                "message": "Không có đối tượng nào tại vị trí vừa click.",
            }
        ack = link.send_lock_target(tid)
        with self._lock:
            if ack.status == "ACK_OK":
                self._status["locked_id"] = ack.locked_target_id
                self._status["fsm_state"] = link.fsm_state
        return {
            "ok": ack.status == "ACK_OK",
            "ack": json.loads(ack.to_json()),
            "drone": link.get_status(),
        }

    def unlock_target(self, reason: str = "USER_UNLOCK") -> Dict[str, Any]:
        with self._lock:
            link = self._drone_link
        if link is None or not link.connected:
            return {"ok": True, "message": "Không có mục tiêu đang khóa.", "drone": self.get_drone_status()}
        ack = link.send_unlock_target(reason=reason)
        with self._lock:
            self._status["locked_id"] = None
            self._status["fsm_state"] = link.fsm_state
            self._status["center_offset"] = None
        return {
            "ok": ack.status == "ACK_OK",
            "ack": json.loads(ack.to_json()),
            "drone": link.get_status(),
        }

    def shutdown(self):
        self.stop_camera()
        self.disconnect_drone()


def list_sample_videos() -> List[str]:
    """Liệt kê tự động các video mẫu trong data/ để chạy thử nhanh ngay trên Web App."""
    if not DATA_DIR.exists():
        return []
    return [f"data/{p.name}" for p in sorted(DATA_DIR.glob("*.mp4"))]


class GCSRequestHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler phục vụ Web UI, REST API và luồng MJPEG real-time."""

    timeout = 5.0

    def _send_security_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Permissions-Policy", "geolocation=(self)")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob: https://tile.openstreetmap.org https://tiles.maps.eox.at; "
            "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )

    def reply(self, code: int, content: bytes = b"", mime: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self._send_security_headers()
        self.end_headers()
        if content:
            self.wfile.write(content)

    def reply_json(self, code: int, payload: Dict[str, Any]):
        self.reply(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _read_json_body(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except (ValueError, TypeError):
            return {}
        if length <= 0 or length > 65536:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _handle_mjpeg_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self._send_security_headers()
        self.end_headers()
        worker: GCSPipelineWorker = self.server.worker
        worker.mjpeg_enter()
        last_seq = -1
        try:
            while not self.server.shutdown_flag.is_set():
                self.server.last_client = time.monotonic()
                seq, jpeg = worker.wait_next_frame(last_seq, timeout=1.0)
                if jpeg is None:
                    cur_state = worker.get_camera_status()["state"]
                    if cur_state in ("idle", "error", "dependencies"):
                        break
                    continue
                if seq == last_seq:
                    continue
                last_seq = seq
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                )
                self.wfile.write(header)
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            worker.mjpeg_exit()

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            self.reply(403)
            return

        path = self.path.split("?", 1)[0]
        worker: GCSPipelineWorker = self.server.worker

        if path == "/api/identity":
            self.reply_json(200, {"app": "drone-dashboard", "version": "1.2-unified"})
        elif path == "/api/pulse":
            self.server.last_client = time.monotonic()
            self.reply(204)
        elif path == "/api/models":
            all_mdls = list(UAVDetector.list_models().keys())
            ui_mdls = [m for m in all_mdls if m != "yolo26n_coco"]
            if DEFAULT_MODEL in ui_mdls:
                ui_mdls.remove(DEFAULT_MODEL)
                ui_mdls.insert(0, DEFAULT_MODEL)
            self.reply_json(
                200,
                {
                    "models": ui_mdls or all_mdls,
                    "default": DEFAULT_MODEL,
                    "reid_arches": list(REID_WEIGHTS_REGISTRY.keys()),
                    "default_reid_arch": DEFAULT_REID_ARCH,
                },
            )
        elif path == "/api/videos":
            self.reply_json(200, {"videos": list_sample_videos()})
        elif path == "/api/camera":
            self.server.last_client = time.monotonic()
            cam_st = worker.get_camera_status()
            cam_st["drone"] = worker.get_drone_status()
            self.reply_json(200, cam_st)
        elif path == "/api/frame":
            self.server.last_client = time.monotonic()
            photo = worker.get_latest_frame()
            self.reply(200, photo, "image/jpeg") if photo else self.reply(204)
        elif path == "/api/stream":
            self._handle_mjpeg_stream()
        elif path == "/api/drone/status":
            qs = parse_qs(urlsplit(self.path).query)
            if "lat" in qs and "lon" in qs:
                try:
                    lat_v, lon_v = float(qs["lat"][0]), float(qs["lon"][0])
                    with worker._lock:
                        if worker._drone_link is not None:
                            worker._drone_link.set_home_anchor(lat_v, lon_v)
                except ValueError:
                    pass
            self.reply_json(200, worker.get_drone_status())
        else:
            files = {
                "/": ("index.html", "text/html"),
                "/index.html": ("index.html", "text/html"),
                "/dashboard.js": ("dashboard.js", "text/javascript"),
                "/geometry.js": ("geometry.js", "text/javascript"),
                "/style.css": ("style.css", "text/css"),
            }
            resource = files.get(path)
            if resource and (WEB_DIR / resource[0]).is_file():
                name, mime = resource
                self.reply(200, (WEB_DIR / name).read_bytes(), f"{mime}; charset=utf-8")
            else:
                self.reply(404)

    def do_POST(self):
        if (
            self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != self.server.url
        ):
            self.reply(403)
            return
        body = self._read_json_body()
        self.server.last_client = time.monotonic()

        path = self.path.split("?", 1)[0]
        worker: GCSPipelineWorker = self.server.worker

        if path == "/api/camera/start":
            status = worker.start_camera(body)
            self.reply_json(200, status)
        elif path == "/api/camera/stop":
            worker.stop_camera()
            self.reply(204)
        elif path == "/api/drone/connect":
            try:
                port_val = int(body.get("port", 14555))
            except (ValueError, TypeError):
                self.reply_json(400, {"error": "invalid_port"})
                return
            res = worker.connect_drone(
                mode=str(body.get("mode", "mock")),
                host=str(body.get("host", "192.168.4.1")),
                port=port_val,
            )
            self.reply_json(200, res)
        elif path == "/api/drone/disconnect":
            res = worker.disconnect_drone()
            self.reply_json(200, res)
        elif path == "/api/drone/ping":
            res = worker.ping_drone()
            self.reply_json(200, res)
        elif path == "/api/drone/scan":
            try:
                port = int(body.get("port", 14555))
                timeout_sec = min(3.0, max(0.3, float(body.get("timeout", 1.2))))
            except (ValueError, TypeError):
                self.reply_json(400, {"error": "invalid_scan_params"})
                return
            include_wifi = bool(body.get("include_wifi", True))
            udp_box: List[List[Dict[str, Any]]] = [[]]
            wifi_box: List[Dict[str, Any]] = [{"supported": False, "current_ssid": "", "networks": [], "message": ""}]

            def _run_udp():
                udp_box[0] = discover_udp_drones(port=port, timeout_sec=timeout_sec)

            def _run_wifi():
                if include_wifi:
                    wifi_box[0] = scan_wifi_networks()

            t1 = threading.Thread(target=_run_udp, daemon=True)
            t2 = threading.Thread(target=_run_wifi, daemon=True)
            t1.start()
            t2.start()
            t1.join(timeout=timeout_sec + 1.5)
            t2.join(timeout=5.0)
            udp_res = udp_box[0]
            wifi_res = wifi_box[0]
            self.reply_json(200, {
                "udp_devices": udp_res,
                "wifi_networks": wifi_res.get("networks", []),
                "current_ssid": wifi_res.get("current_ssid", ""),
                "wifi_supported": wifi_res.get("supported", False),
                "wifi_message": wifi_res.get("message", ""),
            })
        elif path == "/api/drone/wifi/connect":
            res = connect_wifi_ssid(
                ssid=str(body.get("ssid", "")),
                password=body.get("password"),
                auth=body.get("auth"),
            )
            self.reply_json(200, res)
        elif path == "/api/target/click":
            res = worker.lock_target_by_click(
                norm_x=body.get("norm_x"),
                norm_y=body.get("norm_y"),
                target_id=body.get("target_id"),
            )
            self.reply_json(200, res)
        elif path == "/api/target/unlock":
            res = worker.unlock_target(reason=str(body.get("reason", "USER_UNLOCK")))
            self.reply_json(200, res)
        else:
            self.reply(404)

    def log_message(self, _format, *_arguments):
        pass


def open_app_window(url: str):
    """Mở Web GCS chính dưới dạng Desktop App bằng Microsoft Edge --app."""
    for folder in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if folder:
            edge = Path(folder) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if edge.is_file():
                subprocess.Popen([str(edge), f"--app={url}"])
                return
    webbrowser.open(url)


def create_dashboard_server(port: int = 8766) -> ThreadingHTTPServer:
    """Khởi tạo đối tượng ThreadingHTTPServer (hỗ trợ port=0 cho unit test)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), GCSRequestHandler)
    actual_port = server.server_address[1]
    server.host = f"127.0.0.1:{actual_port}"
    server.url = f"http://{server.host}"
    server.worker = GCSPipelineWorker()
    server.last_client = time.monotonic()
    server.shutdown_flag = threading.Event()
    return server


def _close_when_idle(server: ThreadingHTTPServer, idle_timeout_sec: float = 90.0):
    while not server.shutdown_flag.is_set():
        # Tuyệt đối KHÔNG tự tắt server khi AI đang live/hold, đang ghi video hoặc còn luồng MJPEG đang xem
        if server.worker.is_live_or_busy():
            server.last_client = time.monotonic()
        elif (time.monotonic() - server.last_client) >= idle_timeout_sec:
            break
        server.shutdown_flag.wait(10.0)
    if not server.shutdown_flag.is_set():
        server.shutdown_flag.set()
        server.shutdown()


def main():
    cli = argparse.ArgumentParser(description="UAV Human Tracking — Unified Web GCS Dashboard")
    cli.add_argument("--port", type=int, default=8766, help="Cổng HTTP cục bộ (mặc định: 8766)")
    cli.add_argument("--no-browser", action="store_true", help="Không tự mở cửa sổ ứng dụng trình duyệt")
    cli.add_argument("--no-idle-exit", action="store_true", help="Không tự thoát server khi trình duyệt đóng")
    args = cli.parse_args()

    RUNTIME_DIR.mkdir(exist_ok=True)
    (ROOT / DEFAULT_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        handlers=[RotatingFileHandler(RUNTIME_DIR / "dashboard.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")],
        level=logging.WARNING,
    )

    host = f"127.0.0.1:{args.port}"
    url = f"http://{host}"
    try:
        server = create_dashboard_server(args.port)
    except OSError:
        try:
            with _DIRECT_OPENER.open(url + "/api/identity", timeout=1) as response:
                if json.load(response).get("app") != "drone-dashboard":
                    raise RuntimeError(f"Cổng {args.port} đang được ứng dụng khác sử dụng.")
        except (URLError, ValueError) as error:
            raise RuntimeError(f"Cổng {args.port} đang được ứng dụng khác sử dụng.") from error
        if not args.no_browser:
            open_app_window(url)
        return

    if not args.no_browser:
        threading.Timer(0.25, open_app_window, args=(server.url,)).start()
        if not args.no_idle_exit:
            threading.Thread(target=_close_when_idle, args=(server,), daemon=True).start()

    print(f"[*] UAV GCS Dashboard đang chạy tại: {server.url}", flush=True)
    print(f"[*] Thư mục lưu Video:                {ROOT / DEFAULT_OUTPUT_DIR}", flush=True)
    print("    (Nhấn Ctrl+C để dừng server)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown_flag.set()
        server.worker.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
