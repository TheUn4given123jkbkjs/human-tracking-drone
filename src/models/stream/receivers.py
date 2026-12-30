"""
Tầng Model — Thu nhận Luồng Video Đa Nguồn (`BaseStreamReceiver`, `StreamReceiverFactory`,
`CameraStreamReceiver`, `RTSPStreamReceiver`, `FileStreamReceiver`).
Tuân thủ tuyệt đối nguyên tắc đơn luồng sở hữu `cv2.VideoCapture` và hộp thư `_LatestFrameSlot` dùng chung.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import cv2
import numpy as np

_FFMPEG_ENV_LOCK = threading.Lock()


class BaseStreamReceiver(ABC):
    """Interface chung cho mọi nguồn video."""

    def __init__(self, source: Any):
        self.source = source
        self.name: str = str(source)
        self.fps: float = 30.0
        self.width: int = 0
        self.height: int = 0
        self.total_frames: int = 0
        self.is_live: bool = False

    @abstractmethod
    def open(self) -> bool: ...

    @abstractmethod
    def read(self) -> Tuple[bool, Optional[np.ndarray]]: ...

    @abstractmethod
    def is_opened(self) -> bool: ...

    @abstractmethod
    def release(self) -> None: ...


class StreamReceiverFactory:
    """Registry khởi tạo receiver theo cờ `stream_type` hoặc tự nhận diện từ `source`."""

    _REGISTRY: Dict[str, Type[BaseStreamReceiver]] = {}

    @classmethod
    def register(cls, type_name: str):
        def decorator(subclass: Type[BaseStreamReceiver]):
            cls._REGISTRY[type_name.lower()] = subclass
            return subclass

        return decorator

    @classmethod
    def list_registered(cls) -> List[str]:
        return sorted(cls._REGISTRY.keys())

    @classmethod
    def create(cls, source: Any, stream_type: Optional[str] = None, **kwargs) -> BaseStreamReceiver:
        st = (stream_type or "auto").lower()
        if st == "auto":
            src = str(source).strip().lower()
            if src in ("g3", "goggles3", "goggle3", "goggles_3"):
                st = "g3"
            elif src.startswith(("rtsp://", "rtsps://", "udp://", "http://", "https://")):
                st = "rtsp"
            elif src.isdigit():
                st = "camera"
            else:
                st = "file"
        if st not in cls._REGISTRY:
            raise ValueError(f"Loại luồng '{stream_type}' không tồn tại. Hỗ trợ: {', '.join(cls._REGISTRY)}")
        return cls._REGISTRY[st](source, **kwargs)


class _LatestFrameSlot:
    """Hộp thư Condition 1-slot giữ duy nhất frame mới nhất + đo `measured_fps` EMA của cảm biến."""

    def __init__(self):
        self._cond = threading.Condition()
        self._latest: Optional[np.ndarray] = None
        self._seq: int = 0
        self._read_seq: int = 0
        self._prev_ts: float = 0.0
        self.measured_fps: float = 0.0

    def reset(self) -> None:
        with self._cond:
            self._latest = None
            self._seq = 0
            self._read_seq = 0
            self._prev_ts = 0.0
            self.measured_fps = 0.0

    def publish(self, frame: np.ndarray, track_fps: bool = True) -> None:
        now = time.monotonic()
        if track_fps and self._prev_ts > 0.0:
            dt = now - self._prev_ts
            if 0.005 <= dt <= 1.0:
                inst = 1.0 / dt
                self.measured_fps = inst if self.measured_fps == 0.0 else (0.88 * self.measured_fps + 0.12 * inst)
        self._prev_ts = now
        with self._cond:
            self._latest = frame
            self._seq += 1
            self._cond.notify_all()

    def wait_next(self, is_running: Callable[[], bool], timeout_sec: float) -> Tuple[bool, Optional[np.ndarray]]:
        with self._cond:
            if not is_running() and self._seq <= self._read_seq:
                return False, None
            if self._seq == self._read_seq:
                self._cond.wait(timeout=timeout_sec)
            if self._latest is None or self._seq == self._read_seq:
                return False, None
            self._read_seq = self._seq
            return True, self._latest

    def wake_and_clear(self, clear_frame: bool = False) -> None:
        with self._cond:
            if clear_frame:
                self._latest = None
            self._cond.notify_all()


@StreamReceiverFactory.register("camera")
class CameraStreamReceiver(BaseStreamReceiver):
    """Webcam laptop / USB UVC camera chạy luồng nền bất đồng bộ (đơn luồng sở hữu `cv2.VideoCapture`)."""

    def __init__(
        self,
        source: Any = 0,
        timeout_sec: float = 0.5,
        prefer_mjpg: bool = True,
        target_fps: float = 30.0,
        **kwargs,
    ):
        super().__init__(source)
        self.device_index = int(source)
        self.name = f"camera_{self.device_index}"
        self.is_live = True
        self.timeout_sec = max(0.05, float(timeout_sec))
        self.prefer_mjpg = bool(prefer_mjpg)
        self.target_fps = float(target_fps)
        self.cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._open_done = threading.Event()
        self._open_ok = False
        self._slot = _LatestFrameSlot()

    @property
    def measured_fps(self) -> float:
        return self._slot.measured_fps

    def _open_camera_capture(self) -> Tuple[Optional[cv2.VideoCapture], Optional[np.ndarray]]:
        for use_dshow in (True, False):
            cap = cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW) if use_dshow else cv2.VideoCapture(self.device_index)
            if not cap.isOpened():
                cap.release()
                continue
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if self.prefer_mjpg:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                if self.target_fps > 0:
                    cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            except Exception:
                pass
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap, frame
            cap.release()
            if self.prefer_mjpg:
                cap2 = cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW) if use_dshow else cv2.VideoCapture(self.device_index)
                if cap2.isOpened():
                    try:
                        cap2.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    ok2, frame2 = cap2.read()
                    if ok2 and frame2 is not None:
                        return cap2, frame2
                cap2.release()
        return None, None

    def _worker(self) -> None:
        cap = None
        try:
            cap, first_frame = self._open_camera_capture()
            if cap is None or first_frame is None:
                self._open_ok = False
                self._open_done.set()
                return
            self.cap = cap
            self.height, self.width = first_frame.shape[:2]
            reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self.fps = reported_fps if reported_fps >= 5.0 else self.target_fps
            self._slot.publish(first_frame, track_fps=False)
            self._open_ok = True
            self._open_done.set()

            consecutive_fails = 0
            while self._running:
                ok, frame = cap.read()
                if not self._running:
                    break
                if not ok or frame is None:
                    consecutive_fails += 1
                    if consecutive_fails >= 30:
                        break
                    time.sleep(0.005)
                    continue
                consecutive_fails = 0
                self._slot.publish(frame, track_fps=True)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            self.cap = None
            self._running = False
            self._open_done.set()
            self._slot.wake_and_clear(clear_frame=False)

    def open(self) -> bool:
        self.release()
        self._open_done.clear()
        self._open_ok = False
        self._slot.reset()
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True, name="CameraCaptureWorker")
        self._thread.start()
        self._open_done.wait(timeout=4.0)
        if not self._open_ok:
            print(f"[!] [CameraReceiver] Không mở được camera #{self.device_index}.")
            self.release()
            return False
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        return self._slot.wait_next(lambda: self._running, self.timeout_sec)

    def is_opened(self) -> bool:
        return self._running and (self._thread is not None and self._thread.is_alive())

    def release(self) -> None:
        self._running = False
        self._slot.wake_and_clear(clear_frame=False)
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive() and threading.current_thread() is not t:
            t.join(timeout=2.5)
        self._slot.wake_and_clear(clear_frame=True)


@StreamReceiverFactory.register("rtsp")
class RTSPStreamReceiver(BaseStreamReceiver):
    """Luồng video Wi-Fi từ drone (RTSP/UDP/HTTP) với Auto-Reconnect & đơn luồng sở hữu `cv2.VideoCapture`."""

    def __init__(self, source: str, transport: str = "tcp", timeout_sec: float = 0.4, **kwargs):
        super().__init__(source)
        self.url = str(source)
        self.name = "live_" + re.sub(r"[^A-Za-z0-9]+", "_", self.url).strip("_")
        self.transport = transport.lower()
        self.timeout_sec = max(0.05, float(timeout_sec))
        self.is_live = True
        self.cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._open_done = threading.Event()
        self._open_ok = False
        self.is_connected = False
        self._slot = _LatestFrameSlot()

    @property
    def measured_fps(self) -> float:
        return self._slot.measured_fps

    def _open_capture(self, transport_override: Optional[str] = None) -> Optional[cv2.VideoCapture]:
        proto = (transport_override or self.transport).lower()
        with _FFMPEG_ENV_LOCK:
            old_opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
            try:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    f"rtsp_transport;{proto}|fflags;nobuffer|flags;low_delay|max_delay;100000|timeout;3000000"
                )
                cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            finally:
                if old_opts is not None:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = old_opts
                else:
                    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        return None

    def _open_initial_in_worker(self) -> Tuple[Optional[cv2.VideoCapture], Optional[np.ndarray]]:
        cap = self._open_capture(self.transport)
        ok, frame = cap.read() if cap is not None else (False, None)
        if not ok and self.url.lower().startswith("rtsp") and self.transport == "tcp":
            if cap is not None:
                cap.release()
            self.transport = "udp"
            cap = self._open_capture("udp")
            ok, frame = cap.read() if cap is not None else (False, None)
        if not ok or frame is None:
            if cap is not None:
                cap.release()
            return None, None
        return cap, frame

    def _reconnect(self) -> bool:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        if not self._running:
            return False
        new_cap = self._open_capture()
        if new_cap is None:
            return False
        if not self._running:
            new_cap.release()
            return False
        ok, frame = new_cap.read()
        if ok and frame is not None and self._running:
            self.cap = new_cap
            self.is_connected = True
            self._slot.publish(frame, track_fps=False)
            print(f"[✓] [RTSPReceiver] Đã tự động kết nối lại thành công tới: {self.url}")
            return True
        new_cap.release()
        return False

    def _worker(self) -> None:
        try:
            cap, first_frame = self._open_initial_in_worker()
            if cap is None or first_frame is None:
                self._open_ok = False
                self._open_done.set()
                return
            self.cap = cap
            self.height, self.width = first_frame.shape[:2]
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self.fps = raw_fps if 5.0 <= raw_fps <= 60.0 else 30.0
            self.is_connected = True
            self._slot.publish(first_frame, track_fps=False)
            self._open_ok = True
            self._open_done.set()

            consecutive_fails = 0
            while self._running:
                if self.cap is None:
                    self.is_connected = False
                    for _ in range(10):
                        if not self._running:
                            return
                        time.sleep(0.1)
                    self._reconnect()
                    continue
                ok, frame = self.cap.read()
                if not self._running:
                    break
                if not ok or frame is None:
                    consecutive_fails += 1
                    if consecutive_fails >= 25:
                        self.is_connected = False
                        self._reconnect()
                        consecutive_fails = 0
                    else:
                        time.sleep(0.01)
                    continue
                consecutive_fails = 0
                self.is_connected = True
                self._slot.publish(frame, track_fps=True)
        finally:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
            self.is_connected = False
            self._open_done.set()
            self._slot.wake_and_clear(clear_frame=False)

    def open(self) -> bool:
        self.release()
        self._open_done.clear()
        self._open_ok = False
        self._slot.reset()
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True, name="RTSPCaptureWorker")
        self._thread.start()
        self._open_done.wait(timeout=8.0)
        if not self._open_ok:
            print(f"[!] [RTSPReceiver] Không nhận được frame khởi tạo từ: {self.url}")
            self.release()
            return False
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._running:
            return False, None
        return self._slot.wait_next(lambda: self._running, self.timeout_sec)

    def is_opened(self) -> bool:
        return self._running

    def release(self) -> None:
        self._running = False
        self.is_connected = False
        self._slot.wake_and_clear(clear_frame=False)
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive() and threading.current_thread() is not t:
            t.join(timeout=4.0)
        self._slot.wake_and_clear(clear_frame=True)


@StreamReceiverFactory.register("file")
class FileStreamReceiver(BaseStreamReceiver):
    """Tệp video cục bộ (.mp4, .avi, .mkv)."""

    def __init__(self, source: str, **kwargs):
        super().__init__(source)
        self.path = Path(source)
        self.name = self.path.stem
        self.cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        if not self.path.exists():
            print(f"[!] [FileReceiver] Không tìm thấy video: {self.path}")
            return False
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            return False
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        return (False, None) if self.cap is None else self.cap.read()

    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
