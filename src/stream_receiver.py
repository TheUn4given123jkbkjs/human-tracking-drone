"""
Module Thu nhận Luồng Video Đa Nguồn (Generic Stream Receiver).

  - CameraStreamReceiver ("camera"): Webcam laptop / USB UVC camera.
  - RTSPStreamReceiver   ("rtsp"):   Luồng Wi-Fi từ drone (rtsp://, udp://, http://),
                                     worker thread chỉ giữ frame mới nhất (chống trôi độ trễ).
  - FileStreamReceiver   ("file"):   Tệp video cục bộ.

Thêm nguồn mới: kế thừa BaseStreamReceiver và gắn @StreamReceiverFactory.register("tên").
Pipeline không cần sửa.
"""

import os
import re
import time
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, Type
import numpy as np
import cv2

_FFMPEG_ENV_LOCK = threading.Lock()
_WIN32_USER32_CACHE: Optional[Tuple[Any, Any, Any]] = None


class BaseStreamReceiver(ABC):
    """Interface chung cho mọi nguồn video."""

    def __init__(self, source: Any):
        self.source = source
        self.name: str = str(source)      # Dùng để đặt tên file kết quả
        self.fps: float = 30.0
        self.width: int = 0
        self.height: int = 0
        self.total_frames: int = 0        # 0 với luồng live
        self.is_live: bool = False

    @abstractmethod
    def open(self) -> bool: ...

    @abstractmethod
    def read(self) -> Tuple[bool, Optional[np.ndarray]]: ...

    @abstractmethod
    def is_opened(self) -> bool: ...

    @abstractmethod
    def release(self): ...


class StreamReceiverFactory:
    """Registry khởi tạo receiver theo cờ stream_type hoặc tự nhận diện từ source."""
    _REGISTRY: Dict[str, Type[BaseStreamReceiver]] = {}

    @classmethod
    def register(cls, type_name: str):
        def decorator(subclass: Type[BaseStreamReceiver]):
            cls._REGISTRY[type_name.lower()] = subclass
            return subclass
        return decorator

    @classmethod
    def list_registered(cls) -> list:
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


@StreamReceiverFactory.register("camera")
class CameraStreamReceiver(BaseStreamReceiver):
    """
    Webcam laptop / USB UVC camera (DirectShow trên Windows) chạy luồng nền bất đồng bộ (WP40).
    - Tuân thủ nghiêm nguyên tắc đơn luồng sở hữu `cv2.VideoCapture` (`open`/`read`/`release` chỉ trong `_worker`).
    - Giữ duy nhất frame mới nhất (Latest-Frame Condition) phá bỏ bẫy Half-Rate VSync Lock trên `_run_loop`.
    - Cấu hình `MJPG` (fallback `YUY2`), `30 FPS`, `BUFFERSIZE=1` và đo `measured_fps` thực tế của cảm biến.
    """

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
        self.measured_fps: float = 0.0
        self.cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._open_done = threading.Event()
        self._open_ok = False
        self._cond = threading.Condition()
        self._latest: Optional[np.ndarray] = None
        self._seq = 0
        self._read_seq = 0

    def _open_camera_capture(self) -> Tuple[Optional[cv2.VideoCapture], Optional[np.ndarray]]:
        """Mở VideoCapture trên duy nhất luồng `_worker`, ưu tiên MJPG/30fps/BUFFERSIZE=1 và fallback an toàn."""
        for use_dshow in (True, False):
            cap = (
                cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)
                if use_dshow
                else cv2.VideoCapture(self.device_index)
            )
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
            # Fallback YUY2 nếu webcam không hỗ trợ MJPG
            cap.release()
            if self.prefer_mjpg:
                cap2 = (
                    cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)
                    if use_dshow
                    else cv2.VideoCapture(self.device_index)
                )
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

    def _worker(self):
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
            prev_ts = time.monotonic()
            with self._cond:
                self._latest = first_frame
                self._seq = 1
                self._cond.notify_all()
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
                now = time.monotonic()
                dt_cam = now - prev_ts
                prev_ts = now
                if 0.005 <= dt_cam <= 1.0:
                    inst = 1.0 / dt_cam
                    self.measured_fps = inst if self.measured_fps == 0.0 else (0.88 * self.measured_fps + 0.12 * inst)
                with self._cond:
                    self._latest = frame
                    self._seq += 1
                    self._cond.notify_all()
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            self.cap = None
            self._running = False
            self._open_done.set()
            with self._cond:
                self._cond.notify_all()

    def open(self) -> bool:
        self.release()
        self._open_done.clear()
        self._open_ok = False
        self._seq = 0
        self._read_seq = 0
        self._latest = None
        self.measured_fps = 0.0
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
        with self._cond:
            if not self._running and self._seq <= self._read_seq:
                return False, None
            if self._seq == self._read_seq:
                self._cond.wait(timeout=self.timeout_sec)
            if self._latest is None or self._seq == self._read_seq:
                return False, None
            self._read_seq = self._seq
            frame = self._latest
        return True, frame

    def is_opened(self) -> bool:
        return self._running and (self._thread is not None and self._thread.is_alive())

    def release(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            if threading.current_thread() is not self._thread:
                self._thread.join(timeout=2.5)
        self._thread = None
        with self._cond:
            self._latest = None



@StreamReceiverFactory.register("rtsp")
class RTSPStreamReceiver(BaseStreamReceiver):
    """
    Luồng video Wi-Fi từ drone (RTSP/UDP/HTTP).
    Worker thread đọc liên tục và chỉ giữ frame mới nhất (chống trôi độ trễ).
    Tích hợp cơ chế Auto-Reconnect tự động khôi phục kết nối khi rớt sóng Wi-Fi/mất gói,
    không ngắt luồng nhận diện của trạm mặt đất GCS.
    """

    def __init__(self, source: str, transport: str = "tcp", timeout_sec: float = 0.4, **kwargs):
        super().__init__(source)
        self.url = str(source)
        self.name = "live_" + re.sub(r"[^A-Za-z0-9]+", "_", self.url).strip("_")
        self.transport = transport.lower()
        self.timeout_sec = timeout_sec
        self.is_live = True
        self.cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._cond = threading.Condition()
        self._latest: Optional[np.ndarray] = None
        self._seq = 0          # Số thứ tự frame worker đã nhận
        self._read_seq = 0     # Số thứ tự frame đã trả cho pipeline
        self.is_connected = False

    def _open_capture(self, transport_override: Optional[str] = None) -> Optional[cv2.VideoCapture]:
        """Tạo đối tượng VideoCapture tối ưu độ trễ thấp FFMPEG (ưu tiên TCP chống vỡ hình UDP)."""
        proto = (transport_override or self.transport).lower()
        with _FFMPEG_ENV_LOCK:
            old_opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
            try:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    f"rtsp_transport;{proto}|fflags;nobuffer|flags;low_delay|max_delay;500000|stimeout;3000000"
                )
                cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            finally:
                if old_opts is not None:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = old_opts
                else:
                    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
        return cap if (cap is not None and cap.isOpened()) else None

    def open(self) -> bool:
        self.cap = self._open_capture(self.transport)
        ok, frame = self.cap.read() if self.cap is not None else (False, None)
        if not ok and self.url.lower().startswith("rtsp") and self.transport == "tcp":
            # Tự động fallback sang UDP nếu server RTSP chỉ hỗ trợ UDP
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.transport = "udp"
            self.cap = self._open_capture("udp")
            ok, frame = self.cap.read() if self.cap is not None else (False, None)
        if not ok:
            print(f"[!] [RTSPReceiver] Không nhận được frame khởi tạo từ: {self.url}")
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            return False
        self.height, self.width = frame.shape[:2]
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._latest, self._seq = frame, 1
        self._running = True
        self.is_connected = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        return True

    def _reconnect(self) -> bool:
        """Thử kết nối lại luồng video khi mất sóng Wi-Fi."""
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        if not self._running:
            return False
        new_cap = self._open_capture()
        if new_cap is not None:
            if not self._running:
                new_cap.release()
                return False
            ok, frame = new_cap.read()
            if ok and frame is not None and self._running:
                self.cap = new_cap
                self.is_connected = True
                with self._cond:
                    self._latest = frame
                    self._seq += 1
                    self._cond.notify_all()
                print(f"[✓] [RTSPReceiver] Đã tự động kết nối lại thành công tới: {self.url}")
                return True
            new_cap.release()
        return False

    def _worker(self):
        consecutive_fails = 0
        try:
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
                if not ok:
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
                with self._cond:
                    self._latest = frame
                    self._seq += 1
                    self._cond.notify()
        finally:
            # Nguyên tắc đơn luồng sở hữu cv2.VideoCapture: chỉ release() trong _worker để tránh segfault C++
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Đọc frame mới nhất. Nếu chưa có frame mới hoặc mất sóng, trả về (False, None)
        nhưng KHÔNG ngắt luồng (để GCS thực hiện Frame Hold & Auto-Reconnect).
        """
        with self._cond:
            has_new = self._cond.wait_for(
                lambda: self._seq > self._read_seq or not self._running, timeout=self.timeout_sec
            )
            if not self._running:
                return False, None
            if not has_new:
                return False, None
            self._read_seq = self._seq
            return True, self._latest

    def is_opened(self) -> bool:
        return self._running

    def release(self):
        self._running = False
        self.is_connected = False
        with self._cond:
            self._cond.notify_all()
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=4.0)
        if (t is None or not t.is_alive()) and self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None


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
        if self.cap is None:
            return False, None
        return self.cap.read()

    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


# =============================================================================
# DJI GOGGLES 3 LIVEVIEW WINDOW CAPTURE RECEIVER (WINDOWS)
# =============================================================================

_G3_TITLES = ("goggle 3 liveview", "goggles 3 liveview")


def _get_win32_user32():
    """Tải và cache hàm Win32 user32 an toàn trên Windows (trả về None trên OS khác)."""
    global _WIN32_USER32_CACHE
    if os.name != "nt":
        return None
    if _WIN32_USER32_CACHE is not None:
        return _WIN32_USER32_CACHE
    import ctypes as ct
    from ctypes import wintypes

    user32 = ct.WinDLL("user32", use_last_error=True)
    enum_proc = ct.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [enum_proc, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ct.c_int]
    user32.GetWindowTextW.restype = ct.c_int
    for fn in (user32.IsWindowVisible, user32.IsWindow, user32.IsIconic):
        fn.argtypes = [wintypes.HWND]
        fn.restype = wintypes.BOOL
    _WIN32_USER32_CACHE = (user32, enum_proc, ct)
    return _WIN32_USER32_CACHE


def is_window_minimized(hwnd: int) -> bool:
    win = _get_win32_user32()
    if win is None or not hwnd:
        return False
    user32, _, _ = win
    return bool(user32.IsIconic(hwnd))


def is_window_open(hwnd: int) -> bool:
    win = _get_win32_user32()
    if win is None or not hwnd:
        return False
    user32, _, _ = win
    return bool(user32.IsWindow(hwnd))


def find_g3_window() -> Optional[int]:
    """Tìm cửa sổ DJI Goggle 3 LiveView đang mở (ưu tiên cửa sổ không thu nhỏ)."""
    win = _get_win32_user32()
    if win is None:
        return None
    user32, enum_proc, ct = win
    matches = []
    title_buf = ct.create_unicode_buffer(256)

    @enum_proc
    def visit(hwnd, _):
        if user32.IsWindowVisible(hwnd) and user32.GetWindowTextW(hwnd, title_buf, len(title_buf)):
            normalized = " ".join(title_buf.value.casefold().split())
            if normalized in _G3_TITLES:
                matches.append(int(hwnd))
        return True

    user32.EnumWindows(visit, 0)
    return min(matches, key=is_window_minimized, default=None)


class _WindowsCaptureAdapter:
    """Adapter bọc thư viện windows-capture (Windows Graphics Capture API, hỗ trợ tới 60 FPS, Condition + crop trước khi copy)."""

    def __init__(
        self,
        hwnd: int,
        min_interval_sec: float = 0.015,
        crop_ui_chrome: bool = False,
        crop_top_ratio: float = 0.075,
        crop_bottom_ratio: float = 0.11,
    ):
        from windows_capture import WindowsCapture

        self.latest: Optional[Tuple[float, np.ndarray]] = None
        self.closed = threading.Event()
        self._cond = threading.Condition()
        self.already_cropped = bool(crop_ui_chrome)
        self._capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False)
        next_frame = 0.0

        @self._capture.event
        def on_frame_arrived(frame, _control):
            nonlocal next_frame
            try:
                now = time.monotonic()
                if now >= next_frame:
                    buf = frame.frame_buffer
                    if crop_ui_chrome and buf.ndim >= 2 and buf.shape[0] >= 240:
                        h = buf.shape[0]
                        top = int(round(h * crop_top_ratio))
                        bot = int(round(h * crop_bottom_ratio))
                        if (h - top - bot) >= 120:
                            buf = buf[top : h - bot, :]
                    copied = buf.copy()
                    with self._cond:
                        self.latest = (now, copied)
                        self._cond.notify_all()
                    next_frame = now + min_interval_sec
            except Exception:
                pass

        @self._capture.event
        def on_closed():
            self.closed.set()
            with self._cond:
                self._cond.notify_all()

        self._control = self._capture.start_free_threaded()

    def ended(self) -> bool:
        return self.closed.is_set() or self._control.is_finished()

    def close(self):
        try:
            if not self._control.is_finished():
                self._control.stop()
            self.closed.wait(timeout=0.5)
        except Exception:
            pass


@StreamReceiverFactory.register("g3")
class G3WindowStreamReceiver(BaseStreamReceiver):
    """
    Bộ thu video trực tiếp từ ứng dụng DJI Goggle 3 LiveView trên Windows
    qua Windows Graphics Capture API.
    Hỗ trợ bảo toàn trạng thái live (`Frame Hold` & giữ Memory Bank khi cửa sổ
    thu nhỏ hoặc mất khung hình tạm thời, tự động kết nối lại nếu cửa sổ mở lại).
    """

    def __init__(
        self,
        source: Any = "g3",
        stale_timeout_sec: float = 2.0,
        min_interval_sec: float = 0.015,
        read_wait_sec: float = 0.06,
        crop_ui_chrome: bool = True,
        crop_top_ratio: float = 0.075,
        crop_bottom_ratio: float = 0.11,
        window_finder=None,
        minimized_checker=None,
        open_checker=None,
        capture_factory=None,
        **kwargs
    ):
        super().__init__(source)
        self.name = "goggles3_liveview"
        self.is_live = True
        self.fps = 60.0
        self.measured_fps: float = 0.0
        self.stale_timeout_sec = stale_timeout_sec
        self.min_interval_sec = min_interval_sec
        self.read_wait_sec = max(0.005, float(read_wait_sec))
        self.crop_ui_chrome = bool(crop_ui_chrome)
        self.crop_top_ratio = max(0.0, min(0.25, float(crop_top_ratio)))
        self.crop_bottom_ratio = max(0.0, min(0.25, float(crop_bottom_ratio)))
        self._find_window = window_finder or find_g3_window
        self._is_minimized = minimized_checker or is_window_minimized
        self._is_open = open_checker or is_window_open
        self._capture_factory = capture_factory or (
            lambda hwnd: _WindowsCaptureAdapter(
                hwnd,
                min_interval_sec=self.min_interval_sec,
                crop_ui_chrome=self.crop_ui_chrome,
                crop_top_ratio=self.crop_top_ratio,
                crop_bottom_ratio=self.crop_bottom_ratio,
            )
        )

        self.hwnd: Optional[int] = None
        self.status: str = "idle"  # idle|missing|minimized|waiting|live|closed|dependencies|error
        self._adapter: Any = None
        self._running: bool = False
        self._last_captured_ts: float = 0.0
        self.reattach_interval_sec: float = max(0.05, float(kwargs.get("reattach_interval_sec", 1.0)))
        self._next_reattach_ts: float = 0.0

    def _close_adapter(self):
        if self._adapter is not None:
            try:
                self._adapter.close()
            except Exception:
                pass
            self._adapter = None

    def _try_reattach(self) -> bool:
        now = time.monotonic()
        if now < self._next_reattach_ts:
            return False
        self._next_reattach_ts = now + self.reattach_interval_sec
        new_hwnd = self._find_window()
        if new_hwnd is None:
            return False
        if self._is_minimized(new_hwnd):
            self.hwnd = new_hwnd
            self.status = "minimized"
            return False
        self._close_adapter()
        if self._start_capture_for_hwnd(new_hwnd):
            self.status = "waiting"
            return True
        return False

    def _start_capture_for_hwnd(self, hwnd: int) -> bool:
        try:
            self._adapter = self._capture_factory(hwnd)
            self.hwnd = hwnd
            self._last_captured_ts = 0.0
            return True
        except ImportError:
            self.status = "dependencies"
            print("[!] [G3Receiver] Thiếu thư viện 'windows-capture'. Cài bằng: pip install windows-capture==2.0.1")
            return False
        except Exception as e:
            self.status = "error"
            print(f"[!] [G3Receiver] Lỗi khởi động Windows Capture: {e}")
            return False

    def _crop_ui(self, frame: np.ndarray) -> np.ndarray:
        """Cắt sạch thanh tiêu đề trên (~7.5%) và thanh điều khiển dưới (~11%) của cửa sổ Goggle 3 LiveView."""
        if not self.crop_ui_chrome or frame.ndim < 2 or frame.shape[0] < 240:
            return frame
        h = frame.shape[0]
        top = int(round(h * self.crop_top_ratio))
        bot = int(round(h * self.crop_bottom_ratio))
        if (h - top - bot) < 120:
            return frame
        return frame[top : h - bot, :]

    def open(self) -> bool:
        hwnd = self._find_window()
        if hwnd is None:
            self.status = "missing"
            print("[!] [G3Receiver] Không tìm thấy cửa sổ 'Goggle 3 LiveView'. Hãy mở app G3 và bấm Connect trước.")
            return False
        if self._is_minimized(hwnd):
            self.status = "minimized"
            print("[!] [G3Receiver] Cửa sổ 'Goggle 3 LiveView' đang bị thu nhỏ. Hãy khôi phục cửa sổ.")
            return False
        if not self._start_capture_for_hwnd(hwnd):
            return False

        self._running = True
        self.status = "waiting"
        # Đợi tối đa 2.5s lấy frame đầu để xác định kích thước width x height
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and self._running:
            latest = getattr(self._adapter, "latest", None)
            if latest is not None:
                _, raw = latest
                cropped = self._crop_ui(raw)
                self.height, self.width = cropped.shape[:2]
                self.status = "live"
                return True
            if self._adapter.ended():
                self.status = "closed"
                self.release()
                return False
            time.sleep(0.03)

        # Vẫn mở thành công ở trạng thái waiting (cho phép Frame Hold & Web UI báo đang chờ tín hiệu G3)
        if self.width == 0 or self.height == 0:
            self.width, self.height = 1280, 720
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._running:
            return False, None

        if self._adapter is None:
            if not self._try_reattach():
                return False, None

        if self.hwnd is None or not self._is_open(self.hwnd):
            self._close_adapter()
            self.hwnd = None
            self.status = "missing"
            self._next_reattach_ts = time.monotonic() + self.reattach_interval_sec
            return False, None

        if self._is_minimized(self.hwnd):
            self.status = "minimized"
            time.sleep(0.05)
            return False, None

        if self._adapter.ended():
            self._close_adapter()
            self.status = "closed"
            self._next_reattach_ts = time.monotonic() + self.reattach_interval_sec
            return False, None

        # Chờ thụ động bằng Condition (không busy-poll sleep 2ms trên timer 15.6ms của Windows)
        deadline = time.monotonic() + self.read_wait_sec
        adapter_cond = getattr(self._adapter, "_cond", None)
        while True:
            latest = getattr(self._adapter, "latest", None)
            now = time.monotonic()
            if latest is None or (now - latest[0]) > self.stale_timeout_sec:
                self.status = "waiting"
                time.sleep(0.03)
                return False, None

            captured_ts, raw = latest
            if captured_ts > self._last_captured_ts:
                break

            remaining = deadline - now
            if remaining <= 0.0 or not self._running or self._adapter.ended() or self._is_minimized(self.hwnd):
                return False, None
            if adapter_cond is not None:
                with adapter_cond:
                    latest2 = getattr(self._adapter, "latest", None)
                    if latest2 is not None and latest2[0] > self._last_captured_ts:
                        captured_ts, raw = latest2
                        break
                    adapter_cond.wait(timeout=min(remaining, 0.02))
            else:
                time.sleep(0.002)

        if self._last_captured_ts > 0.0:
            delta_s = captured_ts - self._last_captured_ts
            if 0.005 <= delta_s <= 1.0:
                inst = 1.0 / delta_s
                self.measured_fps = inst if self.measured_fps == 0.0 else (0.85 * self.measured_fps + 0.15 * inst)
                self.fps = round(max(5.0, min(60.0, self.measured_fps)), 1)
        self._last_captured_ts = captured_ts
        cropped = raw if getattr(self._adapter, "already_cropped", False) else self._crop_ui(raw)
        if cropped.ndim == 3 and cropped.shape[2] == 4:
            frame = cv2.cvtColor(cropped, cv2.COLOR_BGRA2BGR)
        elif getattr(self._adapter, "already_cropped", False):
            frame = cropped
        else:
            frame = cropped.copy()

        self.height, self.width = frame.shape[:2]
        self.status = "live"
        return True, frame

    def is_opened(self) -> bool:
        return self._running

    def release(self):
        self._running = False
        if self._adapter is not None:
            try:
                self._adapter.close()
            except Exception:
                pass
            self._adapter = None
        self.hwnd = None
