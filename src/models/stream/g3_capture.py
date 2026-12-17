"""
Tầng Model — Bộ thu video trực tiếp từ ứng dụng DJI Goggle 3 LiveView trên Windows
qua Windows Graphics Capture API (60 FPS, Auto-Crop viền UI, Auto-Reattach & Frame Hold).
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Optional, Tuple
import cv2
import numpy as np

from src.models.stream.receivers import BaseStreamReceiver, StreamReceiverFactory

_WIN32_USER32_CACHE: Optional[Tuple[Any, Any, Any]] = None
_G3_TITLES = ("goggle 3 liveview", "goggles 3 liveview")


def _get_win32_user32():
    """Tải và cache hàm Win32 `user32` an toàn trên Windows (trả về None trên OS khác)."""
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
    return False if (win is None or not hwnd) else bool(win[0].IsIconic(hwnd))


def is_window_open(hwnd: int) -> bool:
    win = _get_win32_user32()
    return False if (win is None or not hwnd) else bool(win[0].IsWindow(hwnd))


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
            if " ".join(title_buf.value.casefold().split()) in _G3_TITLES:
                matches.append(int(hwnd))
        return True

    user32.EnumWindows(visit, 0)
    return min(matches, key=is_window_minimized, default=None)


def crop_g3_ui_chrome(
    frame: np.ndarray,
    enabled: bool = True,
    top_ratio: float = 0.075,
    bottom_ratio: float = 0.11,
) -> np.ndarray:
    """Cắt sạch thanh tiêu đề trên (~7.5%) và thanh điều khiển dưới (~11%) của cửa sổ Goggle 3 LiveView."""
    if not enabled or frame.ndim < 2 or frame.shape[0] < 240:
        return frame
    h = frame.shape[0]
    top = int(round(h * top_ratio))
    bot = int(round(h * bottom_ratio))
    return frame if (h - top - bot) < 120 else frame[top : h - bot, :]


class _WindowsCaptureAdapter:
    """Adapter bọc thư viện `windows-capture` (WGC 60 FPS, Condition + crop trước khi copy)."""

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
                    buf = crop_g3_ui_chrome(frame.frame_buffer, crop_ui_chrome, crop_top_ratio, crop_bottom_ratio)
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

    def close(self) -> None:
        try:
            if not self._control.is_finished():
                self._control.stop()
            self.closed.wait(timeout=0.5)
        except Exception:
            pass


@StreamReceiverFactory.register("g3")
class G3WindowStreamReceiver(BaseStreamReceiver):
    """Bộ thu video trực tiếp từ ứng dụng DJI Goggle 3 LiveView trên Windows."""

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
        **kwargs,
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
        self.status: str = "idle"
        self._adapter: Any = None
        self._running: bool = False
        self._last_captured_ts: float = 0.0
        self.reattach_interval_sec: float = max(0.05, float(kwargs.get("reattach_interval_sec", 1.0)))
        self._next_reattach_ts: float = 0.0

    def _close_adapter(self) -> None:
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
        return crop_g3_ui_chrome(frame, self.crop_ui_chrome, self.crop_top_ratio, self.crop_bottom_ratio)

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
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and self._running:
            latest = getattr(self._adapter, "latest", None)
            if latest is not None:
                cropped = self._crop_ui(latest[1])
                self.height, self.width = cropped.shape[:2]
                self.status = "live"
                return True
            if self._adapter.ended():
                self.status = "closed"
                self.release()
                return False
            time.sleep(0.03)

        if self.width == 0 or self.height == 0:
            self.width, self.height = 1280, 720
        return True

    def _wait_fresh_frame(self) -> Tuple[Optional[float], Optional[np.ndarray]]:
        deadline = time.monotonic() + self.read_wait_sec
        adapter_cond = getattr(self._adapter, "_cond", None)
        while True:
            latest = getattr(self._adapter, "latest", None)
            now = time.monotonic()
            if latest is None or (now - latest[0]) > self.stale_timeout_sec:
                self.status = "waiting"
                return None, None
            captured_ts, raw = latest
            if captured_ts > self._last_captured_ts:
                return captured_ts, raw
            remaining = deadline - now
            if remaining <= 0.0 or not self._running or self._adapter.ended() or self._is_minimized(self.hwnd):
                return None, None
            if adapter_cond is not None:
                with adapter_cond:
                    latest2 = getattr(self._adapter, "latest", None)
                    if latest2 is not None and latest2[0] > self._last_captured_ts:
                        return latest2[0], latest2[1]
                    adapter_cond.wait(timeout=min(remaining, 0.02))
            else:
                time.sleep(0.002)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._running:
            return False, None
        if self._adapter is None and not self._try_reattach():
            return False, None
        if self.hwnd is None or not self._is_open(self.hwnd):
            self._close_adapter()
            self.hwnd = None
            self.status = "missing"
            self._next_reattach_ts = time.monotonic() + self.reattach_interval_sec
            return False, None
        if self._is_minimized(self.hwnd):
            self.status = "minimized"
            return False, None
        if self._adapter.ended():
            self._close_adapter()
            self.status = "closed"
            self._next_reattach_ts = time.monotonic() + self.reattach_interval_sec
            return False, None

        captured_ts, raw = self._wait_fresh_frame()
        if captured_ts is None or raw is None:
            return False, None

        if self._last_captured_ts > 0.0:
            delta_s = captured_ts - self._last_captured_ts
            if 0.005 <= delta_s <= 1.0:
                inst = 1.0 / delta_s
                self.measured_fps = inst if self.measured_fps == 0.0 else (0.85 * self.measured_fps + 0.15 * inst)
                self.fps = round(max(5.0, min(60.0, self.measured_fps)), 1)
        self._last_captured_ts = captured_ts

        already_cropped = getattr(self._adapter, "already_cropped", False)
        cropped = raw if already_cropped else self._crop_ui(raw)
        if cropped.ndim == 3 and cropped.shape[2] == 4:
            frame = cv2.cvtColor(cropped, cv2.COLOR_BGRA2BGR)
        else:
            frame = cropped if already_cropped else cropped.copy()

        self.height, self.width = frame.shape[:2]
        self.status = "live"
        return True, frame

    def is_opened(self) -> bool:
        return self._running

    def release(self) -> None:
        self._running = False
        self._close_adapter()
        self.hwnd = None
