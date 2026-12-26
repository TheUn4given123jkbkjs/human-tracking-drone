"""
Tầng View — Bộ nén khung hình MJPEG chuẩn HD (`1280px, quality=82`) trên luồng nền độc lập.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np


class AsyncJpegEncoder:
    """
    Nén MJPEG chuẩn HD (1280px, quality=82) trên luồng nền riêng (slot 1 phần tử mới nhất).
    Giải phóng vòng lặp AI chính khỏi nút thắt nén JPEG (~5.9ms -> ~0.05ms).
    """

    def __init__(
        self,
        publish_fn: Callable[[str, bytes, Dict[str, Any]], Any],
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

    def submit(self, frame: np.ndarray, state: str = "live", updates: Optional[Dict[str, Any]] = None) -> None:
        with self._cond:
            if self._closed:
                return
            if self._pending is not None:
                self.dropped_frames += 1
            self._pending = (frame, state, updates or {})
            self._cond.notify()

    def _loop(self) -> None:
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

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._pending = None
            self._cond.notify_all()
        self._thread.join(timeout=2.0)


_AsyncJpegEncoder = AsyncJpegEncoder
