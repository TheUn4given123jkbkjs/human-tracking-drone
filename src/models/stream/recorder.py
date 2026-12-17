"""
Tầng Model — Lưu trữ Video H.264 Chuẩn Công Nghiệp (`H264VideoWriter` & `AsyncVideoRecorder`).
Fragmented MP4 chống hỏng file khi mất điện, Wall-Clock PTS 1ms VFR và đơn luồng sở hữu PyAV Container.
"""

from __future__ import annotations

from fractions import Fraction
import logging
import queue
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class H264VideoWriter:
    """Bộ ghi video H.264 qua `libx264` / `h264_nvenc` (PyAV) với Fragmented MP4 & OpenCV `mp4v` fallback."""

    def __init__(
        self,
        output_path: str,
        fps: float,
        width: int,
        height: int,
        crf: int = 18,
        use_wall_clock: bool = False,
        preset: str = "veryfast",
        threads: int = 2,
        prefer_nvenc: bool = False,
    ):
        self.output_path = output_path
        self.fps = fps
        self.width = (int(width) // 2) * 2
        self.height = (int(height) // 2) * 2
        self.use_wall_clock = bool(use_wall_clock)
        self._t0: Optional[float] = None
        self._last_pts: int = -1
        self.container = None
        self.stream = None
        self._fallback_cv = None
        self.codec_used = "libx264 (H.264)"
        self._init_container(fps, crf, preset, threads, prefer_nvenc)

    def _init_container(self, fps: float, crf: int, preset: str, threads: int, prefer_nvenc: bool) -> None:
        try:
            import av

            self.container = av.open(
                self.output_path,
                mode="w",
                options={"movflags": "frag_keyframe+empty_moov+default_base_moof"},
            )
            rate = int(round(fps)) if fps > 0 else 30
            if prefer_nvenc:
                try:
                    self.stream = self.container.add_stream("h264_nvenc", rate=rate)
                    self.stream.width, self.stream.height, self.stream.pix_fmt = self.width, self.height, "yuv420p"
                    self.stream.options = {"preset": "p1", "rc": "vbr", "cq": str(max(16, int(crf)))}
                    self.codec_used = "h264_nvenc (NVENC)"
                except Exception:
                    self.stream = None

            if self.stream is None:
                n_threads = max(1, int(threads))
                self.stream = self.container.add_stream("libx264", rate=rate)
                self.stream.width, self.stream.height, self.stream.pix_fmt = self.width, self.height, "yuv420p"
                self.stream.options = {
                    "preset": str(preset),
                    "tune": "zerolatency",
                    "crf": str(crf),
                    "threads": str(n_threads),
                }
                self.codec_used = f"libx264 ({preset}, t={n_threads})"

            if self.use_wall_clock and self.stream is not None:
                self.stream.time_base = Fraction(1, 1000)
                self.stream.codec_context.time_base = Fraction(1, 1000)
        except Exception:
            self.codec_used = "mp4v (OpenCV fallback)"
            self._fallback_cv = cv2.VideoWriter(
                self.output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (self.width, self.height)
            )

    def write(self, frame: np.ndarray, timestamp_sec: Optional[float] = None) -> None:
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        if self._fallback_cv is not None:
            self._fallback_cv.write(frame)
            return
        if self.stream is None or self.container is None:
            return

        import av

        video_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
        if self.use_wall_clock:
            ts = time.perf_counter() if timestamp_sec is None else float(timestamp_sec)
            if self._t0 is None:
                self._t0, pts = ts, 0
            else:
                pts = max(self._last_pts + 1, int(round((ts - self._t0) * 1000.0)))
            self._last_pts = pts
            video_frame.pts = pts
            video_frame.time_base = Fraction(1, 1000)
        for packet in self.stream.encode(video_frame):
            self.container.mux(packet)

    def release(self) -> None:
        if self._fallback_cv is not None:
            self._fallback_cv.release()
            self._fallback_cv = None
            return
        if self.stream is not None and self.container is not None:
            try:
                for packet in self.stream.encode():
                    self.container.mux(packet)
                self.container.close()
            except Exception:
                pass
            self.container = self.stream = None


class AsyncVideoRecorder:
    """Bọc `H264VideoWriter` trên luồng nền đơn chủ sở hữu để không chặn vòng lặp AI."""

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
        self._writer = H264VideoWriter(path, fps=fps, width=width, height=height, crf=crf, use_wall_clock=use_wall_clock)
        self._q: "queue.Queue[Optional[Tuple[np.ndarray, Optional[float]]]]" = queue.Queue(maxsize=max(4, int(max_queue)))
        self._closed = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="AsyncH264Recorder")
        self._thread.start()

    @property
    def codec_used(self) -> str:
        return self._writer.codec_used

    def _loop(self) -> None:
        try:
            while not self._stop.is_set() or not self._q.empty():
                try:
                    item = self._q.get(timeout=0.2)
                except queue.Empty:
                    continue
                if item is None:
                    break
                try:
                    self._writer.write(item[0], timestamp_sec=item[1])
                except Exception:
                    logging.exception("Async H264 write error")
        finally:
            try:
                self._writer.release()
            except Exception:
                logging.exception("Async H264 release error")

    def _enqueue_drop_oldest(self, item: Optional[Tuple[np.ndarray, Optional[float]]]) -> None:
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(item)
            except queue.Full:
                pass

    def write(self, frame: np.ndarray, timestamp_sec: Optional[float] = None, copy: bool = False) -> None:
        if not self._closed:
            self._enqueue_drop_oldest((frame.copy() if copy else frame, timestamp_sec))

    def queue_size(self) -> int:
        return self._q.qsize()

    def release(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        self._enqueue_drop_oldest(None)
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=8.0)
