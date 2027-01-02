"""
Tầng View — Trực quan hóa BBox, Viền Mask Thân Người Target Lock, HUD, Frame Hold & Cửa sổ Xem Trực tiếp.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class TrackingVisualizer:
    """Lớp trực quan hóa chuyên dụng cho bám vết đối tượng người từ UAV."""

    def __init__(self, max_trail_len: int = 35, show_trail: bool = False, max_tracked_histories: int = 256):
        self.max_trail_len = max_trail_len
        self.show_trail = show_trail
        self.max_tracked_histories = max(16, int(max_tracked_histories))
        self.track_history: Dict[int, deque] = {}

    def reset(self) -> None:
        self.track_history.clear()

    def draw_hud(
        self,
        frame: np.ndarray,
        model_name: str,
        tracker_name: str,
        fps: float,
        inference_ms: float,
        postprocess_ms: float,
        active_count: int,
        unique_total: int,
        reacquired_total: int = 0,
        locked_id: Optional[int] = None,
    ) -> np.ndarray:
        """Vẽ bảng đo lường Telemetry HUD nhỏ gọn góc trên bên trái (chỉ trộn đúng vùng ROI)."""
        hud_w, hud_h = 244, 84
        fh, fw = frame.shape[:2]
        x2, y2 = min(fw, 10 + hud_w), min(fh, 10 + hud_h)
        if x2 > 10 and y2 > 10:
            roi = frame[10:y2, 10:x2]
            overlay = np.full_like(roi, 20)
            cv2.addWeighted(overlay, 0.70, roi, 0.30, 0, roi)
        cv2.rectangle(frame, (10, 10), (10 + hud_w, 10 + hud_h), (0, 180, 220), 1)

        cv2.putText(frame, f"{model_name[:18]} | {tracker_name.upper()}", (16, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        cv2.putText(frame, f"FPS: {fps:4.1f} | Inf: {inference_ms:4.1f}ms", (16, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 120), 1)
        cv2.putText(frame, f"Active: {active_count:02d} | Total IDs: {unique_total}", (16, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 215, 0), 1)
        mem_text = f"Re-ID: {reacquired_total} recovered"
        if locked_id is not None:
            mem_text += f" | LOCK: #{locked_id}"
        cv2.putText(frame, mem_text, (16, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 240, 220), 1)
        return frame

    @staticmethod
    def _resolve_track_style(
        track_id: int, conf: float, is_ff: bool, is_locked: bool, is_reid: bool
    ) -> Tuple[Tuple[int, int, int], int, Tuple[int, int, int], str]:
        if track_id < 0:
            return (165, 165, 165), 1, (0, 0, 0), f"TENT ({conf:.2f})"
        if is_locked:
            if is_ff:
                return (0, 165, 255), 2, (0, 0, 0), f"LOCK #{track_id} [COASTING]"
            return (0, 0, 255), 2, (255, 255, 255), f"LOCK #{track_id}"
        if is_reid:
            return (255, 140, 0), 1, (255, 255, 255), f"#{track_id} [RE-ID]"
        if is_ff:
            return (0, 195, 220), 1, (0, 0, 0), f"#{track_id} [HOLD]"
        return (0, 230, 255), 1, (0, 0, 0), f"#{track_id} ({conf:.2f})"

    @staticmethod
    def _draw_locked_reticle_and_mask(
        frame: np.ndarray,
        det: Dict[str, Any],
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        cx: int,
        cy: int,
        color: Tuple[int, int, int],
    ) -> None:
        fh, fw = frame.shape[:2]
        m_roi = det.get("mask")
        bw_i, bh_i = max(1, x2 - x1), max(1, y2 - y1)
        if m_roi is not None and getattr(m_roi, "size", 0) >= 4 and bw_i >= 8 and bh_i >= 8:
            rx1, ry1, rx2, ry2 = max(0, x1), max(0, y1), min(fw, x2), min(fh, y2)
            if rx2 > rx1 + 4 and ry2 > ry1 + 4:
                m_u8 = (np.asarray(m_roi) > 0).astype(np.uint8) * 255
                m_res = cv2.resize(m_u8, (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_NEAREST)
                cnts, _ = cv2.findContours(m_res, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    cv2.drawContours(frame[ry1:ry2, rx1:rx2], cnts, -1, (0, 220, 255), 2, cv2.LINE_AA)
        r = max(8, min(26, int(min(bw_i, bh_i) * 0.35)))
        cv2.circle(frame, (cx, cy), r, color, 1, cv2.LINE_AA)
        cv2.line(frame, (cx - r - 6, cy), (cx - r + 4, cy), color, 1, cv2.LINE_AA)
        cv2.line(frame, (cx + r - 4, cy), (cx + r + 6, cy), color, 1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - r - 6), (cx, cy - r + 4), color, 1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy + r - 4), (cx, cy + r + 6), color, 1, cv2.LINE_AA)
        cv2.line(frame, (fw // 2, fh // 2), (cx, cy), (0, 140, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, (fw // 2, fh // 2), 4, (0, 215, 255), 1, cv2.LINE_AA)

    def _record_trail(self, track_id: int, cx: int, cy: int) -> None:
        hist = self.track_history.get(track_id)
        if hist is None:
            if len(self.track_history) >= self.max_tracked_histories:
                self.track_history.pop(next(iter(self.track_history)), None)
            hist = deque(maxlen=self.max_trail_len)
            self.track_history[track_id] = hist
        hist.append((cx, cy))

    def draw_stabilized_tracks(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        reacquired_ids: Optional[List[int]] = None,
        locked_id: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[int]]:
        """Vẽ danh sách BBox đã qua bộ ổn định 1€ Filter + Forward-Fill."""
        active_ids: List[int] = []
        reacquired_set = set(reacquired_ids or [])
        font_scale = 0.36
        fh, fw = frame.shape[:2]

        for det in detections:
            track_id = int(det["track_id"])
            conf = float(det.get("conf", 0.0))
            if track_id < 0 and conf < 0.65:
                continue
            active_ids.append(track_id)
            x1, y1, x2, y2 = map(int, det["bbox"])
            is_ff = bool(det.get("is_forward_fill", False))
            hold_ratio = max(0.0, min(1.0, float(det.get("hold_ratio", 0.0))))
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            if self.show_trail:
                self._record_trail(track_id, cx, cy)

            is_tent = track_id < 0
            is_locked = (not is_tent) and (locked_id is not None and track_id == locked_id)
            is_reid = (not is_tent) and (track_id in reacquired_set)
            color, thickness, text_color, label = self._resolve_track_style(track_id, conf, is_ff, is_locked, is_reid)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)

            if is_ff and (is_locked or hold_ratio > 0.05):
                alpha = max(0.38, 1.0 - 0.55 * hold_ratio) if is_locked else max(0.32, 1.0 - 0.65 * hold_ratio)
                rx1, ry1 = max(0, x1 - 2), max(0, y1 - th - 5)
                rx2, ry2 = min(fw, max(x2 + 2, x1 + tw + 5)), min(fh, y2 + 2)
                if rx2 > rx1 and ry2 > ry1:
                    roi = frame[ry1:ry2, rx1:rx2]
                    over = roi.copy()
                    cv2.rectangle(over, (x1 - rx1, y1 - ry1), (x2 - rx1, y2 - ry1), color, thickness)
                    cv2.rectangle(over, (x1 - rx1, max(0, y1 - th - 3 - ry1)), (x1 + tw + 3 - rx1, y1 - ry1), color, -1)
                    cv2.putText(over, label, (x1 + 2 - rx1, max(th, y1 - 2 - ry1)),
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 1)
                    cv2.addWeighted(over, alpha, roi, 1.0 - alpha, 0, roi)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                if is_locked:
                    self._draw_locked_reticle_and_mask(frame, det, x1, y1, x2, y2, cx, cy, color)
                cv2.rectangle(frame, (x1, y1 - th - 3), (x1 + tw + 3, y1), color, -1)
                cv2.putText(frame, label, (x1 + 2, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 1)

            if self.show_trail:
                pts = np.array(self.track_history[track_id], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2)

        return frame, active_ids

    def draw_tracks(
        self,
        frame: np.ndarray,
        boxes_result: Any,
        reacquired_ids: Optional[List[int]] = None,
        locked_id: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[int]]:
        if boxes_result is None or boxes_result.id is None:
            return frame, []
        track_ids = boxes_result.id.int().cpu().tolist()
        xyxys = boxes_result.xyxy.cpu().numpy()
        confs = boxes_result.conf.cpu().numpy() if boxes_result.conf is not None else [0.0] * len(track_ids)
        dets = [
            {"track_id": int(tid), "bbox": tuple(float(v) for v in xyxy), "conf": float(cf)}
            for xyxy, tid, cf in zip(xyxys, track_ids, confs)
        ]
        return self.draw_stabilized_tracks(frame, dets, reacquired_ids=reacquired_ids, locked_id=locked_id)


class OverlayFrameRenderer:
    """Bộ vẽ Overlay kết nối `TrackingStepResult` của Controller sang ảnh BGR hiển thị."""

    def __init__(self, show_trail: bool = False):
        self.visualizer = TrackingVisualizer(show_trail=show_trail)

    def reset(self) -> None:
        self.visualizer.reset()

    def render(self, frame: np.ndarray, step: Any) -> np.ndarray:
        rendered, _ = self.visualizer.draw_stabilized_tracks(
            frame, step.stabilized, reacquired_ids=step.reacquired_ids, locked_id=step.locked_id
        )
        return self.visualizer.draw_hud(
            rendered,
            model_name=step.model_name,
            tracker_name=step.tracker_type,
            fps=step.fps,
            inference_ms=step.timings.get("inf_ms", 0.0),
            postprocess_ms=step.timings.get("post_ms", 0.0),
            active_count=len(step.active_ids),
            unique_total=step.unique_total,
            reacquired_total=step.reid_total,
            locked_id=step.locked_id,
        )


class HoldBannerRenderer:
    """
    Vẽ băng cảnh báo Frame Hold không dùng `float32` (cắt > 95% băng thông RAM ~268 MB/s):
    chỉ chạy `cv2.convertScaleAbs(frame, alpha=0.65, beta=0)` đúng 1 lần cho mỗi khung hình gốc.
    """

    def __init__(self):
        self._cached_src_id: Optional[int] = None
        self._dark_base: Optional[np.ndarray] = None

    def render(self, frame: np.ndarray, reason: str, elapsed_s: float) -> np.ndarray:
        src_id = id(frame)
        if self._dark_base is None or self._cached_src_id != src_id:
            self._dark_base = cv2.convertScaleAbs(frame, alpha=0.65, beta=0)
            self._cached_src_id = src_id
        overlay = self._dark_base.copy()
        h, w = overlay.shape[:2]
        banner_h = 46
        cv2.rectangle(overlay, (0, h // 2 - banner_h // 2), (w, h // 2 + banner_h // 2), (18, 22, 160), -1)
        msg = f"[!] {reason} - FRAME HOLD ({elapsed_s:.1f}s)"
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.putText(
            overlay, msg, (max(12, (w - tw) // 2), h // 2 + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
        )
        overlay.flags.writeable = False
        return overlay


class LiveOpenCVPreview:
    """Cửa sổ xem trực tiếp gọn nhẹ cho CLI `--view` (thay thế hoàn toàn `stream_simulator.py`)."""

    def __init__(self, window_name: str = "UAV Human Tracking Preview"):
        self.window_name = window_name
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

    def render_and_show(self, overlaid_frame: np.ndarray, frame_idx: int = 0, live_fps: float = 0.0) -> bool:
        cv2.imshow(self.window_name, overlaid_frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return False
        if key == ord(" "):
            while True:
                k2 = cv2.waitKey(30) & 0xFF
                if k2 in (ord(" "), ord("q"), 27):
                    return k2 not in (ord("q"), 27)
        return True

    def close(self) -> None:
        try:
            cv2.destroyWindow(self.window_name)
        except Exception:
            pass
