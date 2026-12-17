"""
Module trực quan hóa kết quả bám vết (Bounding box, Trajectory trail, UAV Telemetry HUD).
Hỗ trợ hiển thị nhãn mục tiêu khóa [TARGET LOCK] và mục tiêu tái nhận diện [RE-ID].
"""

from collections import deque
from typing import Dict, List, Tuple, Any, Optional
import cv2
import numpy as np


class TrackingVisualizer:
    """
    Lớp trực quan hóa chuyên dụng cho bám vết đối tượng người từ UAV.
    """

    def __init__(self, max_trail_len: int = 35, show_trail: bool = False, max_tracked_histories: int = 256):
        self.max_trail_len = max_trail_len
        self.show_trail = show_trail
        self.max_tracked_histories = max(16, int(max_tracked_histories))
        self.track_history: Dict[int, deque] = {}

    def reset(self):
        """Xóa lịch sử vệt quỹ đạo cho video mới."""
        self.track_history.clear()

    def get_color(self, track_id: int) -> Tuple[int, int, int]:
        """Tạo màu sắc riêng biệt, cố định và nổi bật cho từng ID."""
        tid = abs(int(track_id))
        color_r = (tid * 67) % 255
        color_g = (tid * 131) % 255
        color_b = (tid * 193) % 255
        return (color_b, color_g, color_r)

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
        locked_id: Optional[int] = None
    ) -> np.ndarray:
        """Vẽ bảng đo lường Telemetry HUD nhỏ gọn, thanh thoát góc trên bên trái (chỉ trộn đúng vùng ROI)."""
        hud_w, hud_h = 220, 84
        fh, fw = frame.shape[:2]
        x2, y2 = min(fw, 10 + hud_w), min(fh, 10 + hud_h)
        if x2 > 10 and y2 > 10:
            roi = frame[10:y2, 10:x2]
            overlay = np.full_like(roi, 20)
            cv2.addWeighted(overlay, 0.70, roi, 0.30, 0, roi)
        cv2.rectangle(frame, (10, 10), (10 + hud_w, 10 + hud_h), (0, 180, 220), 1)

        # Dòng 1: Mô hình & Thuật toán
        cv2.putText(frame, f"{model_name[:14]} | {tracker_name.upper()}", (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        # Dòng 2: Tốc độ xử lý & Độ trễ
        cv2.putText(frame, f"FPS: {fps:4.1f} | Inf: {inference_ms:4.1f}ms", (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 120), 1)
        # Dòng 3: Số mục tiêu active & Tổng ID
        cv2.putText(frame, f"Active: {active_count:02d} | Total IDs: {unique_total}", (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 215, 0), 1)
        # Dòng 4: Tái nhận diện Re-ID
        mem_text = f"Re-ID: {reacquired_total} recovered"
        if locked_id is not None:
            mem_text += f" | LOCK: #{locked_id}"
        cv2.putText(frame, mem_text, (16, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 240, 220), 1)

        return frame

    def draw_stabilized_tracks(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        reacquired_ids: Optional[List[int]] = None,
        locked_id: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[int]]:
        """Vẽ danh sách BBox đã qua bộ ổn định 1€ Filter + Forward-Fill (giữ đúng bảng màu ngữ nghĩa)."""
        active_ids: List[int] = []
        reacquired_set = set(reacquired_ids or [])

        for det in detections:
            track_id = int(det["track_id"])
            active_ids.append(track_id)
            x1, y1, x2, y2 = map(int, det["bbox"])
            conf = float(det.get("conf", 0.0))
            is_ff = bool(det.get("is_forward_fill", False))
            hold_ratio = max(0.0, min(1.0, float(det.get("hold_ratio", 0.0))))
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            if self.show_trail:
                hist = self.track_history.get(track_id)
                if hist is None:
                    if len(self.track_history) >= self.max_tracked_histories:
                        oldest_id = next(iter(self.track_history))
                        self.track_history.pop(oldest_id, None)
                    hist = deque(maxlen=self.max_trail_len)
                    self.track_history[track_id] = hist
                hist.append((cx, cy))

            is_tentative = (track_id < 0)
            is_locked = (not is_tentative) and (locked_id is not None and track_id == locked_id)
            is_reid = (not is_tentative) and (track_id in reacquired_set)

            if is_tentative:
                color = (165, 165, 165)
                thickness = 1
                text_color = (0, 0, 0)
            elif is_locked:
                color = (0, 0, 255)
                thickness = 2
                text_color = (255, 255, 255)
            elif is_reid:
                color = (255, 140, 0)
                thickness = 1
                text_color = (255, 255, 255)
            elif is_ff:
                color = (0, 195, 220)
                thickness = 1
                text_color = (0, 0, 0)
            else:
                color = (0, 230, 255)
                thickness = 1
                text_color = (0, 0, 0)

            label = f"#{track_id} ({conf:.2f})"
            if is_tentative:
                label = f"TENT ({conf:.2f})"
            elif is_locked:
                label = f"LOCK #{track_id}" + (" [HOLD]" if is_ff else "")
            elif is_reid:
                label = f"#{track_id} [RE-ID]"
            elif is_ff:
                label = f"#{track_id} [HOLD]"

            font_scale = 0.36
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)

            # Nếu đang giữ khung [HOLD], làm mờ dần hộp & nhãn theo hold_ratio (pha trộn riêng ROI, ~0ms)
            fh, fw = frame.shape[:2]
            if is_ff and hold_ratio > 0.05 and not is_locked:
                alpha = max(0.32, 1.0 - 0.65 * hold_ratio)
                rx1 = max(0, x1 - 2)
                ry1 = max(0, y1 - th - 5)
                rx2 = min(fw, max(x2 + 2, x1 + tw + 5))
                ry2 = min(fh, y2 + 2)
                if rx2 > rx1 and ry2 > ry1:
                    roi = frame[ry1:ry2, rx1:rx2]
                    over = roi.copy()
                    cv2.rectangle(over, (x1 - rx1, y1 - ry1), (x2 - rx1, y2 - ry1), color, thickness)
                    cv2.rectangle(over, (x1 - rx1, max(0, y1 - th - 3 - ry1)), (x1 + tw + 3 - rx1, y1 - ry1), color, -1)
                    cv2.putText(over, label, (x1 + 2 - rx1, max(th, y1 - 2 - ry1)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 1)
                    cv2.addWeighted(over, alpha, roi, 1.0 - alpha, 0, roi)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                if is_locked:
                    # Vẽ viền mặt nạ thân người thật của YOLO26n-seg quanh mục tiêu đang LOCK (< 0.08 ms, WP49.3)
                    m_roi = det.get("mask")
                    bw_i, bh_i = max(1, x2 - x1), max(1, y2 - y1)
                    if m_roi is not None and getattr(m_roi, "size", 0) >= 4 and bw_i >= 8 and bh_i >= 8:
                        rx1, ry1 = max(0, x1), max(0, y1)
                        rx2, ry2 = min(fw, x2), min(fh, y2)
                        if rx2 > rx1 + 4 and ry2 > ry1 + 4:
                            m_u8 = (np.asarray(m_roi) > 0).astype(np.uint8) * 255
                            m_res = cv2.resize(m_u8, (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_NEAREST)
                            cnts, _ = cv2.findContours(m_res, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            if cnts:
                                cv2.drawContours(frame[ry1:ry2, rx1:rx2], cnts, -1, (0, 220, 255), 2, cv2.LINE_AA)
                    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
                    r = max(8, min(26, int(min(bw, bh) * 0.35)))
                    cv2.circle(frame, (cx, cy), r, color, 1, cv2.LINE_AA)
                    cv2.line(frame, (cx - r - 6, cy), (cx - r + 4, cy), color, 1, cv2.LINE_AA)
                    cv2.line(frame, (cx + r - 4, cy), (cx + r + 6, cy), color, 1, cv2.LINE_AA)
                    cv2.line(frame, (cx, cy - r - 6), (cx, cy - r + 4), color, 1, cv2.LINE_AA)
                    cv2.line(frame, (cx, cy + r - 4), (cx, cy + r + 6), color, 1, cv2.LINE_AA)
                    cv2.line(frame, (fw // 2, fh // 2), (cx, cy), (0, 140, 255), 1, cv2.LINE_AA)
                    cv2.circle(frame, (fw // 2, fh // 2), 4, (0, 215, 255), 1, cv2.LINE_AA)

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
        locked_id: Optional[int] = None
    ) -> Tuple[np.ndarray, List[int]]:
        """
        Vẽ bounding box, ID tag và vệt quỹ đạo di chuyển (Trajectory Trail).
        
        Returns:
            Tuple gồm khung hình đã vẽ và danh sách ID đang kích hoạt (active_ids).
        """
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
