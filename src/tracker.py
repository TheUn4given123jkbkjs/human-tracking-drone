"""
Module điều phối thuật toán theo dõi đa đối tượng (Multi-Object Tracking - MOT) cho UAV.
Tích hợp nâng cấp: Appearance Memory Bank chống phân mảnh quỹ đạo và nhảy ID.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import torch

from src.config import (
    TRACKER_REGISTRY,
    DEFAULT_REID_BACKEND,
    DEFAULT_ADAPTIVE_EXTRACTION,
    DEFAULT_MAX_LOST_FRAMES,
    DEFAULT_MAX_LOST_SEC,
    DEFAULT_LOCKED_LOST_SEC,
)
from src.detector import UAVDetector
from src.memory import AppearanceMemoryBank


class UAVTracker:
    """
    Lớp điều phối thuật toán theo dõi đa đối tượng (ByteTrack / BoT-SORT)
    kết hợp tầng Appearance Memory Bank để tái nhận diện (Re-ID) mục tiêu.
    """

    def __init__(
        self,
        detector: UAVDetector,
        tracker_type: str = "bytetrack",
        use_memory: bool = True,
        similarity_thresh: Optional[float] = None,
        partial_sim_thresh: Optional[float] = None,
        max_lost_frames: int = DEFAULT_MAX_LOST_FRAMES,
        max_lost_sec: Optional[float] = DEFAULT_MAX_LOST_SEC,
        locked_lost_sec: Optional[float] = DEFAULT_LOCKED_LOST_SEC,
        max_spatial_distance: float = 450.0,
        memory_mode: str = "all",
        adaptive_extraction: bool = DEFAULT_ADAPTIVE_EXTRACTION,
        feature_update_interval: Optional[int] = None,
        reid_backend: str = DEFAULT_REID_BACKEND,
    ):
        self.detector = detector
        self.tracker_type = tracker_type.lower()
        if self.tracker_type not in TRACKER_REGISTRY:
            raise ValueError(f"[!] Thuật toán '{tracker_type}' không hỗ trợ. Lựa chọn: {list(TRACKER_REGISTRY.keys())}")
        
        self.tracker_cfg = TRACKER_REGISTRY[self.tracker_type]
        self.use_memory = use_memory
        self.reid_backend = reid_backend
        self.frame_idx = 0
        self.baseline_id_map: Dict[int, int] = {}
        self.next_baseline_id: int = 1

        # Khởi tạo Memory Bank nếu được kích hoạt
        if self.use_memory:
            self.memory_bank = AppearanceMemoryBank(
                similarity_thresh=similarity_thresh,
                partial_sim_thresh=partial_sim_thresh,
                max_lost_frames=max_lost_frames,
                max_lost_sec=max_lost_sec,
                locked_lost_sec=locked_lost_sec,
                max_spatial_distance=max_spatial_distance,
                mode=memory_mode,
                adaptive_extraction=adaptive_extraction,
                feature_update_interval=feature_update_interval,
                reid_backend=reid_backend,
            )
            print(
                f"[*] [UAVTracker] Khởi tạo thuật toán: {self.tracker_type.upper()} "
                f"({self.tracker_cfg}) + [MEMORY ON: {self.memory_bank.extractor.backend_info}]"
            )
        else:
            self.memory_bank = None
            print(f"[*] [UAVTracker] Khởi tạo thuật toán: {self.tracker_type.upper()} ({self.tracker_cfg}) [MEMORY OFF]")

    def track(self, frame: np.ndarray, frame_idx: Optional[int] = None, dt: Optional[float] = None) -> Any:
        """
        Thực thi quy trình theo dõi trên khung hình kế tiếp.
        Truyền `dt` thực tế (giây) để đồng hồ Memory Bank lưu chuẩn theo giây bất biến theo FPS.
        """
        if frame_idx is not None:
            self.frame_idx = frame_idx
        else:
            self.frame_idx += 1

        res = self.detector.track_safe(
            frame=frame,
            tracker_cfg=self.tracker_cfg,
            persist=True
        )

        # Luôn gọi Memory Bank trên MỌI frame (kể cả frame 0 detection) để đồng hồ lost_elapsed_sec chính xác
        if self.use_memory and self.memory_bank is not None:
            raw_detections = []
            has_boxes = res.boxes is not None and res.boxes.id is not None and len(res.boxes.id) > 0
            if has_boxes:
                raw_ids = res.boxes.id.int().cpu().tolist()
                xyxys = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else [0.0] * len(raw_ids)
                for raw_id, xyxy, conf in zip(raw_ids, xyxys, confs):
                    x1, y1, x2, y2 = map(int, xyxy)
                    raw_detections.append({
                        "raw_id": raw_id,
                        "bbox": (x1, y1, x2, y2),
                        "conf": float(conf)
                    })

            processed = self.memory_bank.process_frame(frame, self.frame_idx, raw_detections, dt=dt)

            if has_boxes:
                canonical_ids = [p["track_id"] for p in processed]
                if len(canonical_ids) == len(res.boxes.data):
                    new_data = res.boxes.data.clone()
                    new_data[:, 4] = torch.tensor(canonical_ids, dtype=new_data.dtype, device=new_data.device)
                    res.boxes.data = new_data

            res.memory_processed = processed
            res.reacquired_this_frame = [p for p in processed if p.get("reacquired", False)]
            res.memory_events = list(getattr(self.memory_bank, "last_frame_events", []))
            res.promoted_track_ids = list(getattr(self.memory_bank, "last_promoted_ids", []))
        else:
            # Chế độ Baseline: Ánh xạ tuần tự các ID từ 1 cho từng video
            if res.boxes is not None and res.boxes.id is not None and len(res.boxes.id) > 0:
                raw_ids = res.boxes.id.int().cpu().tolist()
                clean_ids = []
                for rid in raw_ids:
                    if rid not in self.baseline_id_map:
                        if len(self.baseline_id_map) >= 4096:
                            oldest = next(iter(self.baseline_id_map))
                            self.baseline_id_map.pop(oldest, None)
                        self.baseline_id_map[rid] = self.next_baseline_id
                        self.next_baseline_id += 1
                    clean_ids.append(self.baseline_id_map[rid])
                if len(clean_ids) == len(res.boxes.data):
                    new_data = res.boxes.data.clone()
                    new_data[:, 4] = torch.tensor(clean_ids, dtype=new_data.dtype, device=new_data.device)
                    res.boxes.data = new_data

            res.memory_processed = []
            res.reacquired_this_frame = []
            res.memory_events = []
            res.promoted_track_ids = []

        return res

    def reset(self):
        """Khởi động lại toàn bộ trạng thái tracker (bao gồm predictor.trackers nội bộ Ultralytics) cho video mới."""
        self.frame_idx = 0
        self.baseline_id_map.clear()
        self.next_baseline_id = 1
        try:
            from ultralytics.trackers.basetrack import BaseTrack
            BaseTrack._count = 0
        except Exception:
            pass
        # Dọn sạch trạng thái Kalman / lost_stracks / BoT-SORT GMC để cô lập tuyệt đối giữa các video
        try:
            pred = getattr(self.detector.model, "predictor", None)
            if pred is not None and hasattr(pred, "trackers"):
                for tr in list(getattr(pred, "trackers", []) or []):
                    if hasattr(tr, "reset"):
                        tr.reset()
                delattr(pred, "trackers")
                if hasattr(pred, "vid_path"):
                    pred.vid_path = [None]
        except Exception:
            pass
        if self.memory_bank is not None:
            self.memory_bank.reset()
