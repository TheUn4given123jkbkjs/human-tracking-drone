"""
Module điều phối thuật toán theo dõi đa đối tượng (Multi-Object Tracking - MOT) cho UAV.
Tích hợp nâng cấp: Appearance Memory Bank chống phân mảnh quỹ đạo và nhảy ID.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import torch

from src.config import (
    TRACKER_REGISTRY,
    DEFAULT_TRACKER,
    DEFAULT_REID_BACKEND,
    DEFAULT_ADAPTIVE_EXTRACTION,
    DEFAULT_MAX_LOST_FRAMES,
    DEFAULT_MAX_LOST_SEC,
    DEFAULT_LOCKED_LOST_SEC,
)
from src.detector import UAVDetector
from src.memory import AppearanceMemoryBank


class _SharedGMCAdapter:
    """
    Bộ điều hợp chia sẻ ma trận affine 2x3 từ GlobalMotionEstimator song song vào BoT-SORT
    để tuyệt đối không chạy trùng 2 lần Optical Flow trên cùng 1 khung hình (WP46.1).
    """

    def __init__(self):
        self.method = "shared_gme"
        self._pending_future = None
        self._pending_matrix: Optional[np.ndarray] = None
        self._identity = np.eye(2, 3, dtype=np.float32)

    def set_pending(self, gmc_matrix: Optional[np.ndarray] = None, gmc_future: Any = None):
        self._pending_matrix = gmc_matrix
        self._pending_future = gmc_future

    def apply(self, raw_frame: np.ndarray, detections: Any = None) -> np.ndarray:
        if self._pending_future is not None:
            try:
                res = self._pending_future.result()
                if isinstance(res, tuple) and len(res) >= 5 and res[4] is not None:
                    mat = np.asarray(res[4], dtype=np.float32)
                    if mat.shape == (2, 3) and np.all(np.isfinite(mat)):
                        return mat
            except Exception:
                pass
        if self._pending_matrix is not None:
            mat = np.asarray(self._pending_matrix, dtype=np.float32)
            if mat.shape == (2, 3) and np.all(np.isfinite(mat)):
                return mat
        return self._identity.copy()

    def reset_params(self):
        self._pending_future = None
        self._pending_matrix = None


class _OSNetBoTSORTEncoder:
    """
    Bộ trích xuất ngoại hình tiêm trực tiếp vào `BOTSORT.encoder`, tái sử dụng OSNet CUDA Graph
    của `AppearanceMemoryBank` và lưu cache vector theo bbox để Memory Bank dùng lại (0 tính trùng, WP46.2).
    """

    def __init__(self, extractor: Any):
        self.extractor = extractor
        self.last_cache: Dict[Tuple[int, int, int, int], np.ndarray] = {}

    def clear_cache(self):
        self.last_cache.clear()

    def __call__(self, img: np.ndarray, bboxes: np.ndarray) -> List[np.ndarray]:
        self.last_cache.clear()
        if img is None or bboxes is None or len(bboxes) == 0:
            return []
        fh, fw = img.shape[:2]
        xyxy_boxes: List[Tuple[int, int, int, int]] = []
        for row in bboxes:
            cx, cy, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            x1 = max(0, min(fw - 1, int(round(cx - 0.5 * w))))
            y1 = max(0, min(fh - 1, int(round(cy - 0.5 * h))))
            x2 = max(x1 + 1, min(fw, int(round(cx + 0.5 * w))))
            y2 = max(y1 + 1, min(fh, int(round(cy + 0.5 * h))))
            xyxy_boxes.append((x1, y1, x2, y2))

        feats = self.extractor.extract_batch(img, xyxy_boxes)
        out: List[np.ndarray] = []
        for box, vec in zip(xyxy_boxes, feats):
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 1e-6:
                arr = arr / norm
            else:
                arr = np.zeros(max(1, int(getattr(self.extractor, "feature_dim", 512))), dtype=np.float32)
                arr[0] = 1.0
            self.last_cache[box] = arr
            out.append(arr)
        return out


class UAVTracker:
    """
    Lớp điều phối thuật toán theo dõi đa đối tượng (BoT-SORT / ByteTrack)
    kết hợp tầng Appearance Memory Bank để tái nhận diện (Re-ID) mục tiêu.
    """

    def __init__(
        self,
        detector: UAVDetector,
        tracker_type: str = DEFAULT_TRACKER,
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
        reid_arch: Optional[str] = None,
        naive_rgb_black_mask: bool = False,
    ):
        self.detector = detector
        self.tracker_type = tracker_type.lower()
        if self.tracker_type not in TRACKER_REGISTRY:
            raise ValueError(f"[!] Thuật toán '{tracker_type}' không hỗ trợ. Lựa chọn: {list(TRACKER_REGISTRY.keys())}")
        
        self.tracker_cfg = TRACKER_REGISTRY[self.tracker_type]
        self.use_memory = use_memory
        self.reid_backend = reid_backend
        self.reid_arch = reid_arch
        self.frame_idx = 0
        self.baseline_id_map: Dict[int, int] = {}
        self.next_baseline_id: int = 1
        self._gmc_adapter = _SharedGMCAdapter()
        self._botsort_encoder: Optional[_OSNetBoTSORTEncoder] = None
        self._botsort_hooked: bool = False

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
                reid_arch=reid_arch,
                naive_rgb_black_mask=naive_rgb_black_mask,
            )
            self._botsort_encoder = _OSNetBoTSORTEncoder(self.memory_bank.extractor)
            print(
                f"[*] [UAVTracker] Khởi tạo thuật toán: {self.tracker_type.upper()} "
                f"({self.tracker_cfg}) + [MEMORY ON: {self.memory_bank.extractor.backend_info}]"
            )
        else:
            self.memory_bank = None
            print(f"[*] [UAVTracker] Khởi tạo thuật toán: {self.tracker_type.upper()} ({self.tracker_cfg}) [MEMORY OFF]")

    def _ensure_botsort_hooks(self, frame: Optional[np.ndarray] = None):
        """Tiêm SharedGMCAdapter & OSNetBoTSORTEncoder vào thực thể BOTSORT của Ultralytics (WP46.1-46.2)."""
        if self.tracker_type != "botsort":
            return
        pred = getattr(self.detector.model, "predictor", None)
        trackers = getattr(pred, "trackers", None) if pred is not None else None
        if not trackers:
            return
        tr = trackers[0]
        if getattr(tr, "_uav_hooks_attached", False):
            self._botsort_hooked = True
            return
        if hasattr(tr, "gmc"):
            tr.gmc = self._gmc_adapter
        if self._botsort_encoder is not None and hasattr(tr, "encoder") and hasattr(tr, "args"):
            tr.encoder = self._botsort_encoder
            tr.args.with_reid = True
            # Backfill smooth_feat cho các BOTrack vừa khởi tạo ở frame 1 (trước khi bật with_reid=True)
            if frame is not None:
                for pool_name in ("tracked_stracks", "lost_stracks"):
                    pool = getattr(tr, pool_name, None) or []
                    missing = [st for st in pool if getattr(st, "smooth_feat", None) is None]
                    if missing:
                        xywhs = np.asarray([st.tlwh_to_xywh(st.tlwh) for st in missing], dtype=np.float32)
                        feats = self._botsort_encoder(frame, xywhs)
                        for st, fv in zip(missing, feats):
                            st.update_features(fv)
        setattr(tr, "_uav_hooks_attached", True)
        self._botsort_hooked = True

    @staticmethod
    def _extract_roi_masks(
        res: Any,
        xyxys: np.ndarray,
        orig_hw: Tuple[int, int],
    ) -> Tuple[List[Optional[np.ndarray]], List[Optional[float]]]:
        """
        Cắt mặt nạ thân người gọn theo từng ROI trực tiếp trên tensor `(N, mh, mw)` của `YOLO26n-seg`
        theo đúng tỉ lệ letterbox Ultralytics (không bung full-frame 1474×732 gây tốn RAM, WP49.2).
        """
        n = len(xyxys)
        masks_obj = getattr(res, "masks", None)
        if masks_obj is None or getattr(masks_obj, "data", None) is None or len(masks_obj.data) != n:
            return [None] * n, [None] * n

        fh, fw = int(orig_hw[0]), int(orig_hw[1])
        m_data = masks_obj.data
        mh, mw = int(m_data.shape[1]), int(m_data.shape[2])
        if fh <= 0 or fw <= 0 or mh <= 0 or mw <= 0:
            return [None] * n, [None] * n

        m_np = m_data.detach().cpu().numpy()
        gain = min(float(mh) / float(fh), float(mw) / float(fw))
        pad_x = (float(mw) - float(fw) * gain) * 0.5
        pad_y = (float(mh) - float(fh) * gain) * 0.5
        scale_norm = (1.0 / 255.0) if float(m_np.max()) > 1.5 else 1.0

        roi_masks: List[Optional[np.ndarray]] = []
        vis_ratios: List[Optional[float]] = []
        for idx, box in enumerate(xyxys):
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            mx1 = max(0, min(mw - 1, int(round(x1 * gain + pad_x))))
            my1 = max(0, min(mh - 1, int(round(y1 * gain + pad_y))))
            mx2 = max(mx1 + 1, min(mw, int(round(x2 * gain + pad_x))))
            my2 = max(my1 + 1, min(mh, int(round(y2 * gain + pad_y))))
            patch = m_np[idx, my1:my2, mx1:mx2]
            if patch.size >= 4:
                roi_masks.append(patch)
                vis_ratios.append(float(patch.mean()) * scale_norm)
            else:
                roi_masks.append(None)
                vis_ratios.append(None)
        return roi_masks, vis_ratios

    def track(
        self,
        frame: np.ndarray,
        frame_idx: Optional[int] = None,
        dt: Optional[float] = None,
        gmc_matrix: Optional[np.ndarray] = None,
        gmc_future: Any = None,
    ) -> Any:
        """
        Thực thi quy trình theo dõi trên khung hình kế tiếp.
        Truyền `dt` thực tế (giây) để đồng hồ Memory Bank lưu chuẩn theo giây bất biến theo FPS,
        và tùy chọn `gmc_matrix` / `gmc_future` để BoT-SORT tái sử dụng GMC không chạy trùng.
        """
        if frame_idx is not None:
            self.frame_idx = frame_idx
        else:
            self.frame_idx += 1

        self._gmc_adapter.set_pending(gmc_matrix=gmc_matrix, gmc_future=gmc_future)
        if self._botsort_encoder is not None:
            self._botsort_encoder.clear_cache()

        res = self.detector.track_safe(
            frame=frame,
            tracker_cfg=self.tracker_cfg,
            persist=True
        )
        if not self._botsort_hooked:
            self._ensure_botsort_hooks(frame)

        # Luôn gọi Memory Bank trên MỌI frame (kể cả frame 0 detection) để đồng hồ lost_elapsed_sec chính xác
        if self.use_memory and self.memory_bank is not None:
            raw_detections = []
            has_boxes = res.boxes is not None and res.boxes.id is not None and len(res.boxes.id) > 0
            if has_boxes:
                raw_ids = res.boxes.id.int().cpu().tolist()
                xyxys = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else [0.0] * len(raw_ids)
                roi_masks, vis_ratios = self._extract_roi_masks(res, xyxys, frame.shape[:2])
                for raw_id, xyxy, conf, r_mask, v_ratio in zip(raw_ids, xyxys, confs, roi_masks, vis_ratios):
                    x1, y1, x2, y2 = map(int, xyxy)
                    raw_detections.append({
                        "raw_id": raw_id,
                        "bbox": (x1, y1, x2, y2),
                        "conf": float(conf),
                        "mask": r_mask,
                        "mask_vis_ratio": v_ratio,
                    })

            precomputed = (
                dict(self._botsort_encoder.last_cache)
                if (self._botsort_encoder is not None and self._botsort_encoder.last_cache)
                else None
            )
            processed = self.memory_bank.process_frame(
                frame,
                self.frame_idx,
                raw_detections,
                dt=dt,
                precomputed_feats=precomputed,
            )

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
        self._botsort_hooked = False
        self._gmc_adapter.reset_params()
        if self._botsort_encoder is not None:
            self._botsort_encoder.clear_cache()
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
