"""
Tầng Model — Điều phối thuật toán theo dõi đa đối tượng (BoT-SORT / ByteTrack) cho UAV,
kết hợp chia sẻ GMC song song, cắt ROI mask trực tiếp trên GPU và cầu nối Appearance Memory Bank.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch

from src.config import (
    DEFAULT_ADAPTIVE_EXTRACTION, DEFAULT_LOCK_FOCUS_MODE, DEFAULT_LOCKED_LOST_SEC,
    DEFAULT_MAX_LOST_FRAMES, DEFAULT_MAX_LOST_SEC, DEFAULT_MAX_PROTOTYPES,
    DEFAULT_NEW_TRACK_INIT_FRAMES, DEFAULT_REID_BACKEND, DEFAULT_TRACKER,
    resolve_reid_weights, resolve_tracker_config,
)
from src.models.detector import UAVDetector
from src.models.geometry import cxcywh_to_xyxy
from src.models.reid.features import AppearanceFeatureExtractor
from src.models.reid.memory_bank import AppearanceMemoryBank
from src.models.stabilizer.gmc import SharedGMCAdapter as _SharedGMCAdapter


class _OSNetBoTSORTEncoder:
    """
    Bộ trích xuất ngoại hình tiêm trực tiếp vào `BOTSORT.encoder`, tái sử dụng OSNet CUDA Graph
    của `AppearanceMemoryBank` và lưu cache vector theo bbox (WP46.2).
    """

    def __init__(self, extractor: Any):
        self.extractor = extractor
        self.last_cache: Dict[Tuple[int, int, int, int], np.ndarray] = {}

    def clear_cache(self) -> None:
        self.last_cache.clear()

    def __call__(self, img: np.ndarray, bboxes: np.ndarray) -> List[np.ndarray]:
        self.last_cache.clear()
        if img is None or bboxes is None or len(bboxes) == 0:
            return []
        shape_hw = img.shape[:2]
        xyxy_boxes: List[Tuple[int, int, int, int]] = []
        for row in bboxes:
            x1, y1, x2, y2 = cxcywh_to_xyxy(float(row[0]), float(row[1]), float(row[2]), float(row[3]), shape_hw)
            ix1, iy1 = int(round(x1)), int(round(y1))
            ix2, iy2 = max(ix1 + 1, int(round(x2))), max(iy1 + 1, int(round(y2)))
            xyxy_boxes.append((ix1, iy1, ix2, iy2))

        feats = self.extractor.extract_batch(img, xyxy_boxes)
        out: List[np.ndarray] = []
        feat_dim = max(1, int(getattr(self.extractor, "feature_dim", 512)))
        for box, vec in zip(xyxy_boxes, feats):
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 1e-6:
                arr = arr / norm
            else:
                arr = np.zeros(feat_dim, dtype=np.float32)
                arr[0] = 1.0
            self.last_cache[box] = arr
            out.append(arr)
        return out


class UAVTracker:
    """Lớp điều phối BoT-SORT / ByteTrack kết hợp tầng Appearance Memory Bank 5 tầng."""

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
        botsort_with_reid: bool = False,
        configs_dir: Optional[str | Path] = None,
        models_dir: Optional[str | Path] = None,
        attention_mode: str = "mini_attn",
        max_history: int = DEFAULT_MAX_PROTOTYPES,
        lock_focus_mode: str = DEFAULT_LOCK_FOCUS_MODE,
        new_track_init_frames: int = DEFAULT_NEW_TRACK_INIT_FRAMES,
    ):
        self.detector = detector
        self.tracker_type = str(tracker_type).strip().lower()
        self.tracker_cfg = resolve_tracker_config(self.tracker_type, configs_dir=configs_dir)
        self.use_memory, self.reid_backend, self.reid_arch = use_memory, reid_backend, reid_arch
        self.botsort_with_reid = bool(botsort_with_reid)
        self.frame_idx, self.baseline_id_map, self.next_baseline_id = 0, {}, 1
        self._gmc_adapter = _SharedGMCAdapter()
        self._botsort_encoder: Optional[_OSNetBoTSORTEncoder] = None
        self._botsort_hooked: bool = False

        if self.use_memory:
            eff_models = models_dir if models_dir is not None else getattr(detector, "_explicit_models_dir", None)
            custom_ext, resolved_arch = self._build_custom_extractor(
                reid_backend, reid_arch, naive_rgb_black_mask, eff_models
            )
            self.reid_arch = resolved_arch
            self.memory_bank: Optional[AppearanceMemoryBank] = AppearanceMemoryBank(
                feature_extractor=custom_ext,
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
                reid_arch=resolved_arch,
                naive_rgb_black_mask=naive_rgb_black_mask,
                max_history=int(max_history),
                attention_mode=str(attention_mode),
                lock_focus_mode=str(lock_focus_mode),
                new_track_init_frames=int(new_track_init_frames),
            )
            self._botsort_encoder = _OSNetBoTSORTEncoder(self.memory_bank.extractor)
            print(
                f"[*] [UAVTracker] Khởi tạo thuật toán: {self.tracker_type.upper()} "
                f"({self.tracker_cfg}) + [MEMORY ON: {self.memory_bank.extractor.backend_info}]"
            )
        else:
            self.memory_bank = None
            print(f"[*] [UAVTracker] Khởi tạo thuật toán: {self.tracker_type.upper()} ({self.tracker_cfg}) [MEMORY OFF]")

    @staticmethod
    def _build_custom_extractor(
        reid_backend: str,
        reid_arch: Optional[str],
        naive_rgb_black_mask: bool,
        models_dir: Optional[str | Path],
    ) -> Tuple[Optional[AppearanceFeatureExtractor], Optional[str]]:
        """Tạo AppearanceFeatureExtractor dùng trọng số từ models_dir / UAVEYES_MODELS_DIR nếu được đặt."""
        has_custom = (
            (models_dir is not None and str(models_dir).strip() != "")
            or bool(os.environ.get("UAVEYES_MODELS_DIR", "").strip())
        )
        if not has_custom:
            return None, reid_arch
        resolved_arch, weights_path = resolve_reid_weights(arch=reid_arch, models_dir=models_dir)
        ext = AppearanceFeatureExtractor(
            backend=reid_backend,
            reid_weights=weights_path,
            reid_arch=resolved_arch,
            naive_rgb_black_mask=naive_rgb_black_mask,
        )
        return ext, resolved_arch

    def _ensure_botsort_hooks(self, frame: Optional[np.ndarray] = None) -> None:
        """Tiêm SharedGMCAdapter & OSNetBoTSORTEncoder vào thực thể BOTSORT của Ultralytics."""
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
            tr.args.with_reid = bool(self.botsort_with_reid)
            if self.botsort_with_reid and frame is not None:
                for pool_name in ("tracked_stracks", "lost_stracks"):
                    pool = getattr(tr, pool_name, None) or []
                    missing = [st for st in pool if getattr(st, "smooth_feat", None) is None]
                    if missing:
                        xywhs = np.asarray([st.tlwh_to_xywh(st.tlwh) for st in missing], dtype=np.float32)
                        for st, fv in zip(missing, self._botsort_encoder(frame, xywhs)):
                            st.update_features(fv)
        setattr(tr, "_uav_hooks_attached", True)
        self._botsort_hooked = True

    @staticmethod
    def _extract_roi_masks(
        res: Any,
        xyxys: np.ndarray,
        orig_hw: Tuple[int, int],
    ) -> Tuple[List[Optional[np.ndarray]], List[Optional[float]]]:
        """Đồng bộ GPU -> CPU đúng 1 lần duy nhất O(1) trên vùng bao union của các ROI, rồi cắt bằng NumPy view."""
        n = len(xyxys)
        if n == 0:
            return [], []
        masks_obj = getattr(res, "masks", None)
        if masks_obj is None or getattr(masks_obj, "data", None) is None or len(masks_obj.data) != n:
            return [None] * n, [None] * n

        fh, fw = int(orig_hw[0]), int(orig_hw[1])
        m_data = masks_obj.data
        mh, mw = int(m_data.shape[1]), int(m_data.shape[2])
        if fh <= 0 or fw <= 0 or mh <= 0 or mw <= 0:
            return [None] * n, [None] * n

        gain = min(float(mh) / float(fh), float(mw) / float(fw))
        pad_x = (float(mw) - float(fw) * gain) * 0.5
        pad_y = (float(mh) - float(fh) * gain) * 0.5

        coords: List[Tuple[int, int, int, int]] = []
        ux1, uy1, ux2, uy2 = mw, mh, 0, 0
        for box in xyxys:
            mx1 = max(0, min(mw - 1, int(round(float(box[0]) * gain + pad_x))))
            my1 = max(0, min(mh - 1, int(round(float(box[1]) * gain + pad_y))))
            mx2 = max(mx1 + 1, min(mw, int(round(float(box[2]) * gain + pad_x))))
            my2 = max(my1 + 1, min(mh, int(round(float(box[3]) * gain + pad_y))))
            coords.append((mx1, my1, mx2, my2))
            ux1, uy1 = min(ux1, mx1), min(uy1, my1)
            ux2, uy2 = max(ux2, mx2), max(uy2, my2)

        m_union = m_data[:, uy1:uy2, ux1:ux2]
        m_np = m_union.detach().cpu().numpy() if isinstance(m_union, torch.Tensor) else np.asarray(m_union)

        roi_masks: List[Optional[np.ndarray]] = []
        vis_ratios: List[Optional[float]] = []
        for idx, (mx1, my1, mx2, my2) in enumerate(coords):
            patch = m_np[idx, my1 - uy1 : my2 - uy1, mx1 - ux1 : mx2 - ux1]
            if patch.size >= 4:
                scale = (1.0 / 255.0) if float(patch.max()) > 1.5 else 1.0
                roi_masks.append(patch)
                vis_ratios.append(float(patch.mean()) * scale)
            else:
                roi_masks.append(None)
                vis_ratios.append(None)
        return roi_masks, vis_ratios

    @staticmethod
    def _unpack_tracked_boxes(boxes: Any) -> Tuple[List[int], np.ndarray, np.ndarray]:
        """Đồng bộ GPU -> CPU đúng 1 lần duy nhất cho toàn bộ tensor `boxes.data`."""
        data = getattr(boxes, "data", None)
        if isinstance(data, torch.Tensor) and data.ndim == 2 and data.shape[1] >= 7:
            arr = data.detach().cpu().numpy()
            return arr[:, 4].astype(np.int64).tolist(), arr[:, :4], arr[:, 5]
        raw_ids = boxes.id.int().cpu().tolist()
        xyxys = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.zeros(len(raw_ids), dtype=np.float32)
        return raw_ids, xyxys, confs

    @staticmethod
    def _rewrite_box_ids(res: Any, new_ids: List[int]) -> None:
        if res.boxes is not None and getattr(res.boxes, "data", None) is not None and len(new_ids) == len(res.boxes.data):
            new_data = res.boxes.data.clone()
            new_data[:, 4] = torch.tensor(new_ids, dtype=new_data.dtype, device=new_data.device)
            res.boxes.data = new_data

    @staticmethod
    def _compute_pan_mag(gmc_matrix: Optional[np.ndarray], gmc_future: Any) -> float:
        if gmc_future is not None:
            try:
                if (not hasattr(gmc_future, "done")) or gmc_future.done():
                    res = gmc_future.result()
                    if isinstance(res, tuple) and len(res) >= 2:
                        dx, dy = float(res[0]), float(res[1])
                        if math.isfinite(dx) and math.isfinite(dy):
                            return float(math.hypot(dx, dy))
                    if isinstance(res, tuple) and len(res) >= 5 and res[4] is not None:
                        gmc_matrix = res[4]
            except Exception:
                pass
        if gmc_matrix is not None:
            try:
                mat = np.asarray(gmc_matrix, dtype=np.float32)
                if mat.shape == (2, 3) and np.all(np.isfinite(mat)):
                    return float(math.hypot(float(mat[0, 2]), float(mat[1, 2])))
            except Exception:
                pass
        return 0.0

    def _track_with_memory(self, frame: np.ndarray, res: Any, dt: Optional[float], pan_mag: float = 0.0) -> None:
        assert self.memory_bank is not None
        raw_detections: List[Dict[str, Any]] = []
        has_boxes = res.boxes is not None and res.boxes.id is not None and len(res.boxes.id) > 0
        if has_boxes:
            raw_ids, xyxys, confs = self._unpack_tracked_boxes(res.boxes)
            roi_masks, vis_ratios = self._extract_roi_masks(res, xyxys, frame.shape[:2])
            for raw_id, xyxy, conf, r_mask, v_ratio in zip(raw_ids, xyxys, confs, roi_masks, vis_ratios):
                x1, y1, x2, y2 = map(int, xyxy)
                raw_detections.append({
                    "raw_id": int(raw_id),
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
            frame, self.frame_idx, raw_detections, dt=dt, precomputed_feats=precomputed, pan_mag=pan_mag
        )
        if has_boxes:
            self._rewrite_box_ids(res, [p["track_id"] for p in processed])

        res.memory_processed = processed
        res.reacquired_this_frame = [p for p in processed if p.get("reacquired", False)]
        res.memory_events = list(getattr(self.memory_bank, "last_frame_events", []))
        res.promoted_track_ids = list(getattr(self.memory_bank, "last_promoted_ids", []))

    def _track_baseline(self, res: Any) -> None:
        if res.boxes is not None and res.boxes.id is not None and len(res.boxes.id) > 0:
            raw_ids, _, _ = self._unpack_tracked_boxes(res.boxes)
            clean_ids: List[int] = []
            for rid in raw_ids:
                if rid not in self.baseline_id_map:
                    if len(self.baseline_id_map) >= 4096:
                        self.baseline_id_map.pop(next(iter(self.baseline_id_map)), None)
                    self.baseline_id_map[rid] = self.next_baseline_id
                    self.next_baseline_id += 1
                clean_ids.append(self.baseline_id_map[rid])
            self._rewrite_box_ids(res, clean_ids)

        res.memory_processed = []
        res.reacquired_this_frame = []
        res.memory_events = []
        res.promoted_track_ids = []

    def track(
        self,
        frame: np.ndarray,
        frame_idx: Optional[int] = None,
        dt: Optional[float] = None,
        gmc_matrix: Optional[np.ndarray] = None,
        gmc_future: Any = None,
    ) -> Any:
        """Thực thi quy trình theo dõi trên khung hình kế tiếp (kèm đồng hồ thực `dt` & chia sẻ GMC)."""
        self.frame_idx = frame_idx if frame_idx is not None else (self.frame_idx + 1)
        self._gmc_adapter.set_pending(gmc_matrix=gmc_matrix, gmc_future=gmc_future)
        if self._botsort_encoder is not None:
            self._botsort_encoder.clear_cache()

        res = self.detector.track_safe(frame=frame, tracker_cfg=self.tracker_cfg, persist=True)
        if not self._botsort_hooked:
            self._ensure_botsort_hooks(frame)

        if self.use_memory and self.memory_bank is not None:
            pan_mag = self._compute_pan_mag(gmc_matrix=gmc_matrix, gmc_future=gmc_future)
            self._track_with_memory(frame, res, dt, pan_mag=pan_mag)
        else:
            self._track_baseline(res)
        return res

    def reset(self) -> None:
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
