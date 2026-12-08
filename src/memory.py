"""
Module Quản lý Bộ nhớ Ngoại hình Đa Góc Nhìn (Diversity-Gated Multi-Prototype Memory Bank)
cho UAV Human Tracking.

Cơ sở khoa học:
- LookOut! (Sayed et al., ACM TOG 2022, Vol. 41, No. 3, DOI: 10.1145/3506693): lấy cảm hứng từ
  khái niệm appearance-encoding gallery lưu trữ đa góc nhìn; nhóm đề xuất cơ chế Diversity-Gated
  Add-Merge-Evict (K=10) trên vector 864-D 3D HSV Histogram (Adaptive Vertical/Radial) tối ưu CPU.
- StrongSORT (Du et al., IEEE TMM 2023) & Deep OC-SORT (Maggiolino et al., 2023):
  khóa cập nhật đặc trưng khi che khuất / độ tin cậy thấp để chống ô nhiễm bộ nhớ.

Cơ chế chính (WP14, WP22-WP23):
1. Lưu trữ tối đa K=10 Prototype góc nhìn theo quy tắc Add-Merge-Evict (kèm `anchor_frame_idx`
   chỉ đúng số thứ tự frame đại diện góc nhìn đó để truy vết trực tiếp trên Debug Monitor).
2. 4 chốt chống trôi / chống cướp ID & Ping-Pong:
   - Clean-Only Gate (không chồng lấn & conf >= 0.40).
   - Inter-Track Margin Gate (giống mình hơn mọi track active khác >= 0.05).
   - 2-Frame Consistency Gate (góc nhìn mới phải lặp ổn định >= 0.72 ở 2 frame sạch liên tiếp).
   - Scale-Aware Spatial Gate & khóa chống nhảy REMAP_CHANGE trên cùng raw_id + khử song sinh.
3. Chấm điểm Re-ID: 80% Top-1 Prototype + 20% Mean Feature (kết hợp Part-Based Top-2/3).
4. Lưu giữ bộ nhớ theo đồng hồ thực (10.0s track thường / 30.0s mục tiêu khóa), bất biến theo FPS.
"""

from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.features import AppearanceFeatureExtractor
from src.config import (
    DEFAULT_SIM_THRESH,
    DEFAULT_PARTIAL_SIM_THRESH,
    DEFAULT_MAX_LOST_FRAMES,
    DEFAULT_MAX_LOST_SEC,
    DEFAULT_LOCKED_LOST_SEC,
    DEFAULT_ADAPTIVE_EXTRACTION,
    DEFAULT_FEATURE_UPDATE_INTERVAL,
    DEFAULT_PROXIMITY_THRESH,
    DEFAULT_LOW_CONF_THRESH,
    DEFAULT_MAX_PROTOTYPES,
    DEFAULT_PROTO_DUP_THRESH,
    DEFAULT_PROTO_MIN_THRESH,
    DEFAULT_PROTO_CLEAN_CONF,
    DEFAULT_PROTO_INTER_MARGIN,
    DEFAULT_PROTO_CONSIST_SIM,
)


@dataclass
class _Prototype:
    """Một góc nhìn đại diện (Prototype) gắn trực tiếp với `anchor_frame_idx` gốc."""
    vector: np.ndarray
    anchor_frame_idx: int
    last_seen_frame: int
    last_seen_ts: float
    count: int = 1
    slicing_mode: str = "vertical"


class TrackMemory:
    """
    Lưu trữ thông tin lịch sử không gian - thời gian và ngân hàng K Prototype đa góc nhìn
    của một đối tượng.
    """

    def __init__(
        self,
        track_id: int,
        initial_feature: np.ndarray,
        initial_bbox: Tuple[int, int, int, int],
        frame_idx: int,
        max_history: int = DEFAULT_MAX_PROTOTYPES,
        ema_alpha: float = 0.25,
        slicing_mode: str = "vertical",
        proto_dup_thresh: float = DEFAULT_PROTO_DUP_THRESH,
        proto_min_thresh: float = DEFAULT_PROTO_MIN_THRESH,
        proto_consist_sim: float = DEFAULT_PROTO_CONSIST_SIM,
    ):
        self.track_id = track_id
        self.max_prototypes = max(1, int(max_history))
        self.max_history = self.max_prototypes
        self.ema_alpha = float(ema_alpha)
        self.slicing_mode = slicing_mode
        self.proto_dup_thresh = float(proto_dup_thresh)
        self.proto_min_thresh = float(proto_min_thresh)
        self.proto_consist_sim = float(proto_consist_sim)

        now_ts = time.monotonic()
        self.prototypes: List[_Prototype] = []
        if initial_feature is not None and initial_feature.size > 0:
            self.prototypes.append(
                _Prototype(
                    vector=initial_feature.copy(),
                    anchor_frame_idx=int(frame_idx),
                    last_seen_frame=int(frame_idx),
                    last_seen_ts=now_ts,
                    count=1,
                    slicing_mode=slicing_mode,
                )
            )
            self.mean_feature: np.ndarray = initial_feature.copy()
        else:
            self.mean_feature = np.array([], dtype=np.float32)

        # Bộ đệm chờ xác nhận 2-Frame Consistency cho góc nhìn mới
        self._pending_proto: Optional[Tuple[np.ndarray, int, str]] = None

        self.last_bbox: Tuple[int, int, int, int] = initial_bbox
        self.last_center: Tuple[float, float] = self._calc_center(initial_bbox)
        self.last_aspect_ratio: float = self._calc_aspect_ratio(initial_bbox)
        self.last_box_size: float = self._calc_box_size(initial_bbox)
        self.last_seen_frame: int = frame_idx
        self.first_seen_frame: int = frame_idx
        self.last_feat_frame: int = frame_idx

        # Observation-Centric Momentum (OCM)
        self.center_history: deque = deque(maxlen=15)
        self.center_history.append((self.last_center, frame_idx))
        self.velocity: Tuple[float, float] = (0.0, 0.0)
        self.speed: float = 0.0
        self.heading_angle: float = 0.0

        self.hits: int = 1
        self.lost_frames: int = 0
        self.lost_elapsed_sec: float = 0.0
        self.age: int = 1
        self.is_locked: bool = False
        self.was_ema_locked: bool = False

    @property
    def feature_history(self) -> List[np.ndarray]:
        """Tương thích ngược: trả danh sách vector của các Prototype hiện có."""
        return [p.vector for p in self.prototypes]

    @staticmethod
    def _calc_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @staticmethod
    def _calc_aspect_ratio(bbox: Tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = bbox
        return max(1.0, float(y2 - y1)) / max(1.0, float(x2 - x1))

    @staticmethod
    def _calc_box_size(bbox: Tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = bbox
        return float(np.sqrt(max(1.0, float(x2 - x1) * float(y2 - y1))))

    def _update_mean_feature(self, feat: np.ndarray, alpha: Optional[float] = None):
        a = self.ema_alpha if alpha is None else float(alpha)
        if self.mean_feature.size > 0:
            self.mean_feature = (1.0 - a) * self.mean_feature + a * feat
            norm = float(np.linalg.norm(self.mean_feature))
            if norm > 1e-6:
                self.mean_feature /= norm
        else:
            self.mean_feature = feat.copy()

    def _merge_most_redundant_pair(self) -> Tuple[int, int, int]:
        """Khi đầy K slot, gộp cặp 2 prototype giống nhau nhất để giữ tối đa độ phủ góc nhìn."""
        n = len(self.prototypes)
        best_i, best_j, best_s = 0, 1, -1.0
        for i in range(n):
            vi = self.prototypes[i].vector
            for j in range(i + 1, n):
                s = AppearanceFeatureExtractor.cosine_similarity(vi, self.prototypes[j].vector)
                if s > best_s:
                    best_s = s
                    best_i, best_j = i, j
        pa, pb = self.prototypes[best_i], self.prototypes[best_j]
        total_c = pa.count + pb.count
        merged_vec = (pa.vector * pa.count + pb.vector * pb.count) / float(max(1, total_c))
        norm = float(np.linalg.norm(merged_vec))
        if norm > 1e-6:
            merged_vec /= norm
        # Giữ anchor_frame_idx của prototype đại diện nhiều frame hơn
        keep_anchor = pa.anchor_frame_idx if pa.count >= pb.count else pb.anchor_frame_idx
        keep_mode = pa.slicing_mode if pa.count >= pb.count else pb.slicing_mode
        a_f, b_f = pa.anchor_frame_idx, pb.anchor_frame_idx
        self.prototypes[best_i] = _Prototype(
            vector=merged_vec,
            anchor_frame_idx=keep_anchor,
            last_seen_frame=max(pa.last_seen_frame, pb.last_seen_frame),
            last_seen_ts=max(pa.last_seen_ts, pb.last_seen_ts),
            count=total_c,
            slicing_mode=keep_mode,
        )
        self.prototypes.pop(best_j)
        return a_f, b_f, keep_anchor

    def _update_prototype_bank(
        self,
        feature: np.ndarray,
        frame_idx: int,
        slicing_mode: str,
        other_active_max_sim: float = 0.0,
        inter_margin: float = DEFAULT_PROTO_INTER_MARGIN,
    ) -> Optional[Dict[str, Any]]:
        """
        Quy trình Band-Pass Add-Merge-Evict 3 vùng ngưỡng:
          - >= dup_thresh (0.85): Merge EMA vào prototype gần nhất (0 tốn slot).
          - [min_thresh, dup_thresh) (0.45..0.85): Yêu cầu 2-Frame Consistency -> Add (hoặc Evict-Merge khi đầy K).
          - < min_thresh (0.45): Ngoại lai -> Từ chối nạp.
        """
        now_ts = time.monotonic()
        if not self.prototypes:
            self.prototypes.append(
                _Prototype(
                    vector=feature.copy(),
                    anchor_frame_idx=int(frame_idx),
                    last_seen_frame=int(frame_idx),
                    last_seen_ts=now_ts,
                    count=1,
                    slicing_mode=slicing_mode,
                )
            )
            self._update_mean_feature(feature, alpha=1.0)
            self.last_feat_frame = frame_idx
            return {
                "type": "PROTO_ADD",
                "f": frame_idx,
                "track_id": self.track_id,
                "anchor_frame": frame_idx,
                "detail": f"#{self.track_id} init proto 1/{self.max_prototypes} (anchor=f{frame_idx}, mode={slicing_mode})",
            }

        best_k = 0
        s_max = -1.0
        for idx_p, p in enumerate(self.prototypes):
            s = AppearanceFeatureExtractor.cosine_similarity(feature, p.vector)
            if s > s_max:
                s_max = s
                best_k = idx_p

        # Chốt Inter-Track Margin: nếu mẫu sạch này giống một người active KHÁC hơn chính mình -> chặn!
        if other_active_max_sim > 0.0 and s_max < (other_active_max_sim + inter_margin):
            self._pending_proto = None
            return {
                "type": "PROTO_REJECT",
                "f": frame_idx,
                "track_id": self.track_id,
                "detail": f"#{self.track_id} chặn góc nhìn (inter-track margin: self={s_max:.2f} vs other={other_active_max_sim:.2f})",
            }

        # Vùng 1: Trùng góc nhìn (>= 0.85) -> Merge EMA tinh luyện prototype gần nhất
        if s_max >= self.proto_dup_thresh:
            p = self.prototypes[best_k]
            w = max(0.08, min(self.ema_alpha, 1.0 / float(p.count + 1)))
            p.vector = (1.0 - w) * p.vector + w * feature
            norm = float(np.linalg.norm(p.vector))
            if norm > 1e-6:
                p.vector /= norm
            p.count += 1
            p.last_seen_frame = int(frame_idx)
            p.last_seen_ts = now_ts
            self._update_mean_feature(feature, alpha=0.15)
            self.last_feat_frame = frame_idx
            self._pending_proto = None
            return None

        # Vùng 3: Ngoại lai đột ngột (< 0.45) -> Từ chối nạp để chống trôi/nhảy nhầm người
        if s_max < self.proto_min_thresh:
            self._pending_proto = None
            return {
                "type": "PROTO_REJECT",
                "f": frame_idx,
                "track_id": self.track_id,
                "detail": f"#{self.track_id} chặn ngoại lai (s_max={s_max:.2f} < {self.proto_min_thresh:.2f})",
            }

        # Vùng 2: Góc nhìn mới hợp lệ (0.45 .. 0.85) -> Kiểm tra 2-Frame Consistency Gate
        if self._pending_proto is None:
            self._pending_proto = (feature.copy(), int(frame_idx), slicing_mode)
            return None

        pend_vec, pend_frame, _ = self._pending_proto
        s_cons = AppearanceFeatureExtractor.cosine_similarity(feature, pend_vec)
        if s_cons >= self.proto_consist_sim and (frame_idx - pend_frame) <= 18:
            new_vec = 0.5 * pend_vec + 0.5 * feature
            norm = float(np.linalg.norm(new_vec))
            if norm > 1e-6:
                new_vec /= norm
            self._pending_proto = None
            self.last_feat_frame = frame_idx
            self._update_mean_feature(new_vec, alpha=0.15)

            if len(self.prototypes) >= self.max_prototypes:
                a_f, b_f, keep_f = self._merge_most_redundant_pair()
                self.prototypes.append(
                    _Prototype(
                        vector=new_vec,
                        anchor_frame_idx=int(frame_idx),
                        last_seen_frame=int(frame_idx),
                        last_seen_ts=now_ts,
                        count=2,
                        slicing_mode=slicing_mode,
                    )
                )
                return {
                    "type": "PROTO_MERGE",
                    "f": frame_idx,
                    "track_id": self.track_id,
                    "anchor_frame": frame_idx,
                    "detail": (
                        f"#{self.track_id} đầy {self.max_prototypes}/{self.max_prototypes}: "
                        f"gộp f{a_f}+f{b_f}→f{keep_f}, thêm góc mới anchor=f{frame_idx} (s_prev={s_max:.2f})"
                    ),
                }

            self.prototypes.append(
                _Prototype(
                    vector=new_vec,
                    anchor_frame_idx=int(frame_idx),
                    last_seen_frame=int(frame_idx),
                    last_seen_ts=now_ts,
                    count=2,
                    slicing_mode=slicing_mode,
                )
            )
            return {
                "type": "PROTO_ADD",
                "f": frame_idx,
                "track_id": self.track_id,
                "anchor_frame": frame_idx,
                "detail": (
                    f"#{self.track_id} thêm góc nhìn {len(self.prototypes)}/{self.max_prototypes} "
                    f"(anchor=f{frame_idx}, s_prev={s_max:.2f}, cons={s_cons:.2f})"
                ),
            }

        # Chưa nhất quán -> thay ứng viên chờ bằng mẫu hiện tại
        self._pending_proto = (feature.copy(), int(frame_idx), slicing_mode)
        return None

    def update(
        self,
        feature: Optional[np.ndarray],
        bbox: Tuple[int, int, int, int],
        frame_idx: int,
        allow_feature_update: bool = True,
        slicing_mode: Optional[str] = None,
        other_active_max_sim: float = 0.0,
        inter_margin: float = DEFAULT_PROTO_INTER_MARGIN,
    ) -> Optional[Dict[str, Any]]:
        """Cập nhật quỹ đạo + ngân hàng Prototype đa góc nhìn (khóa hoàn toàn khi bị che khuất)."""
        proto_event = None
        if feature is not None and feature.size > 0 and (allow_feature_update or self.mean_feature.size == 0):
            mode_use = slicing_mode or self.slicing_mode
            if self.mean_feature.size == 0:
                self.slicing_mode = mode_use
            proto_event = self._update_prototype_bank(
                feature,
                frame_idx=frame_idx,
                slicing_mode=mode_use,
                other_active_max_sim=other_active_max_sim,
                inter_margin=inter_margin,
            )
        elif not allow_feature_update:
            self._pending_proto = None

        new_center = self._calc_center(bbox)
        dt = max(1, frame_idx - self.last_seen_frame)

        vx = (new_center[0] - self.last_center[0]) / float(dt)
        vy = (new_center[1] - self.last_center[1]) / float(dt)

        if self.hits > 1:
            self.velocity = (0.7 * self.velocity[0] + 0.3 * vx, 0.7 * self.velocity[1] + 0.3 * vy)
        else:
            self.velocity = (vx, vy)

        self.speed = float(np.hypot(self.velocity[0], self.velocity[1]))
        if self.speed > 0.5:
            self.heading_angle = float(np.arctan2(self.velocity[1], self.velocity[0]))

        self.last_bbox = bbox
        self.last_center = new_center
        self.last_aspect_ratio = self._calc_aspect_ratio(bbox)
        self.last_box_size = self._calc_box_size(bbox)
        self.center_history.append((new_center, frame_idx))
        self.last_seen_frame = frame_idx
        self.lost_frames = 0
        self.lost_elapsed_sec = 0.0
        self.hits += 1
        self.age = frame_idx - self.first_seen_frame + 1
        return proto_event

    def predict_center(self, target_frame_idx: int, max_extrap_frames: int = 30) -> Tuple[float, float]:
        """Dự phóng vị trí tâm đối tượng theo vector quán tính thực tế (OCM có chặn trần)."""
        dt = min(max_extrap_frames, max(0, target_frame_idx - self.last_seen_frame))
        pred_x = self.last_center[0] + self.velocity[0] * dt
        pred_y = self.last_center[1] + self.velocity[1] * dt
        return (pred_x, pred_y)

    def compute_part_similarity_detailed(self, candidate_feature: np.ndarray) -> Tuple[float, float, int]:
        """
        Chấm điểm Re-ID chuẩn 80% Top-1 Prototype + 20% Mean Feature (Part-Based Top-2/3).
        Trả về (sim_global, sim_top2, best_proto_anchor_frame).
        """
        if candidate_feature is None or candidate_feature.size == 0 or self.mean_feature.size == 0:
            return 0.0, 0.0, -1

        sim_g_mean, sim_p_mean, _ = AppearanceFeatureExtractor.part_similarity(
            candidate_feature, self.mean_feature
        )
        sim_g_max = sim_g_mean
        sim_p_max = sim_p_mean
        best_anchor = self.first_seen_frame

        if self.prototypes:
            sim_g_max = 0.0
            sim_p_max = 0.0
            for p in self.prototypes:
                sg, sp, _ = AppearanceFeatureExtractor.part_similarity(candidate_feature, p.vector)
                if sg > sim_g_max:
                    sim_g_max = sg
                if sp > sim_p_max:
                    sim_p_max = sp
                    best_anchor = p.anchor_frame_idx

        return (
            0.80 * sim_g_max + 0.20 * sim_g_mean,
            0.80 * sim_p_max + 0.20 * sim_p_mean,
            int(best_anchor),
        )

    def compute_part_similarity(self, candidate_feature: np.ndarray) -> Tuple[float, float]:
        """Trả về (sim_global, sim_top2) tương thích ngược."""
        sg, sp, _ = self.compute_part_similarity_detailed(candidate_feature)
        return sg, sp

    def compute_similarity(self, candidate_feature: np.ndarray) -> float:
        """Trả về điểm Cosine toàn phần (tương thích ngược)."""
        sg, _, _ = self.compute_part_similarity_detailed(candidate_feature)
        return sg

    def get_prototype_summary(self, status: str = "active") -> Dict[str, Any]:
        """Xuất gọn danh sách góc nhìn (kèm `anchor_frame`) để hiển thị trên Debug Monitor."""
        return {
            "status": status,
            "count": len(self.prototypes),
            "hits": self.hits,
            "prototypes": [
                {
                    "idx": i,
                    "anchor_frame": p.anchor_frame_idx,
                    "last_frame": p.last_seen_frame,
                    "count": p.count,
                    "mode": p.slicing_mode,
                }
                for i, p in enumerate(self.prototypes)
            ],
        }


class AppearanceMemoryBank:
    """
    Hệ thống ngân hàng bộ nhớ ngoại hình đa đối tượng theo thời gian thực (giây).
    Tích hợp Diversity-Gated Multi-Prototype Bank (K=10 + anchor_frame_idx),
    4 chốt chống trôi / chống cướp ID & Ping-Pong, và phát sự kiện Tầng 4 cho Debug Monitor.
    """

    def __init__(
        self,
        feature_extractor: Optional[AppearanceFeatureExtractor] = None,
        similarity_thresh: float = DEFAULT_SIM_THRESH,
        partial_sim_thresh: float = DEFAULT_PARTIAL_SIM_THRESH,
        max_lost_frames: int = DEFAULT_MAX_LOST_FRAMES,
        max_lost_sec: Optional[float] = DEFAULT_MAX_LOST_SEC,
        locked_lost_sec: Optional[float] = DEFAULT_LOCKED_LOST_SEC,
        max_spatial_distance: float = 450.0,
        max_history: int = DEFAULT_MAX_PROTOTYPES,
        mode: str = "all",
        adaptive_extraction: bool = DEFAULT_ADAPTIVE_EXTRACTION,
        feature_update_interval: int = DEFAULT_FEATURE_UPDATE_INTERVAL,
        proximity_thresh: float = DEFAULT_PROXIMITY_THRESH,
        low_conf_thresh: float = DEFAULT_LOW_CONF_THRESH,
        assumed_fps: float = 30.0,
        proto_dup_thresh: float = DEFAULT_PROTO_DUP_THRESH,
        proto_min_thresh: float = DEFAULT_PROTO_MIN_THRESH,
        proto_clean_conf: float = DEFAULT_PROTO_CLEAN_CONF,
        proto_inter_margin: float = DEFAULT_PROTO_INTER_MARGIN,
        proto_consist_sim: float = DEFAULT_PROTO_CONSIST_SIM,
    ):
        self.extractor = feature_extractor or AppearanceFeatureExtractor()
        self.similarity_thresh = float(similarity_thresh)
        self.partial_sim_thresh = float(partial_sim_thresh)
        self.max_lost_frames = int(max_lost_frames)
        self.max_lost_sec = None if max_lost_sec is None else max(0.0, float(max_lost_sec))
        self.locked_lost_sec = None if locked_lost_sec is None else max(0.0, float(locked_lost_sec))
        self.max_spatial_distance = float(max_spatial_distance)
        self.max_history = max(1, int(max_history))
        self.mode = mode.lower()

        self.adaptive_extraction = adaptive_extraction
        self.feature_update_interval = max(1, int(feature_update_interval))
        self.proximity_thresh = float(proximity_thresh)
        self.low_conf_thresh = float(low_conf_thresh)
        self.assumed_fps = max(1.0, float(assumed_fps))

        self.proto_dup_thresh = float(proto_dup_thresh)
        self.proto_min_thresh = float(proto_min_thresh)
        self.proto_clean_conf = max(float(low_conf_thresh), float(proto_clean_conf))
        self.proto_inter_margin = float(proto_inter_margin)
        self.proto_consist_sim = float(proto_consist_sim)

        self.id_remap_table: Dict[int, int] = {}
        self.next_canonical_id: int = 1

        self.active_tracks: Dict[int, TrackMemory] = {}
        self.lost_tracks: Dict[int, TrackMemory] = {}

        self.locked_target_id: Optional[int] = None
        self._lock = threading.RLock()

        self.reacquired_events: deque = deque(maxlen=2000)
        self.last_frame_events: List[Dict[str, Any]] = []
        self.total_reacquired_count: int = 0
        self.total_extractions_performed: int = 0
        self.total_extractions_skipped: int = 0
        self.total_remap_changes: int = 0
        self.total_ema_locked_frames: int = 0
        self.ema_locked_this_frame: int = 0

    @staticmethod
    def _find_interacting_detections(
        raw_detections: List[Dict[str, Any]],
        iou_thresh: float = 0.10,
        center_dist_scale: float = 0.85,
    ) -> List[bool]:
        """Phát hiện các mục tiêu đang tương tác gần / chồng lấn (Scale-Invariant)."""
        n = len(raw_detections)
        if n <= 1:
            return [False] * n

        interacting = [False] * n
        boxes = [d["bbox"] for d in raw_detections]

        for i in range(n):
            b1 = boxes[i]
            w1 = b1[2] - b1[0]
            h1 = b1[3] - b1[1]
            c1x = (b1[0] + b1[2]) / 2.0
            c1y = (b1[1] + b1[3]) / 2.0
            area1 = max(1, w1 * h1)

            for j in range(i + 1, n):
                b2 = boxes[j]
                w2 = b2[2] - b2[0]
                h2 = b2[3] - b2[1]
                c2x = (b2[0] + b2[2]) / 2.0
                c2y = (b2[1] + b2[3]) / 2.0

                ix1 = max(b1[0], b2[0])
                iy1 = max(b1[1], b2[1])
                ix2 = min(b1[2], b2[2])
                iy2 = min(b1[3], b2[3])
                if ix2 > ix1 and iy2 > iy1:
                    inter_area = (ix2 - ix1) * (iy2 - iy1)
                    area2 = max(1, w2 * h2)
                    iou = inter_area / float(area1 + area2 - inter_area)
                    if iou >= iou_thresh:
                        interacting[i] = True
                        interacting[j] = True
                        continue

                w_avg = (w1 + w2) / 2.0
                h_avg = (h1 + h2) / 2.0
                dx = abs(c1x - c2x)
                dy = abs(c1y - c2y)
                if dx < (center_dist_scale * w_avg) and dy < (0.65 * h_avg):
                    interacting[i] = True
                    interacting[j] = True

        return interacting

    def _max_other_active_sim(
        self,
        self_cid: int,
        feat: np.ndarray,
        slicing_mode: Optional[str] = None,
    ) -> float:
        """Tính nhanh độ tương đồng lớn nhất của `feat` tới mọi track active KHÁC cùng `slicing_mode`."""
        if feat is None or feat.size == 0 or len(self.active_tracks) <= 1:
            return 0.0
        best = 0.0
        for other_id, other_tr in self.active_tracks.items():
            if other_id == self_cid or other_tr.mean_feature.size == 0:
                continue
            if slicing_mode is not None and other_tr.slicing_mode != slicing_mode:
                continue
            s = float(np.dot(feat, other_tr.mean_feature))
            if s > best:
                best = s
        return max(0.0, min(1.0, best))

    def _compute_spatial_limit(self, lost_track: TrackMemory) -> float:
        """Scale-Aware Spatial Gate: bán kính Re-ID tỷ lệ theo kích thước người + thời gian mất dấu."""
        L = max(40.0, lost_track.last_box_size)
        scale_dist = max(120.0, 2.2 * L + 28.0 * lost_track.lost_elapsed_sec)
        return min(self.max_spatial_distance, scale_dist)

    def lock_target(self, target_id: int) -> bool:
        """Khóa một ID cụ thể làm mục tiêu chính (thread-safe với vòng AI)."""
        with self._lock:
            canonical_id = self.id_remap_table.get(target_id, target_id)
            if canonical_id in self.active_tracks:
                self.locked_target_id = canonical_id
                self.active_tracks[canonical_id].is_locked = True
                print(f"[*] [MemoryBank] ĐÃ KHÓA MỤC TIÊU CHÍNH: ID #{canonical_id}")
                return True
            elif canonical_id in self.lost_tracks:
                self.locked_target_id = canonical_id
                self.lost_tracks[canonical_id].is_locked = True
                print(f"[*] [MemoryBank] ĐÃ KHÓA MỤC TIÊU (Hiện đang trong bộ nhớ Lost): ID #{canonical_id}")
                return True
            print(f"[!] [MemoryBank] Không tìm thấy ID #{target_id} để khóa mục tiêu.")
            return False

    def unlock_target(self) -> None:
        """Hủy khóa mục tiêu chính (thread-safe với vòng AI)."""
        with self._lock:
            if self.locked_target_id is not None:
                if self.locked_target_id in self.active_tracks:
                    self.active_tracks[self.locked_target_id].is_locked = False
                if self.locked_target_id in self.lost_tracks:
                    self.lost_tracks[self.locked_target_id].is_locked = False
                print(f"[*] [MemoryBank] Đã hủy khóa mục tiêu ID #{self.locked_target_id}")
                self.locked_target_id = None

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        raw_detections: List[Dict[str, Any]],
        dt: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Xử lý bộ nhớ ngoại hình đa góc nhìn cho từng frame (hỗ trợ cả frame 0 detection).
        """
        with self._lock:
            return self._process_frame_locked(frame, frame_idx, raw_detections, dt=dt)

    def _process_frame_locked(
        self,
        frame: np.ndarray,
        frame_idx: int,
        raw_detections: List[Dict[str, Any]],
        dt: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        step_dt = float(dt) if (dt is not None and dt > 0.0) else (1.0 / self.assumed_fps)
        n_dets = len(raw_detections)
        results: List[Optional[Dict[str, Any]]] = [None] * n_dets
        current_frame_canonical_ids = set()
        frame_events: List[Dict[str, Any]] = []
        self.ema_locked_this_frame = 0

        interacting = self._find_interacting_detections(raw_detections)

        # Chặn tuyệt đối 2 raw_id cùng ánh xạ về 1 canonical_id trong cùng 1 frame (vd f=2621):
        # chỉ giữ hộp gần last_center nhất cho canonical_id đang active, đẩy hộp phụ sang vòng Re-ID/ID riêng
        # để bảo toàn 100% đầu ra YOLO26 Native NMS-Free.
        active_winner_idx: Dict[int, int] = {}
        for i, det in enumerate(raw_detections):
            cid = self.id_remap_table.get(det["raw_id"], det["raw_id"])
            if cid not in self.active_tracks:
                continue
            if cid not in active_winner_idx:
                active_winner_idx[cid] = i
            else:
                tr = self.active_tracks[cid]
                prev_i = active_winner_idx[cid]
                b_prev, b_cur = raw_detections[prev_i]["bbox"], det["bbox"]
                d_prev = float(np.hypot(
                    (b_prev[0] + b_prev[2]) / 2.0 - tr.last_center[0],
                    (b_prev[1] + b_prev[3]) / 2.0 - tr.last_center[1],
                ))
                d_cur = float(np.hypot(
                    (b_cur[0] + b_cur[2]) / 2.0 - tr.last_center[0],
                    (b_cur[1] + b_cur[3]) / 2.0 - tr.last_center[1],
                ))
                if (d_cur < d_prev - 1e-3) or (
                    abs(d_cur - d_prev) <= 1e-3 and float(det["conf"]) > float(raw_detections[prev_i]["conf"])
                ):
                    active_winner_idx[cid] = i

        # Bước 1: Chuẩn bị ứng viên & cập nhật track đang active (có 3 chốt chống ô nhiễm/trôi)
        candidates: List[Dict[str, Any]] = []
        reid_indices: List[int] = []

        for i, det in enumerate(raw_detections):
            raw_id = det["raw_id"]
            bbox = det["bbox"]
            conf = float(det["conf"])
            canonical_id = self.id_remap_table.get(raw_id, raw_id)
            center = ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
            is_clean_for_proto = (not interacting[i]) and (conf >= self.proto_clean_conf)
            cand_mode = self.extractor.infer_slicing_mode(bbox)

            if canonical_id in self.active_tracks and active_winner_idx.get(canonical_id) == i:
                track = self.active_tracks[canonical_id]
                ema_locked_now = (not is_clean_for_proto) and (track.mean_feature.size > 0)
                if ema_locked_now:
                    force_extract = False
                    self.total_ema_locked_frames += 1
                    self.ema_locked_this_frame += 1
                    # Edge-Triggered: chỉ ghi sự kiện log 1 lần khi BẮT ĐẦU đợt chồng lấn
                    if interacting[i] and not track.was_ema_locked:
                        frame_events.append({
                            "type": "EMA_LOCKED",
                            "f": frame_idx,
                            "track_id": canonical_id,
                            "detail": f"#{canonical_id} bắt đầu khóa cập nhật góc nhìn (đang chồng lấn, conf={conf:.2f})",
                        })
                elif not self.adaptive_extraction:
                    force_extract = True
                elif canonical_id == self.locked_target_id:
                    force_extract = True
                elif track.hits < 3 or track._pending_proto is not None:
                    force_extract = True
                elif (frame_idx - track.last_feat_frame) >= self.feature_update_interval:
                    force_extract = True
                else:
                    force_extract = False
                track.was_ema_locked = bool(ema_locked_now and interacting[i])

                if force_extract:
                    extract_mode = track.slicing_mode if track.hits >= 3 else cand_mode
                    feat = self.extractor.extract(frame, bbox, mode_override=extract_mode)
                    self.total_extractions_performed += 1
                    other_sim = self._max_other_active_sim(canonical_id, feat, slicing_mode=extract_mode)
                else:
                    extract_mode = track.slicing_mode
                    feat = None
                    other_sim = 0.0
                    self.total_extractions_skipped += 1

                p_ev = track.update(
                    feat,
                    bbox,
                    frame_idx,
                    allow_feature_update=is_clean_for_proto,
                    slicing_mode=extract_mode,
                    other_active_max_sim=other_sim,
                    inter_margin=self.proto_inter_margin,
                )
                if p_ev is not None:
                    frame_events.append(p_ev)

                current_frame_canonical_ids.add(canonical_id)
                cand_out = {
                    "raw_id": raw_id,
                    "canonical_id": canonical_id,
                    "track_id": canonical_id,
                    "bbox": bbox,
                    "conf": conf,
                    "feat": feat,
                    "center": center,
                    "reacquired": False,
                    "sim": 0.0,
                    "feat_extracted": force_extract,
                }
                candidates.append(cand_out)
                results[i] = cand_out
            else:
                feat = self.extractor.extract(frame, bbox, mode_override=cand_mode)
                self.total_extractions_performed += 1
                is_dup_active_cid = (canonical_id in self.active_tracks)
                cand = {
                    "idx": i,
                    "raw_id": raw_id,
                    "canonical_id": -1 if is_dup_active_cid else canonical_id,
                    "had_prior_remap": (False if is_dup_active_cid else (raw_id in self.id_remap_table)),
                    "bbox": bbox,
                    "conf": conf,
                    "feat": feat,
                    "feat_by_mode": {cand_mode: feat},
                    "slicing_mode": cand_mode,
                    "is_clean": is_clean_for_proto,
                    "is_interacting": interacting[i],
                    "center": center,
                    "reacquired": False,
                    "sim": 0.0,
                    "feat_extracted": True,
                }
                candidates.append(cand)
                reid_indices.append(i)

        # Bước 2: Khớp Re-ID 1-1 với Scale-Aware Spatial Gate & chống Ping-Pong REMAP_CHANGE
        if reid_indices and len(self.lost_tracks) > 0:
            candidate_pairs: List[Tuple[float, float, int, int, int, float, float]] = []
            max_extrap = max(15, int(round(1.5 / max(step_dt, 1e-3))))

            for idx_pos in reid_indices:
                cand = candidates[idx_pos]
                cid = cand["canonical_id"]
                had_prior = cand["had_prior_remap"]
                bbox = cand["bbox"]
                center = cand["center"]
                cand_ar = TrackMemory._calc_aspect_ratio(bbox)

                # Kiểm tra xem ID cũ của chính raw_id này có đang chờ ở lost_tracks gần đây không
                prior_lost_alive = (had_prior and cid in self.lost_tracks)

                for lost_id, lost_track in self.lost_tracks.items():
                    if self.mode == "locked_only" and self.locked_target_id is not None:
                        if lost_id != self.locked_target_id:
                            continue
                    if lost_id in current_frame_canonical_ids:
                        continue

                    req_mode = lost_track.slicing_mode
                    feat_aligned = cand["feat_by_mode"].get(req_mode)
                    if feat_aligned is None:
                        feat_aligned = self.extractor.extract(frame, bbox, mode_override=req_mode)
                        cand["feat_by_mode"][req_mode] = feat_aligned

                    sim_global, sim_top2, best_anchor = lost_track.compute_part_similarity_detailed(feat_aligned)

                    pred_c = lost_track.predict_center(frame_idx, max_extrap_frames=max_extrap)
                    dist = min(
                        float(np.hypot(center[0] - lost_track.last_center[0], center[1] - lost_track.last_center[1])),
                        float(np.hypot(center[0] - pred_c[0], center[1] - pred_c[1])),
                    )

                    max_dist = self._compute_spatial_limit(lost_track)
                    if dist > max_dist:
                        continue

                    # Vùng gần chặt theo kích thước người (<= 1.0 * L) để chống cướp ID từ xa
                    near_radius = max(90.0, 1.0 * lost_track.last_box_size)
                    ar_changed = (
                        abs(cand_ar - lost_track.last_aspect_ratio) / max(0.5, lost_track.last_aspect_ratio)
                        > 0.25
                    )
                    is_near = dist <= near_radius
                    is_partial_context = is_near and (
                        cand["is_interacting"]
                        or ar_changed
                        or cand["conf"] < 0.55
                        or lost_track.lost_elapsed_sec <= 3.0
                    )

                    if cid == lost_id:
                        eff_sim = max(sim_global, 0.92 * sim_top2)
                        req_thresh = max(self.partial_sim_thresh, self.similarity_thresh - 0.10)
                    elif is_partial_context:
                        eff_sim = 0.40 * sim_global + 0.60 * sim_top2
                        if dist <= near_radius * 0.70:
                            req_thresh = self.partial_sim_thresh
                        else:
                            alpha_d = min(1.0, (dist - near_radius * 0.70) / max(1.0, max_dist - near_radius * 0.70))
                            req_thresh = self.partial_sim_thresh + alpha_d * (self.similarity_thresh - self.partial_sim_thresh)
                    else:
                        eff_sim = max(sim_global, 0.85 * sim_top2)
                        req_thresh = self.similarity_thresh

                    # CHỐT CHỐNG PING-PONG: Nếu raw_id đã từng mang ID `cid` đang nằm gần trong lost_tracks,
                    # đòi hỏi biên điểm vượt trội (+0.12) mới cho phép đổi sang một lost_id khác!
                    if prior_lost_alive and lost_id != cid:
                        req_thresh = min(0.92, req_thresh + 0.12)

                    if eff_sim >= req_thresh:
                        prox_bonus = 0.06 * max(0.0, 1.0 - dist / max(1.0, max_dist))
                        same_id_bonus = 0.06 if (had_prior and cid == lost_id) else 0.0
                        composite = eff_sim + prox_bonus + same_id_bonus
                        candidate_pairs.append((composite, eff_sim, idx_pos, lost_id, best_anchor, dist, req_thresh))

            # Gán khớp 1-1 tối ưu toàn cục bằng thuật toán Hungarian (linear_sum_assignment); fallback greedy nếu thiếu scipy
            matched_records: List[Tuple[float, float, int, int, int, float, float]] = []
            if candidate_pairs:
                cand_ids_u = sorted({p[2] for p in candidate_pairs})
                lost_ids_u = sorted({p[3] for p in candidate_pairs})
                pair_lookup: Dict[Tuple[int, int], Tuple[float, float, int, int, int, float, float]] = {}
                for p in candidate_pairs:
                    key = (p[2], p[3])
                    if key not in pair_lookup or p[0] > pair_lookup[key][0]:
                        pair_lookup[key] = p
                try:
                    from scipy.optimize import linear_sum_assignment

                    cost = np.full((len(cand_ids_u), len(lost_ids_u)), 1e6, dtype=np.float64)
                    for r_i, ip in enumerate(cand_ids_u):
                        for c_i, lid in enumerate(lost_ids_u):
                            rec = pair_lookup.get((ip, lid))
                            if rec is not None:
                                cost[r_i, c_i] = -float(rec[0])
                    row_ind, col_ind = linear_sum_assignment(cost)
                    for r_i, c_i in zip(row_ind, col_ind):
                        if cost[r_i, c_i] < 1e5:
                            matched_records.append(pair_lookup[(cand_ids_u[r_i], lost_ids_u[c_i])])
                except Exception:
                    candidate_pairs.sort(key=lambda x: x[0], reverse=True)
                    used_c, used_l = set(), set()
                    for rec in candidate_pairs:
                        if rec[2] in used_c or rec[3] in used_l:
                            continue
                        used_c.add(rec[2])
                        used_l.add(rec[3])
                        matched_records.append(rec)

            matched_lost_ids = {rec[3] for rec in matched_records}
            for _, eff_sim, idx_pos, lost_id, best_anchor, dist_px, req_t in matched_records:
                cand = candidates[idx_pos]
                raw_id = cand["raw_id"]
                prev_mapped = self.id_remap_table.get(raw_id)
                bbox = cand["bbox"]

                reacquired_track = self.lost_tracks.pop(lost_id, None)
                if reacquired_track is None:
                    continue
                feat_for_update = cand["feat_by_mode"].get(reacquired_track.slicing_mode, cand["feat"])
                other_sim = (
                    self._max_other_active_sim(lost_id, feat_for_update, slicing_mode=reacquired_track.slicing_mode)
                    if cand["is_clean"]
                    else 0.0
                )
                p_ev = reacquired_track.update(
                    feat_for_update,
                    bbox,
                    frame_idx,
                    allow_feature_update=cand["is_clean"],
                    slicing_mode=reacquired_track.slicing_mode,
                    other_active_max_sim=other_sim,
                    inter_margin=self.proto_inter_margin,
                )
                if p_ev is not None:
                    frame_events.append(p_ev)

                self.active_tracks[lost_id] = reacquired_track
                self.id_remap_table[raw_id] = lost_id
                current_frame_canonical_ids.add(lost_id)

                # Khử track song sinh ngắn hạn nằm đè đúng cùng vị trí trong lost_tracks (dứt điểm #5 <-> #9)
                # Tuyệt đối KHÔNG xóa các other_lid đã được xếp lịch khớp trong cùng frame (`matched_lost_ids`)!
                twin_limit = max(45.0, 0.55 * reacquired_track.last_box_size)
                for other_lid in list(self.lost_tracks.keys()):
                    if other_lid in matched_lost_ids:
                        continue
                    otr = self.lost_tracks[other_lid]
                    if otr.is_locked or otr.hits > 5:
                        continue
                    d_twin = float(np.hypot(
                        reacquired_track.last_center[0] - otr.last_center[0],
                        reacquired_track.last_center[1] - otr.last_center[1],
                    ))
                    if d_twin <= twin_limit and otr.compute_similarity(feat_for_update) >= 0.72:
                        del self.lost_tracks[other_lid]

                self.total_reacquired_count += 1
                self.reacquired_events.append({
                    "frame": frame_idx,
                    "raw_id": raw_id,
                    "canonical_id": lost_id,
                    "sim": round(float(eff_sim), 4),
                    "matched_proto_frame": best_anchor,
                })

                if prev_mapped is not None and prev_mapped != lost_id:
                    self.total_remap_changes += 1
                    frame_events.append({
                        "type": "REMAP_CHANGE",
                        "f": frame_idx,
                        "raw_id": raw_id,
                        "old_id": prev_mapped,
                        "track_id": lost_id,
                        "sim": round(float(eff_sim), 3),
                        "dist": round(dist_px, 1),
                        "matched_proto_frame": best_anchor,
                        "detail": (
                            f"raw#{raw_id} đổi #{prev_mapped}→#{lost_id} "
                            f"(sim={eff_sim:.2f}>={req_t:.2f}, dist={dist_px:.0f}px, proto=f{best_anchor})"
                        ),
                    })
                else:
                    frame_events.append({
                        "type": "REID_OK",
                        "f": frame_idx,
                        "raw_id": raw_id,
                        "track_id": lost_id,
                        "sim": round(float(eff_sim), 3),
                        "dist": round(dist_px, 1),
                        "matched_proto_frame": best_anchor,
                        "detail": (
                            f"raw#{raw_id}→#{lost_id} khớp proto f{best_anchor} "
                            f"(sim={eff_sim:.2f}>={req_t:.2f}, dist={dist_px:.0f}px)"
                        ),
                    })

                cand["track_id"] = lost_id
                cand["reacquired"] = True
                cand["sim"] = float(eff_sim)
                cand["matched_proto_frame"] = best_anchor
                results[idx_pos] = cand

        # Tạo track mới cho các ứng viên chưa khớp được với Lost Bank
        for idx_pos in reid_indices:
            if results[idx_pos] is not None:
                continue
            cand = candidates[idx_pos]
            raw_id = cand["raw_id"]
            bbox = cand["bbox"]
            feat = cand["feat"]

            # Chặn lỗi Dual-Dict State Corruption: chỉ tái dùng ID cũ nếu không nằm trong CẢ active_tracks LẪN lost_tracks
            if (
                raw_id in self.id_remap_table
                and self.id_remap_table[raw_id] not in self.active_tracks
                and self.id_remap_table[raw_id] not in self.lost_tracks
            ):
                assigned_id = self.id_remap_table[raw_id]
            else:
                assigned_id = self.next_canonical_id
                self.next_canonical_id += 1
                self.id_remap_table[raw_id] = assigned_id

            new_track = TrackMemory(
                track_id=assigned_id,
                initial_feature=feat,
                initial_bbox=bbox,
                frame_idx=frame_idx,
                max_history=self.max_history,
                slicing_mode=cand["slicing_mode"],
                proto_dup_thresh=self.proto_dup_thresh,
                proto_min_thresh=self.proto_min_thresh,
                proto_consist_sim=self.proto_consist_sim,
            )
            self.active_tracks[assigned_id] = new_track
            current_frame_canonical_ids.add(assigned_id)
            cand["track_id"] = assigned_id
            results[idx_pos] = cand
            frame_events.append({
                "type": "NEW_ID",
                "f": frame_idx,
                "raw_id": raw_id,
                "track_id": assigned_id,
                "anchor_frame": frame_idx,
                "detail": f"Tạo #{assigned_id} (raw#{raw_id}, anchor=f{frame_idx}, mode={cand['slicing_mode']})",
            })

        # Bước 3: Luân chuyển các track không quan sát được sang lost_tracks
        active_ids_snapshot = list(self.active_tracks.keys())
        for aid in active_ids_snapshot:
            if aid not in current_frame_canonical_ids:
                track = self.active_tracks.pop(aid)
                track.lost_frames += 1
                track.lost_elapsed_sec += step_dt
                self.lost_tracks[aid] = track

        # Bước 4: Cập nhật đồng hồ mất dấu (giây thực tế / frame) và dọn dẹp các track hết hạn
        lost_ids_snapshot = list(self.lost_tracks.keys())
        for lid in lost_ids_snapshot:
            if lid not in current_frame_canonical_ids:
                if lid not in active_ids_snapshot:
                    self.lost_tracks[lid].lost_frames += 1
                    self.lost_tracks[lid].lost_elapsed_sec += step_dt

                tr = self.lost_tracks[lid]
                expired = False
                if self.max_lost_sec is not None:
                    max_sec = (
                        self.locked_lost_sec
                        if (tr.is_locked and self.locked_lost_sec is not None)
                        else self.max_lost_sec
                    )
                    if tr.lost_elapsed_sec > max_sec + 1e-6:
                        expired = True
                else:
                    max_allowed = self.max_lost_frames * 3 if tr.is_locked else self.max_lost_frames
                    if tr.lost_frames > max_allowed:
                        expired = True

                if expired:
                    frame_events.append({
                        "type": "LOST_EXPIRED",
                        "f": frame_idx,
                        "track_id": lid,
                        "detail": f"Giải phóng #{lid} sau {tr.lost_elapsed_sec:.1f}s ({len(tr.prototypes)} góc nhìn)",
                    })
                    del self.lost_tracks[lid]
                    # Dọn sạch khóa chết trong id_remap_table để tránh phình RAM khi chạy 8 giờ liên tục
                    stale_raws = [rid for rid, cid in self.id_remap_table.items() if cid == lid]
                    for rid in stale_raws:
                        del self.id_remap_table[rid]

        self.last_frame_events = frame_events
        return [r for r in results if r is not None]

    def get_prototype_bank_snapshot(self, max_tracks: int = 20) -> Dict[str, Any]:
        """Trả bản tóm tắt các góc nhìn (`anchor_frame`) của toàn bộ track active + lost gần nhất."""
        with self._lock:
            snap: Dict[str, Any] = {}
            for tid, tr in sorted(self.active_tracks.items()):
                snap[str(tid)] = tr.get_prototype_summary("active")
            # Bổ sung thêm các track lost mới nhất (sắp theo lost_elapsed_sec tăng dần)
            lost_sorted = sorted(self.lost_tracks.items(), key=lambda kv: kv[1].lost_elapsed_sec)
            for tid, tr in lost_sorted:
                if len(snap) >= max_tracks:
                    break
                snap[str(tid)] = tr.get_prototype_summary("lost")
            return snap

    def reset(self):
        """Khởi động lại toàn bộ ngân hàng bộ nhớ cho video mới (bắt đầu ID từ 1)."""
        with self._lock:
            self.next_canonical_id = 1
            self.id_remap_table.clear()
            self.active_tracks.clear()
            self.lost_tracks.clear()
            self.reacquired_events.clear()
            self.last_frame_events.clear()
            self.total_reacquired_count = 0
            self.total_extractions_performed = 0
            self.total_extractions_skipped = 0
            self.total_remap_changes = 0
            self.total_ema_locked_frames = 0
            self.ema_locked_this_frame = 0
            self.locked_target_id = None

    def get_summary(self) -> Dict[str, Any]:
        """Tổng hợp thống kê hoạt động của bộ nhớ."""
        with self._lock:
            total_ops = self.total_extractions_performed + self.total_extractions_skipped
            skip_pct = (self.total_extractions_skipped / total_ops * 100.0) if total_ops > 0 else 0.0
            total_protos = sum(len(t.prototypes) for t in self.active_tracks.values()) + sum(
                len(t.prototypes) for t in self.lost_tracks.values()
            )
            return {
                "total_reacquired": self.total_reacquired_count,
                "total_remap_changes": self.total_remap_changes,
                "active_tracks_count": len(self.active_tracks),
                "lost_tracks_count": len(self.lost_tracks),
                "total_prototypes": total_protos,
                "unique_canonical_ids": max(0, self.next_canonical_id - 1),
                "extractions_performed": self.total_extractions_performed,
                "extractions_skipped": self.total_extractions_skipped,
                "extractions_skipped_percent": skip_pct,
                "events": list(self.reacquired_events),
            }
