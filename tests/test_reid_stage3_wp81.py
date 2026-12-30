"""
Bộ kiểm thử đối kháng & phản biện toán học cho Pha 7 / GĐ3 (WP81 & WP82):
`Mask-Aware Dynamic EMA` & `Head-Anchor Top-35% Mask Cue`.

1. Cụm 1 — `compute_exclusive_mask_clean_ratio` & Cổng Chống Ô Nhiễm Dynamic EMA (Ranh giới dao cạo 0.65):
   - Positive 1: 2 BBox chồng nhau (IoU > 0.25, interacting=True) nhưng mặt nạ 2 người tách rời -> r_clean=1.00, giữ 100% pixel.
   - Positive 2: Mặt nạ người 2 đè đúng 25% pixel người 1 -> r_clean≈0.75 >= 0.65, 0% pixel người 2 lọt trên exclusive_mask
     (kèm biến thể ROI letterbox uint8 {0, 255}).
   - Knife-Edge 0.65: r_clean=0.68 (>= 0.65) mở Dynamic EMA vs r_clean=0.62 (< 0.65) khóa cứng EMA_LOCKED.
   - Attack 1 (Che >35%): Đè 45% -> r_clean≈0.55 < 0.65 -> giữ EMA_LOCKED, không cập nhật prototype.
   - Attack 2 (BBox-only mask=None): Không có mask khi tương tác -> r_clean=0.0, giữ EMA_LOCKED.
   - Attack 3 (Neighbor mask=None bảo thủ): Người 1 có mask, người 2 không có mask đè 50% hộp -> trừ hộp bảo thủ, r_clean<=0.55 -> EMA_LOCKED.
   - Attack 4 (Border-Clipped x1=4): Dù r_clean=1.0 & conf=0.92, sát mép -> từ chối mở Dynamic EMA (is_clean=False).
   - Attack 5 (Low conf 0.48 < 0.55): Dù r_clean=1.0 & giữa khung (>= proto_clean_conf 0.40) -> từ chối mở Dynamic EMA.
   - Edge (Zero mask): Mặt nạ toàn 0 -> không NaN/ZeroDivision, trả (0.0, None) và khóa EMA_LOCKED.

2. Cụm 2 — Chữa Chết Đói `1 Prototype` & Cận Trượt Dynamic EMA (End-to-End `AppearanceMemoryBank`):
   - Positive: Chồng hộp IoU≈0.20 suốt 15 frame liên tiếp với r_clean>=0.80, quay góc mới (sim=0.68)
     -> 0 lần EMA_LOCKED cho #1, thêm thành công prototype thứ 2 (`len >= 2`), `extract_batch` nhận mặt nạ 0% pixel lân cận.
   - Attack: Che 50% (r_clean=0.50 < 0.65) kèm tấn công vector ngoại lai (0.0), trung gian (0.68), kéo trượt (0.88)
     -> khóa EMA_LOCKED, giữ nguyên 1 prototype, vector gốc không dịch chuyển (`dot > 0.999`).
   - Math Bound: `TrackMemory.update(..., ema_scale=0.40)` trượt nhỏ hơn nghiêm ngặt `ema_scale=1.0`
     (và đơn điệu `0.20 < 0.40 < 1.0`), bảo toàn chuẩn đơn vị `||p_new||_2 == 1.0` (`< 1e-5`).

3. Cụm 3 — `Head-Anchor Top-35% Mask Cue` & Chống Ghi Đè Ngoại Hình (Anti-Override):
   - Positive 1 (Bất biến Cắt Đáy Bàn): Full-body (100,100,260,500) cắt đáy 160px còn (100,100,260,340)
     -> tâm hộp nhảy 80px, trong khi `compute_head_anchor` dịch chuyển < 25px (kèm fallback mask=None / zero-mask).
   - Positive 2 (Tie-Break): 2 lost cùng ngoại hình & cùng tâm hộp, #1 có d_head=5px vs #2 d_head=250px
     -> `head_bonus ∈ (0, 0.04]` đẩy #1 lên trên #2 trong khi `eff_sim` giữ nguyên bằng nhau tuyệt đối.
   - Attack 1 (Anti-Override): Kẻ lạ đứng đúng d_head=0px nhưng eff_sim ∈ {0.45, 0.50} < req_thresh (0.52)
     -> `passing == []`, `head_bonus` TUYỆT ĐỐI KHÔNG kéo kẻ lạ vượt ngưỡng ngoại hình.
   - Attack 2 (Doorway exited_border=True, elapsed > 1.5s): `head_bonus == 0.0` (đối chứng với control có thưởng > 0).
   - End-to-End: `AppearanceMemoryBank.process_frame` tính & lưu `last_head_anchor` từ mask vùng đầu sang `lost_tracks`.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np
import pytest

from src.models.geometry import bbox_center, compute_iou
from src.models.reid.crop_quality import (
    compute_exclusive_mask_clean_ratio,
    compute_head_anchor,
    find_interacting_detections,
)
from src.models.reid.matcher import score_against_waiting_pool
from src.models.reid.memory_bank import AppearanceMemoryBank
from src.models.reid.prototype_gallery import TrackMemory

_DIM = 16


# ---------------------------------------------------------------------------
# Công cụ Toán học Tất định & Trình Tạo Mặt nạ Chính xác Từng Pixel
# ---------------------------------------------------------------------------

def _basis(idx: int, dim: int = _DIM) -> np.ndarray:
    """Trả về vector đơn vị cơ sở chuẩn e_idx trong R^dim."""
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v


def _vec_with_cos(u: np.ndarray, v_orth: np.ndarray, target_cos: float) -> np.ndarray:
    """Sinh vector đơn vị w = cos(theta)*u + sin(theta)*v_orth đạt đúng <u, w> == target_cos."""
    assert abs(float(np.dot(u, v_orth))) < 1e-6, "u và v_orth phải trực giao"
    assert -1.0 <= target_cos <= 1.0
    sin_val = math.sqrt(max(0.0, 1.0 - target_cos * target_cos))
    w = (target_cos * u + sin_val * v_orth).astype(np.float32)
    w /= float(np.linalg.norm(w))
    assert abs(float(np.dot(u, w)) - target_cos) < 1e-5
    assert abs(float(np.linalg.norm(w)) - 1.0) < 1e-5
    return w


def _make_hd_textured_frame(w: int = 1280, h: int = 720) -> np.ndarray:
    """Tạo khung hình HD 1280x720 có vân sắc nét đều khắp khung để không bị phạt độ nét Laplacian."""
    rng = np.random.default_rng(202603)
    img = rng.integers(45, 210, size=(h, w, 3), dtype=np.uint8)
    img[::8, :, :] = 235
    img[:, ::8, :] = 25
    return img


def _make_rect_roi_mask(
    bbox: Tuple[int, int, int, int],
    fg_rect: Tuple[int, int, int, int],
    shape_hw: Optional[Tuple[int, int]] = None,
    as_uint8_255: bool = False,
) -> np.ndarray:
    """
    Tạo mặt nạ ROI cục bộ ứng với `bbox = (x1, y1, x2, y2)` bật nền trước (1.0 hoặc 255)
    tại hình chữ nhật tọa độ toàn khung `fg_rect = (fx1, fy1, fx2, fy2)`.
    """
    x1, y1, x2, y2 = bbox
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    mh, mw = shape_hw if shape_hw is not None else (bh, bw)
    mask = np.zeros((mh, mw), dtype=np.uint8 if as_uint8_255 else np.float32)

    fx1, fy1, fx2, fy2 = fg_rect
    ix1, iy1 = max(x1, fx1), max(y1, fy1)
    ix2, iy2 = min(x2, fx2), min(y2, fy2)
    if ix2 > ix1 and iy2 > iy1:
        lx1 = max(0, min(mw, int(round((ix1 - x1) * mw / float(bw)))))
        lx2 = max(lx1, min(mw, int(round((ix2 - x1) * mw / float(bw)))))
        ly1 = max(0, min(mh, int(round((iy1 - y1) * mh / float(bh)))))
        ly2 = max(ly1, min(mh, int(round((iy2 - y1) * mh / float(bh)))))
        mask[ly1:ly2, lx1:lx2] = 255 if as_uint8_255 else 1.0
    return mask


def _project_rect_to_mask_slice(
    bbox: Tuple[int, int, int, int],
    rect: Tuple[int, int, int, int],
    mask_shape: Tuple[int, int],
) -> Tuple[slice, slice]:
    """Ánh xạ hình chữ nhật toàn khung `rect` sang lát `(row_slice, col_slice)` trên mặt nạ ROI `mask_shape`."""
    x1, y1, x2, y2 = bbox
    bw, bh = float(x2 - x1), float(y2 - y1)
    mh, mw = mask_shape
    rx1, ry1, rx2, ry2 = rect
    c1 = max(0, min(mw, int(math.ceil((rx1 - x1) / bw * mw))))
    c2 = max(c1, min(mw, int(math.floor((rx2 - x1) / bw * mw))))
    r1 = max(0, min(mh, int(math.ceil((ry1 - y1) / bh * mh))))
    r2 = max(r1, min(mh, int(math.floor((ry2 - y1) / bh * mh))))
    return slice(r1, r2), slice(c1, c2)


class _DeterministicDeepExtractor:
    """Extractor giả lập tất định hoàn toàn, đồng thời ghi lại mọi `(bbox, mask)` đã nhận trong `extract_batch`."""

    uses_deep_embedding: bool = True
    backend: str = "stub_deep_wp81"
    backend_info: str = "stub_deep_wp81 (16-D)"
    feature_dim: int = _DIM

    def __init__(self, vec_fn: Callable[[Tuple[int, int, int, int]], np.ndarray]):
        self._vec_fn = vec_fn
        self.received_calls: List[List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray]]]] = []

    def infer_slicing_mode(self, bbox: Tuple[int, int, int, int]) -> str:
        return "unified"

    def extract_batch(
        self,
        frame: np.ndarray,
        bboxes: Sequence[Tuple[int, int, int, int]],
        mode_overrides: Optional[Sequence[Optional[str]]] = None,
        masks: Optional[Sequence[Optional[np.ndarray]]] = None,
        all_frame_bboxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
        **kwargs,
    ) -> List[np.ndarray]:
        call_log: List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray]]] = []
        out: List[np.ndarray] = []
        for idx, b in enumerate(bboxes):
            m = masks[idx].copy() if (masks is not None and idx < len(masks) and masks[idx] is not None) else None
            call_log.append((tuple(b), m))
            v = np.asarray(self._vec_fn(tuple(b)), dtype=np.float32).copy()
            n = float(np.linalg.norm(v))
            out.append(v / n if n > 1e-6 else v)
        self.received_calls.append(call_log)
        return out

    def extract(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        mode_override: Optional[str] = None,
        **kwargs,
    ) -> np.ndarray:
        return self.extract_batch(frame, [bbox], mode_overrides=[mode_override], **kwargs)[0]


def _make_bank(
    vec_fn: Callable[[Tuple[int, int, int, int]], np.ndarray],
    **overrides,
) -> Tuple[AppearanceMemoryBank, _DeterministicDeepExtractor]:
    ext = _DeterministicDeepExtractor(vec_fn)
    defaults = dict(
        feature_extractor=ext,
        similarity_thresh=0.58,
        partial_sim_thresh=0.52,
        dormant_grace_sec=0.35,
        border_exit_no_prox_sec=1.5,
        tentative_min_clean=3,
        tentative_max_frames=8,
        ambiguity_margin=0.05,
        adaptive_extraction=False,
        max_lost_sec=60.0,
    )
    defaults.update(overrides)
    return AppearanceMemoryBank(**defaults), ext


def _seed_two_isolated_tracks(
    mb: AppearanceMemoryBank,
    frame: np.ndarray,
    box1_init: Tuple[int, int, int, int],
    box2_init: Tuple[int, int, int, int],
    mask1_init: Optional[np.ndarray],
    mask2_init: Optional[np.ndarray],
    n_frames: int = 3,
    dt: float = 0.04,
) -> Tuple[int, int]:
    """Khởi tạo 2 track sạch độc lập (#1, #2) ở vị trí tách xa trước khi bước vào pha chồng lấn."""
    cid1 = cid2 = -1
    for f in range(1, n_frames + 1):
        dets = [
            {"raw_id": 10, "bbox": box1_init, "conf": 0.92, "mask": mask1_init},
            {"raw_id": 20, "bbox": box2_init, "conf": 0.92, "mask": mask2_init},
        ]
        out = mb.process_frame(frame, f, dets, dt=dt)
        assert len(out) == 2
        by_raw = {d["raw_id"]: d["track_id"] for d in out}
        cid1, cid2 = by_raw[10], by_raw[20]
    assert cid1 == 1 and cid2 == 2
    assert len(mb.active_tracks[1].prototypes) == 1
    assert len(mb.active_tracks[2].prototypes) == 1
    return cid1, cid2


def _make_lost_track(
    tid: int,
    vec: np.ndarray,
    bbox: Tuple[int, int, int, int] = (400, 160, 520, 480),
    head_anchor: Optional[Tuple[float, float]] = None,
    exited_border: bool = False,
    lost_elapsed_sec: float = 2.0,
    first_frame: int = 1,
) -> TrackMemory:
    tr = TrackMemory(
        track_id=tid,
        initial_feature=vec,
        initial_bbox=bbox,
        frame_idx=first_frame,
        slicing_mode="unified",
        initial_quality=0.85,
        uses_deep_embedding=True,
    )
    if head_anchor is not None:
        tr.last_head_anchor = (float(head_anchor[0]), float(head_anchor[1]))
    tr.exited_border = exited_border
    tr.lost_elapsed_sec = lost_elapsed_sec
    return tr


# ===========================================================================
# CỤM 1 — `compute_exclusive_mask_clean_ratio` & CỔNG CHỐNG Ô NHIỄM 0.65
# ===========================================================================

def test_cluster1_positive1_overlapping_bboxes_disjoint_masks_full_clean_ratio() -> None:
    """
    [Positive 1] 2 BBox chồng nhau mạnh (IoU = 0.333 > 0.25, interacting=True), thậm chí cả 2 mặt nạ
    đều đi vào dải giao BBox [400, 500] nhưng tách rời nhau 20px (0 pixel đè nhau):
    -> r_clean == 1.00 và exclusive_mask giữ nguyên 100% pixel của người 1.
    """
    box1 = (300, 160, 500, 480)  # 200x320
    box2 = (400, 160, 600, 480)  # 200x320 -> IoU = 100/300 = 0.3333 > 0.25
    assert compute_iou(box1, box2) > 0.25

    # Mặt nạ 1 ở nửa trái [310, 440], mặt nạ 2 ở nửa phải [460, 590] (cách nhau 20px)
    m1 = _make_rect_roi_mask(box1, (310, 180, 440, 460))
    m2 = _make_rect_roi_mask(box2, (460, 180, 590, 460))
    raw_dets = [
        {"raw_id": 10, "bbox": box1, "conf": 0.90, "mask": m1},
        {"raw_id": 20, "bbox": box2, "conf": 0.90, "mask": m2},
    ]
    assert find_interacting_detections(raw_dets) == [True, True]

    r_clean, ex_mask = compute_exclusive_mask_clean_ratio(0, raw_dets)
    assert r_clean == pytest.approx(1.0, abs=1e-4), f"2 mặt nạ tách rời hoàn toàn phải đạt r_clean=1.0, got {r_clean}"
    assert ex_mask is not None and ex_mask.ndim == 2

    # Đối chiếu trực tiếp với m1 ở cùng độ phân giải lưới độc quyền: giữ nguyên 100% pixel
    m1_ref = cv2.resize((m1 > 0.5).astype(np.uint8), (ex_mask.shape[1], ex_mask.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    assert np.array_equal(ex_mask > 0.5, m1_ref), "exclusive_mask không được xóa bất kỳ pixel sạch nào khi 2 mask tách rời!"


@pytest.mark.parametrize("shape_hw,as_u8", [(None, False), ((80, 50), True)])
def test_cluster1_positive2_exact_25pct_mask_overlap_zero_neighbor_contamination(
    shape_hw: Optional[Tuple[int, int]],
    as_u8: bool,
) -> None:
    """
    [Positive 2 — Cắt chính xác vùng đè] Mặt nạ người 2 đè ĐÚNG 25% pixel của người 1:
    - r_clean ≈ 0.75 (>= 0.65).
    - MỌI pixel thuộc mặt nạ người 2 đều bị xóa sạch (`== 0.0`) trên `exclusive_mask` (0% ô nhiễm pixel lân cận!).
    - Kiểm chứng cả mặt nạ full-res float32 lẫn mặt nạ ROI letterbox thu nhỏ uint8 {0, 255}.
    """
    box1 = (300, 160, 500, 480)  # 200x320
    box2 = (400, 160, 600, 480)  # IoU = 0.333 > 0.25
    # Người 1: x ∈ [320, 480] (rộng 160px); Người 2: x ∈ [440, 580] -> vùng đè [440, 480] = 40/160 = ĐÚNG 25.0%
    m1 = _make_rect_roi_mask(box1, (320, 180, 480, 460), shape_hw=shape_hw, as_uint8_255=as_u8)
    m2 = _make_rect_roi_mask(box2, (440, 180, 580, 460), shape_hw=shape_hw, as_uint8_255=as_u8)
    raw_dets = [
        {"raw_id": 10, "bbox": box1, "conf": 0.90, "mask": m1},
        {"raw_id": 20, "bbox": box2, "conf": 0.90, "mask": m2},
    ]

    r_clean, ex_mask = compute_exclusive_mask_clean_ratio(0, raw_dets)
    assert r_clean == pytest.approx(0.75, abs=0.04), f"Đè 25% phải cho r_clean ≈ 0.75, got {r_clean:.4f}"
    assert r_clean >= 0.65
    assert ex_mask is not None and ex_mask.ndim == 2

    # 1. Chứng thực 0% ô nhiễm pixel lân cận: mọi pixel trong vùng mặt nạ người 2 [440, 480] x [180, 460] PHẢI == 0
    ov_r, ov_c = _project_rect_to_mask_slice(box1, (440, 180, 480, 460), ex_mask.shape)
    overlap_patch = ex_mask[ov_r, ov_c]
    assert overlap_patch.size > 0
    assert int(np.count_nonzero(overlap_patch)) == 0, (
        f"Ô NHIỄM PIXEL LÂN CẬN! Còn {int(np.count_nonzero(overlap_patch))} pixel > 0 trong vùng mặt nạ người 2!"
    )

    # 2. Phần sạch [320, 435] x [185, 455] (bỏ 5px viền lượng tử lưới) phải giữ nguyên gần 100%
    cl_r, cl_c = _project_rect_to_mask_slice(box1, (325, 185, 435, 455), ex_mask.shape)
    clean_patch = ex_mask[cl_r, cl_c]
    assert clean_patch.size > 0
    assert float((clean_patch > 0.5).mean()) >= 0.98, "Phần mặt nạ không bị che không được bị xóa oan!"


@pytest.mark.parametrize("overlap_px,expect_unlocked", [(50, True), (62, False)])
def test_cluster1_knife_edge_065_boundary_unlocks_vs_locks(overlap_px: int, expect_unlocked: bool) -> None:
    """
    [Knife-Edge 0.65] Kiểm định ranh giới dao cạo quanh 0.65 trong `AppearanceMemoryBank`:
    - Mặt nạ 1 rộng 160px: đè 50px -> r_clean = 110/160 = 0.6875 (>= 0.65) -> MỞ khóa Dynamic EMA & cập nhật được prototype.
    - Mặt nạ 1 rộng 160px: đè 62px -> r_clean = 98/160  = 0.6125 (< 0.65)  -> KHÓA cứng EMA_LOCKED, vector bất biến.
    """
    frame = _make_hd_textured_frame()
    e0, e1, e3 = _basis(0), _basis(1), _basis(3)
    v_drift = _vec_with_cos(e0, e1, 0.88)

    box1 = (300, 160, 500, 480)
    box2_init = (820, 160, 1020, 480)
    box2_ov = (380, 160, 580, 480)
    m1 = _make_rect_roi_mask(box1, (320, 180, 480, 460))
    m2_init = _make_rect_roi_mask(box2_init, (840, 180, 1000, 460))
    m2_ov = _make_rect_roi_mask(box2_ov, (480 - overlap_px, 180, 560, 460))

    r_check, _ = compute_exclusive_mask_clean_ratio(
        0, [{"bbox": box1, "mask": m1}, {"bbox": box2_ov, "mask": m2_ov}]
    )
    if expect_unlocked:
        assert r_check >= 0.65
    else:
        assert r_check < 0.65

    state = {"vec1": e0}
    mb, _ = _make_bank(lambda b: state["vec1"] if b[0] < 350 else e3)
    _seed_two_isolated_tracks(mb, frame, box1, box2_init, m1, m2_init)
    count_before = mb.active_tracks[1].prototypes[0].count

    state["vec1"] = v_drift
    ema_locked_events = 0
    for f in range(4, 10):
        mb.process_frame(
            frame, f,
            [
                {"raw_id": 10, "bbox": box1, "conf": 0.92, "mask": m1},
                {"raw_id": 20, "bbox": box2_ov, "conf": 0.92, "mask": m2_ov},
            ],
            dt=0.04,
        )
        ema_locked_events += sum(1 for ev in mb.last_frame_events if ev["type"] == "EMA_LOCKED" and ev["track_id"] == 1)

    tr1 = mb.active_tracks[1]
    if expect_unlocked:
        assert ema_locked_events == 0, f"r_clean={r_check:.3f} >= 0.65 phải mở khóa Dynamic EMA!"
        assert tr1.prototypes[0].count > count_before, "Prototype phải được cập nhật mềm khi r_clean >= 0.65!"
    else:
        assert ema_locked_events >= 1, f"r_clean={r_check:.3f} < 0.65 phải phát EMA_LOCKED!"
        assert tr1.prototypes[0].count == count_before
        assert float(np.dot(tr1.prototypes[0].vector, e0)) > 0.9999


def test_cluster1_attack1_heavy_45pct_mask_occlusion_keeps_ema_locked() -> None:
    """
    [Attack 1 — Che >35%] Mặt nạ người 2 đè 45% pixel người 1 (r_clean ≈ 0.55 < 0.65):
    -> Trong `AppearanceMemoryBank`, PHẢI giữ `EMA_LOCKED` (`allow_feature_update=False`,
       không cập nhật hay thêm prototype, vector gốc bất biến).
    """
    frame = _make_hd_textured_frame()
    e0, e1, e3 = _basis(0), _basis(1), _basis(3)
    v_attack = _vec_with_cos(e0, e1, 0.88)

    box1 = (300, 160, 500, 480)
    box2_init = (820, 160, 1020, 480)
    box2_ov = (380, 160, 580, 480)  # IoU = 120/280 = 0.429

    # Người 1: [320, 480] (160px); Người 2: [408, 560] -> vùng đè [408, 480] = 72/160 = ĐÚNG 45.0%
    m1 = _make_rect_roi_mask(box1, (320, 180, 480, 460))
    m2_init = _make_rect_roi_mask(box2_init, (840, 180, 1000, 460))
    m2_ov = _make_rect_roi_mask(box2_ov, (408, 180, 560, 460))

    r_clean, _ = compute_exclusive_mask_clean_ratio(
        0, [{"bbox": box1, "mask": m1}, {"bbox": box2_ov, "mask": m2_ov}]
    )
    assert r_clean == pytest.approx(0.55, abs=0.04) and r_clean < 0.65

    state = {"vec1": e0}
    mb, _ = _make_bank(lambda b: state["vec1"] if b[0] < 350 else e3)
    _seed_two_isolated_tracks(mb, frame, box1, box2_init, m1, m2_init)
    count_before = mb.active_tracks[1].prototypes[0].count

    state["vec1"] = v_attack
    locked_ev_seen = False
    for f in range(4, 10):
        out = mb.process_frame(
            frame, f,
            [
                {"raw_id": 10, "bbox": box1, "conf": 0.92, "mask": m1},
                {"raw_id": 20, "bbox": box2_ov, "conf": 0.92, "mask": m2_ov},
            ],
            dt=0.04,
        )
        d1 = next(d for d in out if d["track_id"] == 1)
        assert d1["is_clean"] is False
        assert d1["ema_locked_now"] is True
        if any(ev["type"] == "EMA_LOCKED" and ev["track_id"] == 1 for ev in mb.last_frame_events):
            locked_ev_seen = True

    tr1 = mb.active_tracks[1]
    assert locked_ev_seen, "Che 45% (r_clean=0.55 < 0.65) PHẢI phát sự kiện EMA_LOCKED!"
    assert len(tr1.prototypes) == 1
    assert tr1.prototypes[0].count == count_before
    assert float(np.dot(tr1.prototypes[0].vector, e0)) > 0.9999


def test_cluster1_attack2_bbox_only_mask_none_stays_ema_locked() -> None:
    """
    [Attack 2 — BBox-only `mask=None`] Không có mặt nạ khi đang tương tác:
    -> `compute_exclusive_mask_clean_ratio` trả `(0.0, None)` và `AppearanceMemoryBank`
       PHẢI giữ `EMA_LOCKED` 100% (bảo toàn hành vi an toàn cho detector không có mask!).
    """
    frame = _make_hd_textured_frame()
    e0, e1, e3 = _basis(0), _basis(1), _basis(3)
    v_attack = _vec_with_cos(e0, e1, 0.88)

    box1 = (300, 160, 500, 480)
    box2_init = (820, 160, 1020, 480)
    box2_ov = (400, 160, 600, 480)  # IoU = 0.333

    r_clean, ex_mask = compute_exclusive_mask_clean_ratio(
        0, [{"bbox": box1, "mask": None}, {"bbox": box2_ov, "mask": None}]
    )
    assert r_clean == 0.0 and ex_mask is None

    state = {"vec1": e0}
    mb, _ = _make_bank(lambda b: state["vec1"] if b[0] < 350 else e3)
    _seed_two_isolated_tracks(mb, frame, box1, box2_init, None, None)
    count_before = mb.active_tracks[1].prototypes[0].count

    state["vec1"] = v_attack
    locked_ev_seen = False
    for f in range(4, 10):
        out = mb.process_frame(
            frame, f,
            [
                {"raw_id": 10, "bbox": box1, "conf": 0.92, "mask": None},
                {"raw_id": 20, "bbox": box2_ov, "conf": 0.92, "mask": None},
            ],
            dt=0.04,
        )
        d1 = next(d for d in out if d["track_id"] == 1)
        assert d1["is_clean"] is False
        assert d1["ema_locked_now"] is True
        if any(ev["type"] == "EMA_LOCKED" and ev["track_id"] == 1 for ev in mb.last_frame_events):
            locked_ev_seen = True

    tr1 = mb.active_tracks[1]
    assert locked_ev_seen, "Detector BBox-only (mask=None) đang tương tác PHẢI giữ EMA_LOCKED!"
    assert len(tr1.prototypes) == 1
    assert tr1.prototypes[0].count == count_before
    assert float(np.dot(tr1.prototypes[0].vector, e0)) > 0.9999


def test_cluster1_attack3_neighbor_mask_none_conservative_box_subtraction() -> None:
    """
    [Attack 3 — Neighbor `mask=None` bảo thủ] Người 1 có mask nhưng người 2 không có mask (`mask=None`)
    và hộp người 2 đè 50% hộp người 1:
    -> Phần giao hộp PHẢI bị trừ bảo thủ sạch (`== 0.0`), r_clean <= 0.55 < 0.65 -> khóa `EMA_LOCKED`!
    """
    frame = _make_hd_textured_frame()
    e0, e1, e3 = _basis(0), _basis(1), _basis(3)
    v_attack = _vec_with_cos(e0, e1, 0.88)

    box1 = (300, 160, 500, 480)      # [300, 500]
    box2_init = (820, 160, 1020, 480)
    box2_ov = (400, 160, 600, 480)   # Giao hộp [400, 500] = đúng 50% nửa phải hộp 1 và 50% mặt nạ 1 [320, 480]
    m1 = _make_rect_roi_mask(box1, (320, 180, 480, 460))

    r_clean, ex_mask = compute_exclusive_mask_clean_ratio(
        0, [{"bbox": box1, "mask": m1}, {"bbox": box2_ov, "mask": None}]
    )
    assert r_clean <= 0.55 and r_clean < 0.65, f"Phải trừ hộp bảo thủ khi neighbor mask=None: got r_clean={r_clean:.4f}"
    assert ex_mask is not None
    ov_r, ov_c = _project_rect_to_mask_slice(box1, (400, 160, 500, 480), ex_mask.shape)
    assert int(np.count_nonzero(ex_mask[ov_r, ov_c])) == 0, "Vùng giao hộp neighbor mask=None phải bị xóa sạch bảo thủ!"

    state = {"vec1": e0}
    mb, _ = _make_bank(lambda b: state["vec1"] if b[0] < 350 else e3)
    _seed_two_isolated_tracks(mb, frame, box1, box2_init, m1, None)
    count_before = mb.active_tracks[1].prototypes[0].count

    state["vec1"] = v_attack
    locked_ev_seen = False
    for f in range(4, 10):
        out = mb.process_frame(
            frame, f,
            [
                {"raw_id": 10, "bbox": box1, "conf": 0.92, "mask": m1},
                {"raw_id": 20, "bbox": box2_ov, "conf": 0.92, "mask": None},
            ],
            dt=0.04,
        )
        d1 = next(d for d in out if d["track_id"] == 1)
        assert d1["is_clean"] is False
        assert d1["ema_locked_now"] is True
        if any(ev["type"] == "EMA_LOCKED" and ev["track_id"] == 1 for ev in mb.last_frame_events):
            locked_ev_seen = True

    tr1 = mb.active_tracks[1]
    assert locked_ev_seen, "Neighbor mask=None đè 50% hộp PHẢI kích hoạt EMA_LOCKED!"
    assert len(tr1.prototypes) == 1
    assert tr1.prototypes[0].count == count_before
    assert float(np.dot(tr1.prototypes[0].vector, e0)) > 0.9999


def test_cluster1_attack4_border_clipped_blocks_dynamic_ema_despite_perfect_mask() -> None:
    """
    [Attack 4 — Cắt mép khung hình `is_border_clipped=True`] Dù `r_clean == 1.0` và `conf = 0.92`,
    nếu hộp nằm sát mép trái (`x1 = 4`) -> PHẢI từ chối mở khóa Dynamic EMA (`is_clean = False`,
    prototype tuyệt đối không bị cập nhật).
    """
    frame = _make_hd_textured_frame()
    e0, e1, e3 = _basis(0), _basis(1), _basis(3)
    v_attack = _vec_with_cos(e0, e1, 0.88)

    box1_init = (400, 160, 600, 480)
    box2_init = (820, 160, 1020, 480)
    m1_init = _make_rect_roi_mask(box1_init, (420, 180, 580, 460))
    m2_init = _make_rect_roi_mask(box2_init, (840, 180, 1000, 460))

    # Di chuyển #1 sát mép trái (x1=4 <= margin_x=58) kèm #2 chồng hộp nhưng mặt nạ tách rời hoàn toàn (r_clean=1.0)
    box1_edge = (4, 160, 204, 480)
    box2_edge = (104, 160, 304, 480)  # IoU = 0.333
    m1_edge = _make_rect_roi_mask(box1_edge, (14, 180, 94, 460))
    m2_edge = _make_rect_roi_mask(box2_edge, (214, 180, 294, 460))

    r_clean, _ = compute_exclusive_mask_clean_ratio(
        0, [{"bbox": box1_edge, "mask": m1_edge}, {"bbox": box2_edge, "mask": m2_edge}]
    )
    assert r_clean == pytest.approx(1.0, abs=1e-4)

    state = {"vec1": e0}
    mb, _ = _make_bank(lambda b: state["vec1"] if b[0] in (400, 4) else e3)
    _seed_two_isolated_tracks(mb, frame, box1_init, box2_init, m1_init, m2_init)
    count_before = mb.active_tracks[1].prototypes[0].count

    state["vec1"] = v_attack
    for f in range(4, 10):
        out = mb.process_frame(
            frame, f,
            [
                {"raw_id": 10, "bbox": box1_edge, "conf": 0.92, "mask": m1_edge},
                {"raw_id": 20, "bbox": box2_edge, "conf": 0.92, "mask": m2_edge},
            ],
            dt=0.04,
        )
        d1 = next(d for d in out if d["track_id"] == 1)
        assert d1["is_border_clipped"] is True
        assert d1["is_clean"] is False, "Cắt mép x1=4 TUYỆT ĐỐI không được mở khóa Dynamic EMA!"
        assert d1["ema_locked_now"] is True

    tr1 = mb.active_tracks[1]
    assert len(tr1.prototypes) == 1
    assert tr1.prototypes[0].count == count_before
    assert float(np.dot(tr1.prototypes[0].vector, e0)) > 0.9999


def test_cluster1_attack5_low_conf_048_blocks_dynamic_ema_despite_perfect_mask() -> None:
    """
    [Attack 5 — `conf` thấp `0.48 < 0.55`] Dù `r_clean == 1.0` không cắt mép và `conf = 0.48 >= 0.40`
    (ngưỡng thường `proto_clean_conf`), với Dynamic EMA yêu cầu `conf >= 0.55` -> PHẢI từ chối mở khóa!
    """
    frame = _make_hd_textured_frame()
    e0, e1, e3 = _basis(0), _basis(1), _basis(3)
    v_attack = _vec_with_cos(e0, e1, 0.88)

    box1 = (300, 160, 500, 480)
    box2_init = (820, 160, 1020, 480)
    box2_ov = (400, 160, 600, 480)
    m1 = _make_rect_roi_mask(box1, (310, 180, 390, 460))
    m2_init = _make_rect_roi_mask(box2_init, (840, 180, 1000, 460))
    m2_ov = _make_rect_roi_mask(box2_ov, (510, 180, 590, 460))  # 100% tách rời -> r_clean = 1.0

    r_clean, _ = compute_exclusive_mask_clean_ratio(
        0, [{"bbox": box1, "mask": m1}, {"bbox": box2_ov, "mask": m2_ov}]
    )
    assert r_clean == pytest.approx(1.0, abs=1e-4)

    state = {"vec1": e0}
    mb, _ = _make_bank(lambda b: state["vec1"] if b[0] < 350 else e3)
    _seed_two_isolated_tracks(mb, frame, box1, box2_init, m1, m2_init)
    count_before = mb.active_tracks[1].prototypes[0].count

    state["vec1"] = v_attack
    locked_ev_seen = False
    for f in range(4, 10):
        out = mb.process_frame(
            frame, f,
            [
                {"raw_id": 10, "bbox": box1, "conf": 0.48, "mask": m1},
                {"raw_id": 20, "bbox": box2_ov, "conf": 0.92, "mask": m2_ov},
            ],
            dt=0.04,
        )
        d1 = next(d for d in out if d["track_id"] == 1)
        assert d1["is_border_clipped"] is False
        assert d1["is_clean"] is False, "conf=0.48 < 0.55 TUYỆT ĐỐI không được mở khóa Dynamic EMA!"
        assert d1["ema_locked_now"] is True
        if any(ev["type"] == "EMA_LOCKED" and ev["track_id"] == 1 for ev in mb.last_frame_events):
            locked_ev_seen = True

    tr1 = mb.active_tracks[1]
    assert locked_ev_seen
    assert len(tr1.prototypes) == 1
    assert tr1.prototypes[0].count == count_before
    assert float(np.dot(tr1.prototypes[0].vector, e0)) > 0.9999


def test_cluster1_edge_degenerate_zero_mask_safe_and_locked() -> None:
    """[Edge] Mặt nạ rỗng toàn 0 không được gây chia cho 0 / NaN; trả (0.0, None) và khóa EMA_LOCKED."""
    box1 = (300, 160, 500, 480)
    box2 = (400, 160, 600, 480)
    zero_m = np.zeros((320, 200), dtype=np.float32)
    m2 = _make_rect_roi_mask(box2, (460, 180, 580, 460))
    r_clean, ex_mask = compute_exclusive_mask_clean_ratio(
        0, [{"bbox": box1, "mask": zero_m}, {"bbox": box2, "mask": m2}]
    )
    assert math.isfinite(r_clean) and r_clean == 0.0 and ex_mask is None


# ===========================================================================
# CỤM 2 — CHỮA CHẾT ĐÓI `1 PROTOTYPE` & CẬN TRƯỢT DYNAMIC EMA
# ===========================================================================

def test_cluster2_positive_cures_single_prototype_starvation_during_15f_overlap() -> None:
    """
    [Positive — Chữa bệnh `#6 / #15` của `122135`]
    2 người đứng chồng hộp (`IoU ≈ 0.20`, `interacting = True` suốt 15 frame liên tiếp) nhưng mặt nạ
    sạch `r_clean = 0.90 >= 0.80`; người `#1` quay sang góc mặt mới (`sim = 0.68 ∈ [0.48, 0.85)`):
    -> Hệ thống PHẢI mở khóa Dynamic EMA, **0 lần `EMA_LOCKED`** cho `#1`, **thêm thành công prototype thứ 2**
       (`len(tr1.prototypes) >= 2`), thoát chết đói `1 prototype`, và truyền mặt nạ độc quyền 0% pixel lân cận
       vào `extract_batch`!
    """
    frame = _make_hd_textured_frame()
    e0, e1, e3 = _basis(0), _basis(1), _basis(3)
    v_pose2 = _vec_with_cos(e0, e1, 0.68)

    box1 = (300, 160, 500, 480)       # 200x320
    box2_init = (820, 160, 1020, 480)
    box2_ov = (433, 160, 633, 480)    # Giao rộng 67, Hợp rộng 333 -> IoU = 67/333 = 0.2012 ≈ 0.20
    assert compute_iou(box1, box2_ov) == pytest.approx(0.20, abs=0.01)

    # Mặt nạ 1: [310, 470] (160px); Mặt nạ 2: [454, 614] -> đè 16/160 = 10% -> r_clean = 0.90 >= 0.80
    m1 = _make_rect_roi_mask(box1, (310, 180, 470, 460))
    m2_init = _make_rect_roi_mask(box2_init, (840, 180, 1000, 460))
    m2_ov = _make_rect_roi_mask(box2_ov, (454, 180, 614, 460))

    raw_check = [{"bbox": box1, "mask": m1}, {"bbox": box2_ov, "mask": m2_ov}]
    assert find_interacting_detections(raw_check) == [True, True]
    r_clean, _ = compute_exclusive_mask_clean_ratio(0, raw_check)
    assert r_clean >= 0.80, f"Thiết lập phải đạt r_clean >= 0.80, got {r_clean:.3f}"

    state = {"vec1": e0}
    mb, ext = _make_bank(lambda b: state["vec1"] if b[0] < 350 else e3)
    _seed_two_isolated_tracks(mb, frame, box1, box2_init, m1, m2_init)

    # Chuyển sang 15 frame chồng hộp liên tiếp + góc mặt mới (sim=0.68)
    state["vec1"] = v_pose2
    ext.received_calls.clear()
    ema_locked_1 = 0
    proto_add_1 = 0

    for f in range(4, 19):  # Đúng 15 frame liên tiếp
        out = mb.process_frame(
            frame, f,
            [
                {"raw_id": 10, "bbox": box1, "conf": 0.90, "mask": m1},
                {"raw_id": 20, "bbox": box2_ov, "conf": 0.90, "mask": m2_ov},
            ],
            dt=0.04,
        )
        d1 = next(d for d in out if d["track_id"] == 1)
        assert d1["is_interacting"] is True
        assert d1["is_clean"] is True, f"Frame f={f} có r_clean={r_clean:.2f} >= 0.80 phải mở khóa Dynamic EMA!"
        assert d1["ema_locked_now"] is False
        assert 0.25 <= float(d1["ema_scale"]) <= 0.85
        ema_locked_1 += sum(1 for ev in mb.last_frame_events if ev["type"] == "EMA_LOCKED" and ev["track_id"] == 1)
        proto_add_1 += sum(1 for ev in mb.last_frame_events if ev["type"] == "PROTO_ADD" and ev["track_id"] == 1)

    tr1 = mb.active_tracks[1]
    assert ema_locked_1 == 0, f"PHẢI đạt 0 lần EMA_LOCKED cho #1 suốt 15 frame, got {ema_locked_1}"
    assert len(tr1.prototypes) >= 2, f"PHẢI thoát chết đói 1 prototype (len >= 2), got {len(tr1.prototypes)}"
    assert proto_add_1 >= 1, "PHẢI ghi nhận sự kiện PROTO_ADD cho góc nhìn mới của #1!"
    assert float(np.dot(tr1.prototypes[0].vector, e0)) >= 0.95
    assert max(float(np.dot(p.vector, v_pose2)) for p in tr1.prototypes) >= 0.95

    # Xác nhận mask truyền vào extract_batch cho #1 đã bị cắt sạch vùng đè với người 2 [454, 470]
    masks_seen_for_1 = [m for call in ext.received_calls for (b, m) in call if b == box1 and m is not None]
    assert len(masks_seen_for_1) >= 1
    ov_r, ov_c = _project_rect_to_mask_slice(box1, (454, 180, 470, 460), masks_seen_for_1[0].shape)
    if masks_seen_for_1[0][ov_r, ov_c].size > 0:
        assert int(np.count_nonzero(masks_seen_for_1[0][ov_r, ov_c])) == 0, (
            "extract_batch phải nhận exclusive_mask đã xóa 100% pixel vùng đè của người 2!"
        )


@pytest.mark.parametrize(
    "attack_name,attack_cos",
    [
        ("stranger_orthogonal", 0.0),
        ("bandpass_fake_pose", 0.68),
        ("ema_drift_poison", 0.88),
    ],
)
def test_cluster2_attack_heavy_50pct_occlusion_plus_stranger_stays_locked(
    attack_name: str,
    attack_cos: float,
) -> None:
    """
    [Attack — Che nặng 50% + Ngoại lai / Kéo trượt]
    Mặt nạ người 2 che ĐÚNG 50% mặt nạ người 1 (`r_clean = 0.50 < 0.65`) suốt 15 frame kèm vector kẻ lạ /
    vector góc giả / vector kéo trượt -> PHẢI khóa `EMA_LOCKED`, `len(tr1.prototypes) == 1`,
    và vector gốc (`prototypes[0]` lẫn `mean_feature`) không bị dịch chuyển (`dot > 0.999`).
    """
    frame = _make_hd_textured_frame()
    e0, e1, e3 = _basis(0), _basis(1), _basis(3)
    v_attack = _vec_with_cos(e0, e1, attack_cos)

    box1 = (300, 160, 500, 480)
    box2_init = (820, 160, 1020, 480)
    box2_ov = (380, 160, 580, 480)
    # Mặt nạ 1: [320, 480] (160px); Mặt nạ 2: [400, 560] -> đè [400, 480] = 80/160 = ĐÚNG 50.0%
    m1 = _make_rect_roi_mask(box1, (320, 180, 480, 460))
    m2_init = _make_rect_roi_mask(box2_init, (840, 180, 1000, 460))
    m2_ov = _make_rect_roi_mask(box2_ov, (400, 180, 560, 460))

    r_clean, _ = compute_exclusive_mask_clean_ratio(
        0, [{"bbox": box1, "mask": m1}, {"bbox": box2_ov, "mask": m2_ov}]
    )
    assert r_clean == pytest.approx(0.50, abs=0.04) and r_clean < 0.65

    state = {"vec1": e0}
    mb, _ = _make_bank(lambda b: state["vec1"] if b[0] < 350 else e3)
    _seed_two_isolated_tracks(mb, frame, box1, box2_init, m1, m2_init)

    state["vec1"] = v_attack
    locked_ev_count = 0
    for f in range(4, 19):
        mb.process_frame(
            frame, f,
            [
                {"raw_id": 10, "bbox": box1, "conf": 0.92, "mask": m1},
                {"raw_id": 20, "bbox": box2_ov, "conf": 0.92, "mask": m2_ov},
            ],
            dt=0.04,
        )
        locked_ev_count += sum(1 for ev in mb.last_frame_events if ev["type"] == "EMA_LOCKED" and ev["track_id"] == 1)

    tr1 = mb.active_tracks[1]
    assert locked_ev_count >= 1, f"[{attack_name}] Che 50% phải kích hoạt EMA_LOCKED!"
    assert len(tr1.prototypes) == 1, f"[{attack_name}] Che 50% tuyệt đối không được nạp thêm prototype!"
    assert float(np.dot(tr1.prototypes[0].vector, e0)) > 0.999, f"[{attack_name}] Prototype gốc bị trượt khi che 50%!"
    assert float(np.dot(tr1.mean_feature, e0)) > 0.999, f"[{attack_name}] mean_feature bị trượt khi che 50%!"


def test_cluster2_math_bound_ema_scale_040_strictly_smaller_step_and_unit_norm() -> None:
    """
    [Math Bound] Kiểm chứng trực tiếp `TrackMemory.update(..., ema_scale=0.40)` so với `ema_scale=1.0`
    (và tính đơn điệu `0.20 < 0.40 < 1.0`):
    - Bước trượt `||p_new_04 - p_old||` nhỏ hơn nghiêm ngặt `||p_new_10 - p_old||` (và `> 0`).
    - Tương tự cho `mean_feature`.
    - Bảo toàn chuẩn đơn vị `| ||p_new||_2 - 1.0 | < 1e-5` trên mọi nhánh.
    """
    e0, e1 = _basis(0), _basis(1)
    p_old = e0.copy()
    f_upd = _vec_with_cos(e0, e1, 0.86)  # >= proto_dup_thresh (0.80) -> kích hoạt nhánh EMA merge
    box = (400, 160, 520, 480)

    steps_proto: Dict[float, float] = {}
    steps_mean: Dict[float, float] = {}

    for scale in (0.20, 0.40, 1.00):
        tr = TrackMemory(
            track_id=1,
            initial_feature=p_old,
            initial_bbox=box,
            frame_idx=1,
            slicing_mode="unified",
            initial_quality=0.85,
            uses_deep_embedding=True,
        )
        tr.update(
            f_upd, box, frame_idx=2, allow_feature_update=True,
            quality_score=0.85, conf=0.90, ema_scale=scale,
        )
        p_new = tr.prototypes[0].vector
        m_new = tr.mean_feature

        assert abs(float(np.linalg.norm(p_new)) - 1.0) < 1e-5, f"Prototype mất chuẩn đơn vị tại ema_scale={scale}"
        assert abs(float(np.linalg.norm(m_new)) - 1.0) < 1e-5, f"mean_feature mất chuẩn đơn vị tại ema_scale={scale}"

        steps_proto[scale] = float(np.linalg.norm(p_new - p_old))
        steps_mean[scale] = float(np.linalg.norm(m_new - p_old))

    assert 1e-4 < steps_proto[0.20] < steps_proto[0.40] < steps_proto[1.00], (
        f"Bước trượt prototype phải đơn điệu tăng theo ema_scale: {steps_proto}"
    )
    assert 1e-4 < steps_mean[0.20] < steps_mean[0.40] < steps_mean[1.00], (
        f"Bước trượt mean_feature phải đơn điệu tăng theo ema_scale: {steps_mean}"
    )


# ===========================================================================
# CỤM 3 — `Head-Anchor Top-35% Mask Cue` & CHỐNG GHI ĐÈ NGOẠI HÌNH
# ===========================================================================

def test_cluster3_positive1_head_anchor_invariant_to_160px_bottom_table_crop() -> None:
    """
    [Positive 1 — Bất biến Cắt Đáy Bàn]
    Hộp full-body `(100, 100, 260, 500)` với vùng đầu ở trên (`y ∈ [100, 220]`), sau đó cắt đáy hộp
    đi `160 px` còn `(100, 100, 260, 340)` (ngồi khuất sau bàn):
    - Tâm hộp `bbox_center` nhảy đúng `80.0 px`.
    - `compute_head_anchor` dịch chuyển nhỏ hơn nhiều (`< 25.0 px`).
    - Kiểm chứng thêm tính an toàn (không NaN, nằm nửa trên hộp) khi `mask=None` hoặc mặt nạ toàn 0.
    """
    box_full = (100, 100, 260, 500)    # h=400, center=(180, 300)
    box_seated = (100, 100, 260, 340)  # h=240, center=(180, 220) -> nhảy đúng 80px

    c_full = bbox_center(box_full)
    c_seated = bbox_center(box_seated)
    center_jump = float(np.hypot(c_full[0] - c_seated[0], c_full[1] - c_seated[1]))
    assert center_jump == pytest.approx(80.0, abs=1e-6)

    # Dựng mặt nạ người thực tế: vùng đầu đậm ở y ∈ [105, 180] (lệch nhẹ x=180), cổ/vai y ∈ [180, 220], thân dưới [220, 500]
    mask_full = np.zeros((400, 160), dtype=np.float32)
    mask_full[5:80, 35:125] = 1.0     # vùng đầu (y ∈ [105, 180], rộng 90px)
    mask_full[80:120, 58:102] = 1.0   # cổ / vai trên (y ∈ [180, 220], rộng 44px)
    mask_full[120:400, 58:102] = 1.0  # thân dưới + chân (y ∈ [220, 500])
    mask_seated = mask_full[:240, :].copy()  # Cắt chính xác 160px đáy!

    h_full = compute_head_anchor(box_full, mask_full)
    h_seated = compute_head_anchor(box_seated, mask_seated)
    head_shift = float(np.hypot(h_full[0] - h_seated[0], h_full[1] - h_seated[1]))

    assert head_shift < 25.0, (
        f"Head-Anchor phải bất biến trước cắt đáy bàn 160px (< 25px vs center jump 80px), got {head_shift:.2f}px"
    )
    assert head_shift < center_jump * 0.35
    assert 100.0 <= h_full[1] <= 220.0 and 100.0 <= h_seated[1] <= 220.0

    # Kiểm chứng fallback khi mask=None hoặc mask toàn 0
    for deg_mask in (None, np.zeros((240, 160), dtype=np.float32)):
        hf = compute_head_anchor(box_seated, deg_mask)
        assert math.isfinite(hf[0]) and math.isfinite(hf[1])
        assert hf[0] == pytest.approx(180.0, abs=1e-4)
        assert 100.0 < hf[1] < c_seated[1]


def test_cluster3_positive2_head_anchor_tie_break_identical_appearance() -> None:
    """
    [Positive 2 — Tie-Break giữa 2 ứng viên cùng ngoại hình]
    2 track `lost` (`#1`, `#2`) có ngoại hình GIỐNG HỆT NHAU (`e0`) và cùng `last_center` (cô lập hoàn toàn
    `prox_bonus`), nhưng `#1` có `last_head_anchor` khớp (`d_head = 5 px`), `#2` ở xa (`d_head = 250 px`):
    -> `score_against_waiting_pool(..., head_anchor=...)` cộng `head_bonus ∈ (0, 0.04]` làm
       `comp(#1) > comp(#2)` (`passing[0][2] == 1`) trong khi **`eff_sim(#1) == eff_sim(#2)`** tuyệt đối!
    """
    e0 = _basis(0)
    box = (400, 160, 520, 480)
    center = bbox_center(box)  # (460.0, 320.0)
    q_head = (465.0, 200.0)

    tr1 = _make_lost_track(1, e0, bbox=box, head_anchor=(460.0, 200.0), exited_border=False, lost_elapsed_sec=2.0)
    tr2 = _make_lost_track(2, e0, bbox=box, head_anchor=(715.0, 200.0), exited_border=False, lost_elapsed_sec=2.0)
    assert float(np.hypot(q_head[0] - tr1.last_head_anchor[0], q_head[1] - tr1.last_head_anchor[1])) == pytest.approx(5.0, abs=1e-4)
    assert float(np.hypot(q_head[0] - tr2.last_head_anchor[0], q_head[1] - tr2.last_head_anchor[1])) == pytest.approx(250.0, abs=1e-4)

    mb, _ = _make_bank(lambda _b: e0)
    mb.lost_tracks = {1: tr1, 2: tr2}

    passing, _ = score_against_waiting_pool(
        mb, lambda _m: e0, box, center, conf=0.90, is_interacting=True,
        cid=-1, had_prior=False, frame_idx=60, max_extrap=30,
        frame_diag=1468.0, current_frame_canonical_ids=set(),
        include_dormant=False, head_anchor=q_head,
    )
    assert len(passing) == 2
    by_id = {rec[2]: rec for rec in passing}
    comp1, eff1 = by_id[1][0], by_id[1][1]
    comp2, eff2 = by_id[2][0], by_id[2][1]

    # #1 thắng tie-break, eff_sim tuyệt đối bằng nhau, phần chênh chính là head_bonus ∈ (0, 0.04]
    assert passing[0][2] == 1, f"#1 (d_head=5px) phải thắng tie-break trước #2 (d_head=250px), got {passing}"
    assert eff1 == pytest.approx(eff2, abs=1e-6), "head_bonus tuyệt đối không được làm thay đổi eff_sim!"
    head_bonus = comp1 - comp2
    assert 0.0 < head_bonus <= 0.04 + 1e-6, f"head_bonus phải nằm trong (0, 0.04], got {head_bonus:.6f}"


@pytest.mark.parametrize("stranger_sim", [0.45, 0.50])
def test_cluster3_attack1_anti_override_stranger_at_exact_head_position_rejected(stranger_sim: float) -> None:
    """
    [Attack 1 — Anti-Override] Kẻ lạ mặt đứng tại ĐÚNG vị trí đầu (`d_head = 0 px`, `dist = 0 px`),
    khiến `eff_sim + prox_bonus (0.04) + head_bonus (0.04) >= 0.53 > req_thresh (0.52)`,
    NHƯNG `eff_sim ∈ {0.45, 0.50} < req_thresh (0.52)`:
    -> `passing` PHẢI rỗng (`[]`), `head_bonus` TUYỆT ĐỐI KHÔNG được kéo kẻ lạ vượt ngưỡng ngoại hình!
    """
    e0, e1 = _basis(0), _basis(1)
    q_stranger = _vec_with_cos(e0, e1, stranger_sim)
    box = (400, 160, 520, 480)
    center = bbox_center(box)
    head_pt = (460.0, 200.0)

    tr1 = _make_lost_track(1, e0, bbox=box, head_anchor=head_pt, exited_border=False, lost_elapsed_sec=1.0)
    mb, _ = _make_bank(lambda _b: q_stranger)
    mb.lost_tracks = {1: tr1}

    passing, all_scores = score_against_waiting_pool(
        mb, lambda _m: q_stranger, box, center, conf=0.90, is_interacting=True,
        cid=-1, had_prior=False, frame_idx=30, max_extrap=30,
        frame_diag=1468.0, current_frame_canonical_ids=set(),
        include_dormant=False, head_anchor=head_pt,
    )
    assert passing == [], (
        f"ANTI-OVERRIDE VIOLATION! Kẻ lạ sim={stranger_sim} (< 0.52) bị kéo qua ngưỡng bởi head_bonus: {passing}"
    )
    assert len(all_scores) == 1
    comp, eff_s, lid, req_t = all_scores[0]
    assert lid == 1
    assert eff_s == pytest.approx(stranger_sim, abs=1e-4)
    assert req_t == pytest.approx(0.52, abs=1e-4)
    assert comp > req_t, "Ca tấn công phải đủ mạnh sao cho composite > req_thresh nếu thiếu chốt tách eff_sim!"


def test_cluster3_attack2_doorway_exited_border_over_1_5s_disables_head_bonus() -> None:
    """
    [Attack 2 — Doorway `exited_border=True, elapsed > 1.5s`]
    Track rời mép quá `1.5s` (`lost_elapsed_sec = 2.0s`), dù truy vấn trùng khít `d_head = 0 px`:
    -> `head_bonus` PHẢI bằng `0.0` (`comp == eff_sim`, tắt hoàn toàn ưu đãi vị trí đầu sau khi rời mép cửa!).
    - Đối chứng (control): cùng thiết lập nhưng `exited_border=False` -> `head_bonus > 0.0`.
    """
    e0, e1 = _basis(0), _basis(1)
    q_match = _vec_with_cos(e0, e1, 0.80)
    box = (10, 160, 130, 480)
    center = bbox_center(box)
    head_pt = (70.0, 200.0)

    # Attack: exited_border=True, elapsed=2.0s (> 1.5s) -> head_bonus == 0.0 & prox_bonus == 0.0
    tr_door = _make_lost_track(1, e0, bbox=box, head_anchor=head_pt, exited_border=True, lost_elapsed_sec=2.0)
    mb, _ = _make_bank(lambda _b: q_match)
    mb.lost_tracks = {1: tr_door}

    passing_door, _ = score_against_waiting_pool(
        mb, lambda _m: q_match, box, center, conf=0.90, is_interacting=False,
        cid=-1, had_prior=False, frame_idx=60, max_extrap=30,
        frame_diag=1468.0, current_frame_canonical_ids=set(),
        include_dormant=False, head_anchor=head_pt,
    )
    assert len(passing_door) == 1
    comp_door, eff_door = passing_door[0][0], passing_door[0][1]
    assert comp_door == pytest.approx(eff_door, abs=1e-6), (
        f"Track rời mép > 1.5s phải tắt hoàn toàn head_bonus & prox_bonus: comp={comp_door:.5f} vs eff={eff_door:.5f}"
    )

    # Control: exited_border=False cùng elapsed=2.0s, đối chiếu d_head=0 vs d_head=300 để xác nhận head_bonus > 0
    tr_in_near = _make_lost_track(1, e0, bbox=box, head_anchor=head_pt, exited_border=False, lost_elapsed_sec=2.0)
    tr_in_far = _make_lost_track(2, e0, bbox=box, head_anchor=(370.0, 200.0), exited_border=False, lost_elapsed_sec=2.0)
    mb_ctrl, _ = _make_bank(lambda _b: q_match)
    mb_ctrl.lost_tracks = {1: tr_in_near, 2: tr_in_far}
    passing_ctrl, _ = score_against_waiting_pool(
        mb_ctrl, lambda _m: q_match, box, center, conf=0.90, is_interacting=False,
        cid=-1, had_prior=False, frame_idx=60, max_extrap=30,
        frame_diag=1468.0, current_frame_canonical_ids=set(),
        include_dormant=False, head_anchor=head_pt,
    )
    by_id = {rec[2]: rec for rec in passing_ctrl}
    assert by_id[1][0] - by_id[2][0] == pytest.approx(0.04, abs=1e-5)


def test_cluster3_end_to_end_memory_bank_propagates_head_anchor_into_lost_pool() -> None:
    """
    [End-to-End Integration] Kiểm chứng `AppearanceMemoryBank.process_frame()` cập nhật
    `tr.last_head_anchor` từ mặt nạ vùng đầu (lệch trái rõ rệt so với tâm hình học của bbox)
    và bảo toàn nguyên vẹn tọa độ này khi track chuyển sang `lost_tracks`.
    """
    frame = _make_hd_textured_frame()
    e0 = _basis(0)
    mb, _ = _make_bank(lambda _b: e0)

    box = (400, 160, 600, 480)  # center x = 500; đặt vùng đầu lệch hẳn sang trái x ∈ [420, 470], y ∈ [170, 250]
    m_left_head = _make_rect_roi_mask(box, (420, 170, 470, 460))

    for f in range(1, 5):
        out = mb.process_frame(
            frame, f, [{"raw_id": 10, "bbox": box, "conf": 0.92, "mask": m_left_head}], dt=0.1
        )
        assert out[0]["track_id"] == 1

    hx, hy = mb.active_tracks[1].last_head_anchor
    assert 420.0 <= hx <= 470.0, f"last_head_anchor phải bám tâm vùng đầu mặt nạ [420,470] (không phải center 500): {hx}"
    assert 170.0 <= hy <= 280.0

    # Cho track biến mất sang lost_tracks (> dormant 0.35s)
    for f in range(5, 11):
        mb.process_frame(frame, f, [], dt=0.1)
    assert 1 in mb.lost_tracks
    assert mb.lost_tracks[1].last_head_anchor == pytest.approx((hx, hy), abs=1e-4)
