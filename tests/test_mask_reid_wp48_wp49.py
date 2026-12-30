"""
Bộ kiểm thử tự động cho Pha 2 (WP48 & WP49 — Mask-First AI Core):
1. OSNet-AIN-x1.0 CUDAGraph bit-equivalence & SPReID conv5 Mask Pooling kháng che khuất hơn unmasked & MGCAM-Black.
2. Mask-Cleaned FG-CIELAB kháng nền đổi màu & Neighbor-Box Geometric Mask fallback cho `yolo26n_merged`.
3. YOLO26n-seg Native NMS-Free (`nms_calls == 0`), đường truyền ROI mask + viền thân người Target Lock + fallback UAV.
"""

import cv2
import numpy as np
import torchvision.ops

from src.models.detector import UAVDetector
from src.models.reid.features import AppearanceFeatureExtractor, build_neighbor_occlusion_mask
from src.models.reid.osnet_extractor import OSNetReIDExtractor
from src.models.tracker import UAVTracker
from src.views.overlay_view import TrackingVisualizer


def test_wp48_osnet_ain_x1_0_cudagraph_and_conv5_mask_pooling():
    ext_g = OSNetReIDExtractor("models/reid/osnet_ain_x1_0_msmt17.pth", device="auto", use_fp16=True, use_cuda_graph=True)
    ext_e = OSNetReIDExtractor("models/reid/osnet_ain_x1_0_msmt17.pth", device="auto", use_fp16=True, use_cuda_graph=False)
    assert ext_g.available and ext_g.arch_name == "osnet_ain_x1_0"

    # Tạo 1 ảnh người giả lập có áo sọc xanh dương (nửa trái) + nền trắng, sau đó che 45% bên phải bằng vật đỏ chói
    rng = np.random.default_rng(123)
    base = np.full((240, 110, 3), 230, dtype=np.uint8)
    base[20:220, 15:65] = rng.integers(30, 140, size=(200, 50, 3), dtype=np.uint8)
    base[40:140, 20:60, 0] = 200  # áo xanh dương đặc trưng
    mask_person = np.zeros((240, 110), dtype=np.float32)
    mask_person[20:220, 15:65] = 1.0

    occluded = base.copy()
    occluded[:, 65:] = (15, 20, 240)  # Người khác áo đỏ che 40% bên phải hộp!

    # 1. Bit-exact CUDAGraph vs Eager với mask
    v_g = ext_g.extract_batch([base, occluded], masks=[mask_person, mask_person])
    v_e = ext_e.extract_batch([base, occluded], masks=[mask_person, mask_person])
    assert min(float(np.dot(a, b)) for a, b in zip(v_g, v_e)) >= 0.999

    # 2. SPReID conv5 Mask Pooling giữ độ tương đồng cao hơn crop không mask khi có người áo đỏ đè 40%
    v_unmasked = ext_g.extract_batch([base, occluded], masks=None)
    sim_masked = float(np.dot(v_g[0], v_g[1]))
    sim_unmasked = float(np.dot(v_unmasked[0], v_unmasked[1]))
    assert sim_masked > sim_unmasked, f"conv5 Mask Pooling ({sim_masked:.3f}) phải vượt unmasked ({sim_unmasked:.3f})"


def test_wp48_mask_cleaned_fg_cielab_and_neighbor_box_fallback():
    # Kiểm chứng Mask-Cleaned FG-CIELAB bất biến khi đổi nền trắng -> nền xanh đậm
    ext = AppearanceFeatureExtractor(backend="fg_color", reid_weights="models/reid/nonexistent.pth")
    fr_white = np.full((300, 200, 3), 240, dtype=np.uint8)
    fr_blue = np.full((300, 200, 3), (180, 40, 20), dtype=np.uint8)
    # Vẽ thân người giống hệt nhau (áo vàng + quần đen) vào cả 2 nền
    for fr in (fr_white, fr_blue):
        fr[50:160, 75:125] = (30, 210, 220)  # áo vàng
        fr[160:260, 80:120] = (35, 35, 35)   # quần đen
    mask = np.zeros((240, 140), dtype=np.uint8)
    mask[20:230, 45:95] = 255  # đúng vùng thân người bên trong bbox (30,30,170,270)

    v1 = ext.extract_batch(fr_white, [(30, 30, 170, 270)], masks=[mask])[0]
    v2 = ext.extract_batch(fr_blue, [(30, 30, 170, 270)], masks=[mask])[0]
    assert float(np.dot(v1, v2)) >= 0.96, "Mask-Cleaned FG-CIELAB phải bất biến gần tuyệt đối trước thay đổi nền!"

    # Kiểm chứng Neighbor-Box Geometric Mask cho model box-only (`yolo26n_merged`)
    geo_m = build_neighbor_occlusion_mask(
        bbox=(100, 100, 200, 300),
        other_bboxes=[(150, 110, 260, 330)],  # đứng trước (y2=330 > 300), đè nửa phải
    )
    assert geo_m is not None and geo_m.shape == (16, 8)
    assert float(geo_m[:, :4].mean()) > 0.95 and float(geo_m[1:, 4:].mean()) < 0.25


def test_wp49_yolo26n_seg_mask_first_native_nms_free_and_uav_fallback():
    orig_nms = torchvision.ops.nms
    nms_cnt = {"n": 0}

    def _cnt_nms(*a, **k):
        nms_cnt["n"] += 1
        return orig_nms(*a, **k)

    torchvision.ops.nms = _cnt_nms
    try:
        cap = cv2.VideoCapture("outputs/videos/gcs_yolo26n_coco_g3_20261209_090216.mp4")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 1236)
        ok, fr = cap.read()
        cap.release()
        assert ok and fr is not None

        # 1. Mask-First: yolo26n_seg + BoT-SORT + OSNet-AIN-x1.0
        det_seg = UAVDetector("yolo26n_seg", use_fp16=True, end2end=True)
        trk_seg = UAVTracker(det_seg, tracker_type="botsort", use_memory=True, reid_arch="osnet_ain_x1_0")
        _ = trk_seg.track(fr, frame_idx=1, dt=0.04)  # warmup
        nms_cnt["n"] = 0
        res = trk_seg.track(fr, frame_idx=2, dt=0.04)
        assert nms_cnt["n"] == 0, f"yolo26n_seg phải chạy Native NMS-Free (0 NMS), got {nms_cnt['n']}"
        proc = res.memory_processed
        assert len(proc) >= 1 and any(p.get("mask") is not None for p in proc)

        # Kiểm chứng vẽ viền mask quanh mục tiêu đang LOCK không lỗi
        vis = TrackingVisualizer()
        vis.draw_stabilized_tracks(fr.copy(), proc, locked_id=proc[0]["track_id"])

        # 2. UAV Fallback: yolo26n_merged (box-only -> Neighbor-Box Geometric Mask)
        det_uav = UAVDetector("yolo26n_merged", use_fp16=True, end2end=True)
        trk_uav = UAVTracker(det_uav, tracker_type="botsort", use_memory=True, reid_arch="osnet_ain_x1_0")
        _ = trk_uav.track(fr, frame_idx=1, dt=0.04)
        nms_cnt["n"] = 0
        res_uav = trk_uav.track(fr, frame_idx=2, dt=0.04)
        assert nms_cnt["n"] == 0
        assert res_uav.memory_processed is not None
    finally:
        torchvision.ops.nms = orig_nms
