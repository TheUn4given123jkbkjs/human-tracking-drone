"""
Unit tests cho Pha 3 (`WP58`) & Pha 4 (`WP64` — Cổng Verifier `SAM 2.1` Đa Tiêu Chí Khắt Khe):
1. Hồi quy P0 `UAVTracker._extract_roi_masks` với tensor `torch.uint8` nhị phân `{0, 1}` của `Segment26`.
2. Kiểm chứng toán học & định dạng chuẩn Ultralytics `verify_image_label` cho `scripts/sam2_gt_to_polygon.py`.
3. Kiểm chứng cổng Verifier `WP64` (`scripts/sam2_verifier_gates.py` + `scripts/audit_polygon_labels.py`):
   - Chặn tự cắt cạnh (`has_self_intersection`), chặn hộp chữ nhật 4 đỉnh (`V < 6`), chặn mặt nạ rỗng răng cưa (`solidity < 0.45 / 0.58`).
   - Chặn lem hộp người cạnh (`> 0.10`), lem thuyền/phao (`> 0.25`, miễn trừ khi ngồi trong thuyền `>= 80%`), và bọt sóng lóa (`> 35%`).
   - Tăng sáng tạm `CLAHE(3.0) + gamma(0.6)` khi `mean_Y < 55` cho `SAM2Predictor` mà giữ nguyên 100% mảng RGB gốc.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from src.config import PROJECT_ROOT

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str((PROJECT_ROOT / "Ultralytics").resolve()))
from ultralytics.data.utils import verify_image_label
from ultralytics.utils.ops import segments2boxes

try:
    from local.scripts.audit_polygon_labels import audit_polygon_vs_bbox_dirs
    from local.scripts.sam2_gt_to_polygon import (
        ConversionStats,
        SAM2PolygonConverter,
        bbox_iou_xyxy,
        build_inscribed_polygon,
        extract_polygon_from_logit_256,
        format_yolo_seg_lines,
        is_box_preserving_polygon,
    )
    from local.scripts.sam2_roi_refiner import (
        bridge_split_human_contours,
        build_guided_point_prompts,
        check_extremity_coverage,
        compute_core_vs_border_fg_ratio,
        compute_water_ring_lab_affinity,
        merge_coco_multipart_mst_jordan,
        plan_adaptive_roi_tiles,
    )
    from local.scripts.sam2_verifier_gates import (
        compute_exclusion_overlap_ratio,
        compute_foam_glint_ratio,
        compute_neighbor_bleed_ratio,
        enhance_dark_for_sam2,
        has_self_intersection,
        polygon_solidity,
        repair_self_intersecting_polygon,
    )
    _HAS_OFFLINE_SAM2_SCRIPTS = True
except ImportError:
    _HAS_OFFLINE_SAM2_SCRIPTS = False

_SKIP_NO_LOCAL_SAM2 = pytest.mark.skipif(
    not _HAS_OFFLINE_SAM2_SCRIPTS,
    reason="Offline SAM2 data scripts reside in local/scripts/ (gitignored).",
)
from src.models.reid.crop_quality import compute_crop_quality
from src.models.tracker import UAVTracker


def test_segment26_binary_uint8_mask_vis_ratio_not_divided_by_255() -> None:
    """Chặn hồi quy P0: `Results.masks.data` kiểu `torch.uint8` giá trị `{0, 1}` phải giữ `vis_ratio ~ 0.75` và `is_clean == True`."""
    m_data = torch.zeros((1, 160, 160), dtype=torch.uint8)
    m_data[0, 40:100, 60:100] = 1
    fake_res = SimpleNamespace(masks=SimpleNamespace(data=m_data))
    xyxys = np.array([[240.0, 160.0, 400.0, 480.0]], dtype=np.float32)

    roi_masks, vis_ratios = UAVTracker._extract_roi_masks(fake_res, xyxys, (640, 640))
    assert roi_masks[0] is not None and vis_ratios[0] is not None
    assert 0.70 <= vis_ratios[0] <= 0.80, f"vis_ratio bị chia sai 255: {vis_ratios[0]}"

    frame = np.full((640, 640, 3), 120, dtype=np.uint8)
    frame[160:480:4, 240:400] = 230
    q_score, is_clipped, reason = compute_crop_quality(
        frame=frame,
        bbox=(240, 160, 400, 480),
        conf=0.82,
        is_interacting=False,
    )
    assert not is_clipped and reason == "clean"
    if vis_ratios[0] < 0.22:
        q_score = min(q_score, 0.30)
    assert q_score >= 0.45, f"q_score bị ép thấp sai do vis_ratio={vis_ratios[0]}: {q_score}"


@_SKIP_NO_LOCAL_SAM2
def test_inscribed_polygon_preserves_exact_gt_bbox_and_ultralytics_format(tmp_path: Path) -> None:
    """`build_inscribed_polygon` phải cho `segments2boxes` khớp GT BBox 100% và qua cổng `verify_image_label`."""
    gt_xyxy = np.array([0.20, 0.30, 0.36, 0.62], dtype=np.float32)
    poly = build_inscribed_polygon(gt_xyxy, num_vertices=12)
    assert poly.shape == (12, 2)
    assert float(poly.min()) >= 0.0 and float(poly.max()) <= 1.0

    derived_xywh = segments2boxes([poly])[0]
    xc, yc, bw, bh = derived_xywh
    derived_xyxy = [xc - 0.5 * bw, yc - 0.5 * bh, xc + 0.5 * bw, yc + 0.5 * bh]
    assert bbox_iou_xyxy(derived_xyxy, gt_xyxy) > 0.999

    im_path = tmp_path / "sample.jpg"
    lb_path = tmp_path / "sample.txt"
    cv2.imwrite(str(im_path), np.zeros((360, 640, 3), dtype=np.uint8))
    lb_path.write_text(format_yolo_seg_lines([(0, poly)]), encoding="utf-8")

    res = verify_image_label((str(im_path), str(lb_path), "", False, 1, 0, 0, False))
    _, lb, _, segments, _, _, nf_f, _, nc_f, msg = res
    assert nf_f == 1 and nc_f == 0, f"verify_image_label báo lỗi: {msg}"
    assert len(lb) == 1 and len(segments) == 1 and segments[0].shape[0] >= 12


@_SKIP_NO_LOCAL_SAM2
def test_converter_clamps_neighbor_bleed_and_preserves_100pct_gt_boxes(tmp_path: Path) -> None:
    """Kiểm chứng bộ chuyển đổi bảo toàn 100% nhãn GT, kẹp biên `GT+4%`, nhận diện bóng người cong `V >= 6` & bác bỏ mặt nạ hỏng."""
    img = np.full((1080, 1920, 3), 120, dtype=np.uint8)
    lbl_path = tmp_path / "frame01.txt"
    lines = [
        "0 0.500000 0.500000 0.080000 0.240000",
        "0 0.250000 0.400000 0.040000 0.150000",
        "0 0.800000 0.200000 0.005208 0.012963",
        "0 0.800000 0.200000 0.005208 0.012963",
    ]
    lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    conv = SAM2PolygonConverter(min_sam_px=16.0)

    def _fake_sam_chunks(im_bgr: np.ndarray, boxes_px: np.ndarray):
        assert len(boxes_px) == 2
        logits = np.full((2, 256, 256), -4.0, dtype=np.float32)
        r_256 = min(256.0 / 1080.0, 256.0 / 1920.0)
        b0 = boxes_px[0] * r_256
        cx0, cy0 = int(round(0.5 * (b0[0] + b0[2]))), int(round(0.5 * (b0[1] + b0[3])))
        rx0, ry0 = max(3, int(round(0.45 * (b0[2] - b0[0])))), max(6, int(round(0.65 * (b0[3] - b0[1]))))
        # Vẽ bóng elip thân người cong tự nhiên (`V >= 6`) cố tình tràn dọc 1.3x ra ngoài hộp để kiểm chứng kẹp biên GT+4%
        mask_canvas = np.zeros((256, 256), dtype=np.uint8)
        cv2.ellipse(mask_canvas, (cx0, cy0), (rx0, ry0), 0, 0, 360, 255, -1)
        logits[0, mask_canvas > 0] = 3.5
        # Hộp 1: mặt nạ hỏng 1 pixel -> bị từ chối về FB12
        logits[1, int(boxes_px[1][1] * r_256), int(boxes_px[1][0] * r_256)] = 2.0
        return logits, np.array([0.88, 0.75], dtype=np.float32)

    conv._run_sam_chunks = _fake_sam_chunks  # type: ignore[method-assign]
    stats = ConversionStats()
    records = conv.convert_single_image(img, lbl_path, stats=stats)

    assert len(records) == 3
    assert stats.to_dict()["zero_drop_verified"] is True
    assert stats.dedup_dropped_boxes == 1
    assert stats.sam_accepted == 1
    assert stats.quality_ellipse_fallback == 1
    assert stats.tiny_ellipse_fallback == 1

    _, poly0 = records[0]
    assert len(poly0) >= 6 and not has_self_intersection(poly0)
    assert poly0[:, 1].min() >= 0.38 - 0.24 * 0.05
    assert poly0[:, 1].max() <= 0.62 + 0.24 * 0.05

    out_rows = format_yolo_seg_lines(records).strip().splitlines()
    assert len(out_rows) == 3
    for r in out_rows:
        toks = r.split()
        assert len(toks) >= 9 and (len(toks) % 2 == 1)


@_SKIP_NO_LOCAL_SAM2
def test_box_preserving_gate_rejects_half_torso_truncation_and_auditor_verifies_dataset(tmp_path: Path) -> None:
    """Chặn mặt nạ cụt chân / hộp 4 đỉnh và kiểm chứng `audit_polygon_vs_bbox_dirs` cùng ngưỡng sàn theo tầng."""
    gt_box = np.array([0.40, 0.20, 0.50, 0.60], dtype=np.float32)
    half_torso = build_inscribed_polygon([0.40, 0.20, 0.50, 0.42], num_vertices=12)
    assert not is_box_preserving_polygon(half_torso, gt_box, box_iou=0.60, area_ratio=0.45)

    # Hộp chữ nhật 4 đỉnh tràn nền (`V = 4 < 6`, `area_ratio = 0.96 > 0.90`) phải bị bác bỏ
    rect_4v = np.array([[0.40, 0.20], [0.50, 0.20], [0.50, 0.60], [0.40, 0.60]], dtype=np.float32)
    assert not is_box_preserving_polygon(rect_4v, gt_box, box_iou=1.0, area_ratio=0.96)

    full_body = build_inscribed_polygon([0.405, 0.210, 0.495, 0.590], num_vertices=16)
    assert is_box_preserving_polygon(full_body, gt_box, box_iou=0.855, area_ratio=0.67)

    nadir_gt = np.array([0.30, 0.40, 0.50, 0.50], dtype=np.float32)
    nadir_chopped_x = build_inscribed_polygon([0.30, 0.40, 0.40, 0.50], num_vertices=16)
    assert not is_box_preserving_polygon(nadir_chopped_x, nadir_gt, box_iou=0.68, area_ratio=0.45)
    nadir_clean = build_inscribed_polygon([0.31, 0.41, 0.49, 0.49], num_vertices=16)
    assert is_box_preserving_polygon(nadir_clean, nadir_gt, box_iou=0.72, area_ratio=0.56)

    logit_bottom = np.full((256, 256), -4.0, dtype=np.float32)
    r_256 = 256.0 / 1920.0
    gt_bottom_px = np.array([900.0, 960.0, 960.0, 1080.0], dtype=np.float32)
    logit_bottom[int(960 * r_256) : int(1080 * r_256), int(900 * r_256) : int(960 * r_256)] = 4.0
    ext_bot = extract_polygon_from_logit_256(logit_bottom, gt_bottom_px, 1920, 1080)
    assert ext_bot is not None and ext_bot[1] >= 0.85, f"Nén biên dưới 16:9 làm sụt IoU: {ext_bot}"

    im_dir, gt_dir, seg_dir = tmp_path / "images", tmp_path / "gt_labels", tmp_path / "seg_labels"
    for d in (im_dir, gt_dir, seg_dir):
        d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(im_dir / "f1.jpg"), np.full((360, 640, 3), 90, dtype=np.uint8))
    (gt_dir / "f1.txt").write_text("0 0.450000 0.400000 0.100000 0.400000\n", encoding="utf-8")
    (seg_dir / "f1.txt").write_text(format_yolo_seg_lines([(0, full_body)]), encoding="utf-8")

    out_png = tmp_path / "audit_qc.png"
    rep_ok = audit_polygon_vs_bbox_dirs(im_dir, gt_dir, seg_dir, out_png=out_png, default_wh=(640, 360), stratum="pair2_oblique")
    assert rep_ok["passed"] is True
    assert rep_ok["self_intersecting_polygons"] == 0
    assert rep_ok["neighbor_bleed_violations"] == 0
    assert rep_ok["sam_vs_fallback"]["sam_real_count"] == 1
    assert out_png.is_file()

    fb_gt_lines = [f"0 {0.12 + k * 0.14:.6f} 0.500000 0.080000 0.300000" for k in range(6)]
    fb_polys = [(0, build_inscribed_polygon([0.08 + k * 0.14, 0.35, 0.16 + k * 0.14, 0.65], 12)) for k in range(6)]
    (gt_dir / "f1.txt").write_text("\n".join(fb_gt_lines) + "\n", encoding="utf-8")
    (seg_dir / "f1.txt").write_text(format_yolo_seg_lines(fb_polys), encoding="utf-8")
    rep_all_fb = audit_polygon_vs_bbox_dirs(im_dir, gt_dir, seg_dir, default_wh=(640, 360))
    assert rep_all_fb["passed"] is False
    assert rep_all_fb["sam_vs_fallback"]["sam_eligible_accept_pct"] == 0.0


@_SKIP_NO_LOCAL_SAM2
def test_wp64_topology_solidity_neighbor_bleed_water_glint_and_dark_clahe(tmp_path: Path) -> None:
    """Kiểm chứng toàn diện 5 cổng Verifier mới của `WP64.1` & `WP64.2`."""
    gt_box = np.array([0.20, 0.20, 0.40, 0.60], dtype=np.float32)

    # 1. Đa giác hình nơ tự cắt (`bowtie`) bị phát hiện và chặn đứng; hàm repair khôi phục đa giác đơn hợp lệ
    bowtie = np.array(
        [[0.21, 0.21], [0.39, 0.59], [0.39, 0.21], [0.30, 0.35], [0.21, 0.59], [0.21, 0.40]],
        dtype=np.float32,
    )
    assert has_self_intersection(bowtie) is True
    assert not is_box_preserving_polygon(bowtie, gt_box, box_iou=0.88, area_ratio=0.50)
    repaired = repair_self_intersecting_polygon(bowtie, 640, 640)
    assert repaired is not None and not has_self_intersection(repaired)

    # 2. Đa giác răng cưa rỗng (`solidity < 0.45`) bị chặn bởi cổng solidity
    spiky_hollow = np.array(
        [
            [0.30, 0.20],
            [0.31, 0.39],
            [0.40, 0.40],
            [0.31, 0.41],
            [0.30, 0.60],
            [0.29, 0.41],
            [0.20, 0.40],
            [0.29, 0.39],
        ],
        dtype=np.float32,
    )
    assert not has_self_intersection(spiky_hollow)
    assert polygon_solidity(spiky_hollow) < 0.30
    assert not is_box_preserving_polygon(spiky_hollow, gt_box, box_iou=0.95, area_ratio=0.35)

    # 3. Chặn tràn mặt nạ sang người đứng kế bên (`gt_j \ gt_i > 0.10`) cả ở Verifier lẫn Auditor
    gt_i = np.array([0.20, 0.20, 0.34, 0.60], dtype=np.float32)
    gt_j = np.array([0.33, 0.20, 0.47, 0.60], dtype=np.float32)
    bleeding_poly = build_inscribed_polygon([0.20, 0.20, 0.40, 0.60], num_vertices=16)
    bleed_r = compute_neighbor_bleed_ratio(bleeding_poly, gt_i, [gt_i, gt_j], own_idx=0)
    assert bleed_r > 0.20

    im_dir, gt_dir, seg_dir = tmp_path / "im_bleed", tmp_path / "gt_bleed", tmp_path / "seg_bleed"
    for d in (im_dir, gt_dir, seg_dir):
        d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(im_dir / "b1.jpg"), np.full((400, 600, 3), 100, dtype=np.uint8))
    (gt_dir / "b1.txt").write_text("0 0.270000 0.400000 0.140000 0.400000\n0 0.400000 0.400000 0.140000 0.400000\n", encoding="utf-8")
    clean_p2 = build_inscribed_polygon([0.335, 0.21, 0.465, 0.59], num_vertices=16)
    (seg_dir / "b1.txt").write_text(format_yolo_seg_lines([(0, bleeding_poly), (0, clean_p2)]), encoding="utf-8")
    rep_bleed = audit_polygon_vs_bbox_dirs(im_dir, gt_dir, seg_dir, default_wh=(600, 400), stratum="pair2_oblique")
    assert rep_bleed["passed"] is False and rep_bleed["neighbor_bleed_violations"] >= 1

    # 4. Pair 4 Water-SAR: chặn tràn sang hộp thuyền (`> 0.25`), miễn trừ khi người ngồi trong thuyền (`>= 80%`), và chặn bọt sóng trắng (`> 35%`)
    swimmer_gt = np.array([0.30, 0.40, 0.40, 0.56], dtype=np.float32)
    boat_box = np.array([0.38, 0.35, 0.62, 0.62], dtype=np.float32)
    swimmer_bleed_boat = build_inscribed_polygon([0.30, 0.40, 0.48, 0.56], num_vertices=16)
    assert compute_exclusion_overlap_ratio(swimmer_bleed_boat, swimmer_gt, [boat_box]) > 0.30
    seated_in_boat_gt = np.array([0.42, 0.40, 0.50, 0.55], dtype=np.float32)
    seated_poly = build_inscribed_polygon([0.425, 0.405, 0.495, 0.545], num_vertices=16)
    assert compute_exclusion_overlap_ratio(seated_poly, seated_in_boat_gt, [boat_box]) == 0.0

    foam_img = np.full((400, 400, 3), 252, dtype=np.uint8)  # trắng chói V=252, S=0 > 42%
    foam_poly = build_inscribed_polygon([0.31, 0.41, 0.39, 0.55], num_vertices=16)
    assert compute_foam_glint_ratio(foam_img, foam_poly) > 0.85
    # Áo xám sáng (V=200, S=30) KHÔNG bị nhận nhầm là bọt sóng chói lóa
    light_shirt = np.full((400, 400, 3), (185, 200, 178), dtype=np.uint8)
    assert compute_foam_glint_ratio(light_shirt, foam_poly) < 0.05
    conv_water = SAM2PolygonConverter(domain="water_sar")
    assert conv_water.max_area_ratio == 0.78 and conv_water.min_solidity == 0.35 and conv_water.max_foam_glint_ratio == 0.42

    # 5. Pair 5 Night CLAHE: tăng sáng tạm khi `mean_Y < 58` (toàn khung hoặc cục bộ ROI) mà giữ nguyên 100% ảnh gốc
    dark_img = np.full((320, 480, 3), 24, dtype=np.uint8)
    dark_img[80:240, 180:300] = 42
    dark_backup = dark_img.copy()
    enh_img, did_enh, mean_y = enhance_dark_for_sam2(dark_img, dark_luma_thresh=58.0)
    assert did_enh is True and mean_y < 58.0
    assert np.array_equal(dark_img, dark_backup), "CLAHE tạm làm biến đổi ảnh RGB gốc!"
    assert float(enh_img.mean()) > float(dark_img.mean()) + 20.0


@_SKIP_NO_LOCAL_SAM2
def test_wp64_v3_mst_jordan_roi_tiles_extremity_and_zero_fb12_quarantine(tmp_path: Path) -> None:
    """Kiểm chứng toàn bộ nâng cấp Verifier v3: MST Jordan-Ribbon COCO, ROI Tiles, 4-edge extremity, chống đảo nền, 0% FB12."""
    # 1. MST 4px Jordan-Ribbon hợp nhất người COCO bị ô che tách 2 mảnh rời mà không tự cắt
    part_top = [200, 100, 260, 100, 260, 180, 200, 180]
    part_bot = [205, 220, 255, 220, 255, 360, 205, 360]
    merged = merge_coco_multipart_mst_jordan([part_top, part_bot], img_w=640, img_h=480, ribbon_px=4)
    assert merged is not None and len(merged) >= 6 and not has_self_intersection(merged)
    assert float(merged[:, 1].min()) <= 105.0 / 480.0 and float(merged[:, 1].max()) >= 355.0 / 480.0

    # 2. 4-edge extremity chặn cụt đầu 21% dù major_ratio = 0.79 >= 0.78
    gt_box = np.array([0.40, 0.20, 0.50, 0.60], dtype=np.float32)
    headless = build_inscribed_polygon([0.405, 0.284, 0.495, 0.60], num_vertices=16)
    assert not check_extremity_coverage(headless, gt_box, max_major_end_gap=0.14)
    assert not is_box_preserving_polygon(headless, gt_box, box_iou=0.76, area_ratio=0.60)

    # 3. Chống đảo ngược nền (khung viền rỗng lõi như lề đường LLVIP) & hào quang mặt nước Lab
    ring_poly = np.array(
        [[0.40, 0.20], [0.50, 0.20], [0.50, 0.26], [0.42, 0.26], [0.42, 0.54], [0.50, 0.54], [0.50, 0.60], [0.40, 0.60]],
        dtype=np.float32,
    )
    core_occ, border_occ = compute_core_vs_border_fg_ratio(ring_poly, gt_box)
    assert core_occ < 0.20 and border_occ > 0.45

    flat_water = np.full((300, 300, 3), (95, 130, 80), dtype=np.uint8)
    water_halo = build_inscribed_polygon([0.35, 0.35, 0.65, 0.65], num_vertices=16)
    assert compute_water_ring_lab_affinity(flat_water, water_halo, [0.35, 0.35, 0.65, 0.65]) < 3.0

    # 4. Adaptive ROI Tile Clustering + Guided Point Prompts + Limb Bridge
    boxes_4k = np.array([[100, 100, 128, 150], [160, 120, 188, 172], [2900, 1500, 2930, 1560]], dtype=np.float32)
    tiles, ff = plan_adaptive_roi_tiles(boxes_4k, 3840, 2160, tile_size=640, max_tiles=4)
    assert len(tiles) == 2 and len(ff) == 0 and sum(len(c) for _, c in tiles) == 3

    pts_p, lbl_p = build_guided_point_prompts(flat_water, [100, 100, 160, 220], excl_boxes_px=[[180, 110, 260, 210]])
    assert len(pts_p) >= 6 and int(lbl_p[0]) == 1 and int(np.sum(lbl_p == 0)) >= 5

    split_mask = np.zeros((100, 60), dtype=np.uint8)
    split_mask[10:60, 15:45] = 255
    split_mask[66:90, 20:40] = 255
    bridged_pts = bridge_split_human_contours(split_mask, min_side_px=30.0)
    assert bridged_pts is not None and float(bridged_pts[:, 1].max()) >= 85.0

    # 5. Chính sách 0% FB12: ảnh có hộp thất bại bị cách ly sạch (quarantined_images == 1, return [])
    lbl_q = tmp_path / "q1.txt"
    lbl_q.write_text("0 0.500000 0.500000 0.004000 0.010000\n", encoding="utf-8")
    conv_strict = SAM2PolygonConverter(min_sam_px=16.0, strict_zero_fb12=True)
    st_q = ConversionStats()
    recs_q = conv_strict.convert_single_image(np.full((480, 640, 3), 90, dtype=np.uint8), lbl_q, stats=st_q)
    assert recs_q == [] and st_q.quarantined_images == 1

    im_dir, gt_dir, seg_dir = tmp_path / "im_z", tmp_path / "gt_z", tmp_path / "seg_z"
    for d in (im_dir, gt_dir, seg_dir):
        d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(im_dir / "z1.jpg"), np.full((360, 640, 3), 90, dtype=np.uint8))
    (gt_dir / "z1.txt").write_text("0 0.450000 0.400000 0.100000 0.400000\n", encoding="utf-8")
    (seg_dir / "z1.txt").write_text(format_yolo_seg_lines([(0, build_inscribed_polygon(gt_box, 12))]), encoding="utf-8")
    rep_z = audit_polygon_vs_bbox_dirs(im_dir, gt_dir, seg_dir, default_wh=(640, 360), require_zero_fb12=True)
    assert rep_z["passed"] is False and any("fb12_ovals_forbidden" in f for f in rep_z["failures"])
