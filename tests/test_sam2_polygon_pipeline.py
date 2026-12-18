"""
Unit tests cho Pha 3 (`WP58`):
1. Hồi quy P0 `UAVTracker._extract_roi_masks` với tensor `torch.uint8` nhị phân `{0, 1}` của `Segment26` (`vis_ratio` không bị chia oan `255.0`).
2. Kiểm chứng toán học & định dạng chuẩn Ultralytics `verify_image_label` cho `scripts/sam2_gt_to_polygon.py`:
   - Bảo toàn 100% số lượng nhãn GT (`zero_drop_verified == True`, `0` dòng BBox 5 cột).
   - `build_inscribed_polygon` tái tạo chính xác 100% `segments2boxes` (`IoU > 0.999`).
   - Kẹp cứng mặt nạ SAM không tràn sang người cạnh và tự động fallback khi IoU thấp / hộp siêu nhỏ `< 16 px`.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.config import PROJECT_ROOT

os.environ.setdefault("YOLO_CONFIG_DIR", str((PROJECT_ROOT / "Ultralytics").resolve()))
from ultralytics.data.utils import verify_image_label
from ultralytics.utils.ops import segments2boxes

from scripts.sam2_gt_to_polygon import (
    ConversionStats,
    SAM2PolygonConverter,
    bbox_iou_xyxy,
    build_inscribed_polygon,
    extract_polygon_from_logit_256,
    format_yolo_seg_lines,
)
from src.models.reid.crop_quality import compute_crop_quality
from src.models.tracker import UAVTracker


def test_segment26_binary_uint8_mask_vis_ratio_not_divided_by_255() -> None:
    """Chặn hồi quy P0: `Results.masks.data` kiểu `torch.uint8` giá trị `{0, 1}` phải giữ `vis_ratio ~ 0.75` và `is_clean == True`."""
    m_data = torch.zeros((1, 160, 160), dtype=torch.uint8)
    # Hộp chiếm [40:120, 60:100] trên lưới 160x160, lấp đầy 75% bằng giá trị nhị phân `1`
    m_data[0, 40:100, 60:100] = 1  # 60*40 / (80*40) = 0.75
    fake_res = SimpleNamespace(masks=SimpleNamespace(data=m_data))
    xyxys = np.array([[240.0, 160.0, 400.0, 480.0]], dtype=np.float32)

    roi_masks, vis_ratios = UAVTracker._extract_roi_masks(fake_res, xyxys, (640, 640))
    assert roi_masks[0] is not None
    assert vis_ratios[0] is not None
    assert 0.70 <= vis_ratios[0] <= 0.80, f"vis_ratio bị chia sai 255: {vis_ratios[0]}"

    frame = np.full((640, 640, 3), 120, dtype=np.uint8)
    frame[160:480:4, 240:400] = 230  # tạo cạnh sắc nét qua ngưỡng Laplacian
    bbox_int = (240, 160, 400, 480)
    q_score, is_clipped, reason = compute_crop_quality(
        frame=frame,
        bbox=bbox_int,
        conf=0.82,
        is_interacting=False,
    )
    assert not is_clipped and reason == "clean"
    if vis_ratios[0] < 0.22:
        q_score = min(q_score, 0.30)
    assert q_score >= 0.45, f"q_score bị ép thấp sai do vis_ratio={vis_ratios[0]}: {q_score}"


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

    # Ghi ảnh + nhãn thật và gọi trực tiếp `verify_image_label` của Ultralytics 8.4.41
    import cv2

    im_path = tmp_path / "sample.jpg"
    lb_path = tmp_path / "sample.txt"
    cv2.imwrite(str(im_path), np.zeros((360, 640, 3), dtype=np.uint8))
    lb_path.write_text(format_yolo_seg_lines([(0, poly)]), encoding="utf-8")

    res = verify_image_label((str(im_path), str(lb_path), "", False, 1, 0, 0, False))
    im_file, lb, shape, segments, keypoint, nm_f, nf_f, ne_f, nc_f, msg = res
    assert nf_f == 1 and nc_f == 0, f"verify_image_label báo lỗi: {msg}"
    assert len(lb) == 1 and len(segments) == 1
    assert segments[0].shape[0] >= 12


def test_converter_clamps_neighbor_bleed_and_preserves_100pct_gt_boxes(tmp_path: Path) -> None:
    """Kiểm chứng bộ chuyển đổi giả lập `SAM2Predictor` bảo toàn 100% nhãn GT (cả hộp thường, hộp lem nhiễu & hộp siêu nhỏ `< 16 px`)."""
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    lbl_path = tmp_path / "frame01.txt"
    # 3 hộp GT: (1) người bình thường 96x216px, (2) người bị SAM trả mask lem/rỗng -> fallback, (3) người siêu nhỏ 10x14px (<16px) -> tiny fallback
    lines = [
        "0 0.500000 0.500000 0.050000 0.200000",
        "0 0.250000 0.400000 0.040000 0.150000",
        "0 0.800000 0.200000 0.005208 0.012963",
        "0 0.800000 0.200000 0.005208 0.012963",  # dòng trùng cố ý để test dedup
    ]
    lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    conv = SAM2PolygonConverter(min_sam_px=16.0)

    def _fake_sam_chunks(im_bgr: np.ndarray, boxes_px: np.ndarray):
        assert len(boxes_px) == 2  # Hộp thứ 3 siêu nhỏ (<16px) không tốn lượt giải mã SAM
        logits = np.full((2, 256, 256), -4.0, dtype=np.float32)
        r_256 = min(256.0 / 1080.0, 256.0 / 1920.0)
        # Hộp 0: mặt nạ người hợp lệ nhưng cố tình vẽ tràn rộng gấp đôi ra ngoài để kiểm tra kẹp biên GT
        b0 = boxes_px[0] * r_256
        logits[0, max(0, int(b0[1]) - 15) : min(256, int(b0[3]) + 15), int(b0[0] + 2) : int(b0[2] - 2)] = 3.5
        # Hộp 1: mặt nạ hỏng (quá bé chỉ 1 pixel -> phải bị Cổng Chất Lượng từ chối và chuyển sang fallback 12 đỉnh)
        logits[1, int(boxes_px[1][1] * r_256), int(boxes_px[1][0] * r_256)] = 2.0
        scores = np.array([0.88, 0.75], dtype=np.float32)
        return logits, scores

    conv._run_sam_chunks = _fake_sam_chunks  # type: ignore[method-assign]
    stats = ConversionStats()
    records = conv.convert_single_image(img, lbl_path, stats=stats)

    assert len(records) == 3
    assert stats.to_dict()["zero_drop_verified"] is True
    assert stats.dedup_dropped_boxes == 1
    assert stats.sam_accepted == 1
    assert stats.quality_ellipse_fallback == 1
    assert stats.tiny_ellipse_fallback == 1

    # Xác nhận hộp 0 đã bị kẹp chặt trong biên `GT + 4% pad` (không tràn 15 ô logit ra ngoài)
    _, poly0 = records[0]
    assert poly0[:, 1].min() >= 0.40 - 0.20 * 0.05
    assert poly0[:, 1].max() <= 0.60 + 0.20 * 0.05

    txt_out = format_yolo_seg_lines(records)
    out_rows = txt_out.strip().splitlines()
    assert len(out_rows) == 3
    for r in out_rows:
        toks = r.split()
        assert len(toks) >= 9 and (len(toks) % 2 == 1)


def test_box_preserving_gate_rejects_half_torso_truncation_and_auditor_verifies_dataset(tmp_path: Path) -> None:
    """Chặn mặt nạ SAM cụt chân (`h_ratio < 0.72` làm hỏng `segments2boxes`) và kiểm chứng `audit_polygon_vs_bbox_dirs`."""
    import cv2
    from scripts.audit_polygon_labels import audit_polygon_vs_bbox_dirs
    from scripts.sam2_gt_to_polygon import is_box_preserving_polygon

    gt_box = np.array([0.40, 0.20, 0.50, 0.60], dtype=np.float32)  # w=0.10, h=0.40
    # Mặt nạ cụt chân (chỉ lấy 55% chiều cao nửa thân trên -> IoU ~ 0.55..0.60 nhưng h_ratio = 0.55 < 0.72)
    half_torso = build_inscribed_polygon([0.40, 0.20, 0.50, 0.42], num_vertices=12)
    assert not is_box_preserving_polygon(half_torso, gt_box, box_iou=0.60, area_ratio=0.45)

    # Mặt nạ toàn thân chuẩn (giữ 95% chiều cao, gọt gọn nền hai bên 90% chiều rộng, 16 đỉnh SAM thật -> IoU = 0.855)
    full_body = build_inscribed_polygon([0.405, 0.210, 0.495, 0.590], num_vertices=16)
    assert is_box_preserving_polygon(full_body, gt_box, box_iou=0.855, area_ratio=0.67)

    # Kiểm chứng bất biến hướng cho góc chúc đỉnh đầu Nadir BEV (gw > gh)
    nadir_gt = np.array([0.30, 0.40, 0.50, 0.50], dtype=np.float32)  # w=0.20 > h=0.10
    nadir_chopped_x = build_inscribed_polygon([0.30, 0.40, 0.40, 0.50], num_vertices=16)  # major_ratio = 0.50 < 0.75
    assert not is_box_preserving_polygon(nadir_chopped_x, nadir_gt, box_iou=0.68, area_ratio=0.45)
    nadir_clean = build_inscribed_polygon([0.31, 0.41, 0.49, 0.49], num_vertices=16)  # major=0.90, minor=0.80
    assert is_box_preserving_polygon(nadir_clean, nadir_gt, box_iou=0.72, area_ratio=0.56)

    # Kiểm chứng không nén lệch biên dưới ảnh 16:9 (1920x1080, người chạm sát y2=1080)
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
    rep_ok = audit_polygon_vs_bbox_dirs(im_dir, gt_dir, seg_dir, out_png=out_png, default_wh=(640, 360))
    assert rep_ok["passed"] is True
    assert rep_ok["count_mismatch_files"] == 0
    assert rep_ok["sam_vs_fallback"]["sam_real_count"] == 1
    assert rep_ok["derived_box_vs_gt_box"]["major_retention_mean"] >= 0.85
    assert out_png.is_file()

    # Chặn "Pass ảo 100% Fallback": nếu 6 hộp lớn (>=16px) đều rơi 100% về đa giác elip 12 đỉnh -> bắt buộc báo FAIL!
    fb_gt_lines = [f"0 {0.12 + k * 0.14:.6f} 0.500000 0.080000 0.300000" for k in range(6)]
    fb_polys = [(0, build_inscribed_polygon([0.08 + k * 0.14, 0.35, 0.16 + k * 0.14, 0.65], 12)) for k in range(6)]
    (gt_dir / "f1.txt").write_text("\n".join(fb_gt_lines) + "\n", encoding="utf-8")
    (seg_dir / "f1.txt").write_text(format_yolo_seg_lines(fb_polys), encoding="utf-8")
    rep_all_fb = audit_polygon_vs_bbox_dirs(im_dir, gt_dir, seg_dir, default_wh=(640, 360))
    assert rep_all_fb["passed"] is False
    assert rep_all_fb["sam_vs_fallback"]["sam_eligible_accept_pct"] == 0.0

    # Nếu ghi nhầm nhãn suy biến / thiếu đối tượng -> cổng kiểm định bắt buộc báo FAIL (`passed == False`)
    (seg_dir / "f1.txt").write_text("0 0.45 0.40 0.10 0.40\n", encoding="utf-8")
    rep_bad = audit_polygon_vs_bbox_dirs(im_dir, gt_dir, seg_dir, default_wh=(640, 360))
    assert rep_bad["passed"] is False
    assert rep_bad["invalid_token_lines"] == 1

