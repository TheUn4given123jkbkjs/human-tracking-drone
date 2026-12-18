"""
Bộ Kiểm Định Chất Lượng Nhãn Đầu Vào `YOLO-Seg Polygon vs Human GT BBox` (`scripts/audit_polygon_labels.py`).
Đối chiếu trực tiếp 1-1 trên 100% tệp nhãn giữa Polygon và nhãn Human GT BBox gốc trước khi Train:
1. Kiểm định bảo toàn số lượng & nhãn lớp (`0` rơi nhãn, `0` lệch `cls_id`, `0` dòng lỗi token chẵn/ngắn).
2. Nhận diện tất định `O(1)` mặt nạ `SAM2 Real` vs `FB12 Ellipse Fallback` để chống "Pass ảo 100% Fallback".
3. Đo độ khớp `segments2boxes(polygon)` vs `Human GT BBox` (`BoxIoU`, `major/minor retention`, `center_shift`, `-% BG`).
4. Xuất bảng thẻ trực quan 3 hàng (`SAMPLE-SAM` / `CROWD-ADJ` vẽ cả hộp người cạnh / `MIN-IoU` khử trùng chuỗi).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.sam2_gt_to_polygon import bbox_iou_xyxy, build_inscribed_polygon, parse_yolo_gt_boxes


def _polygon_area_norm(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _fast_image_wh(im_path: Path, default_wh: Tuple[int, int]) -> Tuple[int, int]:
    """Đọc nhanh kích thước thực từ header ảnh qua PIL (không giải mã pixel JPEG, <0.4s / 13.5k ảnh)."""
    if not im_path.is_file():
        return default_wh
    try:
        with Image.open(im_path) as im_obj:
            w, h = im_obj.size
            return (int(w), int(h)) if (w > 0 and h > 0) else default_wh
    except Exception:
        return default_wh


def _parse_seg_file(seg_path: Path) -> Tuple[List[Tuple[int, np.ndarray, np.ndarray]], int, int]:
    """Đọc tệp `.txt` YOLO-Seg, trả về `(items, invalid_token_lines, out_of_bounds_verts)`."""
    if not seg_path.is_file():
        return [], 0, 0
    txt = seg_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not txt:
        return [], 0, 0
    items: List[Tuple[int, np.ndarray, np.ndarray]] = []
    bad_lines = oob_verts = 0
    for ln in txt.splitlines():
        toks = ln.strip().split()
        if not toks:
            continue
        if len(toks) < 9 or (len(toks) % 2 == 0):
            bad_lines += 1
            continue
        pts = np.asarray([float(v) for v in toks[1:]], dtype=np.float32).reshape(-1, 2)
        oob_verts += int(np.sum((pts < -1e-4) | (pts > 1.0001)))
        box_n = np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()], dtype=np.float32)
        items.append((int(float(toks[0])), pts, box_n))
    return items, bad_lines, oob_verts


def _audit_single_pair(
    gt_items: Sequence[Tuple[int, np.ndarray, np.ndarray]],
    seg_items: Sequence[Tuple[int, np.ndarray, np.ndarray]],
) -> Tuple[List[Dict[str, float]], bool, int]:
    """Đối khớp 1-1 từng cặp `(GT BBox, Polygon)`, kiểm tra `cls_id` và phân loại `SAM2 Real` vs `FB12`."""
    if len(gt_items) != len(seg_items):
        return [], False, 0
    records: List[Dict[str, float]] = []
    cls_mismatch = 0
    gt_boxes_n = [g[1] for g in gt_items]
    for idx, ((gt_cls, gt_n, gt_p), (seg_cls, poly_n, pbox_n)) in enumerate(zip(gt_items, seg_items)):
        if gt_cls != seg_cls:
            cls_mismatch += 1
        gw, gh = max(1e-6, float(gt_n[2] - gt_n[0])), max(1e-6, float(gt_n[3] - gt_n[1]))
        pw, ph = max(0.0, float(pbox_n[2] - pbox_n[0])), max(0.0, float(pbox_n[3] - pbox_n[1]))
        is_fb12 = (len(poly_n) == 12) and bool(np.allclose(poly_n, build_inscribed_polygon(gt_n, 12), atol=5e-4))
        has_adj = any(m != idx and bbox_iou_xyxy(gt_n, other) > 0.02 for m, other in enumerate(gt_boxes_n))
        dx = abs(0.5 * float(pbox_n[0] + pbox_n[2]) - 0.5 * float(gt_n[0] + gt_n[2])) / gw
        dy = abs(0.5 * float(pbox_n[1] + pbox_n[3]) - 0.5 * float(gt_n[1] + gt_n[3])) / gh
        records.append(
            {
                "idx": float(idx),
                "iou": bbox_iou_xyxy(pbox_n, gt_n),
                "h_ratio": ph / gh,
                "w_ratio": pw / gw,
                "major_ratio": (ph / gh) if gh >= gw else (pw / gw),
                "center_shift": math.hypot(dx, dy),
                "fill_ratio": _polygon_area_norm(poly_n) / max(1e-9, gw * gh),
                "vertices": float(len(poly_n)),
                "min_side_px": min(float(gt_p[2] - gt_p[0]), float(gt_p[3] - gt_p[1])),
                "is_sam_real": 0.0 if is_fb12 else 1.0,
                "has_neighbor": 1.0 if has_adj else 0.0,
            }
        )
    return records, True, cls_mismatch


def _compute_scale_breakdown(sides: np.ndarray, fills: np.ndarray) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, lo, hi in (("tiny_lt16px", 0.0, 16.0), ("small_16_32px", 16.0, 32.0), ("med_32_96px", 32.0, 96.0), ("large_ge96px", 96.0, 1e9)):
        m = (sides >= lo) & (sides < hi)
        cnt = int(np.sum(m))
        mf = float(np.mean(fills[m])) if cnt > 0 else 0.0
        out[name] = {"count": cnt, "fill_ratio_mean": round(mf, 4), "bg_removed_pct": round(max(0.0, (1.0 - mf) * 100.0), 2) if cnt > 0 else 0.0}
    return out


def _summarize_metrics(
    counts: Dict[str, int],
    rows: Sequence[Dict[str, float]],
    min_sam_eligible_pct: float = 50.0,
) -> Dict[str, Any]:
    """Tổng hợp thống kê `Polygon vs GT-BBox`, tách bạch `SAM2 Real` vs `FB12` & phán quyết `passed`."""
    arr = lambda k: (np.asarray([r[k] for r in rows], dtype=np.float32) if rows else np.zeros(0, dtype=np.float32))
    ious, h_rat, w_rat, maj_rat = arr("iou"), arr("h_ratio"), arr("w_ratio"), arr("major_ratio")
    c_shf, fills, verts, sides, is_sam = arr("center_shift"), arr("fill_ratio"), arr("vertices"), arr("min_side_px"), arr("is_sam_real")

    sam_mask = is_sam > 0.5
    elig_mask = sides >= 16.0
    n_tot = max(1, len(rows))
    n_elig = int(np.sum(elig_mask))
    n_sam = int(np.sum(sam_mask))
    sam_elig_pct = round(100.0 * float(np.sum(sam_mask & elig_mask)) / max(1, n_elig), 2) if n_elig > 0 else 100.0
    mean_iou = round(float(np.mean(ious)), 4) if ious.size else 1.0
    p05_iou = round(float(np.percentile(ious, 5.0)), 4) if ious.size else 1.0
    mean_maj = round(float(np.mean(maj_rat)), 4) if maj_rat.size else 1.0

    failures: List[str] = []
    for err_key in ("count_mismatch_files", "class_mismatch_instances", "invalid_token_lines", "out_of_bounds_vertices"):
        if counts[err_key] > 0:
            failures.append(f"{err_key}={counts[err_key]}")
    if ious.size > 0 and mean_iou < 0.75:
        failures.append(f"box_iou_mean={mean_iou}<0.75")
    if ious.size > 0 and p05_iou < 0.60:
        failures.append(f"box_iou_p05={p05_iou}<0.60")
    if maj_rat.size > 0 and mean_maj < 0.80:
        failures.append(f"major_retention_mean={mean_maj}<0.80")
    if n_elig >= 5 and sam_elig_pct < min_sam_eligible_pct:
        failures.append(f"sam_eligible_accept_pct={sam_elig_pct}%<{min_sam_eligible_pct}%")

    sam_bg_cut = round(max(0.0, (1.0 - float(np.mean(fills[sam_mask]))) * 100.0), 2) if n_sam > 0 else 0.0
    return {
        "passed": len(failures) == 0,
        "failures": failures,
        **counts,
        "sam_vs_fallback": {
            "sam_real_count": n_sam,
            "sam_real_pct": round(100.0 * n_sam / n_tot, 2) if rows else 0.0,
            "eligible_ge16px_count": n_elig,
            "sam_eligible_accept_pct": sam_elig_pct,
            "tiny_fb12_pct": round(100.0 * float(np.sum((~sam_mask) & (~elig_mask))) / n_tot, 2) if rows else 0.0,
            "quality_fb12_pct": round(100.0 * float(np.sum((~sam_mask) & elig_mask)) / n_tot, 2) if rows else 0.0,
            "sam_real_bg_removed_pct": sam_bg_cut,
        },
        "derived_box_vs_gt_box": {
            "iou_mean": mean_iou,
            "iou_median": round(float(np.percentile(ious, 50.0)), 4) if ious.size else 1.0,
            "iou_p05": p05_iou,
            "iou_min": round(float(np.min(ious)), 4) if ious.size else 1.0,
            "pct_iou_ge_070": round(float(np.mean(ious >= 0.70) * 100.0), 2) if ious.size else 100.0,
            "pct_iou_ge_085": round(float(np.mean(ious >= 0.85) * 100.0), 2) if ious.size else 100.0,
            "major_retention_mean": mean_maj,
            "height_retention_mean": round(float(np.mean(h_rat)), 4) if h_rat.size else 1.0,
            "width_retention_mean": round(float(np.mean(w_rat)), 4) if w_rat.size else 1.0,
            "center_shift_norm_mean": round(float(np.mean(c_shf)), 4) if c_shf.size else 0.0,
        },
        "polygon_geometry": {
            "fill_ratio_mean": round(float(np.mean(fills)), 4) if fills.size else 0.0,
            "avg_bg_removed_inside_bbox_pct": round(max(0.0, (1.0 - float(np.mean(fills))) * 100.0), 2) if fills.size else 0.0,
            "vertices_median": round(float(np.percentile(verts, 50.0)), 1) if verts.size else 0.0,
            "by_uav_scale": _compute_scale_breakdown(sides, fills),
        },
    }


def _draw_single_audit_card(
    im_bgr: np.ndarray,
    gt_n: np.ndarray,
    poly_n: np.ndarray,
    pbox_n: np.ndarray,
    neighbors_n: Sequence[np.ndarray],
    iou: float,
    fill_r: float,
    tag: str,
) -> Optional[np.ndarray]:
    """Vẽ 1 thẻ đối chiếu (`Vàng = GT BBox`, `Xanh lá = Polygon`, `Cyan = Derived Box`, `Xám = Người lân cận`)."""
    cw, ch = 220, 280
    h, w = im_bgr.shape[:2]
    gx1, gy1, gx2, gy2 = (gt_n[0] * w, gt_n[1] * h, gt_n[2] * w, gt_n[3] * h)
    bw, bh = max(8.0, gx2 - gx1), max(8.0, gy2 - gy1)
    vx1, vy1 = max(0, int(math.floor(gx1 - bw * 0.48))), max(0, int(math.floor(gy1 - bh * 0.30)))
    vx2, vy2 = min(w, int(math.ceil(gx2 + bw * 0.48))), min(h, int(math.ceil(gy2 + bh * 0.30)))
    patch = im_bgr[vy1:vy2, vx1:vx2]
    if patch.size == 0:
        return None
    card = cv2.resize(patch, (cw, ch - 44), interpolation=cv2.INTER_LINEAR)
    sx, sy = cw / max(1.0, float(vx2 - vx1)), (ch - 44) / max(1.0, float(vy2 - vy1))

    for nb in neighbors_n:
        nx1, ny1 = int(round((nb[0] * w - vx1) * sx)), int(round((nb[1] * h - vy1) * sy))
        nx2, ny2 = int(round((nb[2] * w - vx1) * sx)), int(round((nb[3] * h - vy1) * sy))
        cv2.rectangle(card, (nx1, ny1), (nx2, ny2), (165, 165, 165), 1)

    ov = card.copy()
    pts = np.empty((len(poly_n), 2), dtype=np.int32)
    pts[:, 0] = np.clip(np.round((poly_n[:, 0] * w - vx1) * sx), 0, cw - 1).astype(np.int32)
    pts[:, 1] = np.clip(np.round((poly_n[:, 1] * h - vy1) * sy), 0, ch - 45).astype(np.int32)
    cv2.fillPoly(ov, [pts], (0, 240, 130))
    card = cv2.addWeighted(ov, 0.38, card, 0.62, 0.0)
    cv2.polylines(card, [pts], True, (0, 255, 140), 2, cv2.LINE_AA)
    cv2.rectangle(card, (int(round((gx1 - vx1) * sx)), int(round((gy1 - vy1) * sy))), (int(round((gx2 - vx1) * sx)), int(round((gy2 - vy1) * sy))), (0, 230, 255), 2)
    cv2.rectangle(card, (int(round((pbox_n[0] * w - vx1) * sx)), int(round((pbox_n[1] * h - vy1) * sy))), (int(round((pbox_n[2] * w - vx1) * sx)), int(round((pbox_n[3] * h - vy1) * sy))), (255, 200, 0), 1)

    footer = np.full((44, cw, 3), 24, dtype=np.uint8)
    cv2.putText(footer, f"{tag} | IoU={iou:.2f}", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 235, 255), 1, cv2.LINE_AA)
    cv2.putText(footer, f"Fill={fill_r*100:.0f}% (-{max(0.0,(1.0-fill_r)*100.0):.0f}% BG)", (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (140, 255, 170), 1, cv2.LINE_AA)
    return np.vstack([card, footer])


def render_bbox_vs_polygon_audit_png(
    card_specs: Sequence[Tuple[Path, np.ndarray, np.ndarray, np.ndarray, List[np.ndarray], float, float, str]],
    out_png: Path,
) -> None:
    """Xuất bảng ảnh kiểm định đối chiếu `Human GT BBox` vs `SAM2 Polygon` vs `Derived Box`."""
    rendered: List[np.ndarray] = []
    img_cache: Dict[Path, np.ndarray] = {}
    for im_p, gn, pn, pbn, nbs, iou, fr, tag in card_specs[:18]:
        if im_p not in img_cache:
            im = cv2.imread(str(im_p))
            if im is None:
                continue
            img_cache[im_p] = im
        tile = _draw_single_audit_card(img_cache[im_p], gn, pn, pbn, nbs, iou, fr, tag)
        if tile is not None:
            rendered.append(tile)
    if not rendered:
        return
    cols = min(6, len(rendered))
    rows = int(math.ceil(len(rendered) / float(cols)))
    while len(rendered) < rows * cols:
        rendered.append(np.zeros((280, 220, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(rendered[r * cols : (r + 1) * cols]) for r in range(rows)])
    banner = np.full((34, grid.shape[1], 3), 15, dtype=np.uint8)
    cv2.putText(
        banner,
        "AUDIT: Vang=Human GT BBox | Xanh la=SAM2 Polygon | Cyan=Derived Box | Xam=Nguoi ke ben (0% lem)",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), np.vstack([banner, grid]))


def audit_polygon_vs_bbox_dirs(
    images_dir: Path,
    gt_box_labels_dir: Path,
    seg_labels_dir: Path,
    out_png: Optional[Path] = None,
    default_wh: Tuple[int, int] = (1920, 1080),
    min_sam_eligible_pct: float = 50.0,
) -> Dict[str, Any]:
    """Đối chiếu 100% tệp nhãn Polygon trong `seg_labels_dir` với nhãn GT BBox gốc trong `gt_box_labels_dir`."""
    gt_files = sorted(gt_box_labels_dir.glob("*.txt"))
    rows: List[Dict[str, float]] = []
    rep_cards: List[Any] = []
    crowd_cards: List[Any] = []
    low_by_seq: Dict[str, Any] = {}
    counts = {
        "files_audited": len(gt_files),
        "gt_unique_boxes": 0,
        "gt_duplicate_boxes_removed": 0,
        "seg_total_polygons": 0,
        "count_mismatch_files": 0,
        "class_mismatch_instances": 0,
        "invalid_token_lines": 0,
        "out_of_bounds_vertices": 0,
    }

    for idx_f, gt_p in enumerate(gt_files):
        im_p = images_dir / f"{gt_p.stem}.jpg"
        if not im_p.is_file():
            im_p = images_dir / f"{gt_p.stem}.png"
        img_w, img_h = _fast_image_wh(im_p, default_wh)
        gt_items, dedup = parse_yolo_gt_boxes(gt_p, img_w, img_h)
        seg_items, bad_ln, oob_v = _parse_seg_file(seg_labels_dir / gt_p.name)
        counts["gt_duplicate_boxes_removed"] += dedup
        counts["invalid_token_lines"] += bad_ln
        counts["out_of_bounds_vertices"] += oob_v
        counts["gt_unique_boxes"] += len(gt_items)
        counts["seg_total_polygons"] += len(seg_items)

        pair_rows, ok, cls_err = _audit_single_pair(gt_items, seg_items)
        counts["class_mismatch_instances"] += cls_err
        if not ok:
            counts["count_mismatch_files"] += 1
            continue
        rows.extend(pair_rows)
        if out_png is None or not im_p.is_file() or not pair_rows:
            continue

        all_gt_n = [g[1] for g in gt_items]
        seq_key = gt_p.stem.rsplit("_f", 1)[0] if "_f" in gt_p.stem else gt_p.stem.split("_")[0]
        for k, r in enumerate(pair_rows):
            nbs = [all_gt_n[m] for m in range(len(all_gt_n)) if m != k]
            src_lbl = "SAM" if r["is_sam_real"] > 0.5 else "FB12"
            if len(rep_cards) < 6 and r["is_sam_real"] > 0.5 and r["min_side_px"] >= 18.0 and (idx_f % max(1, len(gt_files) // 6) == 0) and k == len(pair_rows) // 2:
                rep_cards.append((im_p, gt_items[k][1], seg_items[k][1], seg_items[k][2], nbs, r["iou"], r["fill_ratio"], f"SAMPLE[{src_lbl}]"))
            elif len(crowd_cards) < 6 and r["has_neighbor"] > 0.5 and r["is_sam_real"] > 0.5:
                crowd_cards.append((im_p, gt_items[k][1], seg_items[k][1], seg_items[k][2], nbs, r["iou"], r["fill_ratio"], "CROWD[SAM]"))
            if r["is_sam_real"] > 0.5 and (seq_key not in low_by_seq or r["iou"] < low_by_seq[seq_key][5]):
                low_by_seq[seq_key] = (im_p, gt_items[k][1], seg_items[k][1], seg_items[k][2], nbs, r["iou"], r["fill_ratio"], "MIN-IoU[SAM]")

    if out_png is not None:
        low_cards = sorted(low_by_seq.values(), key=lambda x: x[5])[:6]
        render_bbox_vs_polygon_audit_png(rep_cards[:6] + crowd_cards[:6] + low_cards, out_png)
    return _summarize_metrics(counts, rows, min_sam_eligible_pct=min_sam_eligible_pct)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit YOLO-Seg Polygon quality against Human GT BBox labels.")
    parser.add_argument("--images", type=Path, required=True, help="Thư mục ảnh.")
    parser.add_argument("--gt-box-labels", type=Path, required=True, help="Thư mục nhãn Human GT BBox gốc.")
    parser.add_argument("--seg-labels", type=Path, required=True, help="Thư mục nhãn YOLO-Seg Polygon cần kiểm định.")
    parser.add_argument("--out-json", type=Path, default=None, help="Đường dẫn lưu báo cáo JSON.")
    parser.add_argument("--out-png", type=Path, default=None, help="Đường dẫn lưu ảnh đối chiếu GT-BBox vs Polygon.")
    args = parser.parse_args()

    report = audit_polygon_vs_bbox_dirs(args.images, args.gt_box_labels, args.seg_labels, out_png=args.out_png)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(f"[AUDIT FAILED] {report['failures']}")


if __name__ == "__main__":
    main()
