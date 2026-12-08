"""
Công cụ Kiểm định Ổn định Bounding Box & Vẽ Biểu đồ Bất thường (BBOX Flagging Check).

So sánh trực tiếp Raw YOLO+ByteTrack với bộ ổn định hóa 1€ Filter + Spike Gating + Forward-Fill
trên toàn bộ video (hỗ trợ cả chế độ detect theo tần số đại diện `--detect-fps K`), xuất:
  1. Báo cáo định lượng: Tỷ lệ phủ full-frame (%), số frame mất box, số frame forward-fill,
     số điểm spike/crossover bất thường, và mức giảm Jitter RMS (%) của tâm (X, Y) & cạnh L.
  2. Biểu đồ 3 tầng chuẩn khoa học (`BBOX Flagging Check`):
     - Tầng 1: Tọa độ X tâm bbox (px)
     - Tầng 2: Tọa độ Y tâm bbox (px)
     - Tầng 3: Độ dài cạnh bbox L = sqrt(w*h) (px)
     Kèm đánh dấu vùng giao thoa (nền vàng), điểm forward-fill (×/▲) và điểm giật bất thường (◇).

Ví dụ chạy:
    python scripts/analyze_bbox_stability.py --source data/gettyimages-2281108543-640_adpp.mp4
    python scripts/analyze_bbox_stability.py --source path/to/video.mp4 --detect-fps 10 --max-hold 12
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bbox_stabilizer import BBoxStabilizer, bbox_side_length, compute_iou, xyxy_to_cxcywh
from src.detector import UAVDetector
from src.tracker import UAVTracker


def _rms_accel_valid(series: List[Optional[float]]) -> float:
    """Tính RMS gia tốc (sai phân bậc 2) trên chuỗi các điểm hợp lệ liên tiếp (hỗ trợ cả stride > 1)."""
    pts = [v for v in series if v is not None]
    if len(pts) < 3:
        return 0.0
    acc = [abs((pts[i + 1] - pts[i]) - (pts[i] - pts[i - 1])) for i in range(1, len(pts) - 1)]
    return float(math.sqrt(sum(v * v for v in acc) / len(acc)))


def analyze_video_bbox_stability(
    source: str,
    model_name: str = "yolo26n_merged",
    tracker_type: str = "bytetrack",
    detect_fps: Optional[float] = None,
    max_hold_frames: int = 12,
    max_frames: Optional[int] = None,
    top_k_tracks: int = 2,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    output_png: Optional[Path] = None,
    output_json: Optional[Path] = None,
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if detect_fps is not None and detect_fps > 0 and detect_fps < src_fps:
        detect_stride = max(1, int(round(src_fps / detect_fps)))
    else:
        detect_stride = 1
    eff_detect_fps = src_fps / detect_stride

    detector = UAVDetector(model_path=model_name, use_fp16=True)
    tracker = UAVTracker(detector=detector, tracker_type=tracker_type, use_memory=True)
    stabilizer = BBoxStabilizer(fps=src_fps, max_hold_frames=max(max_hold_frames, detect_stride * 2))

    # Lưu vết toàn bộ các track qua từng frame
    per_frame_raw: List[Dict[int, Tuple[float, float, float, float]]] = []
    per_frame_stab: List[Dict[int, Dict[str, Any]]] = []
    track_counts: Dict[int, int] = {}

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frame_idx += 1
        if max_frames is not None and frame_idx > max_frames:
            break
        if crop_box is not None:
            x1, y1, x2, y2 = crop_box
            frame = frame[y1:y2, x1:x2]

        is_keyframe = ((frame_idx - 1) % detect_stride == 0)
        raw_dets: List[Dict[str, Any]] = []
        raw_map: Dict[int, Tuple[float, float, float, float]] = {}

        if is_keyframe:
            res = tracker.track(frame, frame_idx=frame_idx)
            if res.boxes is not None and res.boxes.id is not None and len(res.boxes.id) > 0:
                tids = res.boxes.id.int().cpu().tolist()
                xyxys = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else [0.0] * len(tids)
                for tid, xyxy, cf in zip(tids, xyxys, confs):
                    b = tuple(float(v) for v in xyxy)
                    raw_dets.append({"track_id": int(tid), "bbox": b, "conf": float(cf)})
                    raw_map[int(tid)] = b

        stab_dets = stabilizer.update(
            frame_idx=frame_idx,
            detections=raw_dets,
            dt=1.0 / src_fps,
            frame_shape=frame.shape[:2],
            is_keyframe=is_keyframe,
        )
        stab_map: Dict[int, Dict[str, Any]] = {}
        for sd in stab_dets:
            tid = sd["track_id"]
            stab_map[tid] = sd
            track_counts[tid] = track_counts.get(tid, 0) + 1

        per_frame_raw.append(raw_map)
        per_frame_stab.append(stab_map)

    cap.release()
    n_frames = len(per_frame_stab)
    if n_frames == 0:
        raise RuntimeError("Video không có khung hình hợp lệ nào.")

    # Chọn Top-K track xuất hiện lâu nhất để lập biểu đồ kiểm định (giống L/R trên ảnh mẫu)
    selected_ids = [tid for tid, _ in sorted(track_counts.items(), key=lambda kv: -kv[1])[:top_k_tracks]]

    # Xác định các khung có giao thoa (overlap IoU > 0 giữa 2 track chính)
    crossover_frames = set()
    if len(selected_ids) >= 2:
        t0, t1 = selected_ids[0], selected_ids[1]
        for fi in range(n_frames):
            s0 = per_frame_stab[fi].get(t0)
            s1 = per_frame_stab[fi].get(t1)
            if s0 and s1 and compute_iou(s0["bbox"], s1["bbox"]) > 0.0:
                crossover_frames.add(fi)

    # Trích xuất chuỗi số liệu & thống kê định lượng cho từng track được chọn
    track_reports: Dict[int, Dict[str, Any]] = {}
    plot_series: Dict[int, Dict[str, Any]] = {}

    for tid in selected_ids:
        raw_x, raw_y, raw_L = [], [], []
        stb_x, stb_y, stb_L = [], [], []
        ff_frames, spike_frames = [], []
        active_indices = [fi for fi in range(n_frames) if tid in per_frame_stab[fi] or tid in per_frame_raw[fi]]
        span_start = active_indices[0] if active_indices else 0
        span_end = active_indices[-1] if active_indices else n_frames - 1

        raw_missing_in_span = 0
        stab_missing_in_span = 0

        for fi in range(n_frames):
            rb = per_frame_raw[fi].get(tid)
            sd = per_frame_stab[fi].get(tid)
            if rb is not None:
                cx, cy, _, _ = xyxy_to_cxcywh(rb)
                raw_x.append(cx); raw_y.append(cy); raw_L.append(bbox_side_length(rb))
            else:
                raw_x.append(None); raw_y.append(None); raw_L.append(None)
                if span_start <= fi <= span_end:
                    raw_missing_in_span += 1

            if sd is not None:
                cx, cy, _, _ = xyxy_to_cxcywh(sd["bbox"])
                stb_x.append(cx); stb_y.append(cy); stb_L.append(bbox_side_length(sd["bbox"]))
                if sd["is_forward_fill"]:
                    ff_frames.append(fi)
                if sd["flagged_spike"]:
                    spike_frames.append(fi)
            else:
                stb_x.append(None); stb_y.append(None); stb_L.append(None)
                if span_start <= fi <= span_end:
                    stab_missing_in_span += 1

        span_len = max(1, span_end - span_start + 1)
        raw_cov = 100.0 * (span_len - raw_missing_in_span) / span_len
        stab_cov = 100.0 * (span_len - stab_missing_in_span) / span_len
        # So sánh Jitter RMS công bằng trên đúng tập keyframe nơi Raw có detection
        kf_stb_x = [stb_x[fi] for fi in range(n_frames) if raw_x[fi] is not None]
        kf_stb_y = [stb_y[fi] for fi in range(n_frames) if raw_y[fi] is not None]
        raw_jitter_xy = math.hypot(_rms_accel_valid(raw_x), _rms_accel_valid(raw_y))
        stab_kf_jitter_xy = math.hypot(_rms_accel_valid(kf_stb_x), _rms_accel_valid(kf_stb_y))
        stab_full_jitter_xy = math.hypot(_rms_accel_valid(stb_x), _rms_accel_valid(stb_y))
        jitter_red_pct = (
            100.0 * (raw_jitter_xy - stab_kf_jitter_xy) / raw_jitter_xy if raw_jitter_xy > 1e-6 else 0.0
        )

        track_reports[tid] = {
            "span": [span_start, span_end],
            "span_frames": span_len,
            "raw_coverage_pct": round(raw_cov, 2),
            "stabilized_coverage_pct": round(stab_cov, 2),
            "raw_missing_frames": raw_missing_in_span,
            "stabilized_missing_frames": stab_missing_in_span,
            "forward_fill_frames": len(ff_frames),
            "flagged_spikes": len(spike_frames),
            "raw_keyframe_jitter_rms_px": round(raw_jitter_xy, 2),
            "stabilized_keyframe_jitter_rms_px": round(stab_kf_jitter_xy, 2),
            "stabilized_full_jitter_rms_px": round(stab_full_jitter_xy, 2),
            "jitter_reduction_pct": round(jitter_red_pct, 1),
        }
        plot_series[tid] = {
            "raw_x": raw_x, "raw_y": raw_y, "raw_L": raw_L,
            "stb_x": stb_x, "stb_y": stb_y, "stb_L": stb_L,
            "ff": ff_frames, "spikes": spike_frames,
        }

    # Tổng hợp độ phủ full-frame trên toàn video (ít nhất 1 box xuất hiện)
    any_raw_frames = sum(1 for m in per_frame_raw if len(m) > 0)
    any_stab_frames = sum(1 for m in per_frame_stab if len(m) > 0)

    summary = {
        "source": str(source),
        "model": model_name,
        "tracker": tracker_type,
        "video_fps": round(src_fps, 2),
        "detect_fps": round(eff_detect_fps, 2),
        "detect_stride": detect_stride,
        "total_frames": n_frames,
        "full_video_any_box_raw_pct": round(100.0 * any_raw_frames / n_frames, 2),
        "full_video_any_box_stabilized_pct": round(100.0 * any_stab_frames / n_frames, 2),
        "crossover_frames": len(crossover_frames),
        "selected_tracks": track_reports,
    }

    # Vẽ biểu đồ 3 tầng chuẩn BBOX Flagging Check
    if output_png is not None:
        output_png = Path(output_png)
        output_png.parent.mkdir(parents=True, exist_ok=True)
        _plot_bbox_flagging_chart(
            n_frames=n_frames,
            selected_ids=selected_ids,
            plot_series=plot_series,
            crossover_frames=crossover_frames,
            title=f"BBOX Flagging Check ({model_name}, detect {eff_detect_fps:.1f} fps, N={n_frames}) — Raw YOLO vs 1€ Stabilized",
            output_png=output_png,
        )
        summary["chart_path"] = str(output_png)

    if output_json is not None:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


def _plot_bbox_flagging_chart(
    n_frames: int,
    selected_ids: List[int],
    plot_series: Dict[int, Dict[str, Any]],
    crossover_frames: set,
    title: str,
    output_png: Path,
):
    """Vẽ biểu đồ BBOX Flagging 3 tầng bằng Matplotlib OO API (Figure + FigureCanvasAgg), không dùng pyplot toàn cục."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    frames = np.arange(n_frames)
    fig = Figure(figsize=(15, 9), dpi=140, facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 1, sharex=True)

    colors = ["#c96d2d", "#2c7fb8", "#238b45", "#8856a7"]
    ff_markers = ["x", "^", "s", "o"]
    spike_colors = ["#d62728", "#6a3d9a", "#e6550d", "#3182bd"]

    y_specs = [
        ("raw_x", "stb_x", "Tọa độ X tâm bbox (px)"),
        ("raw_y", "stb_y", "Tọa độ Y tâm bbox (px)"),
        ("raw_L", "stb_L", "Độ dài cạnh bbox L = √(w·h) (px)"),
    ]

    for ax_idx, (rk, sk, ylabel) in enumerate(y_specs):
        ax = axes[ax_idx]
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_xlim(0, max(1, n_frames - 1))

        # Tô nền vàng nhạt cho các vùng giao thoa giữa các track
        if crossover_frames:
            sorted_cf = sorted(crossover_frames)
            start = prev = sorted_cf[0]
            for cf in sorted_cf[1:] + [None]:
                if cf is None or cf > prev + 1:
                    ax.axvspan(start, prev + 1, color="#fff3cd", alpha=0.55, zorder=0)
                    if cf is not None:
                        start = prev = cf
                else:
                    prev = cf

        for idx, tid in enumerate(selected_ids):
            ps = plot_series[tid]
            col = colors[idx % len(colors)]
            raw_arr = np.array([np.nan if v is None else v for v in ps[rk]], dtype=float)
            stb_arr = np.array([np.nan if v is None else v for v in ps[sk]], dtype=float)

            # Với stride > 1, nối các điểm raw keyframe bằng đường mảnh mờ để dễ so sánh trực quan
            valid_raw = ~np.isnan(raw_arr)
            if np.any(valid_raw):
                ax.plot(frames[valid_raw], raw_arr[valid_raw], color=col, alpha=0.32, linewidth=1.0, linestyle="--",
                        label=f"Raw YOLO #{tid}" if ax_idx == 0 else None)
            ax.plot(frames, stb_arr, color=col, alpha=0.95, linewidth=1.45,
                    label=f"Stabilized #{tid}" if ax_idx == 0 else None)

            if ps["ff"]:
                ff_x = np.array(ps["ff"], dtype=int)
                ff_y = stb_arr[ff_x]
                ax.scatter(ff_x, ff_y, marker=ff_markers[idx % len(ff_markers)], s=28,
                           color=spike_colors[idx % len(spike_colors)], alpha=0.85, zorder=4,
                           label=f"#{tid} forward-fill ({len(ps['ff'])}f)" if ax_idx == 0 else None)

            if ps["spikes"]:
                sp_x = np.array(ps["spikes"], dtype=int)
                sp_y = raw_arr[sp_x]
                ax.scatter(sp_x, sp_y, marker="D", facecolors="none",
                           edgecolors=spike_colors[idx % len(spike_colors)], linewidths=1.3, s=42, zorder=5,
                           label=f"#{tid} flagged spike ({len(ps['spikes'])})" if ax_idx == 0 else None)

    axes[0].set_title(title, fontsize=12, fontweight="bold", pad=10)
    axes[0].legend(loc="upper right", ncol=3, fontsize=8.2, framealpha=0.9)
    axes[2].set_xlabel("Frame index (nền vàng = giao thoa giữa 2 mục tiêu; ×/▲ = forward-fill; ◇ = spike bất thường)", fontsize=10, fontweight="bold")
    fig.tight_layout()
    tmp_png = Path(str(output_png) + ".tmp.png")
    fig.savefig(tmp_png, bbox_inches="tight")
    fig.clear()
    os.replace(tmp_png, output_png)


def main():
    p = argparse.ArgumentParser(description="Kiểm định độ ổn định BBox & vẽ biểu đồ BBOX Flagging Check")
    p.add_argument("--source", required=True, help="Đường dẫn video cần phân tích (.mp4)")
    p.add_argument("--model", default="yolo26n_merged", help="Tên model (mặc định: yolo26n_merged)")
    p.add_argument("--tracker", default="bytetrack", help="Thuật toán tracking (bytetrack / botsort)")
    p.add_argument("--detect-fps", type=float, default=None, help="Tần số chạy detector đại diện (vd: 10 fps); bỏ trống = full FPS")
    p.add_argument("--max-hold", type=int, default=60, help="Số frame tối đa thực hiện Forward-Fill khi rớt box (mặc định: 60)")
    p.add_argument("--max-frames", type=int, default=None, help="Giới hạn số frame phân tích (tùy chọn)")
    p.add_argument("--top-k", type=int, default=2, help="Số mục tiêu chính hiển thị trên biểu đồ (mặc định: 2)")
    p.add_argument("--output-png", default="outputs/bbox_flagging_check.png", help="Đường dẫn ảnh biểu đồ PNG")
    p.add_argument("--output-json", default="outputs/bbox_flagging_summary.json", help="Đường dẫn JSON thống kê")
    args = p.parse_args()

    summary = analyze_video_bbox_stability(
        source=args.source,
        model_name=args.model,
        tracker_type=args.tracker,
        detect_fps=args.detect_fps,
        max_hold_frames=args.max_hold,
        max_frames=args.max_frames,
        top_k_tracks=args.top_k,
        output_png=Path(args.output_png),
        output_json=Path(args.output_json),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
