"""
Công cụ Kiểm định Ổn định Bounding Box & Vẽ Biểu đồ Bất thường (BBOX Flagging Check).

So sánh trực tiếp Raw YOLO+Tracker với bộ ổn định hóa 1€ Filter + Spike Gating + Forward-Fill
trên toàn bộ video (hỗ trợ cả chế độ detect theo tần số đại diện `--detect-fps K`),
tái sử dụng `compute_rms_accel` (Model) và `plot_bbox_flagging_chart` (View).
"""

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.detector import UAVDetector
from src.models.geometry import bbox_side_length, compute_iou, xyxy_to_cxcywh
from src.models.stabilizer import BBoxStabilizer
from src.models.tracker import UAVTracker
from src.views.telemetry_charts import (
    _plot_bbox_flagging_chart,
    compute_rms_accel,
    plot_bbox_flagging_chart,
)


def _rms_accel_valid(series: List[Optional[float]]) -> float:
    return compute_rms_accel(series, frame_nums=None, max_gap=None)


def _scan_video_tracks(
    cap: cv2.VideoCapture,
    tracker: UAVTracker,
    stabilizer: BBoxStabilizer,
    src_fps: float,
    detect_stride: int,
    max_frames: Optional[int],
    crop_box: Optional[Tuple[int, int, int, int]],
) -> Tuple[List[Dict[int, Tuple[float, float, float, float]]], List[Dict[int, Dict[str, Any]]], Dict[int, int]]:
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
            res = tracker.track(frame, frame_idx=frame_idx, dt=float(detect_stride) / src_fps)
            if res.boxes is not None and res.boxes.id is not None and len(res.boxes.id) > 0:
                tids = res.boxes.id.int().cpu().tolist()
                xyxys = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else [0.0] * len(tids)
                for tid, xyxy, cf in zip(tids, xyxys, confs):
                    b = tuple(float(v) for v in xyxy)
                    raw_dets.append({"track_id": int(tid), "bbox": b, "conf": float(cf)})
                    raw_map[int(tid)] = b  # type: ignore[assignment]

        stab_dets = stabilizer.update(
            frame_idx=frame_idx,
            detections=raw_dets,
            dt=1.0 / src_fps,
            frame_shape=frame.shape[:2],
            is_keyframe=is_keyframe,
        )
        stab_map: Dict[int, Dict[str, Any]] = {}
        for sd in stab_dets:
            tid = int(sd["track_id"])
            stab_map[tid] = sd
            track_counts[tid] = track_counts.get(tid, 0) + 1

        per_frame_raw.append(raw_map)
        per_frame_stab.append(stab_map)

    return per_frame_raw, per_frame_stab, track_counts


def _summarize_single_track(
    tid: int,
    n_frames: int,
    per_frame_raw: List[Dict[int, Tuple[float, float, float, float]]],
    per_frame_stab: List[Dict[int, Dict[str, Any]]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    raw_x, raw_y, raw_L = [], [], []
    stb_x, stb_y, stb_L = [], [], []
    ff_frames, spike_frames = [], []
    active_indices = [fi for fi in range(n_frames) if tid in per_frame_stab[fi] or tid in per_frame_raw[fi]]
    span_start = active_indices[0] if active_indices else 0
    span_end = active_indices[-1] if active_indices else n_frames - 1
    raw_missing = stab_missing = 0

    for fi in range(n_frames):
        rb = per_frame_raw[fi].get(tid)
        sd = per_frame_stab[fi].get(tid)
        if rb is not None:
            cx, cy, _, _ = xyxy_to_cxcywh(rb)
            raw_x.append(cx); raw_y.append(cy); raw_L.append(bbox_side_length(rb))
        else:
            raw_x.append(None); raw_y.append(None); raw_L.append(None)
            if span_start <= fi <= span_end:
                raw_missing += 1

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
                stab_missing += 1

    span_len = max(1, span_end - span_start + 1)
    kf_stb_x = [stb_x[fi] for fi in range(n_frames) if raw_x[fi] is not None]
    kf_stb_y = [stb_y[fi] for fi in range(n_frames) if raw_y[fi] is not None]
    raw_jitter = math.hypot(_rms_accel_valid(raw_x), _rms_accel_valid(raw_y))
    stab_kf_jitter = math.hypot(_rms_accel_valid(kf_stb_x), _rms_accel_valid(kf_stb_y))
    stab_full_jitter = math.hypot(_rms_accel_valid(stb_x), _rms_accel_valid(stb_y))
    jitter_red = 100.0 * (raw_jitter - stab_kf_jitter) / raw_jitter if raw_jitter > 1e-6 else 0.0

    report = {
        "span": [span_start, span_end],
        "span_frames": span_len,
        "raw_coverage_pct": round(100.0 * (span_len - raw_missing) / span_len, 2),
        "stabilized_coverage_pct": round(100.0 * (span_len - stab_missing) / span_len, 2),
        "raw_missing_frames": raw_missing,
        "stabilized_missing_frames": stab_missing,
        "forward_fill_frames": len(ff_frames),
        "flagged_spikes": len(spike_frames),
        "raw_keyframe_jitter_rms_px": round(raw_jitter, 2),
        "stabilized_keyframe_jitter_rms_px": round(stab_kf_jitter, 2),
        "stabilized_full_jitter_rms_px": round(stab_full_jitter, 2),
        "jitter_reduction_pct": round(jitter_red, 1),
    }
    series = {
        "raw_x": raw_x, "raw_y": raw_y, "raw_L": raw_L,
        "stb_x": stb_x, "stb_y": stb_y, "stb_L": stb_L,
        "ff": ff_frames, "spikes": spike_frames,
    }
    return report, series


def _export_analysis_outputs(
    summary: Dict[str, Any],
    n_frames: int,
    selected_ids: List[int],
    plot_series: Dict[int, Dict[str, Any]],
    crossover_frames: set,
    model_name: str,
    eff_detect_fps: float,
    output_png: Optional[Path],
    output_json: Optional[Path],
) -> None:
    if output_png is not None:
        out_p = Path(output_png)
        plot_bbox_flagging_chart(
            n_frames=n_frames, selected_ids=selected_ids, plot_series=plot_series, crossover_frames=crossover_frames,
            title=f"BBOX Flagging Check ({model_name}, detect {eff_detect_fps:.1f} fps, N={n_frames}) — Raw YOLO vs 1€ Stabilized",
            output_png=out_p,
        )
        summary["chart_path"] = str(out_p)
    if output_json is not None:
        out_j = Path(output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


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
    detect_stride = max(1, int(round(src_fps / detect_fps))) if (detect_fps is not None and 0 < detect_fps < src_fps) else 1
    eff_detect_fps = src_fps / detect_stride

    detector = UAVDetector(model_path=model_name, use_fp16=True)
    tracker = UAVTracker(detector=detector, tracker_type=tracker_type, use_memory=True)
    stabilizer = BBoxStabilizer(fps=src_fps, max_hold_frames=max(max_hold_frames, detect_stride * 2))

    per_frame_raw, per_frame_stab, track_counts = _scan_video_tracks(
        cap, tracker, stabilizer, src_fps, detect_stride, max_frames, crop_box
    )
    cap.release()
    n_frames = len(per_frame_stab)
    if n_frames == 0:
        raise RuntimeError("Video không có khung hình hợp lệ nào.")

    selected_ids = [tid for tid, _ in sorted(track_counts.items(), key=lambda kv: -kv[1])[:top_k_tracks]]
    crossover_frames = (
        {
            fi for fi in range(n_frames)
            if selected_ids[0] in per_frame_stab[fi]
            and selected_ids[1] in per_frame_stab[fi]
            and compute_iou(per_frame_stab[fi][selected_ids[0]]["bbox"], per_frame_stab[fi][selected_ids[1]]["bbox"]) > 0.0
        }
        if len(selected_ids) >= 2
        else set()
    )

    track_reports, plot_series = {}, {}
    for tid in selected_ids:
        track_reports[tid], plot_series[tid] = _summarize_single_track(tid, n_frames, per_frame_raw, per_frame_stab)

    summary: Dict[str, Any] = {
        "source": str(source), "model": model_name, "tracker": tracker_type,
        "video_fps": round(src_fps, 2), "detect_fps": round(eff_detect_fps, 2),
        "detect_stride": detect_stride, "total_frames": n_frames,
        "full_video_any_box_raw_pct": round(100.0 * sum(1 for m in per_frame_raw if m) / n_frames, 2),
        "full_video_any_box_stabilized_pct": round(100.0 * sum(1 for m in per_frame_stab if m) / n_frames, 2),
        "crossover_frames": len(crossover_frames), "selected_tracks": track_reports,
    }
    _export_analysis_outputs(
        summary, n_frames, selected_ids, plot_series, crossover_frames, model_name, eff_detect_fps, output_png, output_json
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Kiểm định độ ổn định BBox & vẽ biểu đồ BBOX Flagging Check")
    p.add_argument("--source", required=True, help="Đường dẫn video cần phân tích (.mp4)")
    p.add_argument("--model", default="yolo26n_merged", help="Tên model (mặc định: yolo26n_merged)")
    p.add_argument("--tracker", default="bytetrack", help="Thuật toán tracking (bytetrack / botsort)")
    p.add_argument("--detect-fps", type=float, default=None, help="Tần số chạy detector đại diện (vd: 10 fps)")
    p.add_argument("--max-hold", type=int, default=60, help="Số frame tối đa Forward-Fill khi rớt box")
    p.add_argument("--max-frames", type=int, default=None, help="Giới hạn số frame phân tích")
    p.add_argument("--top-k", type=int, default=2, help="Số mục tiêu chính hiển thị trên biểu đồ")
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


__all__ = ["analyze_video_bbox_stability", "_plot_bbox_flagging_chart", "plot_bbox_flagging_chart"]

if __name__ == "__main__":
    main()
