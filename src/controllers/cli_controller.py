"""
Tầng Controller — Điều phối CLI & Batch Video (`UAVTrackingPipeline`).

Tích hợp `H264VideoWriter`, truyền `dt` thực cho `UAVTracker.track()`, loại bỏ double-sync `.cpu()`
khi Memory Bank bật (`res.memory_processed`) và tính FPS không thiên lệch Jensen (`1 / dt_ema`).
Tuyệt đối KHÔNG import `src.views.*` hay `http.server` (nhận `visualizer` và `preview_factory` qua DI).
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.config import DEFAULT_OUTPUT_DIR, PROJECT_ROOT
from src.models.detector import UAVDetector
from src.models.stream import BaseStreamReceiver, H264VideoWriter, StreamReceiverFactory
from src.models.telemetry import TrackingMetrics
from src.models.tracker import UAVTracker


class UAVTrackingPipeline:
    """Pipeline điều phối luồng xử lý video CLI / Batch độc lập giao diện Web."""

    def __init__(
        self,
        detector: UAVDetector,
        tracker: UAVTracker,
        visualizer: Optional[Any] = None,
        frame_step: int = 1,
        preview_factory: Optional[Callable[[], Any]] = None,
    ):
        self.detector = detector
        self.tracker = tracker
        self.visualizer = visualizer
        self.frame_step = max(1, int(frame_step))
        self.preview_factory = preview_factory
        self.metrics = TrackingMetrics()

    def _resolve_output_path(self, receiver: BaseStreamReceiver, output_path: Optional[str]) -> str:
        vid_stem = receiver.name
        mem_suffix = "_mem" if getattr(self.tracker, "use_memory", False) else ""
        default_filename = f"{self.detector.model_name}_{self.tracker.tracker_type}{mem_suffix}_{vid_stem}.mp4"
        if output_path is None:
            out_dir = PROJECT_ROOT / DEFAULT_OUTPUT_DIR
            out_dir.mkdir(parents=True, exist_ok=True)
            return str(out_dir / default_filename)
        out_p = Path(output_path)
        if out_p.is_dir() or out_p.suffix == "":
            out_p.mkdir(parents=True, exist_ok=True)
            return str(out_p / default_filename)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        return str(out_p)

    def _print_banner(
        self,
        source_path: Any,
        output_path: str,
        codec_used: str,
        width: int,
        height: int,
        orig_fps: float,
        writer_fps: float,
        total_vid_frames: int,
    ) -> None:
        mem_bank = getattr(self.tracker, "memory_bank", None)
        if getattr(self.tracker, "use_memory", False):
            if mem_bank and getattr(mem_bank, "adaptive_extraction", False):
                mem_status = (
                    f"BẬT (Appearance Memory Bank - Adaptive Event-Triggered, "
                    f"Interval: {mem_bank.feature_update_interval}f)"
                )
            else:
                mem_status = "BẬT (Appearance Memory Bank - Full Frame)"
        else:
            mem_status = "TẮT"
        frames_label = f"{total_vid_frames} frames" if total_vid_frames > 0 else "Live Stream"
        print("=" * 70)
        print("🚁 UAV HUMAN TRACKING PIPELINE (MVC HEADLESS CONTROLLER)")
        print(f" • Mô hình:     {self.detector.model_name} ({self.detector.num_parameters:,} params)")
        print(f" • Trọng số:    {self.detector.model_path}")
        print(f" • Thuật toán:  {self.tracker.tracker_type.upper()}")
        print(f" • Bộ nhớ Memory: {mem_status}")
        print(f" • Nguồn vào:   {source_path} ({width}x{height} @ {orig_fps:.1f} FPS, {frames_label})")
        print(f" • Video ra:    {output_path} (Codec: {codec_used}, FPS: {writer_fps:.1f})")
        print(f" • Frame Step:  {self.frame_step} ({'Full 30 FPS' if self.frame_step == 1 else 'Half-rate 15 FPS'})")
        print("=" * 70)

    @staticmethod
    def _handle_live_drop(
        viewer: Any,
        last_rendered_frame: Optional[np.ndarray],
        frame_idx: int,
        drop_state: Dict[str, Any],
    ) -> bool:
        now_ts = time.perf_counter()
        if drop_state["lost_start"] is None:
            drop_state["lost_start"] = now_ts
            print("\n[!] [UAV Stream] Mất tín hiệu video Wi-Fi! Đang kích hoạt Frame Hold & Auto-Reconnect...")
        elapsed_lost = now_ts - drop_state["lost_start"]
        if now_ts - drop_state["last_warn"] >= 2.0:
            print(f"[*] [UAV Stream] Đang đợi tín hiệu video phục hồi... ({elapsed_lost:.1f}s)")
            drop_state["last_warn"] = now_ts

        if viewer is not None and last_rendered_frame is not None:
            hold_frame = cv2.convertScaleAbs(last_rendered_frame, alpha=0.70, beta=0)
            fh, fw = hold_frame.shape[:2]
            bw, bh = min(560, fw - 40), 90
            bx1, by1 = (fw - bw) // 2, (fh - bh) // 2
            cv2.rectangle(hold_frame, (bx1, by1), (bx1 + bw, by1 + bh), (20, 20, 30), -1)
            cv2.rectangle(hold_frame, (bx1, by1), (bx1 + bw, by1 + bh), (0, 0, 255), 2)
            cv2.putText(hold_frame, "SIGNAL LOST - WAITING RECONNECT...", (bx1 + 18, by1 + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 50, 255), 2, cv2.LINE_AA)
            cv2.putText(hold_frame, f"Link Downtime: {elapsed_lost:4.1f}s | Frame Hold Active", (bx1 + 18, by1 + 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 230, 255), 1, cv2.LINE_AA)
            cv2.putText(hold_frame, "[Press Q or ESC on Window to Exit]", (bx1 + 18, by1 + 76),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)
            if not viewer.render_and_show(overlaid_frame=hold_frame, frame_idx=frame_idx, live_fps=0.0):
                print("[!] [GCS] Phi công yêu cầu dừng phiên theo dõi.")
                return False
        time.sleep(0.033)
        return True

    def _process_single_frame(
        self, frame: np.ndarray, track_frame_idx: int, step_dt: float, live_fps: float
    ) -> Tuple[np.ndarray, List[int], float, float, int]:
        res = self.tracker.track(frame, frame_idx=track_frame_idx, dt=step_dt)
        speed = getattr(res, "speed", {}) or {}
        inf_ms = float(speed.get("inference", 0.0))
        post_ms = float(speed.get("postprocess", 0.0))
        reacquired_ids = [int(p["track_id"]) for p in (getattr(res, "reacquired_this_frame", None) or [])]

        reacquired_total = 0
        locked_id = None
        if getattr(self.tracker, "use_memory", False) and self.tracker.memory_bank is not None:
            reacquired_total = self.tracker.memory_bank.total_reacquired_count
            locked_id = self.tracker.memory_bank.locked_target_id

        mem_proc = getattr(res, "memory_processed", None)
        if self.visualizer is not None:
            if mem_proc is not None and hasattr(self.visualizer, "draw_stabilized_tracks"):
                frame, active_ids = self.visualizer.draw_stabilized_tracks(
                    frame, mem_proc, reacquired_ids=reacquired_ids, locked_id=locked_id
                )
            else:
                frame, active_ids = self.visualizer.draw_tracks(
                    frame=frame, boxes_result=res.boxes, reacquired_ids=reacquired_ids, locked_id=locked_id
                )
        elif mem_proc is not None:
            active_ids = [int(item["track_id"]) for item in mem_proc]
        elif res.boxes is not None and res.boxes.id is not None:
            active_ids = [int(tid) for tid in res.boxes.id.int().cpu().tolist()]
        else:
            active_ids = []

        valid_ids = [tid for tid in active_ids if tid > 0]
        self.metrics.record_frame(inf_ms, post_ms, len(valid_ids), valid_ids)

        if self.visualizer is not None:
            frame = self.visualizer.draw_hud(
                frame=frame,
                model_name=self.detector.model_name,
                tracker_name=self.tracker.tracker_type,
                fps=live_fps,
                inference_ms=inf_ms,
                postprocess_ms=post_ms,
                active_count=len(valid_ids),
                unique_total=len(self.metrics.unique_track_ids),
                reacquired_total=reacquired_total,
                locked_id=locked_id,
            )
        return frame, valid_ids, inf_ms, post_ms, reacquired_total

    def _open_cli_session(
        self,
        source_path: Union[str, int, BaseStreamReceiver],
        output_path: Optional[str],
        max_frames: Optional[int],
        view: bool,
        stream_type: Optional[str],
        record_fps: Optional[float],
    ) -> Tuple[BaseStreamReceiver, H264VideoWriter, Any, str, float, int]:
        receiver = (
            source_path
            if isinstance(source_path, BaseStreamReceiver)
            else StreamReceiverFactory.create(source_path, stream_type=stream_type)
        )
        if not receiver.open():
            raise RuntimeError(f"[!] Không mở được nguồn video: {source_path} ({receiver.__class__.__name__})")
        total_vid_frames = receiver.total_frames or (max_frames or 0)
        orig_fps = receiver.fps or 30.0
        writer_fps = (
            float(record_fps)
            if (record_fps is not None and record_fps > 0)
            else (min(orig_fps, 25.0) if receiver.is_live else orig_fps)
        )
        resolved_out = self._resolve_output_path(receiver, output_path)
        out = H264VideoWriter(resolved_out, fps=writer_fps, width=receiver.width, height=receiver.height, crf=18)
        viewer = self.preview_factory() if (view and self.preview_factory is not None) else None
        self._print_banner(
            source_path, resolved_out, out.codec_used, receiver.width, receiver.height, orig_fps, writer_fps, total_vid_frames
        )
        self.metrics = TrackingMetrics()
        if hasattr(self.tracker, "reset"):
            self.tracker.reset()
        if self.visualizer is not None and hasattr(self.visualizer, "reset"):
            self.visualizer.reset()
        return receiver, out, viewer, resolved_out, orig_fps, total_vid_frames

    def _log_cli_progress(
        self, frame_idx: int, total_vid_frames: int, max_frames: Optional[int],
        active_count: int, live_fps: float, inf_ms: float, post_ms: float, reacq_tot: int,
    ) -> None:
        if frame_idx % 30 == 0 or frame_idx == total_vid_frames or (max_frames and frame_idx == max_frames):
            reid_log = f" | Re-ID: {reacq_tot}" if getattr(self.tracker, "use_memory", False) else ""
            tag_total = f"{total_vid_frames:04d}" if total_vid_frames > 0 else "LIVE"
            print(
                f"[{frame_idx:04d}/{tag_total}] Active: {active_count:02d} | "
                f"Live FPS: {live_fps:5.1f} | Inf: {inf_ms:4.1f}ms | Post: {post_ms:4.2f}ms{reid_log}"
            )

    def run_video(
        self,
        source_path: Union[str, int, BaseStreamReceiver],
        output_path: Optional[str] = None,
        max_frames: Optional[int] = None,
        view: bool = False,
        stream_type: Optional[str] = None,
        record_fps: Optional[float] = None,
    ) -> TrackingMetrics:
        receiver, out, viewer, resolved_out, orig_fps, total_vid_frames = self._open_cli_session(
            source_path, output_path, max_frames, view, stream_type, record_fps
        )
        start_time = loop_last_time = time.perf_counter()
        dt_ema, live_fps, frame_idx = 0.0, orig_fps, 0
        last_rendered: Optional[np.ndarray] = None
        drop_state: Dict[str, Any] = {"lost_start": None, "last_warn": 0.0}

        try:
            while receiver.is_opened():
                ret, frame = receiver.read()
                if not ret or frame is None:
                    if not receiver.is_live or not self._handle_live_drop(viewer, last_rendered, frame_idx, drop_state):
                        break
                    continue
                if drop_state["lost_start"] is not None:
                    lost_dur = time.perf_counter() - drop_state["lost_start"]
                    print(f"[✓] [UAV Stream] Tín hiệu video đã khôi phục sau {lost_dur:.1f}s! Tiếp tục bám vết.")
                    start_time += lost_dur
                    loop_last_time, drop_state["lost_start"] = time.perf_counter(), None

                frame_idx += 1
                if max_frames and frame_idx > max_frames:
                    break
                if (frame_idx - 1) % self.frame_step != 0:
                    continue

                now_pre = time.perf_counter()
                track_frame_idx = max(frame_idx, int((now_pre - start_time) * orig_fps) + 1) if receiver.is_live else frame_idx
                step_dt = (max(1.0 / 120.0, min(0.5, now_pre - loop_last_time)) if (receiver.is_live and frame_idx > 1) else (float(self.frame_step) / max(1.0, orig_fps)))
                frame, active_ids, inf_ms, post_ms, reacq_tot = self._process_single_frame(frame, track_frame_idx, step_dt, live_fps)
                last_rendered = frame
                out.write(frame)
                if viewer is not None and not viewer.render_and_show(frame, frame_idx=frame_idx, live_fps=live_fps):
                    break

                now_time = time.perf_counter()
                loop_dt = now_time - loop_last_time
                if loop_dt > 1e-6:
                    dt_ema = loop_dt if (frame_idx <= 1 or dt_ema <= 0.0) else (0.9 * dt_ema + 0.1 * loop_dt)
                    live_fps = 1.0 / max(1e-4, dt_ema)
                loop_last_time = now_time
                self._log_cli_progress(frame_idx, total_vid_frames, max_frames, len(active_ids), live_fps, inf_ms, post_ms, reacq_tot)
        finally:
            receiver.release()
            out.release()
            if viewer is not None:
                viewer.close()

        self.metrics.total_time_ms = (time.perf_counter() - start_time) * 1000.0
        self.print_summary(resolved_out)
        return self.metrics

    def print_summary(self, output_path: str) -> None:
        m = self.metrics
        mem_bank = getattr(self.tracker, "memory_bank", None)
        reacquired_total = mem_bank.total_reacquired_count if mem_bank is not None else 0

        print("\n" + "=" * 70)
        print("📊 BÁO CÁO KHOA HỌC: HIỆU NĂNG BÁM VẾT THỜI GIAN THỰC")
        print("=" * 70)
        print(f" • Mô hình:                {self.detector.model_name}")
        print(f" • Thuật toán Tracking:     {self.tracker.tracker_type.upper()}")
        print(f" • Tầng Appearance Memory:  {'KÍCH HOẠT (Re-ID Bank)' if getattr(self.tracker, 'use_memory', False) else 'TẮT'}")
        if getattr(self.tracker, "use_memory", False) and mem_bank is not None:
            print(f" • Tái nhận diện qua Memory:{reacquired_total} lượt khôi phục ID thành công")
            summary = mem_bank.get_summary()
            total_ops = summary.get("extractions_performed", 0) + summary.get("extractions_skipped", 0)
            if total_ops > 0:
                print(
                    f" • Tối ưu CPU Adaptive:    Tiết kiệm {summary['extractions_skipped_percent']:.1f}% lượt trích xuất "
                    f"({summary['extractions_skipped']:,} bỏ qua / {summary['extractions_performed']:,} thực hiện)"
                )
        print(f" • Tổng số frame xử lý:    {m.total_frames} frames")
        print(f" • Tốc độ trung bình (FPS): {m.average_fps:.2f} FPS")
        print(f" • Độ trễ Inference tb:    {m.avg_inference_ms:.2f} ms")
        print(f" • Hậu xử lý NMS-Free tb:   {m.avg_postprocess_ms:.2f} ms")
        print(f" • Tổng số lượt phát hiện: {m.total_detections} bounding boxes")
        print(f" • Số ID người duy nhất:    {len(m.unique_track_ids)} unique track IDs")
        print(f" • Số người trung bình/frame:{m.avg_active_targets:.2f} targets/frame")
        print(f" • Video kết quả xuất tại:  {output_path}")
        print("=" * 70)
