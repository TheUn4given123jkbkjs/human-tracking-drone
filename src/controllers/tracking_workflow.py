"""
Tầng Controller — Luồng Nghiệp Vụ Bám Vết 8 Tầng Tuần Tự Không Cần Web (`TrackingWorkflow`).

Tuyệt đối KHÔNG phụ thuộc `http.server`, `webbrowser`, `matplotlib` hay `src.views.*`, cho phép
tái sử dụng trực tiếp như một thư viện Python (pull-stream & push-frame) / dịch vụ nhúng độc lập.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

import cv2
import numpy as np

from src.config import DEFAULT_OUTPUT_DIR, PROJECT_ROOT
from src.controllers.workflow_types import (
    TrackingStepResult, WorkflowConfig, build_signal_loss_step, build_tracker_kwargs,
    collect_stabilized_meta, compute_c2_step_state, extract_raw_detections_from_result,
    find_target_in_detections, list_sample_videos, normalize_workflow_source,
    record_step_telemetry, resolve_pull_step_clock, resolve_push_step_clock, validate_bgr_frame,
)
from src.models.c2 import BaseDroneLink, LockFSMCore
from src.models.detector import UAVDetector
from src.models.stabilizer import BBoxStabilizer, GlobalMotionEstimator
from src.models.stream import AsyncVideoRecorder, BaseStreamReceiver, StreamReceiverFactory
from src.models.system_monitor import EdgeResourceMonitor
from src.models.tracker import UAVTracker

os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "Ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
_LOGGER = logging.getLogger(__name__)


class TrackingWorkflow:
    """Luồng nghiệp vụ bám vết 8 tầng tuần tự (Headless Pull-Stream & Push-Frame Controller)."""

    def __init__(
        self, config: Optional[WorkflowConfig] = None,
        frame_renderer: Optional[Callable[[np.ndarray, TrackingStepResult], np.ndarray]] = None,
        frame_publisher: Optional[Callable[[np.ndarray, TrackingStepResult], float]] = None,
        on_loop_reset: Optional[Callable[[], None]] = None,
    ):
        self.config = config or WorkflowConfig()
        self._frame_renderer, self._frame_publisher, self._on_loop_reset = frame_renderer, frame_publisher, on_loop_reset
        self._lock = threading.Lock()
        self.receiver: Optional[BaseStreamReceiver] = None
        self.detector: Optional[UAVDetector] = None
        self.tracker: Optional[UAVTracker] = None
        self.motion_est, self.stabilizer = None, None
        self._gme_executor, self._writer = None, None
        self._drone_link, self._telemetry_sink = None, None
        self.resource_monitor = EdgeResourceMonitor(ram_budget_mb=float(getattr(self.config, "edge_ram_budget_mb", 4096.0)))
        self._standalone_fsm = LockFSMCore(coast_timeout_seconds=float(getattr(self.config, "coast_timeout_sec", 0.50)))
        self.open_error_state = self.open_error_message = self.session_tag = self._source_type_tag = ""
        self.record_path: Optional[str] = None
        self._opened = False
        self._reset_runtime_counters()

    def _reset_runtime_counters(self) -> None:
        with self._lock:
            self._standalone_locked_id: Optional[int] = None
            self._standalone_fsm.on_unlock()
            self._last_detections: List[Dict[str, Any]] = []
            self._frame_size: Tuple[int, int] = (0, 0)
        self._last_valid_frame: Optional[np.ndarray] = None
        self._prev_fg_boxes: List[Tuple[float, float, float, float]] = []
        self._lost_start = self._prev_frame_ts = None
        self._frame_idx = self._total_reid = 0
        self._unique_ids: Set[int] = set()
        self._dt_ema = self._fps_ema = self._ai_ms_ema = 0.0
        self._proto_cache: Dict[str, Any] = {"snap": None, "total": 0}

    def __enter__(self) -> "TrackingWorkflow":
        if not self.open():
            raise RuntimeError(self.open_error_message or f"Không mở được nguồn: {self.config.source}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _init_ai_components(self, source_type_tag: str, fps_hint: float) -> bool:
        try:
            cv2.setNumThreads(2)
        except Exception:
            pass
        cfg = self.config
        self._source_type_tag = source_type_tag
        self.detector = UAVDetector(model_path=cfg.model, conf_thresh=cfg.conf, iou_thresh=cfg.iou, imgsz=cfg.imgsz, device=cfg.device, use_fp16=cfg.use_fp16, end2end=cfg.end2end, models_dir=cfg.models_dir)
        self.tracker = UAVTracker(**build_tracker_kwargs(cfg, self.detector))
        self.motion_est = GlobalMotionEstimator()
        self.stabilizer = BBoxStabilizer(fps=max(1.0, float(fps_hint)), min_cutoff=cfg.min_cutoff, beta=cfg.beta, max_hold_sec=cfg.max_hold_sec, occluded_hold_sec=cfg.occluded_hold_sec, locked_hold_sec=cfg.locked_hold_sec, hold_drift_frames=cfg.hold_drift_frames) if cfg.use_stabilizer else None
        self._gme_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="GMEWorker")
        self.session_tag = f"{self.detector.model_name}_{source_type_tag}_{time.strftime('%Y%m%d_%H%M%S')}"
        if cfg.record:
            rp = Path(cfg.record_path) if cfg.record_path else (PROJECT_ROOT / DEFAULT_OUTPUT_DIR / f"gcs_{self.session_tag}.mp4")
            rp.parent.mkdir(parents=True, exist_ok=True)
            self.record_path = str(rp)
        with self._lock:
            if self._drone_link is not None:
                self._drone_link.attach_memory_bank(self.tracker.memory_bank)
            sink = self._telemetry_sink
        if sink is not None:
            sink.start_session(self.session_tag, model=self.detector.model_name, source_type=source_type_tag, record_path=self.record_path)
        self._reset_runtime_counters()
        if self.resource_monitor is not None:
            self.resource_monitor.reset()
        self._opened = True
        return True

    def open(self) -> bool:
        if str(self.config.source_type or "").strip().lower() == "push":
            return self.open_headless()
        st, src = normalize_workflow_source(self.config)
        self.receiver = StreamReceiverFactory.create(src, stream_type=st)
        if not self.receiver.open():
            err_st = getattr(self.receiver, "status", "error")
            self.open_error_state = err_st if err_st in ("missing", "minimized", "dependencies", "closed") else "error"
            self.open_error_message = f"Nguồn {st}: {err_st}" if self.open_error_state != "error" else f"Không mở được nguồn {st}: {src}"
            return False
        return self._init_ai_components(st, float(self.receiver.fps or self.config.default_fps or 30.0))

    def open_headless(self) -> bool:
        """Khởi tạo chỉ các thành phần AI cho chế độ push-frame (không tạo `StreamReceiver`)."""
        if self._opened and self.detector is not None and self.tracker is not None:
            return True
        self.receiver = None
        raw_st = str(self.config.source_type or "").strip().lower()
        return self._init_ai_components("push" if (not raw_st or raw_st == "file") else raw_st, float(self.config.default_fps or 30.0))

    def reset(self) -> None:
        """Đặt lại trạng thái tracking/GMC/stabilizer/profiler và bộ đếm mà không nạp lại trọng số AI."""
        with self._lock:
            link = self._drone_link
        if link is not None and link.connected and link.locked_target_id is not None:
            try:
                link.send_unlock_target(reason="WORKFLOW_RESET")
            except Exception:
                pass
        for comp in (self.tracker, self.motion_est, self.stabilizer, self.resource_monitor):
            if comp is not None:
                comp.reset()
        self._reset_runtime_counters()

    def close(self, notify_telemetry: bool = True) -> None:
        had_writer = self._writer is not None
        for obj, method in ((self.receiver, "release"), (self._gme_executor, "shutdown"), (self._writer, "release")):
            if obj is not None:
                try:
                    getattr(obj, method)(wait=True) if method == "shutdown" else getattr(obj, method)()
                except Exception:
                    pass
        self.receiver = self._gme_executor = self._writer = None
        if self._frame_idx > 0 and self.resource_monitor is not None:
            try:
                _LOGGER.info("[EdgeMonitor] %s", self.resource_monitor.format_summary_line())
            except Exception:
                pass
        with self._lock:
            sink = self._telemetry_sink
        if notify_telemetry and sink is not None and self._opened:
            sink.on_session_end(auto_export=had_writer)
        self._opened = False

    def attach_drone_link(self, link: Optional[BaseDroneLink]) -> None:
        with self._lock:
            self._drone_link = link
            mb = self.tracker.memory_bank if self.tracker is not None else None
        if link is not None:
            link.attach_memory_bank(mb)

    def attach_telemetry_sink(self, sink: Any) -> None:
        with self._lock:
            self._telemetry_sink = sink

    set_telemetry_sink = attach_telemetry_sink

    def set_frame_renderer(self, renderer: Optional[Callable[[np.ndarray, TrackingStepResult], np.ndarray]]) -> None: self._frame_renderer = renderer
    def set_frame_publisher(self, publisher: Optional[Callable[[np.ndarray, TrackingStepResult], float]]) -> None: self._frame_publisher = publisher
    def set_on_loop_reset(self, callback: Optional[Callable[[], None]]) -> None: self._on_loop_reset = callback

    @property
    def last_detections(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._last_detections)

    @property
    def frame_size(self) -> Tuple[int, int]:
        with self._lock:
            return self._frame_size

    def get_resource_summary(self) -> Dict[str, Any]:
        return dict(self.resource_monitor.get_summary()) if self.resource_monitor is not None else {}

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            fw, fh, link = self._frame_size[0], self._frame_size[1], self._drone_link
            locked = link.locked_target_id if (link is not None and link.connected) else self._standalone_locked_id
        return {
            "opened": self._opened, "session_tag": self.session_tag, "frame_idx": self._frame_idx, "fps": round(self._fps_ema, 1),
            "ai_fps": round(1000.0 / max(0.5, self._ai_ms_ema), 1) if self._ai_ms_ema > 0.0 else 0.0,
            "unique_total": len(self._unique_ids), "reid_total": self._total_reid, "locked_id": locked,
            "frame_w": fw, "frame_h": fh, "recording": self._writer is not None, "record_path": self.record_path, "edge_resources": self.get_resource_summary(),
        }

    def find_target_at_norm_point(self, norm_x: float, norm_y: float) -> Optional[int]:
        with self._lock:
            sz, dets = self._frame_size, list(self._last_detections)
        return find_target_in_detections(dets, sz, norm_x, norm_y)

    def lock_target_by_id(self, target_id: int) -> Dict[str, Any]:
        tid = int(target_id)
        with self._lock:
            link = self._drone_link
        if link is not None and link.connected:
            ack = link.send_lock_target(tid)
            return {"ok": ack.status == "ACK_OK", "ack": ack.to_dict(), "drone": link.get_status()}
        mb = self.tracker.memory_bank if self.tracker is not None else None
        ok = mb.lock_target(tid) if mb is not None else (tid > 0)
        resolved_tid = (int(mb.locked_target_id) if (mb is not None and mb.locked_target_id is not None) else tid) if ok else None
        if ok:
            with self._lock:
                self._standalone_locked_id = resolved_tid
                self._standalone_fsm.on_lock()
        return {"ok": bool(ok), "locked_target_id": resolved_tid}

    lock_target = lock_target_by_id

    def lock_target_by_norm_point(self, norm_x: float, norm_y: float) -> Dict[str, Any]:
        tid = self.find_target_at_norm_point(norm_x, norm_y)
        return self.lock_target_by_id(tid) if tid is not None else {"ok": False, "status": "NO_TARGET_AT_POINT", "message": "Không có đối tượng nào tại vị trí vừa chọn."}

    lock_at_point = lock_target_by_norm_point

    def unlock_target(self, reason: str = "USER_UNLOCK") -> Dict[str, Any]:
        with self._lock:
            self._standalone_locked_id, link = None, self._drone_link
            self._standalone_fsm.on_unlock()
        if link is not None and link.connected:
            ack = link.send_unlock_target(reason=reason)
            return {"ok": ack.status == "ACK_OK", "ack": ack.to_dict(), "drone": link.get_status()}
        if self.tracker is not None and self.tracker.memory_bank is not None:
            self.tracker.memory_bank.unlock_target()
        return {"ok": True, "locked_target_id": None}

    # =========================================================================
    # === TẦNG 1: THU NHẬN KHUNG HÌNH (STREAM CAPTURE & FRAME HOLD) ===
    # =========================================================================

    def _layer1_acquire_frame(self) -> Tuple[bool, Optional[np.ndarray], Optional[TrackingStepResult]]:
        if self.receiver is None:
            raise RuntimeError("TrackingWorkflow đang chạy chế độ push-frame headless; hãy gọi process_frame(frame_bgr).")
        ok, frame = self.receiver.read()
        return (True, frame, None) if (ok and frame is not None) else self._handle_signal_loss()

    def _handle_signal_loss(self) -> Tuple[bool, Optional[np.ndarray], Optional[TrackingStepResult]]:
        assert self.receiver is not None
        if not self.receiver.is_live:
            if self.config.loop_file and getattr(self.receiver, "cap", None) is not None:
                self.receiver.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok2, frame2 = self.receiver.read()
                if ok2 and frame2 is not None:
                    for comp in (self.motion_est, self.stabilizer, self.tracker):
                        if comp is not None:
                            comp.reset()
                    if self._on_loop_reset is not None:
                        self._on_loop_reset()
                    self._prev_fg_boxes, self._prev_frame_ts = [], None
                    return True, frame2, None
            return False, None, None
        g3_status = str(getattr(self.receiver, "status", "waiting") or "waiting")
        self._lost_start = self._lost_start or time.perf_counter()
        elapsed_lost = max(1e-6, time.perf_counter() - self._lost_start)
        step = build_signal_loss_step(self._frame_idx, self._last_valid_frame, g3_status, elapsed_lost, len(self._unique_ids), self._total_reid, self.record_path, self._writer is not None)
        return True, None, step

    def _next_frame_clock(self, explicit_dt: Optional[float] = None, explicit_ts: Optional[float] = None) -> Tuple[float, float]:
        if self.receiver is None:
            frame_ts, step_dt = resolve_push_step_clock(self._prev_frame_ts, self.config.default_fps, explicit_dt, explicit_ts)
        else:
            frame_ts, step_dt, reset_gmc = resolve_pull_step_clock(self.receiver, self._prev_frame_ts, self._lost_start, explicit_dt, explicit_ts)
            if reset_gmc and self.motion_est is not None:
                self.motion_est.reset()
            self._lost_start = None
        self._prev_frame_ts = frame_ts
        self._frame_idx += 1
        return frame_ts, step_dt

    # =========================================================================
    # === TẦNG 2: ƯỚC LƯỢNG CHUYỂN ĐỘNG NỀN (GLOBAL MOTION COMPENSATION) ===
    # =========================================================================

    def _layer2_submit_gmc(self, frame: np.ndarray) -> Tuple[Optional[Future], List[Tuple[float, float, float, float]]]:
        assert self.motion_est is not None
        motion_est, fg_snap = self.motion_est, list(self._prev_fg_boxes)

        def _gme_task(fr_in: np.ndarray, fg_in: List[Tuple[float, float, float, float]]):
            tg0 = time.perf_counter()
            dx_g, dy_g, resp_g = motion_est.estimate(fr_in, fg_boxes=fg_in)
            return dx_g, dy_g, resp_g, (time.perf_counter() - tg0) * 1000.0, motion_est.last_affine_full

        return (self._gme_executor.submit(_gme_task, frame, fg_snap) if self._gme_executor is not None else None), fg_snap

    # =========================================================================
    # === TẦNG 3: PHÁT HIỆN & TÁCH MẶT NẠ (YOLO26 NATIVE NMS-FREE) ===
    # === TẦNG 4: BÁM VẾT, RE-ID MINI-ATTENTION & COLD ARCHIVE ===
    # =========================================================================

    def _layer3_4_detect_track_reid(
        self, frame: np.ndarray, step_dt: float, gmc_job: Tuple[Optional[Future], List[Tuple[float, float, float, float]]],
    ) -> Tuple[Any, List[Dict[str, Any]], Dict[int, Any], List[int], List[int], Dict[str, float], Tuple[float, float, float, float]]:
        assert self.tracker is not None and self.motion_est is not None
        fut, fg_snap = gmc_job
        t_trk0 = time.perf_counter()
        res = self.tracker.track(frame, frame_idx=self._frame_idx, dt=step_dt, gmc_future=fut)
        track_total_ms = (time.perf_counter() - t_trk0) * 1000.0
        if fut is not None:
            cam_dx, cam_dy, cam_resp, gme_ms, _ = fut.result()
        else:
            tg0 = time.perf_counter()
            cam_dx, cam_dy, cam_resp = self.motion_est.estimate(frame, fg_boxes=fg_snap)
            gme_ms = (time.perf_counter() - tg0) * 1000.0
        speed = getattr(res, "speed", {}) or {}
        inf_ms, post_ms, pre_ms = float(speed.get("inference", 0.0)), float(speed.get("postprocess", 0.0)), float(speed.get("preprocess", 0.0))
        reacq_ids = [int(item["track_id"]) for item in (getattr(res, "reacquired_this_frame", None) or [])]
        self._total_reid += len(reacq_ids)
        retired_ids = [int(old_id) for old_id, _ in (getattr(res, "promoted_track_ids", None) or [])]
        raw_dets, mask_by_tid = extract_raw_detections_from_result(res)
        mb = self.tracker.memory_bank
        t34 = {"inf_ms": inf_ms, "post_ms": post_ms, "track_ms": max(0.0, track_total_ms - inf_ms - post_ms - pre_ms), "reid_ms": float(getattr(mb, "last_reid_ms", 0.0)) if mb is not None else 0.0}
        return res, raw_dets, mask_by_tid, reacq_ids, retired_ids, t34, (cam_dx, cam_dy, cam_resp, gme_ms)

    # =========================================================================
    # === TẦNG 5: ỔN ĐỊNH HỘP & KHỬ LỒNG (BBOX STABILIZER) ===
    # =========================================================================

    def _layer5_stabilize_boxes(
        self, frame: np.ndarray, raw_detections: List[Dict[str, Any]], mask_by_tid: Dict[int, Any],
        step_dt: float, cam_dx: float, cam_dy: float, locked_id: Optional[int], retired_ids: List[int],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[int], List[int], Optional[Tuple[int, int, int, int]], float]:
        if self.stabilizer is not None:
            t_stb0 = time.perf_counter()
            stabilized = self.stabilizer.update(frame_idx=self._frame_idx, detections=raw_detections, dt=step_dt, frame_shape=frame.shape[:2], is_keyframe=True, camera_shift=(cam_dx, cam_dy), locked_id=locked_id, retired_ids=retired_ids)
            stab_ms = (time.perf_counter() - t_stb0) * 1000.0
        else:
            stabilized, stab_ms = [dict(d) for d in raw_detections], 0.0
        dets_meta, active_ids, fg_boxes, _disp_bbox, observed_ids, observed_locked_bbox = collect_stabilized_meta(stabilized, mask_by_tid, locked_id, self._unique_ids)
        self._prev_fg_boxes = fg_boxes
        return stabilized, dets_meta, active_ids, observed_ids, observed_locked_bbox, stab_ms

    # =========================================================================
    # === TẦNG 6: KHÓA MỤC TIÊU & ĐIỀU KHIỂN C2 FSM ===
    # =========================================================================

    def _layer6_update_c2_and_lock(
        self, link: Optional[BaseDroneLink], observed_ids: List[int], locked_id: Optional[int],
        observed_locked_bbox: Optional[Tuple[int, int, int, int]], frame_hw: Tuple[int, int], step_dt: float,
    ) -> Tuple[str, Optional[int], Optional[Dict[str, float]]]:
        return compute_c2_step_state(link, self._frame_idx, observed_ids, locked_id, observed_locked_bbox, frame_hw, step_dt=step_dt, standalone_fsm=self._standalone_fsm)

    # =========================================================================
    # === TẦNG 7: HIỂN THỊ, GHI HÌNH & XUẤT LUỒNG ===
    # =========================================================================

    def _ensure_recorder(self, frame: np.ndarray) -> None:
        if self.config.record and self._writer is None and self.record_path is not None:
            is_live = bool(self.receiver.is_live) if self.receiver is not None else False
            cap_fps = 30.0 if is_live else 60.0
            raw_fps = self.receiver.fps if self.receiver is not None else self.config.default_fps
            self._writer = AsyncVideoRecorder(self.record_path, fps=min(raw_fps or cap_fps, cap_fps), width=frame.shape[1], height=frame.shape[0], crf=18, use_wall_clock=is_live)

    def _layer7_render_record_publish(self, step: TrackingStepResult) -> float:
        assert step.frame is not None
        out_img = self._frame_renderer(step.frame, step) if self._frame_renderer is not None else step.frame
        out_img.flags.writeable = False
        step.rendered_frame = self._last_valid_frame = out_img
        if self._writer is not None:
            self._writer.write(out_img, timestamp_sec=step.timestamp)
        return float(self._frame_publisher(out_img, step)) if self._frame_publisher is not None else 0.0

    # =========================================================================
    # === TẦNG 8: GIÁM SÁT TÀI NGUYÊN & QUẢN LÝ TIẾN TRÌNH BIÊN (PI 5 EDGE) ===
    # =========================================================================

    def _layer8_profile_and_telemetry(
        self, step: TrackingStepResult, res: Any, t_ai0: float, encode_ms: float,
        cam_dx: float, cam_dy: float, cam_resp: float, stop_event: Optional[threading.Event],
    ) -> None:
        assert step.frame is not None and self.tracker is not None
        ai_work_ms = (time.perf_counter() - t_ai0) * 1000.0
        self._ai_ms_ema = ai_work_ms if self._ai_ms_ema == 0.0 else (0.85 * self._ai_ms_ema + 0.15 * ai_work_ms)
        step.ai_fps = 1000.0 / max(0.5, self._ai_ms_ema)
        raw_src_fps = float(getattr(self.receiver, "measured_fps", 0.0) or 0.0) if self.receiver is not None else 0.0
        step.source_fps = raw_src_fps if raw_src_fps >= 1.0 else self._fps_ema
        step.timings["encode_ms"], step.timings["ai_work_ms"] = encode_ms, ai_work_ms
        edge_snap = self.resource_monitor.record_step(step.timings, memory_bank=self.tracker.memory_bank)
        step.edge_resources = edge_snap
        with self._lock:
            self._last_detections, self._frame_size, sink = step.detections_meta, (step.frame.shape[1], step.frame.shape[0]), self._telemetry_sink
        if sink is not None and (stop_event is None or not stop_event.is_set()):
            q_sz = self._writer.queue_size() if self._writer is not None else 0
            record_step_telemetry(sink, step, res, self.tracker.memory_bank, self._source_type_tag or self.config.source_type, cam_dx, cam_dy, cam_resp, self._proto_cache, q_sz, edge_resources=edge_snap)

    # =========================================================================
    # === ĐIỀU PHỐI TUẦN TỰ 8 TẦNG (ORCHESTRATOR & PUBLIC ITERATION API) ===
    # =========================================================================

    def _step_valid_frame(
        self, frame: np.ndarray, stop_event: Optional[threading.Event],
        explicit_dt: Optional[float] = None, explicit_ts: Optional[float] = None,
    ) -> TrackingStepResult:
        """Điều phối tuần tự 8 tầng xử lý cho 1 khung hình hợp lệ (Tầng 1 -> Tầng 8)."""
        assert self.detector is not None and self.tracker is not None
        t_ai0 = time.perf_counter()
        frame_ts, step_dt = self._next_frame_clock(explicit_dt=explicit_dt, explicit_ts=explicit_ts)
        self._ensure_recorder(frame)
        res, raw_dets, mask_by_tid, reacq_ids, retired_ids, t34, gmc = self._layer3_4_detect_track_reid(frame, step_dt, self._layer2_submit_gmc(frame))
        cam_dx, cam_dy, cam_resp, gme_ms = gmc
        with self._lock:
            link = self._drone_link
            locked_id = link.locked_target_id if (link is not None and link.connected) else self._standalone_locked_id
        stabilized, dets_meta, active_ids, observed_ids, observed_locked_bbox, stab_ms = self._layer5_stabilize_boxes(frame, raw_dets, mask_by_tid, step_dt, cam_dx, cam_dy, locked_id, retired_ids)
        fsm_state, locked_id, center_offset = self._layer6_update_c2_and_lock(link, observed_ids, locked_id, observed_locked_bbox, frame.shape[:2], step_dt)
        self._dt_ema = step_dt if self._dt_ema == 0.0 else (0.85 * self._dt_ema + 0.15 * step_dt)
        self._fps_ema = 1.0 / max(1e-4, self._dt_ema)
        step = TrackingStepResult(
            frame_idx=self._frame_idx, timestamp=frame_ts, step_dt=step_dt, state="live", frame=frame, raw_detections=raw_dets,
            stabilized=stabilized, detections_meta=dets_meta, mask_by_tid=mask_by_tid, active_ids=active_ids, observed_ids=observed_ids, reacquired_ids=reacq_ids,
            unique_total=len(self._unique_ids), reid_total=self._total_reid, locked_id=locked_id, fsm_state=fsm_state,
            center_offset=center_offset, fps=self._fps_ema, model_name=self.detector.model_name, backend_label=self.detector.backend_label,
            tracker_type=self.tracker.tracker_type, timings={**t34, "gme_ms": gme_ms, "stab_ms": stab_ms, "encode_ms": 0.0, "ai_work_ms": 0.0},
            record_path=self.record_path, recording=self._writer is not None,
        )
        self._layer8_profile_and_telemetry(step, res, t_ai0, self._layer7_render_record_publish(step), cam_dx, cam_dy, cam_resp, stop_event)
        return step

    def process_frame(
        self, frame_bgr: np.ndarray, *, dt: Optional[float] = None,
        frame_ts: Optional[float] = None, stop_event: Optional[threading.Event] = None,
    ) -> TrackingStepResult:
        """Xử lý trực tiếp 1 khung hình BGR theo đúng đường 8 tầng (Push-Frame API)."""
        frame = validate_bgr_frame(frame_bgr)
        if not self._opened:
            self.open_headless()
        return self._step_valid_frame(frame, stop_event, explicit_dt=dt, explicit_ts=frame_ts)

    def step_frame(self, stop_event: Optional[threading.Event] = None) -> Optional[TrackingStepResult]:
        """Thực thi đúng 1 bước vòng lặp 8 tầng (trả `None` khi hết nguồn hoặc đạt `max_frames`)."""
        if not self._opened and not self.open():
            raise RuntimeError(self.open_error_message or "TrackingWorkflow.open() thất bại.")
        if self.config.max_frames is not None and self._frame_idx >= self.config.max_frames:
            return None
        keep_running, frame, hold_step = self._layer1_acquire_frame()
        return None if not keep_running else (hold_step if hold_step is not None else (self._step_valid_frame(frame, stop_event) if frame is not None else None))

    def iter_steps(self, stop_event: Optional[threading.Event] = None) -> Iterator[TrackingStepResult]:
        if not self._opened and not self.open():
            raise RuntimeError(self.open_error_message or "TrackingWorkflow.open() thất bại.")
        if self.receiver is None:
            raise RuntimeError("TrackingWorkflow đang chạy chế độ push-frame headless; hãy gọi process_frame(frame_bgr).")
        wait_fn = stop_event.wait if stop_event is not None else time.sleep
        while stop_event is None or not stop_event.is_set():
            t0 = time.perf_counter()
            step = self.step_frame(stop_event=stop_event)
            if step is None:
                break
            yield step
            if step.hold_elapsed_sec > 0.0:
                wait_fn(0.06)
            elif self.config.pace_file_fps and not self.receiver.is_live:
                remain = (1.0 / min(self.receiver.fps or 60.0, 60.0)) - (time.perf_counter() - t0)
                if remain > 0:
                    wait_fn(min(remain, 0.02))

    def run(self, on_step: Optional[Callable[[TrackingStepResult], Optional[bool]]] = None, stop_event: Optional[threading.Event] = None) -> Dict[str, Any]:
        last_step, t_start, opened_here = None, time.perf_counter(), not self._opened
        if opened_here and not self.open():
            raise RuntimeError(self.open_error_message or "TrackingWorkflow.open() thất bại.")
        try:
            for step in self.iter_steps(stop_event=stop_event):
                last_step = step
                if on_step is not None and on_step(step) is False:
                    break
        finally:
            if opened_here:
                self.close()
        elapsed_s = max(1e-6, time.perf_counter() - t_start)
        return {
            "frames": self._frame_idx, "elapsed_sec": round(elapsed_s, 3), "throughput_fps": round(self._frame_idx / elapsed_s, 2),
            "unique_total": len(self._unique_ids), "unique_ids": sorted(self._unique_ids), "reid_total": self._total_reid,
            "record_path": self.record_path, "last_step": last_step,
        }


__all__ = ["WorkflowConfig", "TrackingStepResult", "TrackingWorkflow", "list_sample_videos"]
