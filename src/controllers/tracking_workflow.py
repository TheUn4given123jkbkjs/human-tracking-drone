"""
Tầng Controller — Luồng Nghiệp Vụ Bám Vết Độc Lập Không Cần Web (`TrackingWorkflow`).

Tuyệt đối KHÔNG phụ thuộc `http.server`, `webbrowser`, `matplotlib` hay `src.views.*`, cho phép
tái sử dụng trực tiếp như một thư viện Python / dịch vụ nhúng / batch benchmark độc lập.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

import cv2
import numpy as np

from src.config import DEFAULT_OUTPUT_DIR, DEFAULT_REID_ARCH, PROJECT_ROOT
from src.controllers.workflow_types import (
    TrackingStepResult,
    WorkflowConfig,
    compute_c2_step_state,
    extract_raw_detections_from_result,
    find_target_in_detections,
    list_sample_videos,
    record_step_telemetry,
)
from src.models.c2 import BaseDroneLink
from src.models.detector import UAVDetector
from src.models.stabilizer import BBoxStabilizer, GlobalMotionEstimator
from src.models.stream import AsyncVideoRecorder, BaseStreamReceiver, StreamReceiverFactory
from src.models.tracker import UAVTracker

os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "Ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


class TrackingWorkflow:
    """Luồng nghiệp vụ bám vết độc lập (Headless Business Workflow Controller)."""

    def __init__(
        self,
        config: Optional[WorkflowConfig] = None,
        frame_renderer: Optional[Callable[[np.ndarray, TrackingStepResult], np.ndarray]] = None,
        frame_publisher: Optional[Callable[[np.ndarray, TrackingStepResult], float]] = None,
        on_loop_reset: Optional[Callable[[], None]] = None,
    ):
        self.config = config or WorkflowConfig()
        self._frame_renderer = frame_renderer
        self._frame_publisher = frame_publisher
        self._on_loop_reset = on_loop_reset

        self._lock = threading.Lock()
        self.receiver: Optional[BaseStreamReceiver] = None
        self.detector: Optional[UAVDetector] = None
        self.tracker: Optional[UAVTracker] = None
        self.motion_est: Optional[GlobalMotionEstimator] = None
        self.stabilizer: Optional[BBoxStabilizer] = None
        self._gme_executor: Optional[ThreadPoolExecutor] = None
        self._writer: Optional[AsyncVideoRecorder] = None

        self._drone_link: Optional[BaseDroneLink] = None
        self._telemetry_sink: Any = None
        self._standalone_locked_id: Optional[int] = None

        self._last_detections: List[Dict[str, Any]] = []
        self._frame_size: Tuple[int, int] = (0, 0)
        self.open_error_state: str = ""
        self.open_error_message: str = ""
        self.record_path: Optional[str] = None
        self.session_tag: str = ""

        self._last_valid_frame: Optional[np.ndarray] = None
        self._prev_fg_boxes: List[Tuple[float, float, float, float]] = []
        self._lost_start: Optional[float] = None
        self._prev_frame_ts: Optional[float] = None
        self._frame_idx: int = 0
        self._unique_ids: Set[int] = set()
        self._total_reid: int = 0
        self._dt_ema: float = 0.0
        self._fps_ema: float = 0.0
        self._ai_ms_ema: float = 0.0
        self._proto_cache: Dict[str, Any] = {"snap": None, "total": 0}
        self._opened: bool = False

    def __enter__(self) -> "TrackingWorkflow":
        if not self.open():
            raise RuntimeError(self.open_error_message or f"Không mở được nguồn: {self.config.source}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _normalize_source(self) -> Tuple[str, str]:
        st = str(self.config.source_type or "file").strip().lower()
        src = str(self.config.source or "").strip()
        if st == "g3":
            src = "g3"
        elif st == "camera" and not src:
            src = "0"
        elif st == "file":
            if not src:
                vids = list_sample_videos()
                src = vids[0] if vids else "data/gettyimages-2281108543-640_adpp.mp4"
            if not Path(src).is_absolute():
                src = str((PROJECT_ROOT / src).resolve())
        self.config.source_type, self.config.source = st, src
        return st, src

    def open(self) -> bool:
        try:
            cv2.setNumThreads(2)
        except Exception:
            pass
        st, src = self._normalize_source()
        self.receiver = StreamReceiverFactory.create(src, stream_type=st)
        if not self.receiver.open():
            err_st = getattr(self.receiver, "status", "error")
            self.open_error_state = err_st if err_st in ("missing", "minimized", "dependencies", "closed") else "error"
            self.open_error_message = (
                f"Nguồn {st}: {err_st}" if self.open_error_state != "error" else f"Không mở được nguồn {st}: {src}"
            )
            return False

        self.detector = UAVDetector(model_path=self.config.model, use_fp16=self.config.use_fp16)
        self.tracker = UAVTracker(
            detector=self.detector, tracker_type=self.config.tracker, use_memory=bool(self.config.use_memory),
            reid_backend=str(self.config.reid_backend or "hybrid"), reid_arch=self.config.reid_arch or DEFAULT_REID_ARCH,
        )
        self.motion_est = GlobalMotionEstimator()
        self.stabilizer = BBoxStabilizer(
            fps=self.receiver.fps or 30.0, min_cutoff=1.2, beta=0.012,
            max_hold_sec=0.25, occluded_hold_sec=0.45, locked_hold_sec=0.50, hold_drift_frames=2,
        )
        self._gme_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="GMEWorker")
        self.session_tag = f"{self.detector.model_name}_{st}_{time.strftime('%Y%m%d_%H%M%S')}"
        if self.config.record:
            rp = Path(self.config.record_path) if self.config.record_path else (PROJECT_ROOT / DEFAULT_OUTPUT_DIR / f"gcs_{self.session_tag}.mp4")
            rp.parent.mkdir(parents=True, exist_ok=True)
            self.record_path = str(rp)

        with self._lock:
            if self._drone_link is not None:
                self._drone_link.attach_memory_bank(self.tracker.memory_bank)
            sink = self._telemetry_sink
        if sink is not None:
            sink.start_session(self.session_tag, model=self.detector.model_name, source_type=st, record_path=self.record_path)
        self._opened = True
        return True

    def close(self, notify_telemetry: bool = True) -> None:
        had_writer = self._writer is not None
        for obj, method in ((self.receiver, "release"), (self._gme_executor, "shutdown"), (self._writer, "release")):
            if obj is not None:
                try:
                    getattr(obj, method)(wait=True) if method == "shutdown" else getattr(obj, method)()
                except Exception:
                    pass
        self.receiver = self._gme_executor = self._writer = None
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

    @property
    def last_detections(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._last_detections)

    @property
    def frame_size(self) -> Tuple[int, int]:
        with self._lock:
            return self._frame_size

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
        ok = mb.lock_target(tid) if mb is not None else True
        if ok:
            with self._lock:
                self._standalone_locked_id = tid
        return {"ok": bool(ok), "locked_target_id": tid if ok else None}

    lock_target = lock_target_by_id

    def lock_target_by_norm_point(self, norm_x: float, norm_y: float) -> Dict[str, Any]:
        tid = self.find_target_at_norm_point(norm_x, norm_y)
        if tid is None:
            return {"ok": False, "status": "NO_TARGET_AT_POINT", "message": "Không có đối tượng nào tại vị trí vừa chọn."}
        return self.lock_target_by_id(tid)

    def unlock_target(self, reason: str = "USER_UNLOCK") -> Dict[str, Any]:
        with self._lock:
            self._standalone_locked_id = None
            link = self._drone_link
        if link is not None and link.connected:
            ack = link.send_unlock_target(reason=reason)
            return {"ok": ack.status == "ACK_OK", "ack": ack.to_dict(), "drone": link.get_status()}
        if self.tracker is not None and self.tracker.memory_bank is not None:
            self.tracker.memory_bank.unlock_target()
        return {"ok": True, "locked_target_id": None}

    def _handle_missing_frame(self) -> Tuple[bool, Optional[np.ndarray], Optional[TrackingStepResult]]:
        assert self.receiver is not None
        if not self.receiver.is_live:
            if self.config.loop_file and hasattr(self.receiver, "cap") and self.receiver.cap is not None:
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
        if self._lost_start is None:
            self._lost_start = time.perf_counter()
        elapsed_lost = time.perf_counter() - self._lost_start
        base_img = self._last_valid_frame
        if base_img is not None:
            if elapsed_lost < 1.5 and g3_status not in ("minimized", "closed", "missing"):
                pub_state, reason = "live", ""
            elif g3_status == "minimized":
                pub_state, reason = "minimized", "G3 MINIMIZED"
            elif g3_status in ("closed", "missing"):
                pub_state, reason = "hold", "G3 RECONNECTING..."
            else:
                pub_state, reason = "hold", "SIGNAL HOLD - RECONNECTING"
        else:
            pub_state = g3_status if g3_status in ("minimized", "missing", "closed") else "waiting"
            reason = "WAITING_SIGNAL"

        return True, None, TrackingStepResult(
            frame_idx=self._frame_idx, timestamp=time.perf_counter(), step_dt=0.06, state=pub_state,
            frame=base_img, rendered_frame=base_img, unique_total=len(self._unique_ids), reid_total=self._total_reid,
            hold_elapsed_sec=elapsed_lost, hold_reason=reason, receiver_status=g3_status,
            record_path=self.record_path, recording=self._writer is not None,
        )

    def _ensure_recorder(self, frame: np.ndarray) -> None:
        assert self.receiver is not None
        if self.config.record and self._writer is None and self.record_path is not None:
            cap_fps = 30.0 if self.receiver.is_live else 60.0
            self._writer = AsyncVideoRecorder(
                self.record_path, fps=min(self.receiver.fps or cap_fps, cap_fps),
                width=frame.shape[1], height=frame.shape[0], crf=18, use_wall_clock=bool(self.receiver.is_live),
            )

    def _run_parallel_ai_and_gme(self, frame: np.ndarray, step_dt: float) -> Tuple[Any, float, float, float, float, float]:
        assert self.tracker is not None and self.motion_est is not None
        motion_est = self.motion_est

        def _gme_task(fr_in: np.ndarray, fg_in: List[Tuple[float, float, float, float]]):
            tg0 = time.perf_counter()
            dx_g, dy_g, resp_g = motion_est.estimate(fr_in, fg_boxes=fg_in)
            return dx_g, dy_g, resp_g, (time.perf_counter() - tg0) * 1000.0, motion_est.last_affine_full

        fg_snap = list(self._prev_fg_boxes)
        fut = self._gme_executor.submit(_gme_task, frame, fg_snap) if self._gme_executor is not None else None
        t_trk0 = time.perf_counter()
        res = self.tracker.track(frame, frame_idx=self._frame_idx, dt=step_dt, gmc_future=fut)
        track_ms = (time.perf_counter() - t_trk0) * 1000.0
        cam_dx, cam_dy, cam_resp, gme_ms, _ = fut.result() if fut is not None else _gme_task(frame, fg_snap)
        return res, track_ms, cam_dx, cam_dy, cam_resp, gme_ms

    def _next_frame_clock(self) -> Tuple[float, float]:
        assert self.receiver is not None
        if self._lost_start is not None and (time.perf_counter() - self._lost_start) > 0.5:
            self._prev_frame_ts = None
            if self.motion_est is not None:
                self.motion_est.reset()
        self._lost_start = None
        frame_ts = time.perf_counter()
        step_dt = (
            max(1.0 / 120.0, min(0.25, frame_ts - self._prev_frame_ts))
            if (self.receiver.is_live and self._prev_frame_ts is not None)
            else (1.0 / max(1.0, self.receiver.fps or 30.0))
        )
        self._prev_frame_ts = frame_ts
        self._frame_idx += 1
        return frame_ts, step_dt

    def _step_valid_frame(self, frame: np.ndarray, stop_event: Optional[threading.Event]) -> TrackingStepResult:
        assert self.receiver is not None and self.detector is not None
        assert self.tracker is not None and self.stabilizer is not None
        self._ensure_recorder(frame)
        frame_ts, step_dt = self._next_frame_clock()

        t_ai0 = time.perf_counter()
        res, track_total_ms, cam_dx, cam_dy, cam_resp, gme_ms = self._run_parallel_ai_and_gme(frame, step_dt)
        speed = getattr(res, "speed", {}) or {}
        inf_ms, post_ms, pre_ms = float(speed.get("inference", 0.0)), float(speed.get("postprocess", 0.0)), float(speed.get("preprocess", 0.0))
        reacq_ids = [int(item["track_id"]) for item in (getattr(res, "reacquired_this_frame", None) or [])]
        self._total_reid += len(reacq_ids)
        raw_detections, mask_by_tid = extract_raw_detections_from_result(res)

        with self._lock:
            link = self._drone_link
            locked_id = link.locked_target_id if (link is not None and link.connected) else self._standalone_locked_id

        retired_ids = [int(old_id) for old_id, _ in (getattr(res, "promoted_track_ids", None) or [])]
        t_stb0 = time.perf_counter()
        stabilized = self.stabilizer.update(
            frame_idx=self._frame_idx, detections=raw_detections, dt=step_dt, frame_shape=frame.shape[:2],
            is_keyframe=True, camera_shift=(cam_dx, cam_dy), locked_id=locked_id, retired_ids=retired_ids,
        )
        stab_ms = (time.perf_counter() - t_stb0) * 1000.0
        detections_meta, active_ids, locked_bbox = self._collect_stabilized_meta(stabilized, mask_by_tid, locked_id)
        fsm_state, locked_id, center_offset = compute_c2_step_state(
            link, self._frame_idx, active_ids, locked_id, locked_bbox, frame.shape[:2]
        )

        self._dt_ema = step_dt if self._dt_ema == 0.0 else (0.85 * self._dt_ema + 0.15 * step_dt)
        self._fps_ema = 1.0 / max(1e-4, self._dt_ema)
        mb = self.tracker.memory_bank
        timings = {
            "inf_ms": inf_ms, "post_ms": post_ms, "track_ms": max(0.0, track_total_ms - inf_ms - post_ms - pre_ms),
            "reid_ms": float(getattr(mb, "last_reid_ms", 0.0)) if mb is not None else 0.0,
            "gme_ms": gme_ms, "stab_ms": stab_ms, "encode_ms": 0.0, "ai_work_ms": 0.0,
        }
        step = TrackingStepResult(
            frame_idx=self._frame_idx, timestamp=frame_ts, step_dt=step_dt, state="live", frame=frame,
            raw_detections=raw_detections, stabilized=stabilized, detections_meta=detections_meta,
            mask_by_tid=mask_by_tid, active_ids=active_ids, reacquired_ids=reacq_ids,
            unique_total=len(self._unique_ids), reid_total=self._total_reid, locked_id=locked_id,
            fsm_state=fsm_state, center_offset=center_offset, fps=self._fps_ema,
            model_name=self.detector.model_name, backend_label=self.detector.backend_label,
            tracker_type=self.tracker.tracker_type, timings=timings,
            record_path=self.record_path, recording=self._writer is not None,
        )
        self._finalize_output_and_metrics(step, res, t_ai0, cam_dx, cam_dy, cam_resp, stop_event)
        return step

    def _collect_stabilized_meta(
        self, stabilized: List[Dict[str, Any]], mask_by_tid: Dict[int, Any], locked_id: Optional[int]
    ) -> Tuple[List[Dict[str, Any]], List[int], Optional[Tuple[int, int, int, int]]]:
        detections_meta: List[Dict[str, Any]] = []
        active_ids: List[int] = []
        fg_boxes: List[Tuple[float, float, float, float]] = []
        locked_bbox: Optional[Tuple[int, int, int, int]] = None
        for sd in stabilized:
            tid = int(sd["track_id"])
            if locked_id is not None and tid == locked_id and tid in mask_by_tid:
                sd["mask"] = mask_by_tid[tid]
            b = tuple(int(round(v)) for v in sd["bbox"])
            detections_meta.append({"track_id": tid, "bbox": b, "conf": float(sd["conf"])})
            if not sd.get("is_forward_fill", False):
                fg_boxes.append(tuple(float(v) for v in sd["bbox"]))
            active_ids.append(tid)
            if tid > 0:
                self._unique_ids.add(tid)
            if locked_id is not None and tid == locked_id:
                locked_bbox = b  # type: ignore[assignment]
        self._prev_fg_boxes = fg_boxes
        return detections_meta, active_ids, locked_bbox

    def _finalize_output_and_metrics(
        self, step: TrackingStepResult, res: Any, t_ai0: float,
        cam_dx: float, cam_dy: float, cam_resp: float, stop_event: Optional[threading.Event],
    ) -> None:
        assert step.frame is not None and self.receiver is not None and self.tracker is not None
        out_img = self._frame_renderer(step.frame, step) if self._frame_renderer is not None else step.frame
        out_img.flags.writeable = False
        step.rendered_frame = out_img
        self._last_valid_frame = out_img
        if self._writer is not None:
            self._writer.write(out_img, timestamp_sec=step.timestamp)
        encode_ms = float(self._frame_publisher(out_img, step)) if self._frame_publisher is not None else 0.0

        ai_work_ms = (time.perf_counter() - t_ai0) * 1000.0
        self._ai_ms_ema = ai_work_ms if self._ai_ms_ema == 0.0 else (0.85 * self._ai_ms_ema + 0.15 * ai_work_ms)
        step.ai_fps = 1000.0 / max(0.5, self._ai_ms_ema)
        raw_src_fps = float(getattr(self.receiver, "measured_fps", 0.0) or 0.0)
        step.source_fps = raw_src_fps if raw_src_fps >= 1.0 else self._fps_ema
        step.timings["encode_ms"] = encode_ms
        step.timings["ai_work_ms"] = ai_work_ms

        with self._lock:
            self._last_detections = step.detections_meta
            self._frame_size = (step.frame.shape[1], step.frame.shape[0])
            sink = self._telemetry_sink
        if sink is not None and (stop_event is None or not stop_event.is_set()):
            q_sz = self._writer.queue_size() if self._writer is not None else 0
            record_step_telemetry(
                sink, step, res, self.tracker.memory_bank, self.config.source_type,
                cam_dx, cam_dy, cam_resp, self._proto_cache, q_sz,
            )

    def iter_steps(self, stop_event: Optional[threading.Event] = None) -> Iterator[TrackingStepResult]:
        if not self._opened and not self.open():
            raise RuntimeError(self.open_error_message or "TrackingWorkflow.open() thất bại.")
        assert self.receiver is not None
        wait_fn = stop_event.wait if stop_event is not None else time.sleep

        while stop_event is None or not stop_event.is_set():
            if self.config.max_frames is not None and self._frame_idx >= self.config.max_frames:
                break
            t0 = time.perf_counter()
            ok, frame = self.receiver.read()
            if not ok or frame is None:
                keep_running, rewound_frame, hold_step = self._handle_missing_frame()
                if not keep_running:
                    break
                if hold_step is not None:
                    yield hold_step
                    wait_fn(0.06)
                    continue
                frame = rewound_frame
                if frame is None:
                    break

            yield self._step_valid_frame(frame, stop_event)
            if self.config.pace_file_fps and not self.receiver.is_live:
                remain = (1.0 / min(self.receiver.fps or 60.0, 60.0)) - (time.perf_counter() - t0)
                if remain > 0:
                    wait_fn(min(remain, 0.02))

    def run(
        self,
        on_step: Optional[Callable[[TrackingStepResult], Optional[bool]]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        last_step: Optional[TrackingStepResult] = None
        t_start = time.perf_counter()
        opened_here = not self._opened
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
            "frames": self._frame_idx, "elapsed_sec": round(elapsed_s, 3),
            "throughput_fps": round(self._frame_idx / elapsed_s, 2),
            "unique_total": len(self._unique_ids), "unique_ids": sorted(self._unique_ids),
            "reid_total": self._total_reid, "record_path": self.record_path, "last_step": last_step,
        }


__all__ = ["WorkflowConfig", "TrackingStepResult", "TrackingWorkflow", "list_sample_videos"]
