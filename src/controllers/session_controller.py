"""
Tầng Controller — Điều phối Phiên Đa Luồng & Kênh C2 (`GCSSessionController`).

Quản lý vòng đời luồng camera/video nền, Frame Hold, C2 2 chiều (Mock / UDP) và Click-to-Lock
bằng cách điều khiển trực tiếp `TrackingWorkflow`.
Tuyệt đối KHÔNG phụ thuộc `http.server`, `webbrowser`, `matplotlib` hay `src.views.*` —
nhận các bộ vẽ/nén khung hình tùy chọn từ tầng View qua Dependency Injection.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.config import DEFAULT_MODEL, DEFAULT_REID_ARCH, DEFAULT_TRACKER
from src.controllers.tracking_workflow import (
    TrackingStepResult,
    TrackingWorkflow,
    WorkflowConfig,
    list_sample_videos,
)
from src.models.c2 import BaseDroneLink, DroneFlightState, DroneLinkFactory
from src.models.tracker import UAVTracker


class GCSSessionController:
    """Bộ điều phối phiên bám vết đa luồng & kênh C2 độc lập giao diện."""

    def __init__(
        self,
        frame_renderer_factory: Optional[Callable[[], Any]] = None,
        hold_renderer_factory: Optional[Callable[[], Any]] = None,
        jpeg_encoder_factory: Optional[Callable[[Callable[[str, bytes, Dict[str, Any]], None]], Any]] = None,
    ):
        self._frame_renderer_factory = frame_renderer_factory
        self._hold_renderer_factory = hold_renderer_factory
        self._jpeg_encoder_factory = jpeg_encoder_factory

        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._drone_lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._stop_event = threading.Event()
        self._run_gen: int = 0
        self._thread: Optional[threading.Thread] = None
        self._active_stream_clients: int = 0

        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0
        self._last_detections: List[Dict[str, Any]] = []
        self._frame_size: Tuple[int, int] = (0, 0)

        self._workflow: Optional[TrackingWorkflow] = None
        self._tracker: Optional[UAVTracker] = None
        self._drone_link: Optional[BaseDroneLink] = None
        self._telemetry_sink: Any = None

        self._config: Dict[str, Any] = {
            "source_type": "g3",
            "source": "g3",
            "model": DEFAULT_MODEL,
            "tracker": DEFAULT_TRACKER,
            "use_memory": True,
            "reid_arch": DEFAULT_REID_ARCH,
            "record": False,
        }
        self._status: Dict[str, Any] = {
            "state": "idle",
            "people": 0,
            "fps": 0.0,
            "inf_ms": 0.0,
            "post_ms": 0.0,
            "reid_count": 0,
            "model": DEFAULT_MODEL,
            "backend": "",
            "source_type": "g3",
            "source": "g3",
            "frame_w": 0,
            "frame_h": 0,
            "locked_id": None,
            "fsm_state": DroneFlightState.SEARCH_ALL_IDS.value,
            "center_offset": None,
            "recording": False,
            "record_path": None,
            "message": "",
        }

    def attach_telemetry_sink(self, sink: Any) -> None:
        with self._lock:
            self._telemetry_sink = sink
            wf = self._workflow
        if wf is not None:
            wf.attach_telemetry_sink(sink)

    def start_camera(self, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._lifecycle_lock:
            self._stop_camera_locked()
            with self._lock:
                merged = dict(self._config)
                if cfg:
                    for k in ("source_type", "source", "model", "tracker", "use_memory", "reid_arch", "record"):
                        if k in cfg and cfg[k] is not None:
                            merged[k] = cfg[k]
                st = str(merged.get("source_type", "g3")).strip().lower()
                src = str(merged.get("source", "")).strip()
                if st == "g3":
                    src = "g3"
                elif st == "camera" and not src:
                    src = "0"
                elif st == "file" and not src:
                    vids = list_sample_videos()
                    src = vids[0] if vids else "data/gettyimages-2281108543-640_adpp.mp4"
                merged["source_type"] = st
                merged["source"] = src
                self._config = merged

                run_stop = threading.Event()
                self._stop_event = run_stop
                self._run_gen += 1
                run_gen = self._run_gen
                self._latest_jpeg = None
                self._last_detections = []
                self._status.update({
                    "state": "starting", "people": 0, "fps": 0.0, "inf_ms": 0.0, "post_ms": 0.0,
                    "reid_count": 0, "model": merged["model"], "source_type": st, "source": src,
                    "recording": bool(merged.get("record", False)), "record_path": None, "message": "",
                })
                self._thread = threading.Thread(
                    target=self._run_loop, args=(dict(merged), run_stop, run_gen), daemon=True
                )
                self._thread.start()
                return dict(self._status)

    def stop_camera(self) -> None:
        with self._lifecycle_lock:
            self._stop_camera_locked()

    def _stop_camera_locked(self) -> None:
        with self._lock:
            ev = self._stop_event
            t = self._thread
        ev.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if t is not None and t.is_alive():
            t.join(timeout=4.0)
        with self._lock:
            self._thread = None
            self._workflow = None
            self._tracker = None
            self._last_detections = []
            link = self._drone_link
            self._status.update({"state": "idle", "people": 0, "fps": 0.0, "recording": False, "message": ""})
        if link is not None:
            try:
                link.attach_memory_bank(None)
            except Exception:
                pass
        with self._frame_cond:
            self._latest_jpeg = None
            self._frame_cond.notify_all()

    def mjpeg_enter(self) -> None:
        with self._lock:
            self._active_stream_clients += 1

    def mjpeg_exit(self) -> None:
        with self._lock:
            self._active_stream_clients = max(0, self._active_stream_clients - 1)

    def is_live_or_busy(self) -> bool:
        with self._lock:
            st = self._status.get("state", "idle")
            rec = bool(self._status.get("recording", False))
            clients = self._active_stream_clients
        return rec or clients > 0 or st in ("starting", "live", "hold", "minimized", "waiting")

    def _publish_frame(
        self,
        state: str,
        jpeg_bytes: Optional[bytes],
        updates: Dict[str, Any],
        run_gen: Optional[int] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        ev = stop_event if stop_event is not None else self._stop_event
        if ev.is_set() or (run_gen is not None and run_gen != self._run_gen):
            return
        if updates or self._status.get("state") != state:
            with self._lock:
                if ev.is_set() or (run_gen is not None and run_gen != self._run_gen):
                    return
                self._status["state"] = state
                if updates:
                    self._status.update(updates)
        if jpeg_bytes is not None:
            with self._frame_cond:
                self._latest_jpeg = jpeg_bytes
                self._frame_seq += 1
                self._frame_cond.notify_all()

    def _handle_hold_step(
        self,
        step: TrackingStepResult,
        hold_renderer: Any,
        jpeg_encoder: Any,
        pub_fn: Callable[[str, Optional[bytes], Dict[str, Any]], None],
        hold_throttle: Dict[str, Any],
    ) -> None:
        if step.frame is None:
            pub_fn(step.state, None, {"message": f"Đang chờ tín hiệu ({step.hold_elapsed_sec:.1f}s)..."})
            return
        now = time.perf_counter()
        key = (step.state, step.hold_reason)
        if key != hold_throttle.get("key") or (now - hold_throttle.get("ts", 0.0)) >= 0.25:
            hold_throttle["key"] = key
            hold_throttle["ts"] = now
            if step.hold_reason and hold_renderer is not None:
                hold_img = hold_renderer.render(step.frame, step.hold_reason, step.hold_elapsed_sec)
            else:
                hold_img = step.frame
            msg = {"message": f"Frame Hold ({step.hold_elapsed_sec:.1f}s)"}
            if jpeg_encoder is not None:
                jpeg_encoder.submit(hold_img, step.state, msg)
            else:
                pub_fn(step.state, None, msg)

    def _update_live_status(
        self, step: TrackingStepResult, stop_event: threading.Event, run_gen: int
    ) -> None:
        fw = step.frame.shape[1] if step.frame is not None else 0
        fh = step.frame.shape[0] if step.frame is not None else 0
        updates = {
            "people": len(step.active_ids),
            "fps": round(step.fps, 1),
            "ai_fps": round(step.ai_fps, 1),
            "source_fps": round(step.source_fps, 1),
            "ai_work_ms": round(step.timings.get("ai_work_ms", 0.0), 2),
            "inf_ms": round(step.timings.get("inf_ms", 0.0), 2),
            "post_ms": round(step.timings.get("post_ms", 0.0), 2),
            "reid_count": step.reid_total,
            "model": step.model_name,
            "backend": step.backend_label,
            "frame_w": fw,
            "frame_h": fh,
            "locked_id": step.locked_id,
            "fsm_state": step.fsm_state,
            "center_offset": step.center_offset,
            "recording": step.recording,
            "record_path": step.record_path,
            "message": "",
        }
        with self._lock:
            if not (stop_event.is_set() or run_gen != self._run_gen):
                self._status["state"] = "live"
                self._status.update(updates)
            self._last_detections = step.detections_meta
            self._frame_size = (fw, fh)

    def _build_session_workflow(
        self, cfg: Dict[str, Any], pub_fn: Callable[[str, Optional[bytes], Dict[str, Any]], None]
    ) -> Tuple[TrackingWorkflow, Any, Any]:
        frame_renderer = self._frame_renderer_factory() if self._frame_renderer_factory is not None else None
        hold_renderer = self._hold_renderer_factory() if self._hold_renderer_factory is not None else None
        jpeg_encoder = self._jpeg_encoder_factory(pub_fn) if self._jpeg_encoder_factory is not None else None
        encode_state = {"first": False, "last_ts": 0.0}

        def _submit_live_jpeg(rendered: np.ndarray, _step: TrackingStepResult) -> float:
            if jpeg_encoder is None:
                return 0.0
            t0 = time.perf_counter()
            if (self._active_stream_clients > 0) or (not encode_state["first"]) or ((t0 - encode_state["last_ts"]) >= 0.25):
                jpeg_encoder.submit(rendered, "live", {})
                encode_state["first"] = True
                encode_state["last_ts"] = t0
            return (time.perf_counter() - t0) * 1000.0

        wf_cfg = WorkflowConfig(
            source_type=cfg["source_type"], source=cfg["source"], model=cfg["model"],
            tracker=cfg.get("tracker", DEFAULT_TRACKER), use_memory=bool(cfg.get("use_memory", True)),
            reid_backend=str(cfg.get("reid_backend", "hybrid")), reid_arch=cfg.get("reid_arch", DEFAULT_REID_ARCH),
            record=bool(cfg.get("record", False)), loop_file=True, pace_file_fps=True,
        )
        workflow = TrackingWorkflow(
            config=wf_cfg,
            frame_renderer=frame_renderer.render if frame_renderer is not None else None,
            frame_publisher=_submit_live_jpeg if jpeg_encoder is not None else None,
            on_loop_reset=frame_renderer.reset if (frame_renderer is not None and hasattr(frame_renderer, "reset")) else None,
        )
        return workflow, hold_renderer, jpeg_encoder

    def _run_loop(self, cfg: Dict[str, Any], stop_event: threading.Event, run_gen: int) -> None:
        workflow: Optional[TrackingWorkflow] = None
        jpeg_encoder: Any = None

        def _pub(state: str, jpeg_bytes: Optional[bytes], updates: Dict[str, Any]) -> None:
            self._publish_frame(state, jpeg_bytes, updates, run_gen=run_gen, stop_event=stop_event)

        try:
            workflow, hold_renderer, jpeg_encoder = self._build_session_workflow(cfg, _pub)
            hold_throttle: Dict[str, Any] = {}
            with self._lock:
                workflow.attach_telemetry_sink(self._telemetry_sink)
                workflow.attach_drone_link(self._drone_link)

            if not workflow.open():
                _pub(workflow.open_error_state or "error", None, {"message": workflow.open_error_message})
                return
            with self._lock:
                if stop_event.is_set() or run_gen != self._run_gen:
                    return
                self._workflow = workflow
                self._tracker = workflow.tracker
                if self._drone_link is not None and workflow.tracker is not None:
                    self._drone_link.attach_memory_bank(workflow.tracker.memory_bank)

            for step in workflow.iter_steps(stop_event=stop_event):
                if step.hold_elapsed_sec > 0.0:
                    self._handle_hold_step(step, hold_renderer, jpeg_encoder, _pub, hold_throttle)
                else:
                    hold_throttle.clear()
                    self._update_live_status(step, stop_event, run_gen)

        except ImportError:
            logging.exception("Missing dependency in GCSSessionController")
            _pub("dependencies", None, {"message": "Thiếu thư viện phụ thuộc (windows-capture/ultralytics)."})
        except Exception as e:
            logging.exception("GCSSessionController error")
            _pub("error", None, {"message": str(e)})
        finally:
            with self._lock:
                is_current = (run_gen == self._run_gen)
            if workflow is not None:
                workflow.close(notify_telemetry=is_current)
            if jpeg_encoder is not None:
                try:
                    jpeg_encoder.close()
                except Exception:
                    pass

    def get_camera_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def get_latest_frame(self) -> Optional[bytes]:
        with self._frame_cond:
            return self._latest_jpeg

    def wait_next_frame(self, last_seq: int, timeout: float = 1.0) -> Tuple[int, Optional[bytes]]:
        with self._frame_cond:
            self._frame_cond.wait_for(
                lambda: self._frame_seq > last_seq or self._stop_event.is_set(), timeout=timeout
            )
            return self._frame_seq, self._latest_jpeg

    def connect_drone(self, mode: str = "mock", host: str = "192.168.4.1", port: int = 14555) -> Dict[str, Any]:
        with self._drone_lock:
            self.disconnect_drone()
            with self._lock:
                mem = self._tracker.memory_bank if self._tracker is not None else None
                wf = self._workflow
            link = DroneLinkFactory.create(mode=mode, host=host, port=port, memory_bank=mem)
            res = link.connect()
            active_link = link if res.get("connected") else None
            with self._lock:
                self._drone_link = active_link
                self._status["locked_id"] = None
                self._status["fsm_state"] = link.fsm_state if active_link else DroneFlightState.SEARCH_ALL_IDS.value
            if wf is not None:
                wf.attach_drone_link(active_link)
            res["status"] = link.get_status()
            return res

    def disconnect_drone(self) -> Dict[str, Any]:
        with self._lock:
            link = self._drone_link
            wf = self._workflow
            self._drone_link = None
            self._status["locked_id"] = None
            self._status["fsm_state"] = DroneFlightState.SEARCH_ALL_IDS.value
            self._status["center_offset"] = None
        if wf is not None:
            wf.attach_drone_link(None)
        if link is not None:
            link.disconnect()
        return self.get_drone_status()

    def set_drone_home_anchor(self, lat: float, lon: float) -> None:
        with self._lock:
            link = self._drone_link
        if link is not None:
            link.set_home_anchor(float(lat), float(lon))

    def ping_drone(self) -> Dict[str, Any]:
        with self._lock:
            link = self._drone_link
        if link is None or not link.connected:
            return {"ok": False, "rtt_ms": None, "message": "Chưa kết nối Drone C2."}
        ok, rtt = link.ping()
        return {"ok": ok, "rtt_ms": rtt, "status": link.get_status()}

    def get_drone_status(self) -> Dict[str, Any]:
        with self._lock:
            link = self._drone_link
        if link is None:
            return {
                "connected": False, "link_state": "DISCONNECTED", "mode": None, "endpoint": "",
                "rtt_ms": None, "last_rx_age_sec": None, "tx_count": 0, "rx_count": 0,
                "fsm_state": DroneFlightState.SEARCH_ALL_IDS.value, "locked_target_id": None,
                "center_offset": None, "last_action": "MANUAL_PILOT_FLIGHT", "last_ack": None,
            }
        return link.get_status()

    def _find_target_at_norm_point(self, norm_x: float, norm_y: float) -> Optional[int]:
        with self._lock:
            wf = self._workflow
        if wf is not None:
            return wf.find_target_at_norm_point(norm_x, norm_y)
        return None

    def lock_target_by_click(
        self, norm_x: Optional[float] = None, norm_y: Optional[float] = None, target_id: Optional[int] = None
    ) -> Dict[str, Any]:
        with self._lock:
            link = self._drone_link
        if link is None or not link.connected:
            return {
                "ok": False,
                "status": "NOT_CONNECTED",
                "message": "Chưa kết nối kênh tín hiệu Drone C2. Hãy bấm 'Kết nối Drone' trước khi khóa mục tiêu.",
            }
        tid = (
            int(target_id)
            if target_id is not None
            else self._find_target_at_norm_point(float(norm_x or 0.0), float(norm_y or 0.0))
        )
        if tid is None:
            return {
                "ok": False,
                "status": "NO_TARGET_AT_POINT",
                "message": "Không có đối tượng nào tại vị trí vừa click.",
            }
        ack = link.send_lock_target(tid)
        with self._lock:
            if ack.status == "ACK_OK":
                self._status["locked_id"] = ack.locked_target_id
                self._status["fsm_state"] = link.fsm_state
        return {"ok": ack.status == "ACK_OK", "ack": ack.to_dict(), "drone": link.get_status()}

    def unlock_target(self, reason: str = "USER_UNLOCK") -> Dict[str, Any]:
        with self._lock:
            link = self._drone_link
        if link is None or not link.connected:
            return {"ok": True, "message": "Không có mục tiêu đang khóa.", "drone": self.get_drone_status()}
        ack = link.send_unlock_target(reason=reason)
        with self._lock:
            self._status["locked_id"] = None
            self._status["fsm_state"] = link.fsm_state
            self._status["center_offset"] = None
        return {"ok": ack.status == "ACK_OK", "ack": ack.to_dict(), "drone": link.get_status()}

    def shutdown(self) -> None:
        self.stop_camera()
        self.disconnect_drone()
