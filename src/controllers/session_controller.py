"""
Tầng Controller — Điều phối Phiên Đa Luồng & Kênh C2 (`GCSSessionController`).

Quản lý vòng đời luồng camera/video nền, Frame Hold, C2 2 chiều (Mock / UDP) và Click-to-Lock
hoàn toàn thông qua thư viện công khai `uaveyes` (`UAVEyesEngine` & `UAVEyesConfig`),
KHÔNG gọi thẳng lõi AI nội bộ (`TrackingWorkflow`, `UAVDetector`, `UAVTracker`).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.controllers.session_helpers import (
    build_default_session_config,
    build_disconnected_drone_status,
    build_idle_status_update,
    build_initial_camera_status,
    build_live_status_update,
    build_no_target_lock_response,
    build_not_connected_lock_response,
    build_starting_status_update,
    build_uaveyes_config,
    normalize_session_config,
)
from src.models.c2 import BaseDroneLink, DroneFlightState, DroneLinkFactory
from uaveyes import UAVEyesEngine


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

        self._engine: Optional[UAVEyesEngine] = None
        self._drone_link: Optional[BaseDroneLink] = None
        self._telemetry_sink: Any = None

        self._config: Dict[str, Any] = build_default_session_config()
        self._status: Dict[str, Any] = build_initial_camera_status()

    def attach_telemetry_sink(self, sink: Any) -> None:
        with self._lock:
            self._telemetry_sink = sink
            eng = self._engine
        if eng is not None:
            eng.attach_telemetry_sink(sink)

    def start_camera(self, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._lifecycle_lock:
            self._stop_camera_locked()
            with self._lock:
                merged = normalize_session_config(self._config, cfg)
                self._config = merged

                run_stop = threading.Event()
                self._stop_event = run_stop
                self._run_gen += 1
                run_gen = self._run_gen
                self._latest_jpeg = None
                self._last_detections = []
                self._status.update(build_starting_status_update(merged))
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
            self._engine = None
            self._last_detections = []
            link = self._drone_link
            self._status.update(build_idle_status_update())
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
        step: Any,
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
        self, step: Any, stop_event: threading.Event, run_gen: int
    ) -> None:
        updates, frame_size = build_live_status_update(step)
        with self._lock:
            if not (stop_event.is_set() or run_gen != self._run_gen):
                self._status["state"] = "live"
                self._status.update(updates)
            self._last_detections = step.detections_meta
            self._frame_size = frame_size

    def _build_session_engine(
        self, cfg: Dict[str, Any], pub_fn: Callable[[str, Optional[bytes], Dict[str, Any]], None]
    ) -> Tuple[UAVEyesEngine, Any, Any, Any, Any]:
        frame_renderer = self._frame_renderer_factory() if self._frame_renderer_factory is not None else None
        hold_renderer = self._hold_renderer_factory() if self._hold_renderer_factory is not None else None
        jpeg_encoder = self._jpeg_encoder_factory(pub_fn) if self._jpeg_encoder_factory is not None else None
        encode_state = {"first": False, "last_ts": 0.0}

        def _submit_live_jpeg(rendered: np.ndarray, _step: Any) -> float:
            if jpeg_encoder is None:
                return 0.0
            t0 = time.perf_counter()
            if (self._active_stream_clients > 0) or (not encode_state["first"]) or ((t0 - encode_state["last_ts"]) >= 0.25):
                jpeg_encoder.submit(rendered, "live", {})
                encode_state["first"] = True
                encode_state["last_ts"] = t0
            return (time.perf_counter() - t0) * 1000.0

        engine = UAVEyesEngine(build_uaveyes_config(cfg))
        return engine, frame_renderer, hold_renderer, jpeg_encoder, (_submit_live_jpeg if jpeg_encoder is not None else None)

    def _run_loop(self, cfg: Dict[str, Any], stop_event: threading.Event, run_gen: int) -> None:
        engine: Optional[UAVEyesEngine] = None
        jpeg_encoder: Any = None

        def _pub(state: str, jpeg_bytes: Optional[bytes], updates: Dict[str, Any]) -> None:
            self._publish_frame(state, jpeg_bytes, updates, run_gen=run_gen, stop_event=stop_event)

        try:
            engine, frame_renderer, hold_renderer, jpeg_encoder, publisher = self._build_session_engine(cfg, _pub)
            hold_throttle: Dict[str, Any] = {}
            with self._lock:
                sink, link = self._telemetry_sink, self._drone_link

            opened = engine.open_stream(
                cfg["source"],
                stream_type=cfg["source_type"],
                record=bool(cfg.get("record", False)),
                loop_file=True,
                pace_file_fps=True,
                frame_renderer=frame_renderer.render if frame_renderer is not None else None,
                frame_publisher=publisher,
                on_loop_reset=frame_renderer.reset if (frame_renderer is not None and hasattr(frame_renderer, "reset")) else None,
                telemetry_sink=sink,
                drone_link=link,
            )
            if not opened:
                _pub(engine.open_error_state or "error", None, {"message": engine.open_error_message})
                return
            with self._lock:
                if stop_event.is_set() or run_gen != self._run_gen:
                    return
                self._engine = engine
                if self._drone_link is not None:
                    self._drone_link.attach_memory_bank(engine.get_memory_bank())

            for step in engine.iter_stream_steps(stop_event=stop_event):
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
            if engine is not None:
                engine.close(notify_telemetry=is_current)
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
                eng = self._engine
                mem = eng.get_memory_bank() if eng is not None else None
            link = DroneLinkFactory.create(mode=mode, host=host, port=port, memory_bank=mem)
            res = link.connect()
            active_link = link if res.get("connected") else None
            with self._lock:
                self._drone_link = active_link
                self._status["locked_id"] = None
                self._status["fsm_state"] = link.fsm_state if active_link else DroneFlightState.SEARCH_ALL_IDS.value
            if eng is not None:
                eng.attach_drone_link(active_link)
            res["status"] = link.get_status()
            return res

    def disconnect_drone(self) -> Dict[str, Any]:
        with self._lock:
            link = self._drone_link
            eng = self._engine
            self._drone_link = None
            self._status["locked_id"] = None
            self._status["fsm_state"] = DroneFlightState.SEARCH_ALL_IDS.value
            self._status["center_offset"] = None
        if eng is not None:
            eng.attach_drone_link(None)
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
            locked_id = self._status.get("locked_id")
            fsm_state = self._status.get("fsm_state")
            center_offset = self._status.get("center_offset")
        if link is None:
            st = build_disconnected_drone_status()
            if locked_id is not None:
                st["locked_target_id"] = locked_id
                st["fsm_state"] = fsm_state or DroneFlightState.TARGET_LOCKED.value
                st["center_offset"] = center_offset
            return st
        return link.get_status()

    def _find_target_at_norm_point(self, norm_x: float, norm_y: float) -> Optional[int]:
        with self._lock:
            eng = self._engine
        if eng is not None:
            return eng.find_target_at(norm_x, norm_y)
        return None

    def lock_target_by_click(
        self, norm_x: Optional[float] = None, norm_y: Optional[float] = None, target_id: Optional[int] = None
    ) -> Dict[str, Any]:
        with self._lock:
            link = self._drone_link
            eng = self._engine
        tid = (
            int(target_id)
            if target_id is not None
            else self._find_target_at_norm_point(float(norm_x or 0.0), float(norm_y or 0.0))
        )
        if tid is None:
            return build_no_target_lock_response()
        if link is not None and link.connected:
            ack = link.send_lock_target(tid)
            with self._lock:
                if ack.status == "ACK_OK":
                    self._status["locked_id"] = ack.locked_target_id
                    self._status["fsm_state"] = link.fsm_state
            return {"ok": ack.status == "ACK_OK", "ack": ack.to_dict(), "drone": link.get_status()}
        if eng is None:
            return build_not_connected_lock_response()
        res = eng.lock(tid)
        with self._lock:
            if res.ok:
                self._status["locked_id"] = res.locked_id
                self._status["fsm_state"] = DroneFlightState.TARGET_LOCKED.value
        ack_dict = {
            "status": "ACK_OK" if res.ok else res.status,
            "locked_target_id": res.locked_id,
            "message": res.message or (f"Đã khóa mục tiêu #{res.locked_id} (uaveyes)" if res.ok else "Không khóa được mục tiêu."),
        }
        return {"ok": bool(res.ok), "ack": ack_dict, "drone": self.get_drone_status()}

    def unlock_target(self, reason: str = "USER_UNLOCK") -> Dict[str, Any]:
        with self._lock:
            link = self._drone_link
            eng = self._engine
        if link is not None and link.connected:
            ack = link.send_unlock_target(reason=reason)
            with self._lock:
                self._status["locked_id"] = None
                self._status["fsm_state"] = link.fsm_state
                self._status["center_offset"] = None
            return {"ok": ack.status == "ACK_OK", "ack": ack.to_dict(), "drone": link.get_status()}
        msg = "Đã hủy khóa mục tiêu."
        if eng is not None:
            res = eng.unlock(reason=reason)
            msg = res.message or msg
        with self._lock:
            self._status["locked_id"] = None
            self._status["fsm_state"] = DroneFlightState.SEARCH_ALL_IDS.value
            self._status["center_offset"] = None
        return {
            "ok": True,
            "ack": {"status": "ACK_OK", "locked_target_id": None, "message": msg},
            "drone": self.get_drone_status(),
        }

    def shutdown(self) -> None:
        self.stop_camera()
        self.disconnect_drone()
