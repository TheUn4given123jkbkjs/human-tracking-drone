"""
Lớp thực thi chính `UAVEyesEngine` của thư viện `uaveyes` (Headless, 0 phụ thuộc Web/UI).

Hỗ trợ song song 2 kiểu nhập dữ liệu:
1. Push-Frame: `result = engine.process_frame(frame_bgr, dt=...)`
2. Pull-Stream: `for result in engine.stream(source=0 | "rtsp://..." | "video.mp4"): ...`
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

from uaveyes.config import UAVEyesConfig
from uaveyes.types import FrameResult, LockResult, frame_result_from_step


def _infer_stream_type(source: Union[int, str, Path], stream_type: str) -> Tuple[str, str]:
    st = str(stream_type or "auto").strip().lower()
    if st != "auto":
        return st, str(source)
    if isinstance(source, int):
        return "camera", str(source)
    raw = str(source).strip()
    if raw.isdigit():
        return "camera", raw
    low = raw.lower()
    if low.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return "rtsp", raw
    if low in ("g3", "goggles3", "dji_g3"):
        return "g3", raw
    return "file", raw


def _dict_to_lock_result(payload: Dict[str, Any], default_status: str) -> LockResult:
    ok = bool(payload.get("ok", False))
    ack = payload.get("ack") if isinstance(payload.get("ack"), dict) else {}
    raw_id = payload.get("locked_target_id")
    if raw_id is None and "locked_target_id" in ack:
        raw_id = ack.get("locked_target_id")
    locked_id = int(raw_id) if (raw_id is not None and int(raw_id) > 0) else None
    status = str(payload.get("status") or ack.get("status") or (default_status if ok else "REJECTED"))
    msg = str(payload.get("message") or ack.get("message") or "")
    return LockResult(ok=ok, locked_id=locked_id, status=status, message=msg)


class UAVEyesEngine:
    """Engine bám vết & khóa mục tiêu người từ UAV (Headless Python SDK)."""

    def __init__(self, config: Optional[UAVEyesConfig] = None) -> None:
        self.config: UAVEyesConfig = config if config is not None else UAVEyesConfig.default()
        if not isinstance(self.config, UAVEyesConfig):
            raise TypeError(f"Expected UAVEyesConfig, got {type(self.config).__name__}")
        self._workflow: Any = None
        self._active_stream_wf: Any = None
        self._lock = threading.RLock()
        self.open_error_state: str = ""
        self.open_error_message: str = ""

    def __enter__(self) -> "UAVEyesEngine":
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _build_workflow(
        self,
        *,
        frame_renderer: Optional[Callable[..., Any]] = None,
        frame_publisher: Optional[Callable[..., float]] = None,
        on_loop_reset: Optional[Callable[[], None]] = None,
        **overrides: Any,
    ) -> Any:
        from src.controllers.tracking_workflow import TrackingWorkflow
        from src.controllers.workflow_types import WorkflowConfig

        wf_cfg = WorkflowConfig.from_pipeline_config(self.config, **overrides)
        return TrackingWorkflow(
            wf_cfg,
            frame_renderer=frame_renderer,
            frame_publisher=frame_publisher,
            on_loop_reset=on_loop_reset,
        )

    def _target_workflow(self) -> Any:
        with self._lock:
            return self._active_stream_wf if self._active_stream_wf is not None else self._workflow

    def open(self) -> "UAVEyesEngine":
        """Nạp trọng số AI và khởi tạo chế độ Push-Frame (không mở camera)."""
        with self._lock:
            if self._workflow is None:
                self._workflow = self._build_workflow(source_type="push", source="")
            if not self._workflow._opened:
                self._workflow.open_headless()
        return self

    def open_stream(
        self,
        source: Union[int, str, Path],
        *,
        stream_type: str = "auto",
        record: bool = False,
        record_path: Optional[str] = None,
        loop_file: bool = False,
        pace_file_fps: bool = False,
        max_frames: Optional[int] = None,
        frame_renderer: Optional[Callable[..., Any]] = None,
        frame_publisher: Optional[Callable[..., float]] = None,
        on_loop_reset: Optional[Callable[[], None]] = None,
        telemetry_sink: Any = None,
        drone_link: Any = None,
    ) -> bool:
        """Mở luồng camera / RTSP / G3 / video qua `uaveyes` (dùng chung cho Web GCS & app tích hợp)."""
        st, src = _infer_stream_type(source, stream_type)
        wf = self._build_workflow(
            frame_renderer=frame_renderer,
            frame_publisher=frame_publisher,
            on_loop_reset=on_loop_reset,
            source_type=st,
            source=src,
            record=bool(record),
            record_path=record_path,
            loop_file=bool(loop_file),
            pace_file_fps=bool(pace_file_fps),
            max_frames=max_frames,
        )
        if telemetry_sink is not None:
            wf.attach_telemetry_sink(telemetry_sink)
        if drone_link is not None:
            wf.attach_drone_link(drone_link)
        if not wf.open():
            self.open_error_state = str(getattr(wf, "open_error_state", "") or "error")
            self.open_error_message = str(getattr(wf, "open_error_message", "") or f"Không mở được nguồn {st}: {src}")
            return False
        with self._lock:
            self._active_stream_wf = wf
            self.open_error_state = ""
            self.open_error_message = ""
        return True

    def iter_stream_steps(self, stop_event: Optional[threading.Event] = None) -> Iterator[Any]:
        """Lặp từng bước luồng đã mở bởi `open_stream()` (giữ đủ metadata & trạng thái Frame Hold)."""
        wf = self._target_workflow()
        if wf is None:
            raise RuntimeError("Chưa gọi open_stream() trước khi lặp luồng.")
        yield from wf.iter_steps(stop_event=stop_event)

    def attach_telemetry_sink(self, sink: Any) -> None:
        wf = self._target_workflow()
        if wf is not None:
            wf.attach_telemetry_sink(sink)

    def attach_drone_link(self, link: Any) -> None:
        wf = self._target_workflow()
        if wf is not None:
            wf.attach_drone_link(link)

    def get_memory_bank(self) -> Any:
        wf = self._target_workflow()
        tr = getattr(wf, "tracker", None) if wf is not None else None
        return getattr(tr, "memory_bank", None) if tr is not None else None

    def close(self, notify_telemetry: bool = True) -> None:
        """Giải phóng sạch tài nguyên & luồng nền (an toàn khi gọi nhiều lần)."""
        with self._lock:
            wfs = [self._active_stream_wf, self._workflow]
            self._active_stream_wf = None
            self._workflow = None
        for wf in wfs:
            if wf is not None:
                try:
                    wf.close(notify_telemetry=notify_telemetry)
                except Exception:
                    pass

    def reset(self) -> None:
        """Đặt lại trạng thái phiên tracking (ID, Memory Bank, GMC, Stabilizer) giữ nguyên trọng số AI."""
        wf = self._target_workflow()
        if wf is not None:
            wf.reset()

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        dt: Optional[float] = None,
        timestamp: Optional[float] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> FrameResult:
        """Xử lý trực tiếp 1 khung hình BGR `(H, W, 3)` và trả về `FrameResult` chuẩn hóa."""
        if self._workflow is None or not self._workflow._opened:
            self.open()
        step = self._workflow.process_frame(frame_bgr, dt=dt, frame_ts=timestamp, stop_event=stop_event)
        return frame_result_from_step(step, include_masks=bool(self.config.include_masks))

    def stream(
        self,
        source: Union[int, str, Path],
        *,
        stream_type: str = "auto",
        max_frames: Optional[int] = None,
        loop_file: bool = False,
        pace_file_fps: bool = False,
        stop_event: Optional[threading.Event] = None,
    ) -> Iterator[FrameResult]:
        """Tự đọc luồng từ webcam (`0`), RTSP (`rtsp://...`) hoặc file video và sinh từng `FrameResult`."""
        st, src = _infer_stream_type(source, stream_type)
        wf = self._build_workflow(
            source_type=st,
            source=src,
            max_frames=max_frames,
            loop_file=bool(loop_file),
            pace_file_fps=bool(pace_file_fps),
        )
        if not wf.open():
            raise RuntimeError(wf.open_error_message or f"Không mở được nguồn {st}: {src}")
        with self._lock:
            self._active_stream_wf = wf
        try:
            for step in wf.iter_steps(stop_event=stop_event):
                yield frame_result_from_step(step, include_masks=bool(self.config.include_masks))
        finally:
            with self._lock:
                if self._active_stream_wf is wf:
                    self._active_stream_wf = None
            wf.close()

    def find_target_at(self, norm_x: float, norm_y: float) -> Optional[int]:
        """Tra cứu `track_id` tại tọa độ chuẩn hóa `(norm_x, norm_y) ∈ [0, 1]^2`."""
        wf = self._target_workflow()
        return wf.find_target_at_norm_point(norm_x, norm_y) if wf is not None else None

    def lock(self, target_id: int) -> LockResult:
        """Khóa mục tiêu theo `track_id`."""
        wf = self._target_workflow()
        if wf is None:
            return LockResult(ok=False, locked_id=None, status="NOT_OPEN", message="Engine chưa mở hoặc chưa có frame.")
        return _dict_to_lock_result(wf.lock_target_by_id(int(target_id)), default_status="LOCKED")

    def lock_at_point(self, norm_x: float, norm_y: float) -> LockResult:
        """Khóa mục tiêu tại tọa độ chuẩn hóa `(norm_x, norm_y) ∈ [0, 1]^2`."""
        wf = self._target_workflow()
        if wf is None:
            return LockResult(ok=False, locked_id=None, status="NOT_OPEN", message="Engine chưa mở hoặc chưa có frame.")
        return _dict_to_lock_result(wf.lock_target_by_norm_point(norm_x, norm_y), default_status="LOCKED")

    def unlock(self, reason: str = "USER_UNLOCK") -> LockResult:
        """Hủy khóa mục tiêu hiện tại và quay về chế độ theo dõi toàn cảnh."""
        wf = self._target_workflow()
        if wf is None:
            return LockResult(ok=True, locked_id=None, status="UNLOCKED", message="Engine chưa mở.")
        return _dict_to_lock_result(wf.unlock_target(reason=reason), default_status="UNLOCKED")

    def get_status(self) -> Dict[str, Any]:
        """Trả trạng thái phiên chạy hiện tại."""
        wf = self._target_workflow()
        if wf is None:
            return {"opened": False, "frame_idx": 0, "locked_id": None}
        return dict(wf.get_status())

    def get_resource_summary(self) -> Dict[str, Any]:
        """Trả báo cáo tài nguyên `EdgeResourceMonitor` (RAM, VRAM, Memory Bank KB, latency 8 tầng)."""
        wf = self._target_workflow()
        return dict(wf.get_resource_summary()) if wf is not None else {}

    @staticmethod
    def list_models(models_dir: Optional[Union[str, Path]] = None) -> Dict[str, str]:
        """Liệt kê tất cả trọng số mô hình khả dụng (an toàn với mọi `CWD`)."""
        from src.models.detector import UAVDetector

        return UAVDetector.list_models(models_dir=models_dir)

    @staticmethod
    def list_sample_videos() -> List[str]:
        """Liệt kê danh sách video mẫu sẵn có để chạy kiểm thử."""
        from src.controllers.workflow_types import list_sample_videos

        return list_sample_videos()


__all__ = ["UAVEyesEngine"]
