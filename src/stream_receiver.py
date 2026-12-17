"""Facade tương thích ngược cho `src.stream_receiver` -> `src.models.stream`."""

from src.models.stream.g3_capture import (
    G3WindowStreamReceiver,
    _WindowsCaptureAdapter,
    find_g3_window,
    is_window_minimized,
    is_window_open,
)
from src.models.stream.receivers import (
    BaseStreamReceiver,
    CameraStreamReceiver,
    FileStreamReceiver,
    RTSPStreamReceiver,
    StreamReceiverFactory,
)

__all__ = [
    "BaseStreamReceiver",
    "CameraStreamReceiver",
    "FileStreamReceiver",
    "G3WindowStreamReceiver",
    "RTSPStreamReceiver",
    "StreamReceiverFactory",
    "_WindowsCaptureAdapter",
    "find_g3_window",
    "is_window_minimized",
    "is_window_open",
]
