"""
Hợp đồng dữ liệu đầu ra chuẩn hóa công khai của thư viện `uaveyes` (0 phụ thuộc UI/AI).
"""

from __future__ import annotations

from src.models.contracts import (
    AimOffset,
    FrameResult,
    LockResult,
    TrackObject,
    frame_result_from_step,
)

__all__ = [
    "TrackObject",
    "AimOffset",
    "LockResult",
    "FrameResult",
    "frame_result_from_step",
]
