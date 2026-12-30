"""
`uaveyes` — Headless Python SDK cho bài toán Phát hiện, Bám vết & Khóa Mục tiêu Người từ UAV.

Dùng PEP 562 lazy `__getattr__` để `import uaveyes` hoàn toàn nhẹ (0 import PyTorch/CV2/UI).
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "1.0.0"

_LAZY_EXPORTS = {
    "UAVEyesConfig": ("uaveyes.config", "UAVEyesConfig"),
    "DetectorConfig": ("uaveyes.config", "DetectorConfig"),
    "ReIDConfig": ("uaveyes.config", "ReIDConfig"),
    "StabilizerConfig": ("uaveyes.config", "StabilizerConfig"),
    "UAVEyesEngine": ("uaveyes.engine", "UAVEyesEngine"),
    "FrameResult": ("uaveyes.types", "FrameResult"),
    "TrackObject": ("uaveyes.types", "TrackObject"),
    "AimOffset": ("uaveyes.types", "AimOffset"),
    "LockResult": ("uaveyes.types", "LockResult"),
}

__all__ = ["__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'uaveyes' has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(import_module(mod_name), attr_name)
    globals()[name] = val
    return val
