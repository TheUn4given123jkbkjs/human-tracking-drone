"""Facade tương thích ngược cho `src.memory` -> `src.models.reid`."""

from src.models.reid.crop_quality import compute_crop_quality
from src.models.reid.memory_bank import AppearanceMemoryBank
from src.models.reid.prototype_gallery import TrackMemory, _Prototype

__all__ = [
    "AppearanceMemoryBank",
    "TrackMemory",
    "_Prototype",
    "compute_crop_quality",
]
