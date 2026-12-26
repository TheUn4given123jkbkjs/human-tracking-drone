"""Facade tương thích ngược cho `src.reid_backbone` -> `src.models.reid`."""

from src.models.reid.osnet_arch import OSNet, OSNetAIN, build_osnet_ain_x1_0, build_osnet_x0_25
from src.models.reid.osnet_extractor import OSNetReIDExtractor

__all__ = [
    "OSNet",
    "OSNetAIN",
    "OSNetReIDExtractor",
    "build_osnet_ain_x1_0",
    "build_osnet_x0_25",
]
