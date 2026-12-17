"""Phân hệ Trích xuất Đặc trưng Mask-First & Ngân hàng Bộ nhớ Ngoại hình 5 Tầng (Tầng Model — Re-ID)."""

from src.models.reid.crop_quality import compute_crop_quality
from src.models.reid.features import AppearanceFeatureExtractor, build_neighbor_occlusion_mask
from src.models.reid.memory_bank import AppearanceMemoryBank
from src.models.reid.osnet_arch import OSNet, OSNetAIN, build_osnet_ain_x1_0, build_osnet_x0_25
from src.models.reid.osnet_extractor import OSNetReIDExtractor, get_cached_osnet
from src.models.reid.prototype_gallery import TrackMemory, _Prototype

__all__ = [
    "AppearanceFeatureExtractor",
    "AppearanceMemoryBank",
    "OSNet",
    "OSNetAIN",
    "OSNetReIDExtractor",
    "TrackMemory",
    "_Prototype",
    "build_neighbor_occlusion_mask",
    "build_osnet_ain_x1_0",
    "build_osnet_x0_25",
    "compute_crop_quality",
    "get_cached_osnet",
]
