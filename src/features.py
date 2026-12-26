"""Facade tương thích ngược cho `src.features` -> `src.models.reid.features`."""

from src.models.reid.features import AppearanceFeatureExtractor, build_neighbor_occlusion_mask
from src.models.reid.osnet_extractor import _OSNET_CACHE, get_cached_osnet as _get_cached_osnet

__all__ = [
    "AppearanceFeatureExtractor",
    "_OSNET_CACHE",
    "_get_cached_osnet",
    "build_neighbor_occlusion_mask",
]
