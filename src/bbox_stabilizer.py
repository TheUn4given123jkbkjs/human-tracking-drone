"""Facade tương thích ngược cho `src.bbox_stabilizer` -> `src.models.stabilizer` & `src.models.geometry`."""

from src.models.geometry import (
    bbox_side_length,
    compute_iomin,
    compute_iou,
    cxcywh_to_xyxy,
    xyxy_to_cxcywh,
)
from src.models.stabilizer.bbox_stabilizer import BBoxStabilizer, OneEuroFilter1D
from src.models.stabilizer.gmc import GlobalMotionEstimator, SharedGMCAdapter

__all__ = [
    "BBoxStabilizer",
    "GlobalMotionEstimator",
    "OneEuroFilter1D",
    "SharedGMCAdapter",
    "bbox_side_length",
    "compute_iomin",
    "compute_iou",
    "cxcywh_to_xyxy",
    "xyxy_to_cxcywh",
]
