"""Facade tương thích ngược cho `src.tracker` -> `src.models.tracker`."""

from src.models.stabilizer.gmc import SharedGMCAdapter as _SharedGMCAdapter
from src.models.tracker import UAVTracker, _OSNetBoTSORTEncoder

__all__ = ["UAVTracker", "_OSNetBoTSORTEncoder", "_SharedGMCAdapter"]
