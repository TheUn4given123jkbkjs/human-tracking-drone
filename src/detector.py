"""Facade tương thích ngược cho `src.detector` -> `src.models.detector`."""

from src.models.detector import PERSON_CLASS_NAMES, UAVDetector

__all__ = ["PERSON_CLASS_NAMES", "UAVDetector"]
