"""Facade tương thích ngược cho `src.target_protocol` -> `src.models.c2.protocol`."""

from src.models.c2.protocol import (
    DroneFlightState,
    LockTargetAck,
    LockTargetCommand,
    TargetMissionController,
    UnlockTargetCommand,
    compute_center_offset,
)

__all__ = [
    "DroneFlightState",
    "LockTargetAck",
    "LockTargetCommand",
    "TargetMissionController",
    "UnlockTargetCommand",
    "compute_center_offset",
]
