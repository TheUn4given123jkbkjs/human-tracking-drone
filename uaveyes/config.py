"""
Cấu hình phân tầng công khai của thư viện `uaveyes` (0 phụ thuộc PyTorch/CV2/UI).
"""

from __future__ import annotations

from src.config import (
    DEFAULT_MODEL,
    DEFAULT_TRACKER,
    DetectorConfig,
    PipelineConfig,
    ReIDConfig,
    StabilizerConfig,
    resolve_configs_dir,
    resolve_models_dir,
    resolve_reid_weights,
    resolve_tracker_config,
)

UAVEyesConfig = PipelineConfig

__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_TRACKER",
    "DetectorConfig",
    "ReIDConfig",
    "StabilizerConfig",
    "PipelineConfig",
    "UAVEyesConfig",
    "resolve_models_dir",
    "resolve_configs_dir",
    "resolve_tracker_config",
    "resolve_reid_weights",
]
