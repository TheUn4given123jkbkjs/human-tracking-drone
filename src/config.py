"""
Cấu hình hệ thống UAV Human Tracking.
Tuân thủ nguyên tắc Dynamic Discovery (quét động mô hình từ thư mục models/).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Thư mục gốc dự án, mô hình và kết quả (tách riêng Video và Biểu đồ Telemetry trong outputs/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path("models")
OUTPUTS_ROOT = Path("outputs")
DEFAULT_OUTPUT_DIR = OUTPUTS_ROOT / "videos"
DEFAULT_TELEMETRY_DIR = OUTPUTS_ROOT / "telemetry"

# Mô hình mặc định (Ưu tiên 4 tầng: UAV Seg Đa góc nhìn v2 -> UAV Seg v1 -> COCO Seg Mask-First -> UAV BBox fallback)
if (PROJECT_ROOT / "models" / "yolo26n_seg_uav_v2" / "weights" / "best.pt").is_file():
    DEFAULT_MODEL = "yolo26n_seg_uav_v2"
elif (PROJECT_ROOT / "models" / "yolo26n_seg_uav" / "weights" / "best.pt").is_file():
    DEFAULT_MODEL = "yolo26n_seg_uav"
elif (PROJECT_ROOT / "models" / "yolo26n_seg" / "weights" / "best.pt").is_file():
    DEFAULT_MODEL = "yolo26n_seg"
else:
    DEFAULT_MODEL = "yolo26n_merged"

# Cấu hình Tracker có sẵn (mặc định BoT-SORT hợp nhất GMC + OSNet Re-ID; giữ ByteTrack cho đối chứng)
_BYTETRACK_UAV_CFG = PROJECT_ROOT / "configs" / "bytetrack_uav.yaml"
_BOTSORT_UAV_CFG = PROJECT_ROOT / "configs" / "botsort_uav.yaml"
TRACKER_REGISTRY = {
    "bytetrack": str(_BYTETRACK_UAV_CFG) if _BYTETRACK_UAV_CFG.is_file() else "bytetrack.yaml",
    "botsort": str(_BOTSORT_UAV_CFG) if _BOTSORT_UAV_CFG.is_file() else "botsort.yaml",
}
DEFAULT_TRACKER = "botsort"

# Tham số mặc định của hệ thống
DEFAULT_CONF = 0.20
DEFAULT_IOU = 0.50
DEFAULT_IMGSZ = 640
DEFAULT_DEVICE = "0"
DEFAULT_END2END = True  # Bật thật nhánh one2one Native NMS-Free của YOLO26 (0 lần gọi torchvision.ops.nms)

# Cấu hình Tối ưu hóa Bộ nhớ Ngoại hình (Adaptive Event-Triggered Appearance Memory)
DEFAULT_ADAPTIVE_EXTRACTION = True
DEFAULT_FEATURE_UPDATE_INTERVAL = 3
DEFAULT_SIM_THRESH = 0.62          # Ngưỡng Cosine Similarity toàn phần (khi ở xa)
DEFAULT_PARTIAL_SIM_THRESH = 0.50  # Ngưỡng Part-Based Top-2/3 khi che khuất 1 phần ở gần vị trí cũ
DEFAULT_MAX_LOST_FRAMES = 60       # Fallback theo frame nếu không cung cấp đồng hồ dt
DEFAULT_MAX_LOST_SEC = 60.0        # Thời gian lưu vết tối đa theo đồng hồ thực cho track thường (giây)
DEFAULT_LOCKED_LOST_SEC = 90.0     # Thời gian lưu vết tối đa theo đồng hồ thực cho mục tiêu đang khóa (giây)

# Ngân hàng Prototype Đa Góc Nhìn (Diversity-Gated Add-Merge-Evict, WP22-WP23)
DEFAULT_MAX_PROTOTYPES = 10        # Số góc nhìn đại diện tối đa (K) cho mỗi track
DEFAULT_PROTO_DUP_THRESH = 0.85    # >= 0.85: trùng góc nhìn -> Merge EMA vào prototype gần nhất
DEFAULT_PROTO_MIN_THRESH = 0.45    # < 0.45: ngoại lai đột ngột -> Chặn không nạp
DEFAULT_PROTO_CLEAN_CONF = 0.40    # Clean-Only Gate: chỉ cập nhật prototype khi conf >= 0.40 & không chồng lấn
DEFAULT_PROTO_INTER_MARGIN = 0.05  # Inter-Track Margin Gate: giống chính mình hơn track active khác >= 0.05
DEFAULT_PROTO_CONSIST_SIM = 0.72   # 2-Frame Consistency Gate: góc nhìn mới phải ổn định 2 frame liên tiếp

# Tái Thiết Kế 5 Tầng Re-ID & Memory Bank (WP35-WP39) + OSNet-AIN-x1.0 & Mask Pooling (WP48)
DEFAULT_REID_BACKEND = "hybrid"    # 'hybrid' (OSNet + FG-CIELAB) | 'osnet' | 'hsv_legacy'
REID_WEIGHTS_REGISTRY = {
    "osnet_ain_x1_0": str(PROJECT_ROOT / "models" / "reid" / "osnet_ain_x1_0_msmt17.pth"),
    "osnet_x0_25": str(PROJECT_ROOT / "models" / "reid" / "osnet_x0_25_msmt17.pth"),
}
DEFAULT_REID_ARCH = (
    "osnet_ain_x1_0"
    if Path(REID_WEIGHTS_REGISTRY["osnet_ain_x1_0"]).is_file()
    else "osnet_x0_25"
)
DEFAULT_REID_WEIGHTS = REID_WEIGHTS_REGISTRY[DEFAULT_REID_ARCH]
DEFAULT_REID_TINY_BOX_PX = 24      # Box UAV siêu nhỏ (< 24px) tăng trọng số nhánh màu tiền cảnh CIELAB
DEFAULT_REID_UPDATE_INTERVAL = 5   # Tần suất trích xuất active track khi dùng Deep Re-ID (amortized < 2 ms/f)

# Ngưỡng hiệu chuẩn thực nghiệm (Pre-ReLU BNNeck OSNet-x0.25 / 608-D Hybrid, đo trên 215029: FAR<=5% tại 0.59, FAR<=1% tại 0.68)
DEFAULT_DEEP_SIM_THRESH = 0.58
DEFAULT_DEEP_PARTIAL_SIM_THRESH = 0.52
DEFAULT_DEEP_PROTO_DUP_THRESH = 0.80
DEFAULT_DEEP_PROTO_MIN_THRESH = 0.38
DEFAULT_DEEP_PROTO_CONSIST_SIM = 0.65

# Quality Gate, Active<->Dormant<->Lost Hysteresis, Tentative Confirmation & Ambiguity Margin
DEFAULT_BORDER_MARGIN_PX = 10      # Vùng biên tối thiểu (px) cho hộp UAV nhỏ
DEFAULT_BORDER_MARGIN_RATIO = 0.045  # Vùng biên tỷ lệ (4.5% chiều rộng) cho người cận/trung cảnh để tránh dải cắt cửa
DEFAULT_MIN_QUALITY_SCORE = 0.45   # Điểm chất lượng tối thiểu cho phép nạp/gộp Prototype
DEFAULT_DORMANT_GRACE_SEC = 0.35   # Giữ track chớp mất dấu <= 0.35s trong vùng đệm Dormant
DEFAULT_BORDER_EXIT_NO_PROX_SEC = 1.5  # Track rời mép > 1.5s: tắt thưởng khoảng cách & partial threshold
DEFAULT_TENTATIVE_MIN_CLEAN = 3    # Số frame sạch (không cắt viền) tích lũy trước khi chốt Re-ID dài hạn
DEFAULT_TENTATIVE_MAX_FRAMES = 8   # Trần chờ tối đa (frame) cho tracklet tentative
DEFAULT_AMBIGUITY_MARGIN = 0.05    # Biên chênh lệch tối thiểu (best - second_best) khi nhiều lost cạnh tranh
DEFAULT_LOCK_FOCUS_MODE = "focused"  # "focused" (cắt tải người lạ xa >2.5*L khi khóa) | "full_crowd" (giữ MOT toàn cảnh)
VALID_LOCK_FOCUS_MODES = ("focused", "full_crowd")
DEFAULT_NEW_TRACK_INIT_FRAMES = 3    # Số frame thử việc toàn cục trước khi cấp canonical ID mới (Issue #3)
DEFAULT_COAST_TIMEOUT_SEC = 0.50     # Thời gian đệm TARGET_COASTING trước khi xoay 360° tìm kiếm (Issue #4)

# CWD-Safe Asset Resolution (an toàn khi gọi từ thư mục dự án khác sau pip install)
_TRACKER_YAML_MAP: Dict[str, Tuple[str, str]] = {
    "botsort": ("botsort_uav.yaml", "botsort.yaml"),
    "bytetrack": ("bytetrack_uav.yaml", "bytetrack.yaml"),
}
_REID_WEIGHT_FILES: Dict[str, str] = {
    "osnet_ain_x1_0": "osnet_ain_x1_0_msmt17.pth",
    "osnet_x0_25": "osnet_x0_25_msmt17.pth",
}


def resolve_models_dir(models_dir: Optional[str | Path] = None) -> Path:
    """Resolve thư mục models/: tham số -> UAVEYES_MODELS_DIR -> PROJECT_ROOT/models -> CWD/models."""
    if models_dir is not None and str(models_dir).strip():
        return Path(models_dir).expanduser().resolve()
    env_dir = os.environ.get("UAVEYES_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    project_models = PROJECT_ROOT / "models"
    return project_models.resolve() if project_models.is_dir() else Path("models").resolve()


def resolve_configs_dir(configs_dir: Optional[str | Path] = None) -> Path:
    """Resolve thư mục configs/: tham số -> UAVEYES_CONFIGS_DIR -> PROJECT_ROOT/configs."""
    if configs_dir is not None and str(configs_dir).strip():
        return Path(configs_dir).expanduser().resolve()
    env_dir = os.environ.get("UAVEYES_CONFIGS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (PROJECT_ROOT / "configs").resolve()


def resolve_tracker_config(
    tracker_type: str = DEFAULT_TRACKER, configs_dir: Optional[str | Path] = None
) -> str:
    """Trả đường dẫn tuyệt đối tới YAML tracker UAV (fallback tên YAML Ultralytics nếu thiếu)."""
    key = str(tracker_type).strip().lower()
    if key not in _TRACKER_YAML_MAP:
        raise ValueError(f"Tracker '{tracker_type}' không hỗ trợ. Lựa chọn: {sorted(_TRACKER_YAML_MAP)}")
    uav_yaml, fallback_yaml = _TRACKER_YAML_MAP[key]
    candidate = resolve_configs_dir(configs_dir) / uav_yaml
    return str(candidate.resolve()) if candidate.is_file() else fallback_yaml


def resolve_reid_weights(
    arch: Optional[str] = None, models_dir: Optional[str | Path] = None
) -> Tuple[str, str]:
    """Trả cặp (arch_name, abs_weights_path) từ <models_dir>/reid."""
    reid_dir = resolve_models_dir(models_dir) / "reid"
    if arch is None or not str(arch).strip():
        ain_path = reid_dir / _REID_WEIGHT_FILES["osnet_ain_x1_0"]
        arch_name = "osnet_ain_x1_0" if ain_path.is_file() else "osnet_x0_25"
    else:
        arch_name = str(arch).strip()
        if arch_name not in _REID_WEIGHT_FILES:
            raise ValueError(f"Re-ID arch '{arch}' không hỗ trợ. Lựa chọn: {sorted(_REID_WEIGHT_FILES)}")
    return arch_name, str((reid_dir / _REID_WEIGHT_FILES[arch_name]).resolve())


# Typed Config Dataclasses (stdlib-only, không nạp torch/cv2/ultralytics/views)
@dataclass
class DetectorConfig:
    model: str = DEFAULT_MODEL
    conf: float = DEFAULT_CONF
    iou: float = DEFAULT_IOU
    imgsz: int = DEFAULT_IMGSZ
    device: str = DEFAULT_DEVICE
    use_fp16: bool = True
    end2end: bool = DEFAULT_END2END
    models_dir: Optional[str | Path] = None

    def __post_init__(self) -> None:
        if not (0.0 < float(self.conf) <= 1.0):
            raise ValueError(f"conf phải nằm trong (0, 1], nhận: {self.conf!r}")
        if not (0.0 < float(self.iou) <= 1.0):
            raise ValueError(f"iou phải nằm trong (0, 1], nhận: {self.iou!r}")
        if int(self.imgsz) < 64:
            raise ValueError(f"imgsz phải >= 64, nhận: {self.imgsz!r}")


@dataclass
class ReIDConfig:
    enabled: bool = True
    backend: str = DEFAULT_REID_BACKEND
    arch: str = DEFAULT_REID_ARCH
    attention_mode: str = "mini_attn"
    max_lost_sec: float = DEFAULT_MAX_LOST_SEC
    locked_lost_sec: float = DEFAULT_LOCKED_LOST_SEC
    update_interval: int = DEFAULT_REID_UPDATE_INTERVAL
    max_prototypes: int = DEFAULT_MAX_PROTOTYPES
    lock_focus_mode: str = DEFAULT_LOCK_FOCUS_MODE
    new_track_init_frames: int = DEFAULT_NEW_TRACK_INIT_FRAMES

    def __post_init__(self) -> None:
        if float(self.max_lost_sec) < 0.0 or float(self.locked_lost_sec) < 0.0:
            raise ValueError("max_lost_sec và locked_lost_sec phải >= 0")
        if int(self.update_interval) < 1 or int(self.max_prototypes) < 1 or int(self.new_track_init_frames) < 1:
            raise ValueError("update_interval, max_prototypes và new_track_init_frames phải >= 1")
        if str(self.backend).strip().lower() not in ("hybrid", "osnet", "hsv_legacy"):
            raise ValueError(f"ReID backend không hợp lệ: {self.backend!r}")
        if str(self.attention_mode).strip().lower() not in ("mini_attn", "legacy_top2"):
            raise ValueError(f"attention_mode không hợp lệ: {self.attention_mode!r}")
        self.lock_focus_mode = str(self.lock_focus_mode).strip().lower()
        if self.lock_focus_mode not in VALID_LOCK_FOCUS_MODES:
            raise ValueError(f"lock_focus_mode phải thuộc {VALID_LOCK_FOCUS_MODES}, nhận: {self.lock_focus_mode!r}")


@dataclass
class StabilizerConfig:
    enabled: bool = True
    min_cutoff: float = 1.2
    beta: float = 0.012
    max_hold_sec: float = 0.25
    occluded_hold_sec: float = 0.45
    locked_hold_sec: float = 0.50
    hold_drift_frames: int = 2
    coast_timeout_sec: float = DEFAULT_COAST_TIMEOUT_SEC

    def __post_init__(self) -> None:
        if float(self.min_cutoff) <= 0.0 or float(self.beta) < 0.0:
            raise ValueError("min_cutoff phải > 0 và beta phải >= 0")
        if min(self.max_hold_sec, self.occluded_hold_sec, self.locked_hold_sec, self.hold_drift_frames, self.coast_timeout_sec) < 0:
            raise ValueError("Các tham số hold/coast của StabilizerConfig phải >= 0")


_SHORTHAND_ROUTES: Dict[str, Tuple[str, str]] = {
    **{k: ("detector", k) for k in ("model", "conf", "iou", "imgsz", "device", "use_fp16", "end2end", "models_dir")},
    "use_memory": ("reid", "enabled"), "reid_enabled": ("reid", "enabled"),
    "reid_backend": ("reid", "backend"), "reid_arch": ("reid", "arch"), "reid_update_interval": ("reid", "update_interval"),
    **{k: ("reid", k) for k in ("attention_mode", "max_lost_sec", "locked_lost_sec", "update_interval", "max_prototypes", "lock_focus_mode", "new_track_init_frames")},
    "use_stabilizer": ("stabilizer", "enabled"), "stabilizer_enabled": ("stabilizer", "enabled"),
    **{k: ("stabilizer", k) for k in ("min_cutoff", "beta", "max_hold_sec", "occluded_hold_sec", "locked_hold_sec", "hold_drift_frames", "coast_timeout_sec")},
}
_PIPELINE_TOP_FIELDS = frozenset({"tracker", "ram_budget_mb", "include_masks", "configs_dir"})
_SUBCONFIG_TYPES = {"detector": DetectorConfig, "reid": ReIDConfig, "stabilizer": StabilizerConfig}


def _coerce_subconfig(value: Any, base: Any, cls_type: type) -> Any:
    if isinstance(value, cls_type):
        return replace(value)
    if isinstance(value, dict):
        return replace(base, **value)
    raise TypeError(f"Expected {cls_type.__name__} or dict, got {type(value).__name__}")


@dataclass
class PipelineConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    reid: ReIDConfig = field(default_factory=ReIDConfig)
    stabilizer: StabilizerConfig = field(default_factory=StabilizerConfig)
    tracker: str = DEFAULT_TRACKER
    ram_budget_mb: float = 4096.0
    include_masks: bool = False
    configs_dir: Optional[str | Path] = None

    def __post_init__(self) -> None:
        self.tracker = str(self.tracker).strip().lower()
        if not (0.0 < float(self.detector.conf) <= 1.0):
            raise ValueError(f"detector.conf phải nằm trong (0, 1], nhận: {self.detector.conf!r}")
        if int(self.detector.imgsz) < 64:
            raise ValueError(f"detector.imgsz phải >= 64, nhận: {self.detector.imgsz!r}")
        if float(self.ram_budget_mb) <= 0.0:
            raise ValueError(f"ram_budget_mb phải > 0, nhận: {self.ram_budget_mb!r}")
        if self.tracker not in ("botsort", "bytetrack"):
            raise ValueError(f"tracker phải là 'botsort' hoặc 'bytetrack', nhận: {self.tracker!r}")

    @classmethod
    def _apply_overrides(cls, base: PipelineConfig, overrides: Dict[str, Any]) -> PipelineConfig:
        subs = {k: replace(getattr(base, k)) for k in _SUBCONFIG_TYPES}
        for name, cls_type in _SUBCONFIG_TYPES.items():
            if name in overrides:
                subs[name] = _coerce_subconfig(overrides[name], subs[name], cls_type)
        top = {k: getattr(base, k) for k in _PIPELINE_TOP_FIELDS}
        sub_kw: Dict[str, Dict[str, Any]] = {k: {} for k in _SUBCONFIG_TYPES}
        unknown = []
        for key, val in overrides.items():
            if key in _SUBCONFIG_TYPES:
                continue
            if key in _PIPELINE_TOP_FIELDS:
                top[key] = val
            elif key in _SHORTHAND_ROUTES:
                sec, attr = _SHORTHAND_ROUTES[key]
                sub_kw[sec][attr] = val
            else:
                unknown.append(key)
        if unknown:
            raise TypeError(f"Tham số PipelineConfig không hợp lệ: {sorted(unknown)}")
        for name, kw in sub_kw.items():
            if kw:
                subs[name] = replace(subs[name], **kw)
        return cls(**subs, **top)

    @classmethod
    def default(cls, **overrides: Any) -> PipelineConfig:
        """Preset cấu hình chuẩn mặc định, hỗ trợ shorthand overrides."""
        return cls._apply_overrides(cls(), overrides)

    @classmethod
    def crowd(cls, **overrides: Any) -> PipelineConfig:
        """Preset môi trường đông người: yolo26n_seg_uav_v2 + BoT-SORT + Mini-Attn + bộ nhớ dài."""
        base = cls(
            detector=DetectorConfig(model="yolo26n_seg_uav_v2"),
            reid=ReIDConfig(enabled=True, attention_mode="mini_attn", max_lost_sec=60.0, locked_lost_sec=90.0),
            tracker="botsort",
        )
        return cls._apply_overrides(base, overrides)

    @classmethod
    def fast(cls, **overrides: Any) -> PipelineConfig:
        """Preset ưu tiên tốc độ: FP16, tắt xuất mask, giãn chu kỳ cập nhật Re-ID."""
        base = cls(detector=DetectorConfig(use_fp16=True), reid=ReIDConfig(update_interval=8), include_masks=False)
        return cls._apply_overrides(base, overrides)

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển sang dict thuần JSON-serializable."""
        det = asdict(self.detector)
        det["models_dir"] = str(det["models_dir"]) if det["models_dir"] is not None else None
        return {
            "detector": det, "reid": asdict(self.reid), "stabilizer": asdict(self.stabilizer),
            "tracker": self.tracker, "ram_budget_mb": self.ram_budget_mb,
            "include_masks": self.include_masks,
            "configs_dir": str(self.configs_dir) if self.configs_dir is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PipelineConfig:
        """Khởi tạo PipelineConfig từ dict lồng nhau hoặc shorthand dict."""
        if not isinstance(data, dict):
            raise TypeError(f"PipelineConfig.from_dict yêu cầu dict, nhận: {type(data).__name__}")
        return cls._apply_overrides(cls(), data)
