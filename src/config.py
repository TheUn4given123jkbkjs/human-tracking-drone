"""
Cấu hình hệ thống UAV Human Tracking.
Tuân thủ nguyên tắc Dynamic Discovery (quét động mô hình từ thư mục models/).
"""

from pathlib import Path

# Thư mục gốc dự án, mô hình và kết quả (tách riêng Video và Biểu đồ Telemetry trong outputs/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path("models")
OUTPUTS_ROOT = Path("outputs")
DEFAULT_OUTPUT_DIR = OUTPUTS_ROOT / "videos"
DEFAULT_TELEMETRY_DIR = OUTPUTS_ROOT / "telemetry"

# Mô hình mặc định (YOLO26n Nano - Tối ưu thời gian thực >= 30-60 FPS)
DEFAULT_MODEL = "yolo26n_merged"

# Cấu hình Tracker có sẵn (ưu tiên cấu hình UAV cục bộ đồng bộ DEFAULT_CONF=0.20)
_BYTETRACK_UAV_CFG = PROJECT_ROOT / "configs" / "bytetrack_uav.yaml"
TRACKER_REGISTRY = {
    "bytetrack": str(_BYTETRACK_UAV_CFG) if _BYTETRACK_UAV_CFG.is_file() else "bytetrack.yaml",
    "botsort": "botsort.yaml"
}
DEFAULT_TRACKER = "bytetrack"

# Tham số mặc định của hệ thống
DEFAULT_CONF = 0.20
DEFAULT_IOU = 0.50
DEFAULT_IMGSZ = 640
DEFAULT_DEVICE = "0"
DEFAULT_END2END = True  # Bật thật nhánh one2one Native NMS-Free của YOLO26 (0 lần gọi torchvision.ops.nms)

# Cấu hình Tối ưu hóa Bộ nhớ Ngoại hình (Adaptive Event-Triggered Appearance Memory)
DEFAULT_ADAPTIVE_EXTRACTION = True
DEFAULT_FEATURE_UPDATE_INTERVAL = 3
DEFAULT_PROXIMITY_THRESH = 60.0    # Khoảng cách tâm pixel kích hoạt bảo vệ chống nhảy ID
DEFAULT_LOW_CONF_THRESH = 0.35     # Ngưỡng tin cậy kích hoạt khóa EMA chống ô nhiễm
DEFAULT_SIM_THRESH = 0.62          # Ngưỡng Cosine Similarity toàn phần (khi ở xa)
DEFAULT_PARTIAL_SIM_THRESH = 0.50  # Ngưỡng Part-Based Top-2/3 khi che khuất 1 phần ở gần vị trí cũ
DEFAULT_MAX_LOST_FRAMES = 60       # Fallback theo frame nếu không cung cấp đồng hồ dt
DEFAULT_MAX_LOST_SEC = 10.0        # Thời gian lưu vết tối đa theo đồng hồ thực cho track thường (giây)
DEFAULT_LOCKED_LOST_SEC = 30.0     # Thời gian lưu vết tối đa theo đồng hồ thực cho mục tiêu đang khóa (giây)

# Ngân hàng Prototype Đa Góc Nhìn (Diversity-Gated Add-Merge-Evict, WP22-WP23)
DEFAULT_MAX_PROTOTYPES = 10        # Số góc nhìn đại diện tối đa (K) cho mỗi track
DEFAULT_PROTO_DUP_THRESH = 0.85    # >= 0.85: trùng góc nhìn -> Merge EMA vào prototype gần nhất
DEFAULT_PROTO_MIN_THRESH = 0.45    # < 0.45: ngoại lai đột ngột -> Chặn không nạp
DEFAULT_PROTO_CLEAN_CONF = 0.40    # Clean-Only Gate: chỉ cập nhật prototype khi conf >= 0.40 & không chồng lấn
DEFAULT_PROTO_INTER_MARGIN = 0.05  # Inter-Track Margin Gate: giống chính mình hơn track active khác >= 0.05
DEFAULT_PROTO_CONSIST_SIM = 0.72   # 2-Frame Consistency Gate: góc nhìn mới phải ổn định 2 frame liên tiếp
