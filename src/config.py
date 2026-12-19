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
