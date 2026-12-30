"""
=============================================================================
 CLI ENTRYPOINT: UAV HUMAN TRACKING SYSTEM (MVC Architecture)
=============================================================================
"""

import argparse
import importlib.util
from pathlib import Path
import sys

from src.config import (
    DEFAULT_CONF,
    DEFAULT_DEVICE,
    DEFAULT_IMGSZ,
    DEFAULT_IOU,
    DEFAULT_MODEL,
    DEFAULT_TRACKER,
)
from src.controllers.cli_controller import UAVTrackingPipeline
from src.models.detector import UAVDetector
from src.models.tracker import UAVTracker
from src.views.overlay_view import LiveOpenCVPreview, TrackingVisualizer

_DEFAULT_SAMPLE_SRC = "data/gettyimages-1345327468-640_adpp.mp4"


def print_available_models() -> None:
    """In danh sách các mô hình có sẵn trong thư mục `models/`."""
    print("=" * 80)
    print("🤖 DANH SÁCH MÔ HÌNH HỢP LỆ (QUÉT TỰ ĐỘNG TỪ THƯ MỤC 'models/'):")
    print("=" * 80)
    models = UAVDetector.list_models()
    if not models:
        print("  [!] Không tìm thấy mô hình nào chứa weights/best.pt trong 'models/'.")
    else:
        for name, p in models.items():
            size_mb = Path(p).stat().st_size / (1024 * 1024)
            print(f"  • {name:<25} | Kích thước: {size_mb:>5.1f} MB | {p}")
    print("-" * 80)
    print("💡 CÁCH GỌI LỆNH CHUẨN XÁC:")
    print("   python track_drone.py                               # Chạy mặc định")
    print("   python track_drone.py --model yolo26n_merged        # Drone Onboard Model")
    print("   python track_drone.py --model yolo26s_merged        # Ground Station High-Accuracy")
    print("=" * 80)


def _add_model_and_stream_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Tên thư mục mô hình trong models/ hoặc file .pt")
    parser.add_argument("--list-models", action="store_true", help="Liệt kê các mô hình có sẵn trong 'models/' và thoát")
    parser.add_argument("--tracker", type=str, default=DEFAULT_TRACKER, choices=["bytetrack", "botsort"], help="Thuật toán bám vết")
    parser.add_argument("--source", type=str, default=_DEFAULT_SAMPLE_SRC, help="Nguồn video: .mp4, camera index, 'g3', hoặc rtsp://...")
    parser.add_argument("--stream-type", type=str, default="auto", help="Giao thức nguồn: 'auto' | 'g3' | 'camera' | 'rtsp' | 'file'")
    parser.add_argument("--receiver-module", type=str, default=None, help="Đường dẫn file Python chứa Stream Receiver tùy biến")
    parser.add_argument("--record-fps", type=float, default=None, help="FPS khi ghi video đầu ra")
    parser.add_argument("--out", type=str, default=None, help="Đường dẫn file/thư mục lưu video kết quả")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Ngưỡng tin cậy phát hiện")
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU, help="Ngưỡng IoU cho tracking association")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="Kích thước ảnh đầu vào (640, 960, 1280)")
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE, help="Thiết bị tính toán: '0' (GPU) hoặc 'cpu'")


def _add_memory_and_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--step", type=int, default=1, help="Bước nhảy frame: 1 = Full FPS, 2 = Half-rate")
    parser.add_argument("--trail", action=argparse.BooleanOptionalAction, default=False, help="Hiện/Ẩn vệt đường quỹ đạo")
    parser.add_argument("--memory", action=argparse.BooleanOptionalAction, default=True, help="Bật/Tắt Appearance Memory Bank")
    parser.add_argument("--adaptive-memory", action=argparse.BooleanOptionalAction, default=True, help="Bật/Tắt trích xuất thích ứng")
    parser.add_argument("--feat-interval", type=int, default=None, help="Tần suất làm mới đặc trưng định kỳ")
    parser.add_argument("--sim-thresh", type=float, default=None, help="Ngưỡng Cosine Similarity để Re-ID")
    parser.add_argument("--reid-backend", type=str, default="hybrid", choices=["hybrid", "osnet", "hsv_legacy"], help="Backend Re-ID")
    parser.add_argument("--max-lost-frames", type=int, default=60, help="Số frame tối đa lưu vết mục tiêu mất dấu")
    parser.add_argument("--max-frames", type=int, default=None, help="Giới hạn số frame kiểm thử")
    parser.add_argument("--view", action=argparse.BooleanOptionalAction, default=None, help="Bật/Tắt cửa sổ xem trực tiếp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="UAV Human Tracking System — MVC Architecture",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_model_and_stream_args(parser)
    _add_memory_and_runtime_args(parser)
    return parser.parse_args()


def _load_custom_receiver_module(module_path: str) -> None:
    p = Path(module_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"[!] Không tìm thấy file module receiver: {module_path}")
    spec = importlib.util.spec_from_file_location(p.stem, p)
    if spec is None or spec.loader is None:
        raise ImportError(f"[!] Không thể nạp spec cho module receiver: {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(f"[+] Đã nạp thành công module receiver: {module_path}")


def main() -> None:
    args = parse_args()
    if args.receiver_module:
        _load_custom_receiver_module(args.receiver_module)
    if args.list_models:
        print_available_models()
        sys.exit(0)

    if args.source == _DEFAULT_SAMPLE_SRC:
        if args.stream_type == "camera":
            args.source = "0"
        elif args.stream_type == "g3":
            args.source = "g3"
        elif args.stream_type == "rtsp":
            raise ValueError("[!] Khi dùng '--stream-type rtsp', hãy truyền URL qua '--source rtsp://...'.")

    detector = UAVDetector(model_path=args.model, conf_thresh=args.conf, iou_thresh=args.iou, imgsz=args.imgsz, device=args.device)
    tracker = UAVTracker(
        detector=detector, tracker_type=args.tracker, use_memory=args.memory, similarity_thresh=args.sim_thresh,
        max_lost_frames=args.max_lost_frames, adaptive_extraction=args.adaptive_memory,
        feature_update_interval=args.feat_interval, reid_backend=args.reid_backend,
    )
    visualizer = TrackingVisualizer(max_trail_len=35, show_trail=args.trail)
    pipeline = UAVTrackingPipeline(
        detector=detector,
        tracker=tracker,
        visualizer=visualizer,
        frame_step=args.step,
        preview_factory=LiveOpenCVPreview,
    )

    src_str = str(args.source).strip().lower()
    is_live = (
        src_str.isdigit()
        or src_str in ("g3", "goggles3", "goggle3", "goggles_3")
        or str(args.stream_type).lower() in ("g3", "camera", "rtsp")
        or any(src_str.startswith(p) for p in ("rtsp://", "rtsps://", "udp://", "http://", "https://"))
    )
    pipeline.run_video(
        source_path=args.source, output_path=args.out, max_frames=args.max_frames,
        view=is_live if args.view is None else args.view, stream_type=args.stream_type, record_fps=args.record_fps,
    )


if __name__ == "__main__":
    main()
