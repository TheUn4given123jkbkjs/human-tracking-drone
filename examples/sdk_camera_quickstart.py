"""
Ví dụ tích hợp nhanh thư viện `uaveyes` (Headless SDK — 0 giao diện Web/UI).

Chạy thử:
    python examples/sdk_camera_quickstart.py --mode push --source 0 --max-frames 60
    python examples/sdk_camera_quickstart.py --mode stream --source rtsp://192.168.0.215:8554/live --max-frames 120
"""

from __future__ import annotations

import argparse
import cv2

from uaveyes import UAVEyesConfig, UAVEyesEngine


def run_push_frame_example(source: int | str, max_frames: int) -> None:
    """Kiểu 1 (Push-Frame): Ứng dụng tự đọc camera và đẩy từng khung hình vào `uaveyes`."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được nguồn camera/video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dt = 1.0 / max(1.0, float(fps))
    try:
        with UAVEyesEngine(UAVEyesConfig.default()) as engine:
            for _ in range(max_frames):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                result = engine.process_frame(frame, dt=dt)
                if result.locked_id is None and result.tracks:
                    engine.lock(result.tracks[0].track_id)
                print(
                    f"[PUSH f={result.frame_idx:04d}] ids={result.active_ids} "
                    f"locked={result.locked_id} aim={result.aim_offset.to_dict() if result.aim_offset else None}"
                )
    finally:
        cap.release()


def run_pull_stream_example(source: int | str, max_frames: int) -> None:
    """Kiểu 2 (Pull-Stream): Giao `uaveyes` tự đọc webcam / RTSP / file video."""
    engine = UAVEyesEngine(UAVEyesConfig.default())
    try:
        for result in engine.stream(source, max_frames=max_frames):
            if result.locked_id is None and result.tracks:
                engine.lock(result.tracks[0].track_id)
            print(
                f"[STREAM f={result.frame_idx:04d}] ids={result.active_ids} "
                f"locked={result.locked_id} fps={result.fps:.1f}"
            )
    finally:
        engine.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="uaveyes SDK Quickstart")
    parser.add_argument("--mode", choices=("push", "stream"), default="push")
    parser.add_argument("--source", default="0", help="Camera index (0), RTSP URL, or video path")
    parser.add_argument("--max-frames", type=int, default=60)
    args = parser.parse_args()
    src: int | str = int(args.source) if str(args.source).isdigit() else str(args.source)
    if args.mode == "push":
        run_push_frame_example(src, args.max_frames)
    else:
        run_pull_stream_example(src, args.max_frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
