"""
Đóng gói bản bàn giao Portable ZIP cho UAV GCS Dashboard (Windows).
Gom toàn bộ mã nguồn sạch (src/, web/, configs/, launch_dashboard.py, track_drone.py, run.cmd, requirements.txt),
bộ trọng số YOLO26 Native NMS-Free (yolo26n_seg_uav, yolo26n_seg, yolo26n_merged) + OSNet Re-ID và G3_LiveView,
sau đó kiểm định toàn vẹn bằng ZipFile.testzip().
"""

from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent.parent

INCLUDE_FILES = [
    "README.md",
    "requirements.txt",
    "run.cmd",
    "run",
    "launch_dashboard.py",
    "track_drone.py",
    "scripts/open_g3.cmd",
    "models/yolo26n_seg_uav_v2/weights/best.pt",
    "models/yolo26n_seg_uav/weights/best.pt",
    "models/yolo26n_seg/weights/best.pt",
    "models/yolo26n_merged/weights/best.pt",
    "models/reid/osnet_ain_x1_0_msmt17.pth",
    "models/reid/osnet_x0_25_msmt17.pth",
]
INCLUDE_DIRS = [
    "configs",
    "src",
    "web",
]
G3_REQUIRED = ("Goggle 3 LiveView.exe", "Goggle 3 LiveView.dll", "ffmpeg/ffmpeg.exe")


def build_handoff_zip(output_path: Path, viewer_dir: Path = None, include_viewer: bool = True) -> Path:
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".new.zip")

    if include_viewer and viewer_dir is None:
        for candidate in (
            ROOT / "G3_LiveView",
            ROOT / "Drone_Dashboard_Ban_Giao" / "Drone_Dashboard" / "G3_LiveView",
        ):
            if all((candidate / req).is_file() for req in G3_REQUIRED):
                viewer_dir = candidate
                break

    if include_viewer and viewer_dir is not None:
        if not all((viewer_dir / req).is_file() for req in G3_REQUIRED):
            raise FileNotFoundError(f"Thư mục G3_LiveView không đầy đủ: {viewer_dir}")

    prefix = "UAV_GCS_Dashboard/"
    try:
        with ZipFile(tmp_path, "w", ZIP_DEFLATED, compresslevel=6) as zf:
            for rel in INCLUDE_FILES:
                fp = ROOT / rel
                if fp.is_file():
                    zf.write(fp, prefix + rel)

            for drel in INCLUDE_DIRS:
                dpath = ROOT / drel
                if not dpath.is_dir():
                    continue
                for fp in sorted(dpath.rglob("*")):
                    if fp.is_file() and "__pycache__" not in fp.parts and fp.suffix != ".pyc":
                        zf.write(fp, prefix + fp.relative_to(ROOT).as_posix())

            if include_viewer and viewer_dir is not None:
                for fp in sorted(viewer_dir.rglob("*")):
                    if fp.is_file():
                        zf.write(fp, prefix + "G3_LiveView/" + fp.relative_to(viewer_dir).as_posix())

        with ZipFile(tmp_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise OSError(f"Lỗi toàn vẹn ZIP tại tệp: {bad}")

        tmp_path.replace(output_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    return output_path


def main():
    cli = ArgumentParser(description="Đóng gói UAV GCS Dashboard Portable ZIP")
    cli.add_argument("--output", type=Path, default=ROOT / "local" / "UAV_GCS_Dashboard_Handoff.zip")
    cli.add_argument("--viewer", type=Path, default=None, help="Đường dẫn thư mục G3_LiveView (nếu có)")
    cli.add_argument("--no-viewer", action="store_true", help="Không đính kèm thư mục binary G3_LiveView")
    args = cli.parse_args()

    out = build_handoff_zip(args.output, viewer_dir=args.viewer, include_viewer=not args.no_viewer)
    print(f"[✓] Đã đóng gói thành công: {out} ({out.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
