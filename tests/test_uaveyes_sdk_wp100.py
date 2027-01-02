"""
Kiểm thử đối kháng & chứng minh tương đương Bit-Exact cho thư viện `uaveyes` (`WP100–WP101`).
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_090216 = PROJECT_ROOT / "outputs" / "videos" / "gcs_yolo26n_coco_g3_20261209_090216.mp4"
VIDEO_215029 = PROJECT_ROOT / "outputs" / "videos" / "gcs_yolo26n_coco_camera_20261208_215029.mp4"


def test_uaveyes_package_ast_and_sloc() -> None:
    """Mọi tệp trong `uaveyes/` phải <= 250 SLOC, hàm <= 75d và 0 phụ thuộc Web/UI."""
    forbidden = ("src.views", "http.server", "matplotlib", "webbrowser")
    files = sorted((PROJECT_ROOT / "uaveyes").glob("*.py"))
    assert len(files) >= 4
    for p in files:
        src = p.read_text(encoding="utf-8")
        sloc = sum(1 for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))
        assert sloc <= 250, f"{p.name} vượt 250 SLOC: {sloc}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                span = int(node.end_lineno or node.lineno) - int(node.lineno) + 1
                assert span <= 75, f"{p.name}::{node.name} dài {span} dòng > 75"
            elif isinstance(node, ast.Import):
                for a in node.names:
                    assert not any(a.name.startswith(f) for f in forbidden), f"Cấm import {a.name} trong {p.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not any(mod.startswith(f) for f in forbidden), f"Cấm import {mod} trong {p.name}"


def test_uaveyes_import_is_lazy_and_ui_free(tmp_path: Path) -> None:
    """Chạy ở CWD ngoài repo: `import uaveyes` không nạp PyTorch/Ultralytics/CV2/UI."""
    code = (
        "import sys, json\n"
        "for bad in ('src.views', 'http.server', 'matplotlib', 'webbrowser'):\n"
        "    sys.modules[bad] = None\n"
        "import uaveyes\n"
        "from uaveyes import UAVEyesConfig, FrameResult, TrackObject, AimOffset, LockResult\n"
        "cfg = UAVEyesConfig.default()\n"
        "res = FrameResult(frame_idx=1, timestamp=1.0, dt=0.033, frame_size=(640, 360), state='live',\n"
        "    tracks=[TrackObject(track_id=1, bbox=(10, 20, 100, 200), conf=0.9, is_locked=True)],\n"
        "    active_ids=[1], reacquired_ids=[], locked_id=1,\n"
        "    aim_offset=AimOffset.from_bbox(1, (10, 20, 100, 200), 640, 360),\n"
        "    timings={'inf_ms': float('nan')})\n"
        "parsed = json.loads(res.to_json())\n"
        "assert parsed['timings']['inf_ms'] == 0.0\n"
        "assert -1.0 <= parsed['aim_offset']['dx'] <= 1.0\n"
        "heavy = [m for m in ('torch', 'ultralytics', 'cv2') if m in sys.modules]\n"
        "assert not heavy, f'Lazy import bị rò: {heavy}'\n"
        "print('LAZY_UI_FREE_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_UI_FREE_OK" in proc.stdout


def test_uaveyes_works_from_external_cwd_and_validates_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Chạy từ thư mục ngoài repo tìm đủ model & validate cấu hình nghiêm ngặt."""
    from uaveyes import UAVEyesConfig, UAVEyesEngine

    monkeypatch.chdir(tmp_path)
    models = UAVEyesEngine.list_models()
    assert "yolo26n_seg_uav_v2" in models
    assert Path(models["yolo26n_seg_uav_v2"]).is_file()

    cfg_crowd = UAVEyesConfig.crowd(attention_mode="legacy_top2", max_prototypes=6)
    cfg_rt = UAVEyesConfig.from_dict(cfg_crowd.to_dict())
    assert cfg_rt.reid.attention_mode == "legacy_top2"
    assert cfg_rt.reid.max_prototypes == 6

    with pytest.raises(ValueError):
        UAVEyesConfig.default(conf=1.5)
    with pytest.raises(ValueError):
        UAVEyesConfig.default(attention_mode="invalid_mode")
    with pytest.raises(ValueError):
        UAVEyesConfig.default(reid_backend="invalid_backend")


def test_uaveyes_config_propagates_to_memory_bank() -> None:
    """`attention_mode` và `max_prototypes` từ `UAVEyesConfig` phải đi suốt tới `AppearanceMemoryBank`."""
    from uaveyes import UAVEyesConfig, UAVEyesEngine

    cfg = UAVEyesConfig.default(attention_mode="legacy_top2", max_prototypes=6, device="cpu", use_fp16=False)
    with UAVEyesEngine(cfg) as engine:
        mb = engine._workflow.tracker.memory_bank
        assert mb is not None
        assert mb.attention_mode == "legacy_top2"
        assert mb.max_history == 6


def test_uaveyes_lifecycle_validation_and_no_thread_leak() -> None:
    """Kiểm tra biên frame lỗi, `lock/unlock/reset`, JSON sạch và 0 rò thread `GMEWorker`."""
    from uaveyes import UAVEyesConfig, UAVEyesEngine

    engine = UAVEyesEngine(UAVEyesConfig.fast(device="cpu", use_fp16=False))
    assert engine.lock(1).ok is False
    assert engine.lock(1).status == "NOT_OPEN"

    engine.open()
    try:
        with pytest.raises(ValueError):
            engine.process_frame(np.zeros((2, 2, 3), dtype=np.uint8))
        with pytest.raises(ValueError):
            engine.process_frame(np.zeros((64, 64), dtype=np.uint8))

        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        r1 = engine.process_frame(blank, dt=1.0 / 30.0)
        assert r1.frame_idx == 1
        assert r1.frame_size == (640, 360)
        parsed = json.loads(r1.to_json())
        assert parsed["frame_idx"] == 1
        assert engine.lock(-5).ok is False

        engine.reset()
        assert engine.get_status()["frame_idx"] == 0
        r2 = engine.process_frame(blank, dt=1.0 / 30.0)
        assert r2.frame_idx == 1
    finally:
        engine.close()

    leaked = [t.name for t in threading.enumerate() if "GMEWorker" in t.name]
    assert not leaked, f"Rò rỉ luồng nền sau close(): {leaked}"


@pytest.mark.parametrize("video_path", [VIDEO_090216, VIDEO_215029], ids=["090216", "215029"])
def test_uaveyes_push_vs_pull_bit_exact_on_real_video(video_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Push-Frame (`process_frame`) và Pull-Stream (`stream`) khớp 100% từng frame trên video thật (NMS = 0)."""
    if not video_path.is_file():
        pytest.skip(f"Không có video kiểm chứng cục bộ: {video_path}")
    import torchvision.ops as tv_ops
    from uaveyes import UAVEyesConfig, UAVEyesEngine

    nms_counter = {"calls": 0, "counting": False}
    orig_nms = tv_ops.nms

    def _spy_nms(*args, **kwargs):
        if nms_counter["counting"]:
            nms_counter["calls"] += 1
        return orig_nms(*args, **kwargs)

    monkeypatch.setattr(tv_ops, "nms", _spy_nms)
    max_f = 60

    # 1. Pull-Stream via uaveyes.stream()
    pull_ids = []
    pull_reid = 0
    pull_unique = 0
    eng_pull = UAVEyesEngine(UAVEyesConfig.default())
    try:
        for idx, res in enumerate(eng_pull.stream(video_path, max_frames=max_f), start=1):
            if idx == 1:
                nms_counter["counting"] = True
            pull_ids.append(list(res.active_ids))
            pull_reid = res.reid_total
            pull_unique = res.unique_total
            json.loads(res.to_json())
    finally:
        nms_counter["counting"] = False
        eng_pull.close()

    # 2. Push-Frame via external cv2.VideoCapture + uaveyes.process_frame()
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dt = 1.0 / max(1.0, float(fps))
    push_ids = []
    push_reid = 0
    push_unique = 0
    try:
        with UAVEyesEngine(UAVEyesConfig.default()) as eng_push:
            for idx in range(1, max_f + 1):
                ok, frame = cap.read()
                assert ok and frame is not None
                if idx == 2:
                    nms_counter["counting"] = True
                res = eng_push.process_frame(frame, dt=dt)
                push_ids.append(list(res.active_ids))
                push_reid = res.reid_total
                push_unique = res.unique_total
                json.loads(res.to_json())
    finally:
        nms_counter["counting"] = False
        cap.release()

    assert len(pull_ids) == max_f == len(push_ids)
    assert push_ids == pull_ids, "Lệch active_ids giữa Push-Frame và Pull-Stream!"
    assert push_unique == pull_unique
    assert push_reid == pull_reid
    assert nms_counter["calls"] == 0, f"Phát hiện gọi NMS sau warmup: {nms_counter['calls']}"


def test_benchmarks_ledger_integrity_and_nms_free() -> None:
    """Kho bằng chứng bất biến `benchmarks/` phải pass xác thực SHA-256 & NMS=0 bằng 1 lệnh."""
    script = PROJECT_ROOT / "benchmarks" / "build_paper_tables.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--verify-weights"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[OK] Verified" in proc.stdout
    assert "NMS=0" in proc.stdout


def test_web_uses_uaveyes_sdk_not_internal_ai_directly() -> None:
    """Web GCS (`web_view`, `session_controller`, `session_helpers`) phải đi qua `uaveyes`, cấm gọi thẳng lõi AI."""
    web_files = [
        PROJECT_ROOT / "src" / "views" / "web_view.py",
        PROJECT_ROOT / "src" / "controllers" / "session_controller.py",
        PROJECT_ROOT / "src" / "controllers" / "session_helpers.py",
    ]
    forbidden_modules = (
        "src.controllers.tracking_workflow",
        "src.controllers.workflow_types",
        "src.models.detector",
        "src.models.tracker",
    )
    for p in web_files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        imports_uaveyes = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "uaveyes" or a.name.startswith("uaveyes."):
                        imports_uaveyes = True
                    assert not any(a.name.startswith(fm) for fm in forbidden_modules), f"{p.name} gọi thẳng {a.name}!"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "uaveyes" or mod.startswith("uaveyes."):
                    imports_uaveyes = True
                assert not any(mod.startswith(fm) for fm in forbidden_modules), f"{p.name} gọi thẳng {mod}!"
        assert imports_uaveyes, f"{p.name} chưa import và dùng thư viện uaveyes!"
