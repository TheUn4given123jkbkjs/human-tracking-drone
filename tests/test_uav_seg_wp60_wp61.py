"""
Bộ kiểm thử tự động Pha 3 (`WP60` & `WP61` — Mô hình Phân đoạn Chuyên biệt UAV `yolo26n_seg_uav`):
  1. `test_wp60_default_model_priority_hud_i18n_and_handoff_zip`
  2. `test_wp61_yolo26n_seg_uav_artifact_sha256_and_web_api_default`
  3. `test_wp61_yolo26n_seg_uav_native_nms_free_mask_reid_and_clean_gate`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import threading
import traceback
from urllib.request import ProxyHandler, build_opener
from zipfile import ZipFile

import cv2
import numpy as np
import torchvision.ops

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.package_handoff import INCLUDE_FILES, build_handoff_zip
from src.config import DEFAULT_MODEL
from src.models.detector import UAVDetector
from src.models.tracker import UAVTracker
from src.views.overlay_view import TrackingVisualizer
from src.views.web_view import create_dashboard_server

_DIRECT_OPENER = build_opener(ProxyHandler({}))


def test_wp60_default_model_priority_hud_i18n_and_handoff_zip():
    """Kiểm chứng ưu tiên `DEFAULT_MODEL == 'yolo26n_seg_uav_v2'` (giữ song song v1), HUD `[:18]`, nhãn `VI/EN/CS` và đóng gói ZIP."""
    assert DEFAULT_MODEL == "yolo26n_seg_uav_v2"
    assert "models/yolo26n_seg_uav_v2/weights/best.pt" in INCLUDE_FILES
    assert "models/yolo26n_seg_uav/weights/best.pt" in INCLUDE_FILES

    # Kiểm tra i18n phẳng VI / EN / CS cho 4 mô hình trong web/i18n.js & web/video_ai.js
    i18n_js = (ROOT / "web" / "i18n.js").read_text(encoding="utf-8")
    video_js = (ROOT / "web" / "video_ai.js").read_text(encoding="utf-8")
    for lang_hdr in ("  vi: {", "  en: {", "  cs: {"):
        s_idx = i18n_js.index(lang_hdr)
        e_idx = i18n_js.index("\n  }", s_idx)
        blk = i18n_js[s_idx:e_idx]
        for k in ("mdlSegUavV2:", "mdlSegUav:", "mdlSegCoco:", "mdlBoxUav:"):
            assert k in blk, f"Thiếu khóa {k} trong khối ngôn ngữ {lang_hdr}"
    assert "yolo26n_seg_uav_v2: 'mdlSegUavV2'" in video_js
    assert "yolo26n_seg_uav: 'mdlSegUav'" in video_js

    # Kiểm chứng HUD vẽ trọn tên 'yolo26n_seg_uav_v2' (18 ký tự <= [:18]) không lỗi
    vis = TrackingVisualizer()
    canvas = np.zeros((240, 360, 3), dtype=np.uint8)
    out = vis.draw_hud(
        canvas,
        model_name="yolo26n_seg_uav_v2",
        tracker_name="botsort",
        fps=42.5,
        inference_ms=3.4,
        postprocess_ms=1.1,
        active_count=4,
        unique_total=4,
        reacquired_total=1,
        locked_id=1,
    )
    assert out.shape == (240, 360, 3) and int(out[:95, :255].sum()) > 0

    # Kiểm chứng Portable ZIP đính kèm song song cả v2 và v1
    tmp_zip = ROOT / "local" / "test_wp60_uav_seg_handoff.zip"
    tmp_zip.unlink(missing_ok=True)
    try:
        built = build_handoff_zip(tmp_zip, include_viewer=False)
        with ZipFile(built, "r") as zf:
            assert zf.testzip() is None
            names = set(zf.namelist())
            assert "UAV_GCS_Dashboard/models/yolo26n_seg_uav_v2/weights/best.pt" in names
            assert "UAV_GCS_Dashboard/models/yolo26n_seg_uav/weights/best.pt" in names
    finally:
        tmp_zip.unlink(missing_ok=True)


def test_wp61_yolo26n_seg_uav_artifact_sha256_and_web_api_default():
    """Đối chiếu toàn vẹn `SHA-256` cả v1 (`eval_summary.json`) & v2 (`eval_summary_v2.json`) và kiểm tra `/api/models`."""
    for mdl_name, sum_name, rows_key in (
        ("yolo26n_seg_uav", "eval_summary.json", "benchmark_3way"),
        ("yolo26n_seg_uav_v2", "eval_summary_v2.json", "benchmark_4way_5domain"),
    ):
        mdl_dir = ROOT / "models" / mdl_name
        best_pt = mdl_dir / "weights" / "best.pt"
        eval_json = mdl_dir / sum_name
        assert best_pt.is_file() and eval_json.is_file()
        meta = json.loads(eval_json.read_text(encoding="utf-8"))
        sha_actual = hashlib.sha256(best_pt.read_bytes()).hexdigest()
        assert sha_actual == meta["best_pt_sha256"], f"{mdl_name} lệch SHA-256 so với biên bản kiểm định Colab!"
        assert meta["head_type"] == "Segment26" and meta["nc"] == 1
        assert all(r["nms_calls"] == 0 for r in meta[rows_key])

    srv = create_dashboard_server(port=0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with _DIRECT_OPENER.open(srv.url + "/api/models", timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["default"] == "yolo26n_seg_uav_v2"
            assert payload["models"][0] == "yolo26n_seg_uav_v2"
            assert "yolo26n_seg_uav" in payload["models"]
    finally:
        srv.shutdown_flag.set()
        srv.worker.shutdown()
        srv.shutdown()
        srv.server_close()


def test_wp61_yolo26n_seg_uav_native_nms_free_mask_reid_and_clean_gate():
    """
    Kiểm chứng `UAVDetector('yolo26n_seg_uav')` + `UAVTracker` chạy `Segment26` (`nc=1`, `person_classes is None`,
    `nms_calls == 0`), sinh mặt nạ thực trên video UAV góc cao và `vis_ratio` P0 không chặn oan `is_clean`.
    """
    orig_nms = torchvision.ops.nms
    nms_cnt = {"n": 0}

    def _spy_nms(*a, **k):
        if any("warmup" in fr.name for fr in traceback.extract_stack()):
            return orig_nms(*a, **k)
        nms_cnt["n"] += 1
        return orig_nms(*a, **k)

    torchvision.ops.nms = _spy_nms
    try:
        det = UAVDetector("yolo26n_seg_uav", use_fp16=True, end2end=True)
        head = det.model.model.model[-1]
        assert type(head).__name__ == "Segment26"
        assert det.model.model.nc == 1
        assert det.person_classes is None

        cap = cv2.VideoCapture(str(ROOT / "data" / "gettyimages-2272676305-640_adpp.mp4"))
        ok1, fr1 = cap.read()
        ok2, fr2 = cap.read()
        cap.release()
        assert ok1 and ok2 and fr1 is not None and fr2 is not None

        trk = UAVTracker(det, tracker_type="botsort", use_memory=True, reid_arch="osnet_ain_x1_0")
        _ = trk.track(fr1, frame_idx=1, dt=0.04)  # warmup
        nms_cnt["n"] = 0
        res = trk.track(fr2, frame_idx=2, dt=0.04)
        assert nms_cnt["n"] == 0, f"yolo26n_seg_uav vi phạm Native NMS-Free: nms_calls={nms_cnt['n']}"

        proc = res.memory_processed
        assert len(proc) >= 5, f"Kỳ vọng phát hiện >= 5 người góc cao trên 2272676305, thực tế {len(proc)}"
        assert any(p.get("mask") is not None for p in proc), "Phải trích xuất được ROI instance mask cho từng track!"
        assert any(p.get("is_clean", False) for p in proc), "Bản vá P0 vis_ratio phải cho phép track sạch vượt cổng is_clean!"

        # Kiểm chứng đồng thời yolo26n_seg_uav_v2 (Pha 4 — Segment26 nc=1, nms_calls == 0, mask + is_clean)
        det_v2 = UAVDetector("yolo26n_seg_uav_v2", use_fp16=True, end2end=True)
        assert type(det_v2.model.model.model[-1]).__name__ == "Segment26"
        assert det_v2.model.model.nc == 1 and det_v2.person_classes is None
        trk_v2 = UAVTracker(det_v2, tracker_type="botsort", use_memory=True, reid_arch="osnet_ain_x1_0")
        _ = trk_v2.track(fr1, frame_idx=1, dt=0.04)
        nms_cnt["n"] = 0
        res_v2 = trk_v2.track(fr2, frame_idx=2, dt=0.04)
        assert nms_cnt["n"] == 0, f"yolo26n_seg_uav_v2 vi phạm Native NMS-Free: nms_calls={nms_cnt['n']}"
        proc_v2 = res_v2.memory_processed
        assert len(proc_v2) >= 5 and any(p.get("mask") is not None for p in proc_v2) and any(p.get("is_clean", False) for p in proc_v2)
    finally:
        torchvision.ops.nms = orig_nms
