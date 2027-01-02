"""
Kiểm thử miền Web GCS Server, Debug Monitor Server, Đa Ngôn Ngữ i18n & Đóng gói Portable ZIP:
  1. `test_web_dashboard_end_to_end_mjpeg_and_click_to_lock`
  2. `test_web_i18n_keys_complete`
  3. `test_package_handoff_zip_integrity`
  4. `test_debug_dashboard_separate_server_and_outputs`
"""

import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.config import DEFAULT_OUTPUT_DIR, DEFAULT_TELEMETRY_DIR
from src.models.c2.protocol import DroneFlightState
from src.views.debug_view import BBoxTelemetryStore, create_debug_server
from src.views.web_view import create_dashboard_server

_DIRECT_OPENER = build_opener(ProxyHandler({}))


def test_web_dashboard_end_to_end_mjpeg_and_click_to_lock():
    """Kiểm chứng Web GCS Server + 7 module JS + chặn path-traversal + MJPEG + Click-to-Lock + 403 Origin."""
    server = create_dashboard_server(port=0)
    base_url = server.url
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    def get_json(path):
        with _DIRECT_OPENER.open(base_url + path, timeout=5) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    def post_json(path, payload=None, origin=None):
        data = json.dumps(payload or {}).encode("utf-8")
        req = Request(
            base_url + path,
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Origin": origin if origin is not None else base_url,
            },
        )
        with _DIRECT_OPENER.open(req, timeout=10) as r:
            raw = r.read()
            return r.status, (json.loads(raw.decode("utf-8")) if raw else None)

    try:
        code, ident = get_json("/api/identity")
        assert code == 200 and ident["app"] == "drone-dashboard"
        code, models = get_json("/api/models")
        assert code == 200 and "yolo26n_merged" in models["models"]
        code, videos = get_json("/api/videos")
        assert code == 200 and len(videos["videos"]) >= 1
        with _DIRECT_OPENER.open(base_url + "/", timeout=5) as r:
            html = r.read().decode("utf-8")
            assert "Drone Dashboard" in html

        # Kiểm chứng phục vụ đủ 7 tệp JS modular và chặn path-traversal 404
        for js_name in ("geometry.js", "i18n.js", "demo_player.js", "map_planner.js", "video_ai.js", "drone_c2.js", "dashboard.js"):
            with _DIRECT_OPENER.open(f"{base_url}/{js_name}", timeout=5) as r:
                assert r.status == 200 and len(r.read()) > 100
        trav_blocked = False
        try:
            _DIRECT_OPENER.open(base_url + "/../launch_dashboard.py", timeout=5)
        except HTTPError as he:
            trav_blocked = (he.code == 404)
        assert trav_blocked

        blocked = False
        try:
            post_json("/api/drone/connect", {"mode": "mock"}, origin="http://evil.example")
        except HTTPError as he:
            blocked = (he.code == 403)
        assert blocked, "Server phải trả 403 khi Origin không khớp!"

        code, _ = post_json("/api/camera/start", {
            "source_type": "file",
            "source": "data/gettyimages-2281108543-640_adpp.mp4",
            "model": "yolo26n_merged",
            "use_memory": True,
            "record": False,
        })
        assert code == 200

        deadline = time.monotonic() + 20.0
        cam = {}
        while time.monotonic() < deadline:
            _, cam = get_json("/api/camera")
            if cam.get("state") == "live" and cam.get("people", 0) > 0:
                break
            time.sleep(0.25)
        assert cam.get("state") == "live" and cam.get("people", 0) > 0
        assert cam.get("fps", 0) > 0

        with _DIRECT_OPENER.open(base_url + "/api/stream", timeout=5) as resp:
            assert "multipart/x-mixed-replace" in resp.headers.get("Content-Type", "")
            chunk = resp.read(4096)
            assert b"--frame" in chunk and b"\xff\xd8" in chunk

        # Click-to-Lock hoạt động trực tiếp qua uaveyes ngay cả khi CHƯA kết nối Drone C2
        dets0 = list(server.worker._last_detections)
        fw0, fh0 = server.worker._frame_size
        assert dets0 and fw0 > 0 and fh0 > 0
        x1, y1, x2, y2 = dets0[0]["bbox"]
        nx0, ny0 = ((x1 + x2) / 2.0) / fw0, ((y1 + y2) / 2.0) / fh0
        code, local_lock = post_json("/api/target/click", {"norm_x": nx0, "norm_y": ny0})
        assert code == 200 and local_lock["ok"] is True
        assert local_lock["drone"]["connected"] is False
        assert local_lock["drone"]["locked_target_id"] == dets0[0]["track_id"]
        assert local_lock["drone"]["fsm_state"] == DroneFlightState.TARGET_LOCKED.value
        code, local_unlock = post_json("/api/target/unlock", {"reason": "LOCAL_TEST_DONE"})
        assert code == 200 and local_unlock["ok"] is True
        assert local_unlock["drone"]["locked_target_id"] is None

        code, dconn = post_json("/api/drone/connect", {"mode": "mock"})
        assert code == 200 and dconn["connected"] is True

        dets = list(server.worker._last_detections)
        fw, fh = server.worker._frame_size
        assert dets and fw > 0 and fh > 0
        x1, y1, x2, y2 = dets[0]["bbox"]
        norm_x = ((x1 + x2) / 2.0) / fw
        norm_y = ((y1 + y2) / 2.0) / fh

        code, lock_res = post_json("/api/target/click", {"norm_x": norm_x, "norm_y": norm_y})
        assert code == 200 and lock_res["ok"] is True
        assert lock_res["ack"]["status"] == "ACK_OK"
        assert lock_res["drone"]["fsm_state"] == DroneFlightState.TARGET_LOCKED.value
        assert lock_res["drone"]["locked_target_id"] == dets[0]["track_id"]

        code, unlock_res = post_json("/api/target/unlock", {"reason": "TEST_DONE"})
        assert code == 200 and unlock_res["ok"] is True
        assert unlock_res["drone"]["fsm_state"] == DroneFlightState.SEARCH_ALL_IDS.value
        assert unlock_res["drone"]["locked_target_id"] is None

        post_json("/api/camera/stop")
    finally:
        server.shutdown_flag.set()
        server.worker.shutdown()
        server.shutdown()
        server.server_close()


def test_web_i18n_keys_complete():
    """Kiểm tra 100% key data-i trong web/index.html có đủ bản dịch VI, EN, CS trong web/i18n.js."""
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "i18n.js").read_text(encoding="utf-8")
    keys = set(re.findall(r'data-i="([^"]+)"', html))
    assert len(keys) >= 25

    for lang_block in ("  vi: {", "  en: {", "  cs: {"):
        start = js.index(lang_block)
        end = js.index("\n  }", start)
        section = js[start:end]
        missing = [k for k in sorted(keys) if f"{k}:" not in section]
        assert not missing, f"Ngôn ngữ {lang_block} thiếu key i18n: {missing}"


def test_package_handoff_zip_integrity():
    """Kiểm chứng deploy/package_handoff.py xuất ZIP hợp lệ và vượt qua testzip()."""
    from deploy.package_handoff import build_handoff_zip

    tmp_zip = ROOT / "local" / "test_handoff_verify.zip"
    if tmp_zip.exists():
        tmp_zip.unlink()
    try:
        out = build_handoff_zip(tmp_zip, include_viewer=False)
        assert out.is_file() and out.stat().st_size > 100_000
        with ZipFile(out, "r") as zf:
            assert zf.testzip() is None
            names = set(zf.namelist())
            for req in (
                "UAV_GCS_Dashboard/run.cmd",
                "UAV_GCS_Dashboard/launch_dashboard.py",
                "UAV_GCS_Dashboard/configs/botsort_uav.yaml",
                "UAV_GCS_Dashboard/src/views/web_view.py",
                "UAV_GCS_Dashboard/src/controllers/tracking_workflow.py",
                "UAV_GCS_Dashboard/src/models/c2/transports.py",
                "UAV_GCS_Dashboard/web/index.html",
                "UAV_GCS_Dashboard/web/i18n.js",
                "UAV_GCS_Dashboard/models/yolo26n_merged/weights/best.pt",
            ):
                assert req in names, f"ZIP bàn giao thiếu tệp: {req}"
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()


def test_debug_dashboard_separate_server_and_outputs():
    """Kiểm chứng src/views/debug_view.py chạy độc lập và tách outputs/videos vs outputs/telemetry."""
    assert str(DEFAULT_OUTPUT_DIR).replace("\\", "/") == "outputs/videos"
    assert str(DEFAULT_TELEMETRY_DIR).replace("\\", "/") == "outputs/telemetry"

    store = BBoxTelemetryStore()
    store.start_session("unit_test_dbg", model="yolo26n_merged", source_type="file")
    for fi in range(1, 16):
        raw = [{"track_id": 1, "bbox": (100.0 + fi * 2, 120.0, 140.0 + fi * 2, 200.0)}] if fi % 4 != 0 else []
        stab = [{
            "track_id": 1,
            "bbox": (100.0 + fi * 2, 120.0, 140.0 + fi * 2, 200.0),
            "raw_bbox": raw[0]["bbox"] if raw else None,
            "is_forward_fill": not bool(raw),
            "flagged_spike": (fi == 7),
        }]
        store.record_frame(
            fi, raw, stab,
            {"state": "live", "fps": 25.0, "locked_id": 1},
            layer_metrics={"step_dt_ms": 40.0, "cam_dx": 2.0, "cam_dy": -1.0, "pan_mag": 2.2, "inf_ms": 14.0, "track_ms": 0.4, "encode_ms": 2.1, "mem_active": 1, "mem_lost": 0, "proto_total": 2},
            layer4_events=[{"type": "REMAP_CHANGE", "f": fi, "detail": "raw#2 đổi #1→#3"}] if fi == 10 else [],
            prototype_bank={"1": {"status": "active", "count": 2, "prototypes": [{"idx": 0, "anchor_frame": 1, "count": 5, "mode": "vertical"}, {"idx": 1, "anchor_frame": 8, "count": 2, "mode": "vertical"}]}},
        )

    dbg = create_debug_server(store=store, port=0)
    t = threading.Thread(target=dbg.serve_forever, daemon=True)
    t.start()
    exported_files = []
    try:
        with _DIRECT_OPENER.open(dbg.url + "/api/identity", timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["app"] == "debug-dashboard"
        with _DIRECT_OPENER.open(dbg.url + "/", timeout=5) as r:
            assert "BBOX Flagging Monitor" in r.read().decode("utf-8")
        with _DIRECT_OPENER.open(dbg.url + "/api/telemetry?limit=50&event_filter=REMAP", timeout=5) as r:
            snap = json.loads(r.read().decode("utf-8"))
            assert snap["total_frames"] == 15
            assert snap["ff_events"] == 3 and snap["spike_events"] == 1
            assert snap["selected_ids"] == [1]
            assert snap["layers_latest"]["l3_yolo"]["inf_ms"] == 14.0
            assert snap["session_event_total"] == 1 and len(snap["session_events"]) == 1
            assert snap["event_counts"]["REMAP_CHANGE"] == 1
            assert snap["prototype_bank"]["1"]["prototypes"][1]["anchor_frame"] == 8

        req = Request(
            dbg.url + "/api/telemetry/export",
            data=json.dumps({"save_png": True}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "Origin": dbg.url},
        )
        with _DIRECT_OPENER.open(req, timeout=15) as r:
            exp = json.loads(r.read().decode("utf-8"))
            assert exp["ok"] is True
            jp, pp = Path(exp["json_path"]), Path(exp["png_path"])
            assert jp.is_file() and "outputs" in str(jp) and "telemetry" in str(jp)
            assert pp.is_file() and pp.stat().st_size > 5000
            exported_files.extend([jp, pp])
    finally:
        dbg.shutdown()
        dbg.server_close()
        for f in exported_files:
            if f.exists():
                f.unlink()
