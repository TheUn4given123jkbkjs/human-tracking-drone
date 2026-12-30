"""
Bộ kiểm thử kiến trúc MVC 3 tầng, Luồng Nghiệp Vụ Headless Độc Lập Không Cần Web (`TrackingWorkflow`),
Vá rò cache không mask của BoT-SORT & Đóng gói Portable ZIP / PNG Độc lập (`WP51` – `WP57`):
  1. `test_mvc_one_way_ast_dependency_boundary_and_code_limits`
  2. `test_headless_tracking_workflow_standalone_without_web_or_http`
  3. `test_botsort_unmasked_precomputed_feats_never_contaminate_mask_reid_gallery`
  4. `test_portable_handoff_zip_and_standalone_png_export_without_scripts`
"""

import ast
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _count_sloc(src_text: str) -> int:
    """Đếm SLOC thực (bỏ dòng trống, dòng comment `#` và docstring độc lập)."""
    tree = ast.parse(src_text)
    doc_lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    for ln in range(node.body[0].lineno, (node.body[0].end_lineno or node.body[0].lineno) + 1):
                        doc_lines.add(ln)
    cnt = 0
    for idx, line in enumerate(src_text.splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("#") or idx in doc_lines:
            continue
        cnt += 1
    return cnt


def test_mvc_one_way_ast_dependency_boundary_and_code_limits():
    """
    1. Quét AST 100% `src/models/**` & `src/controllers/**`: cấm tuyệt đối mọi import sang
       `src.views`, `http.server`, `webbrowser`, `matplotlib` và xác nhận 0 tệp facade cũ trong `src/`.
    2. Quét SLOC & độ dài hàm trên toàn bộ mã sản xuất (`src/**`, entrypoints, scripts chính):
       0 tệp > 450 SLOC, 0 hàm > 75 dòng.
    """
    assert sorted(p.name for p in (ROOT / "src").glob("*.py")) == ["__init__.py", "config.py"], (
        "Phát hiện tệp facade tồn dư ở thư mục gốc `src/`!"
    )
    forbidden_prefixes = (
        "src.views",
        "http.server",
        "http",
        "webbrowser",
        "matplotlib",
    )

    boundary_violations = []
    for sub in ("models", "controllers"):
        for py_path in sorted((ROOT / "src" / sub).rglob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if any(alias.name == p or alias.name.startswith(p + ".") for p in forbidden_prefixes):
                            boundary_violations.append(f"{py_path.relative_to(ROOT)}:{node.lineno} import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if any(node.module == p or node.module.startswith(p + ".") for p in forbidden_prefixes):
                        boundary_violations.append(f"{py_path.relative_to(ROOT)}:{node.lineno} from {node.module}")
    assert not boundary_violations, f"Vi phạm biên kiến trúc MVC 1 chiều: {boundary_violations}"

    prod_files = [
        *sorted((ROOT / "src").rglob("*.py")),
        ROOT / "launch_dashboard.py",
        ROOT / "track_drone.py",
        *sorted((ROOT / "scripts").glob("*.py")),
    ]
    sloc_violations = []
    fn_violations = []
    for py_path in prod_files:
        txt = py_path.read_text(encoding="utf-8")
        sloc = _count_sloc(txt)
        if sloc > 450:
            sloc_violations.append(f"{py_path.relative_to(ROOT)} ({sloc} SLOC > 450)")
        tree = ast.parse(txt, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno:
                fn_len = node.end_lineno - node.lineno + 1
                if fn_len > 75:
                    fn_violations.append(f"{py_path.relative_to(ROOT)}:{node.name} ({fn_len} lines > 75)")

    assert not sloc_violations, f"Phát hiện tệp vượt trần 450 SLOC: {sloc_violations}"
    assert not fn_violations, f"Phát hiện hàm vượt trần 75 dòng: {fn_violations}"


def test_headless_tracking_workflow_standalone_without_web_or_http():
    """Chạy `TrackingWorkflow` + `LocalMockDroneLink` trong tiến trình sạch 100% không nạp HTTP/Web/Matplotlib."""
    script = """
import json, sys
from src.controllers import TrackingWorkflow, WorkflowConfig
from src.models.c2 import LocalMockDroneLink, DroneFlightState
from src.models.telemetry import BBoxTelemetryStore

store = BBoxTelemetryStore(maxlen=50)
link = LocalMockDroneLink()
assert link.connect()["connected"] is True

cfg = WorkflowConfig(
    source_type="file",
    source="data/gettyimages-2281108543-640_adpp.mp4",
    model="yolo26n_merged",
    use_memory=True,
    max_frames=10,
)
locked_seen = False
with TrackingWorkflow(cfg) as wf:
    wf.attach_drone_link(link)
    wf.attach_telemetry_sink(store)
    for step in wf.iter_steps():
        if not locked_seen and step.active_ids:
            pos_ids = [t for t in step.active_ids if t > 0]
            if pos_ids:
                res = wf.lock_target_by_id(pos_ids[0])
                assert res["ok"] is True
                locked_seen = True
        elif locked_seen and step.locked_id is not None:
            assert step.fsm_state == DroneFlightState.TARGET_LOCKED.value
            assert step.center_offset is not None

u_res = link.send_unlock_target()
assert u_res.status == "ACK_OK"
link.disconnect()

forbidden_loaded = [
    m for m in ("http.server", "webbrowser", "matplotlib", "src.views.web_view", "src.views.debug_view")
    if m in sys.modules
]
snap = store.get_snapshot(limit=50)
print("HEADLESS_RESULT:" + json.dumps({
    "frames": snap["total_frames"],
    "locked_seen": locked_seen,
    "forbidden_loaded": forbidden_loaded,
}))
"""
    proc = subprocess.run([sys.executable, "-c", script], cwd=str(ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, f"Headless workflow subprocess lỗi:\n{proc.stderr}\n{proc.stdout}"
    marker = [ln for ln in proc.stdout.splitlines() if ln.startswith("HEADLESS_RESULT:")]
    assert marker, f"Không tìm thấy kết quả HEADLESS_RESULT:\n{proc.stdout}"
    payload = json.loads(marker[-1].split("HEADLESS_RESULT:", 1)[1])
    assert payload["frames"] == 10
    assert payload["locked_seen"] is True
    assert payload["forbidden_loaded"] == [], f"Tiến trình headless vô tình nạp module giao diện/HTTP: {payload}"


def test_botsort_unmasked_precomputed_feats_never_contaminate_mask_reid_gallery():
    """
    Kiểm chứng bản vá WP53: khi có `mask` từ `YOLO26n-seg`, vector `precomputed_feats` không mask
    của BoT-SORT KHÔNG BAO GIỜ được phép lọt vào Prototype Bank hay `_lock_anchor_protos`.
    """
    from src.models.reid.features import AppearanceFeatureExtractor
    from src.models.reid.memory_bank import AppearanceMemoryBank

    v_clean_masked = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_poison_unmasked = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    class _MaskAwareStub(AppearanceFeatureExtractor):
        def __init__(self):
            super().__init__(backend="hsv_legacy")
            self.uses_deep_embedding = True
            self.backend = "stub_mask_deep"
            self.feature_dim = 8
            self.calls_with_mask = 0

        def infer_slicing_mode(self, bbox):
            return "unified"

        def extract_batch(self, frame, bboxes, mode_overrides=None, **kwargs):
            masks = kwargs.get("masks")
            if masks and any(m is not None for m in masks):
                self.calls_with_mask += 1
            return [v_clean_masked.copy() for _ in bboxes]

    stub = _MaskAwareStub()
    mb = AppearanceMemoryBank(feature_extractor=stub, feature_update_interval=5)
    rng = np.random.default_rng(11)
    frame = rng.integers(30, 220, size=(480, 640, 3), dtype=np.uint8)
    roi_mask = np.ones((64, 32), dtype=np.uint8)

    for fi in range(1, 12):
        mb.process_frame(
            frame,
            fi,
            [{"raw_id": 1, "bbox": (200, 100, 320, 400), "conf": 0.92, "mask": roi_mask}],
            dt=0.04,
            precomputed_feats={(200, 100, 320, 400): v_poison_unmasked.copy()},
        )
        if fi == 2:
            assert mb.lock_target(1) is True

    assert stub.calls_with_mask >= 2, "Bộ trích xuất có mask phải chạy ở frame tạo mới và frame định kỳ!"
    tr = mb.active_tracks[1]
    for proto in tr.prototypes:
        assert float(np.dot(proto.vector, v_poison_unmasked)) < 1e-5, "Prototype Bank bị nhiễm vector không mask!"
        assert float(np.dot(proto.vector, v_clean_masked)) > 0.99
    for anchor_vec in mb._lock_anchor_protos:
        assert float(np.dot(anchor_vec, v_poison_unmasked)) < 1e-5, "Lock-Anchor Gallery bị nhiễm vector không mask!"


def test_portable_handoff_zip_and_standalone_png_export_without_scripts():
    """
    1. `build_handoff_zip` đóng gói đủ `configs/`, 8 tệp `web/*.js`, và 3 tầng `src/{models,controllers,views}/`.
    2. `BBoxTelemetryStore.export(save_png=True)` xuất PNG thành công ngay cả khi khóa `scripts.*` trong `sys.modules`.
    """
    from scripts.package_handoff import build_handoff_zip
    from src.views.debug_view import BBoxTelemetryStore

    tmp_zip = ROOT / "local" / "test_mvc_handoff.zip"
    if tmp_zip.exists():
        tmp_zip.unlink()
    try:
        out = build_handoff_zip(tmp_zip, include_viewer=False)
        with ZipFile(out, "r") as zf:
            names = set(zf.namelist())
            for req in (
                "UAV_GCS_Dashboard/configs/botsort_uav.yaml",
                "UAV_GCS_Dashboard/configs/bytetrack_uav.yaml",
                "UAV_GCS_Dashboard/src/models/telemetry.py",
                "UAV_GCS_Dashboard/src/controllers/tracking_workflow.py",
                "UAV_GCS_Dashboard/src/views/telemetry_charts.py",
                "UAV_GCS_Dashboard/web/geometry.js",
                "UAV_GCS_Dashboard/web/i18n.js",
                "UAV_GCS_Dashboard/web/demo_player.js",
                "UAV_GCS_Dashboard/web/map_planner.js",
                "UAV_GCS_Dashboard/web/video_ai.js",
                "UAV_GCS_Dashboard/web/drone_c2.js",
                "UAV_GCS_Dashboard/web/dashboard.js",
                "UAV_GCS_Dashboard/web/telemetry.js",
            ):
                assert req in names, f"Portable ZIP thiếu tệp MVC bắt buộc: {req}"
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()

    store = BBoxTelemetryStore()
    store.start_session("mvc_standalone_png", model="yolo26n_seg", source_type="file")
    for fi in range(1, 10):
        d = [{"track_id": 1, "bbox": (120.0 + fi, 100.0, 200.0 + fi, 320.0), "conf": 0.9}]
        store.record_frame(fi, d, d, {"state": "live", "fps": 30.0})

    sentinel = object()
    prev_mod = sys.modules.get("scripts.analyze_bbox_stability", sentinel)
    sys.modules["scripts.analyze_bbox_stability"] = None  # type: ignore[assignment]
    exp = {}
    try:
        exp = store.export(save_png=True)
        assert exp["ok"] is True and exp["png_path"]
        assert Path(exp["png_path"]).is_file() and Path(exp["png_path"]).stat().st_size > 5000
    finally:
        if prev_mod is sentinel:
            sys.modules.pop("scripts.analyze_bbox_stability", None)
        else:
            sys.modules["scripts.analyze_bbox_stability"] = prev_mod
        for k in ("json_path", "png_path"):
            p = Path(exp[k]) if exp.get(k) else None
            if p and p.exists():
                p.unlink()
