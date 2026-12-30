"""Kiểm thử hồi quy Pha 6 (WP73–WP75): Chống Zombie TENT, Re-Anchor AE, Single-Pass BoT-SORT, FFmpeg 7.1 & Stabilizer step_dt."""

from __future__ import annotations

import inspect
import numpy as np
import yaml

from src.config import PROJECT_ROOT
from src.models.reid.memory_bank import AppearanceMemoryBank
from src.models.reid.prototype_gallery import TrackMemory
from src.models.stabilizer.bbox_stabilizer import BBoxStabilizer
from src.models.stabilizer.gmc import GlobalMotionEstimator
from src.models.stream.receivers import RTSPStreamReceiver


def _unit(seed: int, dim: int = 16) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / max(1e-6, float(np.linalg.norm(v)))


class _FixedBankExtractor:
    """Extractor giả lập ánh xạ cố định theo tọa độ x1 hộp để kiểm chứng toán học Memory Bank."""

    uses_deep_embedding = True
    feature_dim = 16

    def __init__(self):
        self.v_a = _unit(11)
        self.v_b = _unit(22)
        self.v_c = _unit(33)

    def _pick(self, bbox):
        x1 = bbox[0]
        if x1 < 80:
            return self.v_b
        if x1 < 400:
            return self.v_a
        return self.v_c

    def extract_batch(self, frame, bboxes, **kwargs):
        return [self._pick(b).copy() for b in bboxes]

    def extract(self, frame, bbox, **kwargs):
        return self._pick(bbox).copy()

    def infer_slicing_mode(self, bbox):
        return "unified"


def test_wp73_zero_zombie_tent_and_glitch_blocking() -> None:
    """Định lý 1: Người sát mép không bao giờ kẹt TENT > 36f; nhiễu <10 hits không vào lost_tracks."""
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    mb = AppearanceMemoryBank(
        max_lost_sec=60.0,
        adaptive_extraction=False,
        tentative_min_clean=3,
        tentative_max_frames=8,
    )
    mb.extractor = _FixedBankExtractor()

    # 1. Tạo người #1 rồi cho vào lost_tracks để kích hoạt TENTATIVE_WAIT
    for fi in range(1, 6):
        mb.process_frame(frame, fi, [{"raw_id": 1, "bbox": (200, 100, 360, 500), "conf": 0.9}], dt=0.033)
    for fi in range(6, 25):
        mb.process_frame(frame, fi, [], dt=0.05)
    assert 1 in mb.lost_tracks

    # 2. Nhiễu bàn tay 9 hits sát mép trái -> mất dấu -> KHÔNG được tạo ID dương vào lost_tracks
    for fi in range(25, 34):
        out = mb.process_frame(frame, fi, [{"raw_id": 99, "bbox": (5, 200, 120, 520), "conf": 0.55}], dt=0.033)
        assert out[0]["track_id"] < 0
    for fi in range(34, 52):
        mb.process_frame(frame, fi, [], dt=0.05)
    assert list(mb.lost_tracks.keys()) == [1] and mb.next_canonical_id == 2

    # 3. Người thật đứng sát mép trái liên tục -> phải thoát TENT tại age <= 36
    promoted_at = None
    for idx in range(42):
        fi = 52 + idx
        out = mb.process_frame(frame, fi, [{"raw_id": 200, "bbox": (5, 100, 165, 580), "conf": 0.88}], dt=0.033)
        if out[0]["track_id"] > 0:
            promoted_at = idx
            break
    assert promoted_at is not None and promoted_at <= 37, f"Zombie TENT không được promote kịp: {promoted_at}"


def test_wp73_bounded_reanchor_replaces_overexposed_prototype() -> None:
    """Định lý 2: Track 1 prototype q ∈ [0.30, 0.35) tự re-anchor sau đúng 3 mẫu sạch nhất quán."""
    v_bad = _unit(101)
    v_good = -v_bad  # cos = -1.0 < proto_min_thresh -> vốn sẽ bị PROTO_REJECT vô hạn
    tr = TrackMemory(
        track_id=4,
        initial_feature=v_bad,
        initial_bbox=(200, 100, 380, 520),
        frame_idx=828,
        slicing_mode="unified",
        initial_quality=0.32,
    )
    events = [
        tr.update(v_good, (200, 100, 380, 520), 830 + k, slicing_mode="unified", quality_score=0.82, conf=0.86)["type"]
        for k in range(3)
    ]
    assert events == ["PROTO_REJECT", "PROTO_REJECT", "PROTO_ADD"]
    assert len(tr.prototypes) == 1
    assert tr.prototypes[0].quality_score >= 0.70
    assert float(np.dot(tr.prototypes[0].vector, v_good)) > 0.99

    # Track có prototype gốc sạch (q >= 0.35) KHÔNG được phép re-anchor
    tr_clean = TrackMemory(4, v_bad, (200, 100, 380, 520), 1, slicing_mode="unified", initial_quality=0.50)
    ev_clean = [
        tr_clean.update(v_good, (200, 100, 380, 520), 2 + k, slicing_mode="unified", quality_score=0.85, conf=0.90)["type"]
        for k in range(4)
    ]
    assert all(e == "PROTO_REJECT" for e in ev_clean)
    assert float(np.dot(tr_clean.prototypes[0].vector, v_bad)) > 0.99


def test_wp74_botsort_config_cosine_threshold_and_single_pass() -> None:
    """Xác thực configs/botsort_uav.yaml đặt đúng appearance_thresh=0.75 (cos >= 0.50) và with_reid=False."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "botsort_uav.yaml").read_text(encoding="utf-8"))
    assert abs(float(cfg["appearance_thresh"]) - 0.75) < 1e-6
    assert cfg["with_reid"] is False


def test_wp75_rtsp_ffmpeg71_mediamtx_stabilizer_dt_and_gmc_safety() -> None:
    """Xác thực FFmpeg 7.1 timeout/BUFFERSIZE, mediamtx.yml imx708 LF, Stabilizer eff_gap & GMC < 5%."""
    src_open = inspect.getsource(RTSPStreamReceiver._open_capture)
    assert "timeout;3000000" in src_open and "stimeout;" not in src_open
    assert "max_delay;100000" in src_open and "CAP_PROP_BUFFERSIZE" in src_open

    mtx_path = PROJECT_ROOT / "scripts" / "pi5" / "mediamtx.yml"
    assert b"\r" not in mtx_path.read_bytes()
    mtx = yaml.safe_load(mtx_path.read_text(encoding="utf-8"))
    live = mtx["paths"]["live"]
    assert live["rpiCameraBitrate"] == 2500000
    assert live["rpiCameraIDRPeriod"] == 30
    assert live["rpiCameraAfMode"] == "auto"
    assert live["rpiCameraExposure"] == "sport"

    # Stabilizer: dịch 90px trong nhịp khựng dt=0.2s không bị báo false spike; dịch 300px vẫn bắt spike
    stab = BBoxStabilizer(fps=30.0)
    stab.update(1, [{"track_id": 1, "bbox": (200, 200, 320, 420), "conf": 0.9}], dt=0.033, frame_shape=(720, 1280))
    out2 = stab.update(2, [{"track_id": 1, "bbox": (290, 200, 410, 420), "conf": 0.9}], dt=0.20, frame_shape=(720, 1280))
    assert out2[0]["flagged_spike"] is False
    out3 = stab.update(3, [{"track_id": 1, "bbox": (590, 200, 710, 420), "conf": 0.9}], dt=0.20, frame_shape=(720, 1280))
    assert out3[0]["flagged_spike"] is True

    # GMC: foreground phủ >95% khung hình -> bỏ qua ego-motion trả (0, 0, 0), KHÔNG bám người
    gme = GlobalMotionEstimator()
    rng = np.random.default_rng(7)
    f1 = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    f2 = np.roll(f1, 15, axis=1)
    gme.estimate(f1)
    dx, dy, q = gme.estimate(f2, fg_boxes=[(0, 0, 1280, 720)])
    assert (dx, dy, q) == (0.0, 0.0, 0.0)
