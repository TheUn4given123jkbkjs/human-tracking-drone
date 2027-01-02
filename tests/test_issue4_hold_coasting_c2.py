"""
Kiểm thử Issue #4 (`P0`): Tách hộp [HOLD] giả khỏi Tầng 6 C2 FSM/Aim,
bổ sung trạng thái đệm TARGET_COASTING (0.50s), vá kẹt UDP TARGET_OFFSET
và replay video thật (`system-qa` Lớp 1 + Lớp 2).
"""

from __future__ import annotations

import importlib.util
import time

import cv2
import numpy as np
import pytest

from src.config import PROJECT_ROOT
from src.controllers.workflow_types import TrackingStepResult, collect_stabilized_meta
from src.models.c2.protocol import DroneFlightState, TargetMissionController
from src.models.c2.transports import LocalMockDroneLink
from src.models.c2.udp_transport import UDPJsonDroneLink
from src.models.contracts import frame_result_from_step
from src.models.reid.memory_bank import AppearanceMemoryBank
from uaveyes import UAVEyesConfig, UAVEyesEngine


def _load_pi5_agent_cls():
    agent_path = PROJECT_ROOT / "deploy" / "pi5" / "pi5_uav_agent.py"
    spec = importlib.util.spec_from_file_location("pi5_uav_agent_issue4", agent_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Pi5UAVAgent

VIDEO_142913 = PROJECT_ROOT / "outputs" / "videos" / "gcs_yolo26n_seg_uav_v2_camera_20270102_142913.mp4"
VIDEO_153333 = PROJECT_ROOT / "outputs" / "videos" / "gcs_yolo26n_seg_uav_v2_camera_20270102_153333.mp4"


def test_collect_stabilized_meta_separates_observed_from_hold():
    """Hộp [HOLD] vẫn giữ trong `active_ids` cho HUD nhưng BẮT BUỘC loại khỏi `observed_ids` & `observed_locked_bbox`."""
    stabilized = [
        {"track_id": 1, "bbox": (10.0, 20.0, 110.0, 220.0), "conf": 0.65, "is_forward_fill": True},
        {"track_id": 2, "bbox": (300.0, 50.0, 400.0, 250.0), "conf": 0.88, "is_forward_fill": False},
    ]
    unique_ids: set = set()
    res = collect_stabilized_meta(stabilized, {}, locked_id=1, unique_ids=unique_ids)
    assert len(res) == 6, "collect_stabilized_meta phải trả thêm (observed_ids, observed_locked_bbox)"
    dets_meta, active_ids, fg_boxes, locked_bbox, observed_ids, observed_locked_bbox = res
    assert active_ids == [1, 2]
    assert locked_bbox == (10, 20, 110, 220)
    assert observed_ids == [2]
    assert observed_locked_bbox is None
    assert len(fg_boxes) == 1 and len(dets_meta) == 2


def test_fsm_coasting_hysteresis_deterministic_dt():
    """FSM phải vào TARGET_COASTING trong 0.50s theo `dt`, hồi phục không xoay 360°, quá 0.50s mới SPIN_SEARCH."""
    assert hasattr(DroneFlightState, "TARGET_COASTING")
    bank = AppearanceMemoryBank(new_track_init_frames=1)
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    bank.process_frame(frame, 1, [{"raw_id": 1, "bbox": (100, 100, 160, 220), "conf": 0.9}])

    ctrl = TargetMissionController(bank, search_timeout_seconds=1.0, coast_timeout_seconds=0.50)
    ctrl.handle_lock_command('{"command_id":"c1","target_id":1,"timestamp":1.0,"mode":"SEMI_AUTONOMOUS"}')
    assert ctrl.state == DroneFlightState.TARGET_LOCKED

    # Mất dấu 10 frame (10 * 0.033 = 0.33s < 0.50s) -> phải ở TARGET_COASTING, 0 yaw_rate
    for i in range(10):
        act = ctrl.update_cycle([], frame_idx=2 + i, dt=0.033)
        assert act["state"] == DroneFlightState.TARGET_COASTING.value
        assert act["yaw_rate"] == 0.0

    # Thấy lại thật -> quay thẳng về TARGET_LOCKED mà chưa từng xoay 360°
    act_rec = ctrl.update_cycle([1], frame_idx=12, dt=0.033)
    assert act_rec["state"] == DroneFlightState.TARGET_LOCKED.value

    # Mất dấu liên tục vượt 0.50s (16 * 0.033 = 0.528s >= 0.50s) -> chuyển sang TARGET_LOST_SPIN_SEARCH
    states = [ctrl.update_cycle([], frame_idx=13 + i, dt=0.033)["state"] for i in range(16)]
    assert states[0] == DroneFlightState.TARGET_COASTING.value
    assert states[-1] == DroneFlightState.TARGET_LOST_SPIN_SEARCH.value

    # Quá search_timeout_seconds (1.0s) -> STANDBY_HOVER
    for i in range(35):
        last_act = ctrl.update_cycle([], frame_idx=30 + i, dt=0.033)
    assert last_act["state"] == DroneFlightState.STANDBY_HOVER.value


def test_udp_link_sends_zero_target_offset_during_coasting_and_loss():
    """Khóa van an toàn UDP: mất detection thật phải xóa `last_center_offset = None` và bắn 0 gói `TARGET_OFFSET`."""
    Pi5UAVAgent = _load_pi5_agent_cls()
    agent = Pi5UAVAgent(host="127.0.0.1", port=0, log_interval_sec=10.0)
    port = agent.start()
    link = UDPJsonDroneLink(host="127.0.0.1", port=port, offset_send_hz=100.0)
    try:
        assert link.connect()["connected"] is True
        ack = link.send_lock_target(7)
        assert ack.status == "ACK_OK"

        # 1) Có detection thật -> Pi 5 nhận được TARGET_OFFSET
        link.update_fsm([7], frame_idx=1, locked_bbox=(420, 120, 520, 320), frame_shape=(360, 640), dt=0.033)
        time.sleep(0.05)
        rx_when_locked = agent.get_state()["offset_rx_count"]
        assert rx_when_locked >= 1
        assert link.last_center_offset is not None

        # 2) Mất detection thật (chỉ còn hộp [HOLD] bị lọc nên observed_ids=[], locked_bbox=None)
        for idx in range(2, 12):
            time.sleep(0.015)
            info = link.update_fsm([], frame_idx=idx, locked_bbox=None, frame_shape=(360, 640), dt=0.033)
            assert info["center_offset"] is None
            assert link.last_center_offset is None
            assert info["state"] == DroneFlightState.TARGET_COASTING.value

        time.sleep(0.05)
        assert agent.get_state()["offset_rx_count"] == rx_when_locked, (
            "UDPJsonDroneLink rò gói TARGET_OFFSET cũ trong khi đang mất dấu / COASTING!"
        )
    finally:
        link.disconnect()
        agent.stop()


def test_frame_result_suppresses_aim_offset_when_locked_target_is_hold():
    """SDK `uaveyes.FrameResult` phải khóa `aim_offset = None` khi `locked_target.is_hold == True`."""
    step = TrackingStepResult(
        frame_idx=50,
        timestamp=1.0,
        step_dt=0.033,
        state="live",
        frame=np.zeros((360, 640, 3), dtype=np.uint8),
        stabilized=[
            {"track_id": 1, "bbox": (500.0, 60.0, 620.0, 300.0), "conf": 0.55, "is_forward_fill": True},
            {"track_id": 2, "bbox": (100.0, 80.0, 180.0, 260.0), "conf": 0.90, "is_forward_fill": False},
        ],
        active_ids=[1, 2],
        locked_id=1,
        fsm_state=DroneFlightState.TARGET_COASTING.value,
        center_offset=None,
    )
    fr = frame_result_from_step(step)
    assert fr.locked_target is not None and fr.locked_target.is_hold is True
    assert fr.aim_offset is None, "FrameResult không được tự fallback tính aim_offset từ hộp [HOLD] giả!"
    assert getattr(fr, "observed_ids", None) == [2]


def test_mock_link_coasting_clears_offset_before_spin():
    """LocalMockDroneLink phải vào TARGET_COASTING với `center_offset=None` trước khi SPIN_SEARCH."""
    bank = AppearanceMemoryBank(new_track_init_frames=1)
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    bank.process_frame(frame, 1, [{"raw_id": 1, "bbox": (100, 100, 160, 220), "conf": 0.9}])
    link = LocalMockDroneLink(memory_bank=bank, search_timeout_seconds=0.5, coast_timeout_seconds=0.5)
    assert link.connect()["connected"] is True
    assert link.send_lock_target(1).status == "ACK_OK"

    info_seen = link.update_fsm([1], 2, locked_bbox=(400, 100, 500, 300), frame_shape=(360, 640), dt=0.033)
    assert info_seen["state"] == DroneFlightState.TARGET_LOCKED.value
    assert info_seen["center_offset"] is not None

    info_coast = link.update_fsm([], 3, locked_bbox=None, frame_shape=(360, 640), dt=0.033)
    assert info_coast["state"] == DroneFlightState.TARGET_COASTING.value
    assert info_coast["center_offset"] is None
    link.disconnect()


@pytest.mark.skipif(not VIDEO_153333.is_file(), reason="Không có video thật 153333")
def test_real_video_short_blackout_coasting_and_zero_hold_aim_leak():
    """Lớp 2 Real-Video Replay: blackout 8 frame (0.27s < 0.50s) trên video thật 153333 -> 0 aim leak, 0 SPIN_SEARCH."""
    cfg = UAVEyesConfig.default()
    cap = cv2.VideoCapture(str(VIDEO_153333))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 200)
    hold_frames = 0
    hold_aim_leaks = 0
    coast_frames = 0
    spin_frames = 0
    locked_id = None
    try:
        with UAVEyesEngine(cfg) as engine:
            for fidx in range(200, 285):
                ok, frame = cap.read()
                assert ok and frame is not None
                if 240 <= fidx < 248:
                    frame = np.zeros_like(frame)
                res = engine.process_frame(frame, dt=1.0 / 30.0)
                if locked_id is None and fidx >= 215:
                    real = [t for t in res.tracks if t.track_id > 0 and not t.is_hold]
                    if real:
                        lr = engine.lock(real[0].track_id)
                        if lr.ok:
                            locked_id = lr.locked_id
                if locked_id is not None:
                    if res.locked_target is not None and res.locked_target.is_hold:
                        hold_frames += 1
                        if res.aim_offset is not None:
                            hold_aim_leaks += 1
                    if res.fsm_state == DroneFlightState.TARGET_COASTING.value:
                        coast_frames += 1
                    if res.fsm_state == DroneFlightState.TARGET_LOST_SPIN_SEARCH.value:
                        spin_frames += 1
    finally:
        cap.release()

    assert locked_id is not None
    assert hold_frames >= 5, f"Kỳ vọng ít nhất 5 frame [HOLD] trong blackout 8f, nhận {hold_frames}"
    assert hold_aim_leaks == 0, f"Phát hiện {hold_aim_leaks} frame rò aim_offset khi đang [HOLD]!"
    assert coast_frames >= 5, f"Kỳ vọng ít nhất 5 frame TARGET_COASTING, nhận {coast_frames}"
    assert spin_frames == 0, f"Blackout ngắn 8f (0.27s < 0.50s) không được giật sang SPIN_SEARCH (nhận {spin_frames}f)!"
