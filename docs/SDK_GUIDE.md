# `uaveyes` — Headless UAV Human Tracking & Target-Lock SDK

Thư viện Python độc lập giao diện (**0 phụ thuộc Web/UI/Matplotlib**) đóng gói trọn vẹn pipeline 8 tầng: **YOLO26n-seg Native NMS-Free (`yolo26n_seg_uav_v2`) + BoT-SORT + Pan-Aware GMC + OSNet-AIN 3-Part Mini-Attention + Cold Archive + 1€ BBox Stabilizer + Edge Resource Monitor**.

## 1. Cài đặt

```bash
pip install -e .
```

Nếu tích hợp vào một dự án ở thư mục khác (`CWD` ngoài repo), chỉ định thư mục chứa trọng số qua biến môi trường hoặc tham số cấu hình:

```bash
set UAVEYES_MODELS_DIR=D:\path\to\models
```

## 2. Cách dùng #1 — Push-Frame (Tự đọc Camera / ROS2 / Picamera2 / OpenCV)

```python
import cv2
from uaveyes import UAVEyesConfig, UAVEyesEngine

cap = cv2.VideoCapture(0)
with UAVEyesEngine(UAVEyesConfig.default()) as engine:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = engine.process_frame(frame)          # Nhận ảnh BGR -> trả FrameResult
        if res.locked_id is None and res.tracks:
            engine.lock(res.tracks[0].track_id)    # Khóa mục tiêu theo ID
        payload_json = res.to_json()               # Sạch NaN/Inf, gửi thẳng UDP/ROS2/MQTT
```

## 3. Cách dùng #2 — Pull-Stream (Webcam / RTSP / Video File)

```python
from uaveyes import UAVEyesConfig, UAVEyesEngine

engine = UAVEyesEngine(UAVEyesConfig.crowd(device="0"))
for res in engine.stream("rtsp://192.168.0.215:8554/live"):
    print(res.frame_idx, res.active_ids, res.aim_offset)
```

## 4. API Công Khai Chính (`from uaveyes import ...`)

- **`UAVEyesConfig`**: `.default(**kw)`, `.crowd(**kw)`, `.fast(**kw)`, `.from_dict(d)`, `.to_dict()`.
- **`UAVEyesEngine`**: `open()`, `process_frame(frame_bgr, dt=None, timestamp=None)`, `stream(source, ...)`, `lock(target_id)`, `lock_at_point(norm_x, norm_y)`, `unlock()`, `find_target_at(norm_x, norm_y)`, `reset()`, `close()`, `get_status()`, `get_resource_summary()`, `list_models()`.
- **Kiểu đầu ra**: `FrameResult` (`.to_dict()`, `.to_json()`), `TrackObject`, `AimOffset` (`dx, dy ∈ [-1.0, 1.0]` + `dx_px, dy_px`), `LockResult`.
