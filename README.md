# 🛸 UAV Human Tracking System — YOLO26 & ByteTrack / BoT-SORT

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO26%20(NMS--Free)-00599C.svg?logo=yolo&logoColor=white)](https://docs.ultralytics.com/)
[![Trackers](https://img.shields.io/badge/Trackers-ByteTrack%20%7C%20BoT--SORT-brightgreen.svg)]()
[![Architecture](https://img.shields.io/badge/Architecture-Modular%20OOP-orange.svg)]()
[![Release](https://img.shields.io/badge/Release-v1.2-blue.svg)]()

> **Đề tài NCKH:** Nhận diện & bám vết người thời gian thực cho thiết bị bay không người lái (UAV) sử dụng kiến trúc YOLO26 Native NMS-Free kết hợp ByteTrack & BoT-SORT.

---

## 📌 1. TỔNG QUAN HỆ THỐNG & ĐẶC TÍNH KỸ THUẬT

- **Kiến trúc Native NMS-Free:** Sử dụng One-to-One Head (loại bỏ tầng lọc NMS và phân phối DFL), đưa độ trễ hậu xử lý xuống $\le 0.35 - 1.0\text{ ms/frame}$, tốc độ toàn chuỗi đạt $\ge 80 - 170\text{ FPS}$ trên GPU.
- **Hợp nhất Dữ liệu Đa tầng Góc nhìn:**
  - *VisDrone-DET (3.739 ảnh sạch):* Đã mask đen 81.540 vùng nhiễu *ignored*, tối ưu dải độ cao 5–20m góc xiên $15^\circ - 45^\circ$.
  - *P-DESTRE 4K (75 video chuỗi):* Khắc phục triệt để điểm mù góc dốc thẳng đứng $45^\circ - 90^\circ$ (Bird's-Eye View).
- **Kiến trúc Vận hành Thực tế:**
  - *Ground Station (Hiện tại):* Drone truyền video thô về laptop trạm mặt đất qua sóng vô tuyến/Wi-Fi; GPU máy trạm chạy `yolo26n_merged` / `yolo26s_merged` + ByteTrack/BoT-SORT hiển thị Telemetry HUD hỗ trợ phi công lái thủ công bằng tay cầm RC.
  - *Onboard Edge (Định hướng mở rộng):* Nghiên cứu lượng tử hóa TensorRT (FP16/INT8) triển khai mô hình Nano `yolo26n_merged` lên máy tính nhúng trên drone.

---

## ✨ 2. CÓ GÌ MỚI Ở BẢN CẬP NHẬT v1.2 (WHAT'S NEW)

1. **Ứng dụng Web GCS Hợp nhất (`./run`) & Cửa sổ Debug BBOX Monitor độc lập:**
   - Chạy `./run` khởi mở đồng thời **Web GCS Dashboard** (`http://127.0.0.1:8766`: Video AI MJPEG, Bản đồ lập tuyến SAR, Kênh C2 2 chiều UDP/Mock, Click-to-Lock, đa ngôn ngữ `VI / EN / CS`) và **BBOX Flagging Monitor** (`http://127.0.0.1:8767`: biểu đồ 3 tầng $X, Y, L$, Coverage, Spike, Jitter thời gian thực).
   - Tách riêng dữ liệu xuất vào `outputs/videos/` (MP4 H.264) và `outputs/telemetry/` (JSON + PNG).
2. **Thu nhận DJI Goggles 3 LiveView & Ghi H.264 Chuẩn Thời Gian Thực `1.00×`:**
   - Tự động nhận diện cửa sổ `Goggle 3 LiveView` qua Windows Graphics Capture, **Auto-Crop viền UI (`7.5%` trên / `11%` dưới)**, bảo toàn Memory Bank qua *Frame Hold* khi rớt tín hiệu.
   - Ghi hình bất đồng bộ `libx264` (`CRF 18`) gắn mốc **Wall-Clock PTS (`1/1000s`)** giúp video live luôn phát lại chuẩn đúng tốc độ `1.00×` bất kể FPS biến thiên.
3. **Ổn định hóa Bounding Box (`BBoxStabilizer`) phục vụ Planning UAV:**
   - Lọc **1€ Filter** (Casiez et al., CHI 2012) giảm `56–62%` rung giật liên tục trên cả tâm $(X, Y)$ và kích thước cạnh $L = \sqrt{w \cdot h}$.
   - **Bù chuyển động lia camera (`GlobalMotionEstimator`):** Phase Correlation (`< 0.7 ms/frame`) dịch chuyển hộp `[HOLD]` theo hướng lia và tự hủy tức thì khi lia gắt (triệt tiêu bóng ma dính tường/nền).
   - **Hold theo thời gian thực phân cấp:** `0.25s` ở vùng trống, **Occlusion-Aware Hold `0.45s`** khi có người khác đi ngang chồng lấn, và `0.50s` cho mục tiêu đang khóa.
4. **Bộ nhớ Ngoại hình Thời gian thực (`10s / 30s`) & Part-Based Re-ID Chống Che Khuất:**
   - Lưu đặc trưng theo đồng hồ thực bất biến FPS (**`10.0s`** track thường / **`30.0s`** mục tiêu khóa), thay cho đếm cứng 60 frame.
   - **Part-Based Top-2/3 Zone Matching** + **Khóa EMA chống ô nhiễm (`Occlusion-Gated EMA`)** khi chồng lấn/độ tin cậy thấp + ngưỡng thích nghi không gian (`0.50–0.62`) + khớp 1-1 không tranh chấp, cắt giảm `> 50%` phân mảnh ID khi bị che khuất 1 phần hoặc đi cắt ngang.
5. **Tương thích ngược Single CLI (`track_drone.py`):** Giữ đầy đủ chế độ dòng lệnh `./run --cli` và nạp động bộ thu qua `--receiver-module`.

---

## 📂 2.1. CẤU TRÚC MÃ NGUỒN CHÍNH

```text
human_tracking_drone/
├── run / run.cmd                 # Điểm khởi chạy thống nhất (Web GCS + Debug Monitor; --cli -> track_drone.py)
├── launch_dashboard.py           # Bộ điều phối server Web GCS (:8766) & Debug Monitor (:8767)
├── track_drone.py                # CLI thực nghiệm batch & benchmark
├── src/
│   ├── config.py                 # Hằng số cấu hình & đường dẫn outputs/videos, outputs/telemetry
│   ├── detector.py               # YOLO26 Native NMS-Free (FP16 -> FP32 -> CPU fallback)
│   ├── tracker.py                # ByteTrack / BoT-SORT kết nối Appearance Memory Bank
│   ├── features.py               # Đặc trưng HSV 3 vùng (Vertical/Radial) & Part-Based Top-2/3
│   ├── memory.py                 # Memory Bank thời gian thực (10s/30s), khóa EMA & khớp 1-1
│   ├── bbox_stabilizer.py        # 1€ Filter, Spike Gating, GlobalMotionEstimator & Occlusion-Aware Hold
│   ├── stream_receiver.py        # Đa nguồn: DJI Goggles 3 (Auto-Crop), Camera, RTSP, File
│   ├── pipeline.py               # H264VideoWriter (Wall-Clock PTS) & UAVTrackingPipeline
│   ├── drone_link.py             # Kênh C2 2 chiều (UDP JSON + Discovery/Wi-Fi + LocalMockDroneLink)
│   ├── target_protocol.py        # Giao thức LockTarget / ACK & FSM 4 trạng thái
│   ├── web_dashboard.py          # Backend Web GCS (MJPEG, C2 API, Async H.264)
│   ├── debug_dashboard.py        # Backend Debug Monitor độc lập (:8767)
│   ├── visualizer.py / metrics.py / stream_simulator.py
├── web/                          # Giao diện Web GCS (index.html, dashboard.js) & Debug (telemetry.html, telemetry.js)
├── deploy/                       # Gói triển khai Pi 5 (deploy/pi5/), package_handoff.py, open_g3.cmd
├── models/                       # Trọng số chuẩn best.pt (yolo26n_merged, yolo26s_merged, yolo26n_visdrone)
├── configs/ & examples/          # Cấu hình dataset & ví dụ custom receiver
└── tests/                        # 13 bài kiểm thử tự động (test_gcs_app_and_c2, test_cli, test_stream_reconnect)
```

---

## 🛠️ 3. CÀI ĐẶT MÔI TRƯỜNG (INSTALLATION)

### 3.1. Yêu Cầu Tiên Quyết
- **Hệ điều hành:** Windows 10/11 hoặc Linux (Ubuntu 20.04/22.04).
- **Python:** Phiên bản **3.10 – 3.12** (khuyên dùng Python 3.11 hoặc 3.12).
- **Card đồ họa:** NVIDIA GPU hỗ trợ CUDA (khuyên dùng CUDA 12.1+).

### 3.2. Các Bước Cài Đặt

```powershell
# Bước 1: Clone repository và mở thư mục dự án:
git clone https://github.com/TheUn4given123jkbkjs/human-tracking-drone.git
cd human-tracking-drone

# Bước 2: Khởi tạo và kích hoạt môi trường ảo:
python -m venv .venv

# Trên Windows (PowerShell):
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1

# Trên Linux / macOS:
source .venv/bin/activate

# Bước 3: Cài đặt PyTorch hỗ trợ GPU CUDA 12.x:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Bước 4: Cài đặt toàn bộ các thư viện phụ thuộc:
pip install -r requirements.txt
```

---

## 💻 4. HƯỚNG DẪN SỬ DỤNG — ỨNG DỤNG WEB GCS (`./run`) & CLI

### 4.0. Khởi Chạy Nhanh Ứng Dụng Web GCS Hợp Nhất (`./run`)

Khởi chạy toàn bộ hệ thống (Video AI thời gian thực + Bản đồ lập tuyến SAR + Kênh tín hiệu 2 chiều Drone C2 & Click-to-Lock) bằng một lệnh duy nhất:

```powershell
# Mở thẳng Web GCS Dashboard (http://127.0.0.1:8766 dạng cửa sổ App, hỗ trợ VI / EN / CS):
.\run

# Chọn cổng tùy biến hoặc chạy không tự mở trình duyệt:
.\run --port 8770 --no-browser

# Chuyển tiếp lệnh sang CLI thực nghiệm track_drone.py:
.\run --cli --list-models
.\run --cli --source g3 --stream-type g3
```

- **Đa nguồn Video trên Web App:** Hỗ trợ thu trực tiếp từ **DJI Goggles 3 LiveView** (`g3`, yêu cầu mở ứng dụng `Goggle 3 LiveView.exe` và bấm *Connect* trước), **Video mẫu (`data/`)**, **Webcam (`0`)** và **Wi-Fi RTSP**, hiển thị mượt qua luồng **MJPEG (`/api/stream`)** kèm tùy chọn bật/tắt `Memory Bank` và ghi hình `H.264`.
- **Kênh Tín hiệu 2 Chiều Drone (C2) & Click-to-Lock:** Kết nối độc lập qua **Local Mock Drone** (mô phỏng đầy đủ FSM 4 trạng thái & ACK) hoặc **UDP Wi-Fi Drone** (`IP:Port` ESP32/Raspberry Pi, Handshake `PING/PONG`, đo RTT ms, Timeout Retry ACK). Khi đã kết nối C2, **click trực tiếp vào người trên khung video** để khóa mục tiêu (viền Đỏ + tâm ngắm + vector lệch tâm $\Delta x, \Delta y$).
- **Đóng gói bản bàn giao Portable Windows:** Chạy `python deploy/package_handoff.py` (tùy chọn `--viewer <thư_mục_G3_LiveView>`).

### 4.1. Cú Pháp CLI Thực Nghiệm (`track_drone.py`)

Hệ thống vẫn giữ đầy đủ điểm truy cập CLI [track_drone.py](track_drone.py) cho các thực nghiệm benchmark hàng loạt:

```powershell
# Kiểm tra danh sách mô hình hợp lệ có sẵn trên máy:
python track_drone.py --list-models
```

**Cú pháp tổng quát:**
```powershell
python track_drone.py --source <nguồn_vào> [--model <model>] [--tracker <tracker>] [--view] [tùy_chọn]
```

**Các ví dụ phổ biến:**
```powershell
# 1. Chạy trên video flycam (Mặc định yolo26n_merged, xuất file H.264 siêu nét):
python track_drone.py --source data/gettyimages-1345327468-640_adpp.mp4

# 2. Chạy có cửa sổ theo dõi trực tiếp trên màn hình (Direct RAM View 0ms latency):
python track_drone.py --source data/gettyimages-1345327468-640_adpp.mp4 --view

# 3. Kết nối Webcam laptop (Tự động mở cửa sổ theo dõi):
python track_drone.py --source 0

# 4. Kết nối luồng Wi-Fi RTSP truyền trực tiếp từ Drone:
python track_drone.py --source rtsp://192.168.1.1:8554/live

# 5. Chạy mô hình trạm mặt đất yolo26s_merged kết hợp BoT-SORT bù rung lắc camera:
python track_drone.py --model yolo26s_merged --tracker botsort --source data/gettyimages-1345327468-640_adpp.mp4 --view
```

### 4.2. Bảng Tham Số Cốt Lõi (Core Parameters)

| Tham Số | Các Lựa Chọn | Mặc Định | Ý Nghĩa |
| :--- | :---: | :---: | :--- |
| **`--source`** | `File .mp4`, `Camera (0, 1)`, `URL (rtsp://, udp://)` | Video mẫu | Nguồn video đầu vào (tệp, webcam hoặc drone) |
| **`--view`** / **`--no-view`** | `--view`, `--no-view` | *Tự động* | Bật/tắt cửa sổ theo dõi trực tiếp |
| **`--model`** | `yolo26n_merged`, `yolo26s_merged`, `yolo26n_visdrone` | `yolo26n_merged` | Tên mô hình AI |
| **`--tracker`** | `bytetrack`, `botsort` | `bytetrack` | Thuật toán bám vết |
| **`--out`** | `Đường dẫn file .mp4 hoặc thư mục` | `outputs/videos/` | Đường dẫn lưu video H.264 đầu ra |

### 4.3. Bảng Tùy Chọn Nâng Cao (Advanced Options)

| Tham Số | Các Lựa Chọn | Mặc Định | Ý Nghĩa |
| :--- | :---: | :---: | :--- |
| **`--conf`** | `[0; 1]` | `0.20` | Ngưỡng tin cậy phát hiện |
| **`--iou`** | `[0; 1]` | `0.50` | Ngưỡng IoU liên kết vết |
| **`--step`** | `1`, `2` | `1` | Bước nhảy frame (1: 30 FPS, 2: 15 FPS) |
| **`--memory`** / **`--no-memory`** | `--memory`, `--no-memory` | `--memory` | Bật/tắt tầng Appearance Memory Bank |
| **`--adaptive-memory`** / **`--no-adaptive-memory`** | `--adaptive-memory`, `--no-adaptive-memory` | `--adaptive-memory` | Bật/tắt trích xuất thích ứng theo sự kiện |
| **`--feat-interval`** | `[1; 30]` | `3` | Chu kỳ làm mới template cho mục tiêu ổn định |
| **`--sim-thresh`** | `[0; 1]` | `0.62` | Ngưỡng Cosine Similarity (tự nới mềm tới `0.50` Part-Based khi che khuất 1 phần gần vị trí cũ) |
| **`--max-lost-frames`** | `[1; 300]` | `60` | Fallback số frame lưu dấu (mặc định dùng đồng hồ thực `10.0s` thường / `30.0s` locked) |
| **`--trail`** / **`--no-trail`** | `--trail`, `--no-trail` | `--no-trail` | Hiện/ẩn vệt quỹ đạo di chuyển |
| **`--stream-type`** | `auto`, `camera`, `rtsp`, `file` | `auto` | Giao thức/chế độ thu video |
| **`--record-fps`** | `Số thực > 0` | *Tự động* | Tốc độ FPS khi ghi video đầu ra |
| **`--receiver-module`** | `Đường dẫn file .py` | `None` | File Python chứa bộ thu tùy biến |
| **`--device`** | `0`, `cpu` | `0` | Thiết bị tính toán (GPU hoặc CPU) |
| **`--max-frames`** | `Số nguyên > 0` | `None` | Giới hạn số frame kiểm thử |
| **`--list-models`** | `--list-models` | `False` | Liệt kê các mô hình có sẵn và thoát |

> [!NOTE]
> **Mối quan hệ giữa `--source` và `--stream-type`:**
> - `--source` là **địa chỉ dữ liệu cụ thể** (bắt buộc khi muốn đổi nguồn: đường dẫn file, camera index `0`, hay URL RTSP).
> - `--stream-type` là **giao thức giải mã** (mặc định là `auto`). Cơ chế `auto` sẽ tự động nhận diện từ `--source`: nếu là số (`0`, `1`) tự chuyển sang `camera`, nếu bắt đầu bằng `rtsp://` tự chuyển sang `rtsp`, còn lại là `file`. Do đó, người dùng **chỉ cần truyền `--source`**, không cần gõ thêm `--stream-type`.
---

## 📊 5. KẾT QUẢ THỰC NGHIỆM NHẬN DIỆN (EVALUATION)

Chuẩn hóa đo lường cùng điều kiện trên Tesla T4 GPU (batch 16, imgsz 640), kiểm thử trên 440 ảnh VisDrone Val và 773 ảnh từ toàn bộ 15 video P-DESTRE Val:

| Mô Hình | Tham Số | Kích Thước | VisDrone Val ($mAP_{50}$) | VisDrone Recall | P-DESTRE Val 15vids ($mAP_{50}$) | P-DESTRE Recall | Độ Trễ Suy Luận (T4) | Đánh Giá Thực Nghiệm & Khoa Học |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`yolo26n_visdrone`** *(Baseline)* | 2.5M | $5.2\text{ MB}$ | **57.35%** | 56.38% | **47.61%** | 45.05% | **2.64 ms** | Tụt gần $-10\%$ $mAP$ ở góc dốc $45^\circ-90^\circ$ do thiếu dữ liệu đỉnh đầu |
| **`yolo26n_merged`** *(Nano)* | 2.5M | $5.2\text{ MB}$ | **58.30%** | 59.09% | **88.36%** | 86.52% | **3.15 ms** | Không quên tri thức cũ (+0.95%), đột phá góc dốc, tối ưu Edge Onboard |
| **`yolo26s_merged`** *(Small)* | **9.5M** | $19.4\text{ MB}$ | **61.47%** | **63.37%** | **66.80%** | 63.70% | **5.19 ms** | **Dẫn đầu toàn diện VisDrone (+4.12% mAP, +7% Recall), tối ưu trạm mặt đất** |

---

## 📈 6. GIAO DIỆN BẢNG THÔNG SỐ HUD (HEADS-UP DISPLAY) & THỊ GIÁC

Bảng đo lường Telemetry HUD hiển thị trực tiếp ở góc trên bên trái video với thiết kế thu nhỏ $220 \times 84\text{ px}$ (giảm hơn 60% diện tích, độ trong suốt 70%, chữ sắc nét, không che khuất mục tiêu):
* **MODEL | TRACKER:** Tên mô hình AI và thuật toán bám vết đang thực thi.
* **FPS | Inf:** Tốc độ khung hình tức thời (End-to-End Loop FPS) và độ trễ suy luận mạng nơ-ron (ms).
* **Active | Total IDs:** Số đối tượng đang bám vết đồng thời và tổng số ID duy nhất (được đánh số tuần tự từ `#1` cho từng video).
* **Re-ID:** Số lượt khôi phục danh tính thành công qua Memory Bank / Trạng thái TARGET LOCK.
* **BBox Labels:** Cỡ chữ gọn gàng (`font_scale=0.36`), độ dày nét viền hộp được tinh chỉnh mảnh gọn, badge nền ôm sát vừa vặn viền hộp.

### Quy Chuẩn Màu Sắc Bounding Box Ngữ Nghĩa:
Nhằm giúp người điều khiển và phi công dễ dàng nhận diện trạng thái của từng mục tiêu mà không bị rối mắt:
* 🟡 **Màu Vàng (Yellow):** Mục tiêu người mới phát hiện lần đầu trong tầm quan sát của camera.
* 🔵 **Màu Xanh biển (Sky Blue):** Mục tiêu từng bị che khuất hoặc mất dấu tạm thời và vừa được **Appearance Memory Bank** tái nhận diện (Re-ID) khôi phục lại danh tính thành công.
* 🔴 **Màu Đỏ (Red):** Mục tiêu đang được phi công hoặc trạm mặt đất khóa bám vết chính (**Locked Target**).

---

## 📜 7. TRÍCH DẪN KHOA HỌC

* **Ultralytics Framework (v8.4.x):** One-to-One Head Native NMS-Free Real-time Detection Architecture.
* **ByteTrack:** *Zhang et al.*, "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022.
* **BoT-SORT:** *Aharon et al.*, "BoT-SORT: Robust Associations Multi-Pedestrian Tracking", arXiv:2206.14651, 2022.
* **One Euro Filter:** *Casiez, Roussel & Vogel*, "1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems", ACM CHI 2012 (DOI: `10.1145/2207676.2208639`).
* **P-DESTRE:** *Kumar et al.*, "P-DESTRE: Pedestrian Detection, Tracking, and Re-Identification from Aerial Devices", IEEE TPAMI, 2021.
* **VisDrone-DET:** *Zhu et al.*, "Vision Meets Drones: A Challenge", IEEE TPAMI, 2021.
