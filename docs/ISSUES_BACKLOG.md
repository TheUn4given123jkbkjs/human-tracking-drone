# 📌 Backlog Issues Phát Triển Tiếp Theo (Sau Bản Phát Hành `v1.2`)

> **Cơ sở lập danh sách:** Số liệu thực nghiệm từ phiên live DJI Goggles 3 `20261207_170330` (`4,550 frames / 222s`), bản chạy đối chứng `WP24` (`tag v1.2`, commit `331c09b`) và lộ trình nghiên cứu [RESEARCH_ROADMAP.md](./RESEARCH_ROADMAP.md).  
> **Đồng bộ lên GitHub Issues:** Máy hiện chưa cài `gh` (GitHub CLI). Khi cần đẩy trực tiếp danh sách này lên tab Issues của GitHub, chạy `winget install GitHub.cli` $\rightarrow$ `gh auth login`, rồi dùng lệnh `gh issue create` tương ứng ở cuối tệp.

---

## Issue #1 — `[Detector / P1]` Kiểm định thực địa ngoài trời (UAV 10–25m) & thu hẹp khoảng trống miền nhận diện

- **Labels:** `priority:high`, `detector`, `experiment`
- **Bối cảnh & Bằng chứng (`v1.2`):**
  - Tầng Tracking & Memory Bank đã hạ lỗi xuống rất thấp (`REMAP_CHANGE = 0.066%`, rủi ro cướp ID xa `= 0.24%`), điểm nghẽn lớn nhất còn lại nằm ở Tầng 3 (Detector `yolo26n_merged`): `raw_cov = 67.5%` khi người cúi khuất/quá sát ống kính trong phòng lab và từng nhận nhầm thoáng qua lưng ghế xoay xanh (`162321` tại `01:13`).
- **Mục tiêu & Đầu việc:**
  - [ ] Quay bộ dữ liệu kiểm định bay thật ngoài trời (độ cao 10–25m, góc xiên $15^\circ-45^\circ$ & góc dốc $60^\circ-90^\circ$) bằng DJI Goggles 3.
  - [ ] So sánh đối chứng `yolo26n_merged` vs `yolo26s_merged` và `imgsz = 640` vs `960` trên cùng video bay thật (`mAP`, `raw_cov`, `FPS`, tỷ lệ false positive).
  - [ ] Đánh giá bổ sung bộ lọc loại trừ false positive tĩnh hoặc ngưỡng `conf` thích nghi theo môi trường (trong nhà / ngoài trời).
- **Tiêu chí hoàn thành (DoD):** Có bảng đối chứng định lượng rõ ràng và chọn ra cấu hình detector tối ưu cho cả 2 chế độ: *Onboard Edge* & *Ground Station*.

---

## Issue #2 — `[Re-ID & Debug UI / P1]` Triệt tiêu 0.24% ca Re-ID cự ly xa & Xem ảnh thumbnail `anchor_frame` trực tiếp trên Debug Monitor

- **Labels:** `priority:high`, `re-id`, `debug-monitor`
- **Bối cảnh & Bằng chứng (`v1.2`):**
  - Trên `4,550 frames` (`425` ca `REID_OK`), trung vị khoảng cách là `7.1 px`, `sim` trung bình `0.869`, nhưng vẫn còn **1 ca cự ly xa (`0.24%`)** tại `f=1217` (`raw#215 → #9`, `sim=0.55`, `dist=241 px`) và `9` ca `sim < 0.58`.
  - Trên Debug Monitor hiện tại, mỗi góc nhìn trong Prototype Bank đã hiển thị chip `f<anchor_frame>(×count)`, nhưng người dùng chưa bấm xem trực tiếp ảnh crop của frame gốc đó được.
- **Mục tiêu & Đầu việc:**
  - [ ] Trong `src/memory.py`: cấm hạ ngưỡng xuống `partial_sim_thresh = 0.50` khi `dist > 150 px` (ở xa bắt buộc giữ ngưỡng chặt `>= 0.62`).
  - [ ] Trong `src/memory.py` + `src/debug_dashboard.py`: lưu thêm ảnh crop thumbnail nén nhẹ (JPEG `48×96`, ~2 KB) gắn với mỗi `_Prototype(anchor_frame_idx)`.
  - [ ] Trong `web/telemetry.html` + `web/telemetry.js`: bấm/hover vào chip `f3566(×54)` hiển thị ngay ảnh crop góc nhìn đó + khung sự kiện `REID_OK` kèm ảnh so sánh ứng viên vs prototype đã khớp.
- **Tiêu chí hoàn thành (DoD):** `far_reid (>220px)` về `0` trên `170330`, Debug Monitor hiển thị thumbnail góc nhìn với độ trễ bổ sung `< 0.2 ms/frame`.

---

## Issue #3 — `[Performance / P2]` Tăng tốc suy luận live DJI Goggles 3 lên ổn định ≥ 45–60 FPS (TensorRT FP16 / ONNX)

- **Labels:** `priority:medium`, `performance`, `gpu`
- **Bối cảnh & Bằng chứng (`v1.2`):**
  - Pipeline đã mở trần thu G3 lên `60 FPS`, tách luồng Async H.264 và tối ưu Memory (`0.076 ms/f`) + GME (`0.27–0.74 ms/f`). Tuy nhiên trên phiên live `170330`, `Inf` PyTorch vẫn chiếm `~23–25 ms/frame` nên tốc độ thực đạt `20.5 – 25.9 FPS`.
- **Mục tiêu & Đầu việc:**
  - [ ] Hỗ trợ nạp tự động trọng số đã lượng tử hóa `.engine` (TensorRT FP16) hoặc `.onnx` trong `src/detector.py` (giữ fallback `.pt` tự động).
  - [ ] Tạo script export chuẩn `scripts/export_tensorrt.py` cho `yolo26n_merged` & `yolo26s_merged`.
  - [ ] Đo benchmark đối chứng PyTorch FP16 vs TensorRT FP16 trên cùng video G3 `170330` (ghi nhận `inf_ms`, end-to-end `FPS`, sai lệch `mAP`).
- **Tiêu chí hoàn thành (DoD):** `inf_ms` giảm tối thiểu `40–50%`, luồng live G3 đạt ổn định `>= 45 FPS` trên GPU laptop.

---

## Issue #4 — `[Tracking / P2]` Kiểm định đối chứng ByteTrack vs BoT-SORT (CMC) khi Drone lượn vòng & bay nhanh

- **Labels:** `priority:medium`, `tracking`, `experiment`
- **Bối cảnh:**
  - Các phiên test live vừa qua chủ yếu quay trong nhà với tốc độ lia máy vừa phải. Cần kiểm định hệ thống khi drone bay lượn vòng nhanh, đổi cao độ liên tục và có rung lắc gimbal mạnh.
- **Mục tiêu & Đầu việc:**
  - [ ] Chạy ma trận thực nghiệm `2 model (26n, 26s) × 2 tracker (ByteTrack, BoT-SORT)` có bật/tắt `GlobalMotionEstimator` + Multi-Prototype Bank.
  - [ ] Ghi nhận đầy đủ: `FPS`, `unique_ids`, `REMAP_CHANGE`, `Jitter RMS`, và độ ổn định `[HOLD]` khi lia nhanh.
- **Tiêu chí hoàn thành (DoD):** Xuất báo cáo bảng so sánh chuẩn khoa học đưa vào bài báo / báo cáo NCKH.

---

## Issue #5 — `[C2 & Planning / P2]` Tích hợp phần cứng thật kênh C2 UDP (ESP32 / Raspberry Pi 5) & kiểm chứng hàm Planning

- **Labels:** `priority:medium`, `hardware`, `c2-link`
- **Bối cảnh:**
  - `UDPJsonDroneLink` (Discovery, PING/PONG, RTT, LOCK/UNLOCK ACK, FSM 4 trạng thái) và `BBoxStabilizer` (giảm rung Jitter `66.0%`) hiện mới kiểm thử trên loopback/Mock.
- **Mục tiêu & Đầu việc:**
  - [ ] Viết firmware/script nhận lệnh mẫu phía drone (`examples/drone_udp_agent.py` cho Raspberry Pi 5 / ESP32) tương thích giao thức JSON trong `src/target_protocol.py`.
  - [ ] Kiểm thử thực tế trên mạng Wi-Fi thật: đo RTT, tỷ lệ mất gói, phản hồi ACK khi Click-to-Lock và độ mượt tín hiệu lệch tâm $(\Delta x, \Delta y)$ cấp vào bộ điều khiển PID / Planning.
  - [ ] Xác minh hành vi an toàn Fail-Safe (`TARGET_LOST_SPIN_SEARCH` $\rightarrow$ `STANDBY_HOVER`) khi mất dấu mục tiêu khóa quá ngưỡng.
- **Tiêu chí hoàn thành (DoD):** Kết nối C2 2 chiều chạy ổn định thực tế với RTT `< 50 ms`, không gây xung đột tín hiệu điều khiển.

---

## Issue #6 — `[Release & CI / P3]` Hợp nhất PR `feature/gcs-dashboard-g3` $\rightarrow$ `main`, tạo GitHub Release `v1.2` & CI tự động

- **Labels:** `priority:low`, `ci-cd`, `release`
- **Mục tiêu & Đầu việc:**
  - [ ] Mở và review Pull Request từ `feature/gcs-dashboard-g3` vào `main`.
  - [ ] Tạo GitHub Release cho tag `v1.2` kèm tóm tắt cải tiến & biểu đồ đối chứng.
  - [ ] Thêm workflow `.github/workflows/ci.yml` tự động chạy unit tests (các test không cần GPU/video nặng) trên mỗi Push/PR.

---

## Lệnh đẩy nhanh lên GitHub Issues (sau khi cài `gh` CLI)

```powershell
# Cài đặt và đăng nhập GitHub CLI (1 lần duy nhất):
winget install --id GitHub.cli -e
gh auth login

# Tạo nhanh 6 Issues lên repo TheUn4given123jkbkjs/human-tracking-drone:
gh issue create -t "[Detector / P1] Kiem dinh bay UAV ngoai troi & thu hep khoang trong mien nhan dien" -b "Xem chi tiet Issue #1 trong docs/ISSUES_BACKLOG.md (tag v1.2)."
gh issue create -t "[Re-ID / P1] Triet tieu 0.24% Re-ID cu ly xa & xem thumbnail anchor_frame tren Debug Monitor" -b "Xem chi tiet Issue #2 trong docs/ISSUES_BACKLOG.md (tag v1.2)."
gh issue create -t "[Performance / P2] Tang toc suy luan live DJI Goggles 3 len >= 45-60 FPS (TensorRT FP16 / ONNX)" -b "Xem chi tiet Issue #3 trong docs/ISSUES_BACKLOG.md (tag v1.2)."
gh issue create -t "[Tracking / P2] Kiem dinh doi chung ByteTrack vs BoT-SORT (CMC) khi Drone luon vong" -b "Xem chi tiet Issue #4 trong docs/ISSUES_BACKLOG.md (tag v1.2)."
gh issue create -t "[C2 & Planning / P2] Tich hop phan cung that kenh C2 UDP (ESP32 / Pi5) & kiem chung Planning" -b "Xem chi tiet Issue #5 trong docs/ISSUES_BACKLOG.md (tag v1.2)."
gh issue create -t "[Release & CI / P3] Hop nhat PR feature/gcs-dashboard-g3 -> main, Release v1.2 & GitHub Actions CI" -b "Xem chi tiet Issue #6 trong docs/ISSUES_BACKLOG.md (tag v1.2)."
```
