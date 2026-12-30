# 📌 Backlog Issues Phát Triển Tiếp Theo (Sau Bản Phát Hành `uaveyes v1.0.0`)

> **Mốc phát hành:** `v1.0.0` (`uaveyes 1.0.0` — Headless Python SDK, `yolo26n_seg_uav_v2`, 8-Layer Pipeline + Mini-Attention + Cold Archive, kho phản biện `benchmarks/`, `143/143 pytest` PASS, `NMS = 0`).  
> **Tiến độ các Issue cũ từ `v1.2`:** Toàn bộ 5/6 issue cũ đã được giải quyết trong Pha 3–10 (huấn luyện đa miền `yolo26n_seg_uav_v2` `59.18% Box@50 / 55.01% Mask@50`, OSNet-AIN 3-Part Mini-Attention, hợp nhất BoT-SORT + Shared GMC, tích hợp phần cứng Pi 5 RTSP + UDP C2 `14555`, merge `main` và đóng gói `uaveyes v1.0.0`). Danh sách dưới đây tập trung vào các lỗi/cải tiến còn lại để sửa dần từ **`v1.0.0` → `v1.1.0` → `v2.0.0`**.

---

## Nhóm 1 — Sửa Lỗi Lõi `Track → Lock → Aim` (Ưu tiên cao — Lộ trình `v1.0.1` / `v1.1.0`)

### Issue #1 — `[Track-Lock / P0]` Khắc phục `locked_only` "khóa nửa mùa" & bổ sung Auto Compute Shedding khi `TARGET_LOCKED`
- **Labels:** `priority:high`, `track-lock`, `performance`
- **Hiện trạng & Vị trí mã nguồn:**
  - `src/controllers/tracking_workflow.py` (`lock_target_by_id`) chưa chuyển `memory_bank.mode = "locked_only"` ở chế độ standalone/SDK.
  - Kể cả khi `mode == "locked_only"`, cờ này chỉ lọc 1 dòng ở `src/models/reid/matcher.py` (`lost_id != mb.locked_target_id`), trong khi toàn bộ bộ máy MOT phía trước/sau (`batch_prep.py` trích OSNet cho cả đám đông, `identity_consolidator.py`, `cold_archive.py`, `bbox_stabilizer.py`) vẫn chạy đủ tải.
- **Đầu việc:**
  - [ ] Khi vào trạng thái `TARGET_LOCKED`, chỉ chạy Re-ID on-demand cho `locked_id` + những người trong bán kính giao cắt `<= 2.5×L` (đủ giữ ngữ cảnh `coexisted_ids` cho DRM chống tráo áo giống).
  - [ ] Tạm dừng Consolidator DSU / Cold Archive cho các ID nền không liên quan khi đang khóa 1 mục tiêu duy nhất; tự bật lại ngay khi `unlock()`.
- **DoD:** Giảm rõ rệt `reid_ms` & `track_ms` lúc đang `TARGET_LOCKED` trên `165655` (7 người), `0%` khóa nhầm người mặc áo giống.

---

### Issue #2 — `[Track-Lock / P0]` Mở làn VIP Fast-Recovery cho `locked_id` (xóa bẫy treo `Tentative 36f`)
- **Labels:** `priority:high`, `track-lock`, `re-id`
- **Hiện trạng & Vị trí mã nguồn:**
  - Khi mục tiêu đang khóa xuất hiện lại sau xoay camera (`pan_mag > 25 px`) hoặc từ mép khung hình (`is_border_clipped`), `src/models/reid/matcher.py` & `pool_lifecycle.py` đẩy ứng viên vào ID tạm âm chờ `tentative_min_clean=3` (có thể kẹt tối đa `36f ~ 1.2s`). Suốt thời gian đó `locked_id` vắng mặt trong `active_ids` khiến FSM vẫn quay 360°.
- **Đầu việc:**
  - [ ] Mở làn **VIP Fast-Recovery**: khi `locked_target_id` đang ở `lost_tracks` hoặc `cold_archive`, chấm trực tiếp các detection mới với `Lock-Anchor Gallery` (có khóa chặt bởi `coexisted_ids` + biên DRM).
  - [ ] Cho phép tái khóa trong `1–2` frame sạch khi điểm tương đồng vượt ngưỡng tin cậy cao mà không bị xếp hàng sau `tentative 36f`.
- **DoD:** Rút ngắn thời gian phục hồi khóa (Lock Recovery Time) trên `170157` & `215029`, `0` ca khóa nhầm trong bộ test đối kháng đồng phục/mép cửa.

---

### Issue #3 — `[FSM & Stabilizer / P0]` Tách hộp giả `HOLD` khỏi `FSM` & bổ sung Soft-Hysteresis (`LOCKED → COASTING → LOCAL_REACQUIRE → SPIN_SEARCH`)
- **Labels:** `priority:high`, `fsm`, `stabilizer`
- **Hiện trạng & Vị trí mã nguồn:**
  - `src/controllers/workflow_types.py` (`collect_stabilized_meta`) hiện đưa cả hộp dự đoán `is_forward_fill=True` (hộp `[HOLD]`) vào `active_ids` và `locked_bbox`. Khi mất dấu thật, hệ thống tiếp tục gửi `center_offset` của hộp giả suốt `0.50s` rồi vừa hết `[HOLD]` là `src/models/c2/protocol.py` (`TargetMissionController.update_cycle`) nhảy thẳng sang xoay 360° (`TARGET_LOST_SPIN_SEARCH`) với `0` hysteresis.
- **Đầu việc:**
  - [ ] Phân tách rõ `measured_active_ids` vs `held_ids` (`is_forward_fill`) từ Tầng 5 sang Tầng 6.
  - [ ] Bổ sung trạng thái đệm `COASTING` (giảm mềm lệnh lái / giữ cờ `is_predicted=True`) trước khi chuyển `SPIN_SEARCH`, chống giật yaw và bám "hộp ma".
- **DoD:** Không còn gửi lệnh bám giả như đo thật khi `[HOLD]`; test đối kháng xác nhận chuyển pha mượt không dao động `LOCKED ↔ SPIN_SEARCH`.

---

### Issue #4 — `[GMC & Pan / P1]` Xóa race condition `gmc_future.done()` làm rơi `pan_mag = 0.0` khi xoay nhanh
- **Labels:** `priority:high`, `gmc`, `bug`
- **Hiện trạng & Vị trí mã nguồn:**
  - `src/models/tracker.py` (`_compute_pan_mag`) kiểm tra `if gmc_future.done(): ...` — nếu luồng GMC nền chưa xong kịp thời điểm đó, `pan_mag` rơi thầm về `0.0`, khiến các cổng bảo vệ xoay nhanh (`pan_mag >= 8.0` Pan-Aware `exited_border`, `pan_mag > 25.0` Blur/Pan Freeze) hoạt động không tất định trên `170157`.
- **Đầu việc:**
  - [ ] Chờ đồng bộ kết quả `gmc_future.result()` (chỉ tốn `~1.6 ms`, vốn đã chạy song song trong suốt pha YOLO inference `~12–15 ms`) để `pan_mag` luôn chính xác và tất định 100%.
  - [ ] Nới `spike_damp_gain` của 1€ Filter (`src/models/stabilizer/bbox_stabilizer.py`) theo độ lớn `pan_mag` để tránh trễ pha ngắm lúc xoay nhanh.
- **DoD:** `pan_mag` 100% tất định giữa các lần chạy trên `170157`; giảm ID mới sinh lúc xoay nhanh.

---

### Issue #5 — `[Aiming & C2 / P1]` Thống nhất đơn vị `center_offset` nội bộ & ngắm theo trọng tâm Mask thân trên
- **Labels:** `priority:medium`, `aiming`, `c2-link`
- **Hiện trạng & Vị trí mã nguồn:**
  - `src/models/contracts.py` (`AimOffset`) đã thống nhất sạch chuẩn `dx, dy ∈ [-1.0, 1.0]` cho người dùng `uaveyes`, nhưng nội bộ `src/controllers/workflow_types.py` (`compute_c2_step_state` nhánh standalone) vẫn trả `dx, dy` theo pixel (ngược với `src/models/c2/protocol.py` chuẩn hóa `[-1.0, 1.0]`).
  - Tâm ngắm hiện tính từ tâm hình chữ nhật BBox thay vì tận dụng **mask segment** từ `yolo26n_seg_uav_v2` (dễ rung khi người vung tay/bị che chân).
- **Đầu việc:**
  - [ ] Thống nhất `workflow_types.py` dùng chung `compute_center_offset` (`dx, dy ∈ [-1, 1]` + `dx_px, dy_px`), cập nhật test tương ứng.
  - [ ] Thêm tùy chọn tính điểm ngắm theo **trọng tâm vùng thân trên (upper-torso mask centroid, 20%–55% chiều cao mask)** kèm deadband chống rung và tỷ lệ cự ly (`height_ratio`) cho bộ điều khiển bay.
- **DoD:** Giảm RMS jitter của tín hiệu ngắm `(dx, dy)` trên cảnh che khuất chân (`165655`) và thống nhất 1 chuẩn tọa độ duy nhất toàn kho.

---

## Nhóm 2 — Bảo Trì SDK `uaveyes`, Phần Cứng Pi 5 & Phản Biện Khoa Học (Lộ trình `v1.1+` / `v2.0`)

### Issue #6 — `[SDK / P2]` Hỗ trợ `include_masks=True` khi `use_memory=False` & dọn 5 private method chết
- **Labels:** `priority:low`, `sdk`, `cleanup`
- **Hiện trạng:**
  - Khi `use_memory=False`, `UAVTracker._track_baseline()` đặt `res.memory_processed = []`, nên `extract_raw_detections_from_result()` bỏ qua `res.masks` (`step.mask_by_tid == {}`).
  - Còn 5 private method không có caller (`memory_bank._lock_anchor_sim`, `prototype_gallery._calc_center/_calc_aspect_ratio/_calc_box_size`, `web_view._encode_jpeg`).
- **Đầu việc:**
  - [ ] Bổ sung trích xuất `roi_masks` trong `_track_baseline()` khi `res.masks` khả dụng.
  - [ ] Xóa sạch 5 private method chết và thêm test `UAVEyesEngine(UAVEyesConfig.fast(use_memory=False, include_masks=True))`.

---

### Issue #7 — `[Pi 5 Hardware / P2]` Đồng bộ `scripts/pi5/mediamtx.yml` (`rpiCameraExposure: sport`) lên Pi 5
- **Labels:** `priority:medium`, `hardware`, `pi5`
- **Hiện trạng:** Video xoay camera `170157` quay bằng cấu hình `mediamtx.yml` cũ chưa bật chế độ phơi sáng thể thao (`sport`), gây nhòe chuyển động nặng ở tốc độ `100–165 px/f`.
- **Đầu việc:**
  - [ ] Đồng bộ `scripts/pi5/mediamtx.yml` sang Pi 5 (`192.168.0.215`), restart `pi5-rtsp.service` và quay lại bài test xoay camera đối chứng với `170157`.

---

### Issue #8 — `[Edge / P2]` Biên dịch Pure-ONNX (`YOLO26n-seg-v2` + `OSNet` INT8) & Chế độ Biên Pi 5 + Hailo-8L (5 Tầng Lean)
- **Labels:** `priority:low`, `edge`, `hailo-8l`, `onnx`
- **Bối cảnh (từ `/brainstorm`):** Tạm gác sang sau khi hoàn thiện dứt điểm Nhóm 1 (`Track-Lock`).
- **Đầu việc:**
  - [ ] Export `yolo26n_seg_uav_v2.onnx` (opset 11 tĩnh, cắt 10 `end_node_names` cho nhánh `one2one` + `proto`) để biên dịch `.hef` trên Hailo-8L (calibration INT8 bằng ảnh UAV thực).
  - [ ] Export `osnet_x0_25` / `osnet_ain_x1_0` sang ONNX INT8 chạy theo sự kiện trên CPU Cortex-A76 Pi 5 (`0` context-switch Hailo-8L).
  - [ ] Chuyển `Picamera2` sang Dual-Stream ISP (`lores 640×640` cho NPU + `main 1280×720` đẩy vào MediaMTX publisher mode) để tránh xung đột `libcamera`.

---

### Issue #9 — `[Scientific Defense / P2]` Mở rộng kho `benchmarks/` (Chấm MOT chuẩn HOTA/IDF1 & Đối chứng Trạm vs Biên)
- **Labels:** `priority:medium`, `experiment`, `benchmarks`
- **Đầu việc:**
  - [ ] Bổ sung runner chấm **HOTA / IDF1 / MOTA / IDSW / Lock Continuity & Recovery Time** trên chuỗi có GT vào `benchmarks/ledger/05_mot_standard_gt/`.
  - [ ] Bổ sung bảng đối chứng suy hao lượng tử hóa (`FP32 .pt` vs `ONNX` vs `Hailo-8L INT8 .hef`) và độ trễ vật lý đầu–cuối **Glass-to-Command ($T_{e2e}$)** Trạm vs Biên (`tc netem` stress test) vào `benchmarks/build_paper_tables.py`.

---

### Issue #10 — `[CI/CD / P3]` Thiết lập GitHub Actions CI cho `uaveyes` & MVC AST Gate
- **Labels:** `priority:low`, `ci-cd`
- **Đầu việc:**
  - [ ] Tạo `.github/workflows/ci.yml` tự động chạy `pip install -e . --no-deps`, kiểm tra AST/SLOC (`<= 450 SLOC`, `<= 75d`, `0` UI import trong `uaveyes/`), `node --check web/*.js`, và nhóm unit test không cần GPU/video cục bộ trên mỗi Push/PR.

---

## Lệnh tạo nhanh GitHub Issues (khi có `gh` CLI)

```powershell
gh issue create -t "[Track-Lock / P0] Compute Shedding khi TARGET_LOCKED & sua locked_only nua mua" -b "Xem Issue #1 trong docs/ISSUES_BACKLOG.md (moc v1.0.0)."
gh issue create -t "[Track-Lock / P0] VIP Fast-Recovery cho locked_id (xoa bay treo Tentative 36f)" -b "Xem Issue #2 trong docs/ISSUES_BACKLOG.md (moc v1.0.0)."
gh issue create -t "[FSM & Stabilizer / P0] Tach hop gia HOLD khoi FSM & Soft-Hysteresis" -b "Xem Issue #3 trong docs/ISSUES_BACKLOG.md (moc v1.0.0)."
gh issue create -t "[GMC & Pan / P1] Xoa race condition gmc_future.done() lam roi pan_mag = 0.0" -b "Xem Issue #4 trong docs/ISSUES_BACKLOG.md (moc v1.0.0)."
gh issue create -t "[Aiming & C2 / P1] Thong nhat don vi center_offset & ngam trong tam Mask than tren" -b "Xem Issue #5 trong docs/ISSUES_BACKLOG.md (moc v1.0.0)."
gh issue create -t "[SDK / P2] Ho tro include_masks khi use_memory=False & don 5 private method chet" -b "Xem Issue #6 trong docs/ISSUES_BACKLOG.md (moc v1.0.0)."
gh issue create -t "[Pi 5 Hardware / P2] Dong bo mediamtx.yml (rpiCameraExposure: sport) len Pi 5" -b "Xem Issue #7 trong docs/ISSUES_BACKLOG.md (moc v1.0.0)."
gh issue create -t "[Edge / P2] Pure-ONNX & Che do Bien Pi 5 + Hailo-8L (5 Tang Lean)" -b "Xem Issue #8 trong docs/ISSUES_BACKLOG.md (moc v1.0.0)."
gh issue create -t "[Scientific Defense / P2] Bo sung HOTA/IDF1 & doi chung Tram vs Bien vao benchmarks/" -b "Xem Issue #9 trong docs/ISSUES_BACKLOG.md (moc v1.0.0)."
gh issue create -t "[CI/CD / P3] Thiet lap GitHub Actions CI cho uaveyes & MVC AST Gate" -b "Xem Issue #10 trong docs/ISSUES_BACKLOG.md (moc v1.0.0)."
```
