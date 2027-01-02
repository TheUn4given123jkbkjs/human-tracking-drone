# Danh Sách Các Lỗi & Việc Cần Sửa Dần (Sau Bản `uaveyes v1.0.0`)

> **Cách đọc file này:** Mỗi mục dưới đây trình bày đúng 4 ý đơn giản:
> 1. **Ngoài thực tế bị hiện tượng gì?** (nhìn bằng mắt khi test camera/drone sẽ thấy gì)
> 2. **Hiện tại code ở đó đang làm gì nên mới bị vậy?**
> 3. **Hướng sửa cụ thể là gì?**
> 4. **Test sao để biết đã sửa xong?**
>
> *(Các việc cũ từ bản `v1.2` trước đây — như train lại `yolo26n_seg_uav_v2`, nâng cấp Re-ID Mini-Attention, gắn Pi 5 RTSP/UDP, đóng gói thư viện `uaveyes` — đều đã làm xong hết rồi. Đây là danh sách những vấn đề **còn tồn tại ở bản `v1.0.0`** để sửa từ từ.)*

---

## NHÓM 1 — Các lỗi trực tiếp ảnh hưởng tới việc Bám & Khóa Mục Tiêu (Sửa trước)

### Issue #1 — Đã bấm KHÓA 1 người rồi, nhưng máy vẫn tốn sức đi xử lý Re-ID cho tất cả mọi người xung quanh
- **Ưu tiên:** Cao (`P0`)
- **Ngoài thực tế bị hiện tượng gì?**
  - Trong phòng có 7 người (như video `165655`), dù phi công đã bấm **khóa đúng 1 người** để drone bám theo, phần mềm vẫn tốn CPU/GPU đi cắt ảnh và phân tích ngoại hình cho cả 6 người kia. Máy nặng hơn cần thiết, nhất là sau này đưa lên máy yếu (như Pi 5).
- **Hiện tại code đang làm gì nên mới bị vậy?**
  - Ở `src/controllers/tracking_workflow.py` (hàm `lock_target_by_id`): khi bạn khóa mục tiêu từ thư viện `uaveyes`, code **không bật chế độ chỉ bám mục tiêu khóa** (`memory_bank.mode = "locked_only"`).
  - Kể cả khi bật `locked_only` (lúc chạy qua Web GCS), trong `src/models/reid/matcher.py` nó chỉ bỏ qua đúng 1 bước nhỏ là *không tìm lại ID bị mất cho người lạ*, còn lại:
    - `src/models/reid/batch_prep.py` vẫn trích xuất đặc trưng OSNet định kỳ cho tất cả mọi người.
    - `src/models/reid/identity_consolidator.py` & `cold_archive.py` vẫn gộp ID và lưu hồ sơ 10 phút cho cả 6 người không cần bám.
- **Hướng sửa cụ thể:**
  - [ ] Khi đang ở trạng thái **đã khóa 1 người (`locked_id`)**: tạm dừng việc lưu hồ sơ/gộp ID cho những người đứng xa không liên quan.
  - [ ] Chỉ trích xuất ngoại hình (OSNet) cho **chính người đang khóa** và **những người đứng sát gần họ** (trong tầm khoảng `2.5` lần chiều rộng hộp, để phòng trường hợp có người mặc áo giống đi ngang qua cắt mặt thì máy vẫn biết phân biệt để không nhảy nhầm).
  - [ ] Khi bấm **Hủy khóa (`unlock`)**, bật lại toàn bộ chế độ theo dõi đám đông như bình thường.
- **Test sao để biết đã sửa xong?**
  - Chạy lại video `165655` (7 người) trong trạng thái khóa người `#1`: thời gian xử lý `reid_ms` giảm rõ rệt mà không bị nhảy nhầm sang người mặc áo trắng khác.

---

### Issue #2 — Người bị khóa vừa ló mặt ra lại mà drone vẫn đứng xoay 360° mất hơn 1 giây mới chịu nhận ra
- **Ưu tiên:** Cao (`P0`)
- **Ngoài thực tế bị hiện tượng gì?**
  - Khi người bị khóa đi khuất sau vật cản hoặc bị xoay camera trượt ra ngoài rồi vừa xuất hiện lại ngay trong khung hình, thay vì nhận ra ngay lập tức để khóa tiếp, khung của họ lại bị gắn nhãn tạm **`TENT`** (chờ xác minh) khá lâu — có lúc tới 1 giây (`36 frame`). Trong suốt 1 giây đó, bộ điều khiển bay tưởng là "vẫn đang mất dấu" nên cứ tiếp tục xoay vòng tìm kiếm.
- **Hiện tại code đang làm gì nên mới bị vậy?**
  - Để chống nhận nhầm người lạ trong đám đông, `src/models/reid/matcher.py` và `pool_lifecycle.py` bắt mọi người mới xuất hiện ở mép khung hình hoặc lúc camera đang xoay phải đi qua "hàng đợi kiểm tra" (`tentative`: ID tạm là số âm `-1, -2...`, phải đứng rõ nét liên tiếp 3 frame sạch mới được trả lại ID thật, nếu bị nhòe/che khuất có thể kẹt tối đa `36` frame).
  - Hiện tại **người đang bị khóa (`locked_id`) cũng bị xếp chung hàng đợi này** như người lạ bình thường, không có lối ưu tiên.
- **Hướng sửa cụ thể:**
  - [ ] Khi `locked_id` đang bị mất dấu (nằm trong danh sách tạm mất `lost_tracks` hoặc kho lưu 10 phút `cold_archive`), hễ có detection mới xuất hiện thì đem so thẳng với bộ ảnh gốc chuẩn nhất của người bị khóa (`_lock_anchor_protos`).
  - [ ] Nếu độ giống vượt ngưỡng an toàn cao (và không phải người khác đang đứng cùng khung hình), trả lại ngay `locked_id` chỉ sau **1–2 frame** thay vì bắt chờ hàng đợi 36 frame.
- **Test sao để biết đã sửa xong?**
  - Test trên video `215029` (người đi ra cửa rồi quay lại) và `170157` (xoay camera): thời gian từ lúc người bị khóa lọt vào khung tới lúc nhận lại `locked_id` giảm mạnh, và `0` lần nhận nhầm người khác mặc áo giống.

---

### Issue #3 — Khi mất dấu mục tiêu, hộp dự đoán giả (`[HOLD]`) làm bộ điều khiển tưởng là vẫn đang thấy người thật, rồi hết giờ lại giật xoay 360° ngay
- **Ưu tiên:** Cao (`P0`)
- **Ngoài thực tế bị hiện tượng gì?**
  - Khi người bị khóa đột ngột biến mất (ví dụ bước ra sau tường), hộp đỏ không biến mất ngay mà đứng im/trôi theo nền thêm **0.5 giây** (chế độ `[HOLD]` để chống nhấp nháy khung hình trên màn hình).
  - Vấn đề là bộ điều khiển bay (FSM) không biết đó là hộp **giả lập** — nó tưởng vẫn đang thấy người thật nên vẫn phát lệnh lái bám theo hộp giả suốt 0.5 giây. Đúng giây thứ 0.51 khi hộp giả tắt, nó giật mạnh sang chế độ quay 360° tìm kiếm ngay lập tức mà không có bước giảm tốc đệm.
- **Hiện tại code đang làm gì nên mới bị vậy?**
  - Ở `src/controllers/workflow_types.py` (hàm `collect_stabilized_meta`): code gom chung cả người **phát hiện thật** lẫn hộp **giả lập `[HOLD]`** (`is_forward_fill=True`) vào chung một danh sách `active_ids` và gửi sang Tầng 6.
  - Ở `src/models/c2/protocol.py` (hàm `TargetMissionController.update_cycle`): hễ `locked_id` không có trong `active_ids` dù chỉ đúng 1 frame là lập tức nhảy từ `TARGET_LOCKED` sang `TARGET_LOST_SPIN_SEARCH` (quay 360°).
- **Hướng sửa cụ thể:**
  - [ ] Tách riêng 2 thông tin truyền sang bộ điều khiển bay: **thấy thật** vs **đang giữ hộp giả `[HOLD]`**.
  - [ ] Thêm một bước đệm ở giữa gọi là **trôi giữ nguyên vị trí (`COASTING`)**: trong ~0.3–0.5 giây đầu mất dấu thật, tạm giảm/tắt lệnh lái để drone không đuổi theo hộp giả; nếu quá thời gian đệm mới chuyển sang xoay tìm kiếm 360°.
- **Test sao để biết đã sửa xong?**
  - Giả lập che mất người bị khóa trong 10 frame rồi hiện lại: drone không gửi lệnh lái giả theo hộp `[HOLD]` và không bị nhảy giật sang xoay 360° oan.

---

### Issue #4 — Khi xoay camera nhanh (`170157`), có lúc máy đọc nhầm tốc độ xoay bằng `0` nên các cơ chế chống nhòe không kích hoạt
- **Ưu tiên:** Trung bình–Cao (`P1`)
- **Ngoài thực tế bị hiện tượng gì?**
  - Lúc bạn thử cầm camera Pi 5 xoay nhanh (`170157`), có frame máy nhận ra là đang xoay nhanh nên đóng băng cập nhật ảnh nhòe tốt, nhưng có frame máy lại tưởng camera đang đứng yên nên vẫn lưu ảnh nhòe và tưởng người đi ra ngoài cửa.
- **Hiện tại code đang làm gì nên mới bị vậy?**
  - Để tăng tốc FPS, Tầng 2 (ước lượng chuyển động xoay nền GMC) chạy ở một luồng nền song song với YOLO.
  - Trong `src/models/tracker.py` (hàm `_compute_pan_mag`), code viết `if gmc_future.done():` — nghĩa là *"nếu luồng xoay nền tình cờ chạy xong rồi thì lấy số, còn nếu chậm hơn YOLO nửa mili-giây chưa xong kịp thì bỏ qua, coi như camera không xoay (`pan_mag = 0.0`)"*.
  - Kết quả là lúc chạy nhanh hay chậm khác nhau 1 chút là `pan_mag` lúc có lúc mất (không ổn định).
- **Hướng sửa cụ thể:**
  - [ ] Đợi lấy đúng kết quả từ `gmc_future.result()` (vì GMC chạy chỉ mất ~1.6 ms trong khi YOLO đã mất ~12 ms nên gần như xong sẵn, có chờ cũng chỉ thêm chưa tới 0.5 ms) để `pan_mag` lúc nào cũng chính xác 100%.
  - [ ] Khi `pan_mag` lớn (camera đang xoay đuổi theo người), tự nới nhẹ lực hãm chống giật của bộ lọc làm mượt hộp (`src/models/stabilizer/bbox_stabilizer.py`) để hộp không bị kéo tụt lại phía sau người.
- **Test sao để biết đã sửa xong?**
  - Chạy lặp lại video `170157` nhiều lần: giá trị `pan_mag` và số ID sinh ra giống hệt nhau giữa mọi lần chạy, hộp bám sát người hơn khi xoay nhanh.

---

### Issue #5 — Tâm ngắm hiện lấy giữa khung chữ nhật (dễ giật khi vung tay/che chân) và lệch đơn vị tọa độ bên trong code cũ
- **Ưu tiên:** Trung bình (`P1`)
- **Ngoài thực tế bị hiện tượng gì?**
  - Khi người bị khóa bước đi vung tay, hoặc đi qua sau cái bàn làm mất nửa chân dưới, khung chữ nhật co ngắn lại khiến tâm khung bị nhảy lên/xuống khá mạnh — nếu truyền thẳng vào bộ điều khiển gimbal/drone thì drone sẽ bị gật lên xuống theo.
  - Ngoài ra, ở bên trong code cũ: `src/models/c2/protocol.py` tính độ lệch tâm theo tỷ lệ `[-1.0 đến +1.0]`, còn một nhánh nội bộ ở `src/controllers/workflow_types.py` lại lưu độ lệch theo số `pixel` (thư viện `uaveyes` ở ngoài đã tự đổi về `[-1, 1]` giúp người dùng rồi, nhưng bên trong `src/` vẫn nên thống nhất cho đỡ rối).
- **Hiện tại code đang làm gì nên mới bị vậy?**
  - Dù mô hình `yolo26n_seg_uav_v2` đã tách sẵn **mặt nạ hình dáng cơ thể người (mask)** ở Tầng 3, hàm tính tâm ngắm `compute_center_offset` (`src/models/c2/protocol.py`) vẫn chỉ lấy `(x1 + x2) / 2, (y1 + y2) / 2` của hình chữ nhật BBox.
- **Hướng sửa cụ thể:**
  - [ ] Sửa nhánh standalone trong `src/controllers/workflow_types.py` dùng chung đúng 1 hàm `compute_center_offset` (trả về `dx, dy` trong `[-1, 1]` và `dx_px, dy_px`).
  - [ ] Thêm tùy chọn tính tâm ngắm dựa trên **phần thân trên của mặt nạ mask** (vùng ngực/vai, khoảng 20%–55% từ đỉnh đầu xuống) — vì dù mất chân hay vung tay, vùng ngực/vai luôn đứng yên và chắc nhất.
  - [ ] Thêm vùng chết nhỏ (`deadband`, ví dụ lệch `< 3%` khung hình thì coi như bằng `0`) để drone không bị lắc qua lắc lại quanh tâm.
- **Test sao để biết đã sửa xong?**
  - Đo độ rung của tín hiệu `(dx, dy)` trên video có người bị che nửa dưới (`165655`): tâm ngắm mượt hơn hẳn so với tâm BBox.

---

## NHÓM 2 — Dọn dẹp kỹ thuật, Phần cứng Pi 5 & Phản biện khoa học (Làm dần về sau)

### Issue #6 — Khi tắt bộ nhớ Re-ID (`use_memory=False`) mà vẫn muốn lấy mặt nạ Mask từ `uaveyes` thì bị trả về rỗng
- **Ưu tiên:** Thấp (`P2`)
- **Ngoài thực tế bị hiện tượng gì?**
  - Nếu người dùng thư viện `uaveyes` muốn chạy siêu nhanh nên tắt Re-ID (`use_memory=False`) nhưng vẫn bật `include_masks=True` để lấy mask hình người, kết quả trả ra đang bị `mask = None`.
- **Hiện tại code đang làm gì nên mới bị vậy?**
  - Ở `src/models/tracker.py` (hàm `_track_baseline`): khi `use_memory=False`, code bỏ qua bước cắt mặt nạ ROI từ đầu ra YOLO nên `mask_by_tid` bị rỗng.
  - Nhân tiện cũng còn 5 hàm nội bộ cũ không ai gọi nữa (`_lock_anchor_sim`, `_calc_center`, `_calc_aspect_ratio`, `_calc_box_size`, `_encode_jpeg`).
- **Hướng sửa cụ thể:**
  - [ ] Bổ sung cắt mask trong `_track_baseline()` khi YOLO có trả về `res.masks`, đồng thời xóa 5 hàm thừa kia đi cho sạch.

---

### Issue #7 — Camera trên Raspberry Pi 5 vẫn đang dùng cấu hình cũ nên quay xoay bị nhòe hình
- **Ưu tiên:** Trung bình (`P2`)
- **Ngoài thực tế bị hiện tượng gì?**
  - Khi bạn test xoay camera Pi 5 (`170157`), khung hình bị nhòe chuyển động khá nặng, làm AI nhận diện người khó hơn hẳn lúc đứng yên.
- **Hiện tại đang làm gì nên mới bị vậy?**
  - Trong repo mình đã thêm dòng `rpiCameraExposure: sport` (tốc độ màn trập nhanh chống nhòe) ở `scripts/pi5/mediamtx.yml`, nhưng **chưa chép đè file này sang con Pi 5 (`192.168.0.215`)** và chưa restart dịch vụ `pi5-rtsp`.
- **Hướng sửa cụ thể:**
  - [ ] Chép `scripts/pi5/mediamtx.yml` sang Pi 5 (qua WinSCP hoặc `scp`), chạy `sudo systemctl restart pi5-rtsp`, rồi quay thử lại 1 đoạn xoay camera để so trực tiếp với `170157`.

---

### Issue #8 — Đưa xuống chạy trực tiếp trên biên Raspberry Pi 5 + Hailo-8L (Làm sau khi Nhóm 1 ổn định)
- **Ưu tiên:** Để sau (`P2`)
- **Vấn đề thực tế:**
  - Hiện tại Pi 5 mới chỉ quay và truyền video qua Wi-Fi về laptop xử lý (phụ thuộc sóng Wi-Fi). Khi nào muốn drone tự xử lý độc lập trên Pi 5 + Hailo-8L (`13 TOPS`), sẽ cần 3 việc đã khảo sát sẵn ở bản `/brainstorm`:
    - [ ] Xuất `yolo26n_seg_uav_v2` sang ONNX (cắt 10 nút đầu ra `one2one` + `proto`) rồi biên dịch sang `.hef` cho Hailo-8L (vì lệnh tự động của Ultralytics chưa hỗ trợ `yolo26-seg`).
    - [ ] Xuất Re-ID (`osnet_x0_25` hoặc `osnet_ain_x1_0`) sang ONNX INT8 chạy trên 4 nhân CPU của Pi 5 theo sự kiện để không làm giật chip Hailo-8L.
    - [ ] Chuyển camera Pi 5 sang chế độ 1 tiến trình tách 2 luồng (`640×640` cho AI + `720p` đẩy ra MediaMTX) để không bị lỗi `Device or resource busy` khi tranh giành camera với MediaMTX.

---

### Issue #9 — Bổ sung thước đo học thuật chuẩn quốc tế (HOTA / IDF1) vào kho đối chứng `benchmarks/`
- **Ưu tiên:** Trung bình (`P2`)
- **Vấn đề thực tế:**
  - Hiện kho `benchmarks/` đã khóa an toàn toàn bộ bảng đối chứng `mAP@50` (4 mô hình × 5 miền) và chỉ số tracking (`Unique IDs`, `REID_OK`, `Lock %`). Tuy nhiên khi ra hội đồng NCKH hoặc viết bài báo quốc tế, người phản biện thường hỏi thêm các chỉ số chuẩn MOT như **HOTA, IDF1, MOTA, IDSW** và **độ trễ thực từ lúc camera thấy đến lúc lệnh điều khiển tới drone**.
- **Hướng sửa cụ thể:**
  - [ ] Viết thêm script chấm HOTA / IDF1 trên 1–2 đoạn video có nhãn chuẩn GT và lưu vào `benchmarks/ledger/`.

---

### Issue #10 — Tự động kiểm tra test trên GitHub mỗi khi push code (GitHub Actions CI)
- **Ưu tiên:** Thấp (`P3`)
- **Vấn đề thực tế:**
  - Hiện mỗi lần sửa code đều phải tự chạy `pytest` và `node --check` bằng tay trên máy.
- **Hướng sửa cụ thể:**
  - [ ] Thêm file `.github/workflows/ci.yml` để GitHub tự chạy `pip install -e . --no-deps`, kiểm tra giới hạn SLOC/MVC AST, kiểm tra JS và các test không cần GPU mỗi lần push.

---

### Issue #11 (GitHub #12) — Nâng cấp `uaveyes.lock()` trả kèm tọa độ `(x, y)` & thêm cờ bật/tắt vẽ mũi tên ngắm (`show_aim_arrow`)
- **Ưu tiên:** Cao (`P1`)
- **Ngoài thực tế cần gì?**
  - Khi người dùng gọi `engine.lock(target_id)` (hoặc `lock_at_point`), muốn nhận lại **ngay cặp tọa độ mục tiêu `(x, y)` và độ lệch tâm `(dx, dy)`** mà không phải đi tìm lại trong `tracks`, kèm cờ bật/tắt `show_aim_arrow` để hiện mũi tên ngắm trực quan khi cần (tắt đi khi chạy thuần điều khiển cho nhẹ).
- **Hướng sửa cụ thể:**
  - [ ] Bổ sung `target_x, target_y` vào `AimOffset` và `aim_offset` vào `LockResult`; cập nhật `UAVEyesEngine.lock()` / `lock_at_point()` trả kèm ngay.
  - [ ] Thêm cờ `show_aim_arrow=False` kèm hàm tiện ích `UAVEyesEngine.render(frame, result, show_aim_arrow=...)` vẽ trên bản sao sạch (không vẽ đè lên ảnh gốc).

---

### Issue #12 (GitHub #13) — Đối chứng phương án trích đặc trưng Re-ID thích nghi góc nhìn / mặt nạ `mask` thay cho chia cứng 3 dải ngang
- **Ưu tiên:** Trung bình (`P2`)
- **Ngoài thực tế bị hạn chế gì?**
  - Khi người ngồi sau bàn/laptop, dải `Chân` gần như biến mất; còn khi drone nhìn từ trên cao (`60°–90°`), cơ thể người thành hình tròn/bầu dục (đầu ở giữa, vai bao quanh) nên chia cứng 3 lát ngang (`Đầu / Thân / Chân`) không còn khớp.
- **Hướng thử nghiệm & đối chứng (làm sau Nhóm P0):**
  - [ ] So sánh A/B phương án chia 3 dải hiện tại với **Mask-Adaptive Pooling** (chỉ gom đặc trưng trên pixel cơ thể thật trên `mask`) và **Hình học thích nghi theo dáng khung** (góc trên cao tách vòng tâm đầu vs vòng ngoài vai/áo) trên video thật theo quy trình `system-qa`.
