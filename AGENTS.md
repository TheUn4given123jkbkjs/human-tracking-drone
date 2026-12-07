# Hướng dẫn Agent Nghiên cứu Khoa học (Academic Research Guidelines)

## 1. Luồng Lập Kế Hoạch & Khóa Ngữ Cảnh (`planning` -> `checkpoint`)
- **Khi thiết kế thực nghiệm / giai đoạn mới (`planning`):** Khảo sát hiện trạng dữ liệu & mã nguồn $\rightarrow$ Dùng `ask_question` hỏi chốt các quyết định trọng yếu ($H_0/H_1$, chia tập dữ liệu, metric, kiến trúc) $\rightarrow$ Định hình Kế hoạch Tổng quát và chờ người dùng duyệt trước khi sinh checklist.
- **Khi kế hoạch đã duyệt & đầu mỗi phiên làm việc (`checkpoint`):** BẮT BUỘC đọc `local/docs/context_checkpoint.md` (hoặc tệp checkpoint hiện hành) và `local/docs/subtask_plan_XX.md` đang `in_progress`; cập nhật `[x]` định lượng 1 dòng ngay sau mỗi bước kiểm chứng.

## 2. Liêm Chính Học Thuật & Kỷ Luật Thực Nghiệm
- **Mục tiêu:** Thực hiện nghiên cứu với sự liêm chính học thuật, phương pháp luận thực nghiệm chuẩn xác và kỷ luật kỹ thuật (`karpathy-guidelines`).
- **Tuyệt đối không ảo giác (`web-verification`):** Tra cứu y văn/bài báo/dữ liệu thực nghiệm qua `search_web` hoặc tài liệu sơ cấp trước khi đưa ra kết luận.
- **Cô lập dữ liệu & chống rò rỉ (`research-methodology`):** Tuyệt đối không nạp nhãn kiểm định vào quá trình huấn luyện hay trích xuất đặc trưng (tuân thủ nghiêm ngặt Sequence-level split).
- **Minh bạch giả thuyết:** Mọi luận điểm phải gắn liền với luận cứ thực nghiệm và phương pháp chứng minh rõ ràng ($H_0 / H_1$).
- **Tập trung nghiên cứu:** 80% trọng tâm là tối ưu hóa mô hình thị giác AI (YOLO26 Native NMS-Free) và thuật toán tracking (ByteTrack & BoT-SORT); 20% là ứng dụng thực nghiệm hỗ trợ phi công.
