# Triển khai Raspberry Pi 5 UAV (RTSP + UDP C2)

Gói gọn nhẹ cài đặt luồng camera H.264 (`rtsp://<IP>:8554/live`) qua MediaMTX và tác tử UDP C2 (`14555`) tự khởi động bằng `systemd`.

## 1. Chép thư mục sang Pi 5 bằng WinSCP
- Kéo cả thư mục `scripts/pi5/` sang Pi 5 (ví dụ `/home/pi/pi5`).
- *(Tùy chọn offline)* Nếu Pi 5 không có Internet, tải sẵn `mediamtx_*_linux_arm64.tar.gz` đặt vào cùng thư mục `pi5/` trước khi chạy.

## 2. Chạy cài đặt tự động
Mở SSH trên Pi 5 và chạy:
```bash
cd ~/pi5 && sudo bash setup_pi5.sh
```
Script sẽ tự cài MediaMTX vào `/opt/pi5_uav/`, bật 2 dịch vụ `pi5-rtsp.service` & `pi5-uav-agent.service`, rồi in ra IP và URL `rtsp://<IP>:8554/live` để dán vào Web GCS.

## 3. Kiểm tra trạng thái & xem log
```bash
sudo systemctl status pi5-rtsp pi5-uav-agent --no-pager
journalctl -u pi5-uav-agent -f
```
