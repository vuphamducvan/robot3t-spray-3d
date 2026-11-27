# Robot3T — Automated 3D Garment Spray-Painting Trajectory System

Hệ thống tự động thu nhận đám mây điểm 3D từ camera **Zivid 2 M70**, nhận diện **12 mốc giải phẫu 3D (YOLO-Pose)**, phân loại kích thước quần, sinh & chuyển quỹ đạo phun theo **4 phương pháp (`P1`, `P3`, `P4`, `P3+P4`)**, giải động học nghịch 6-DOF và kiểm tra an toàn cho **Dobot CR10A**, điều khiển trực quan qua **Web Studio (HTTP + UDP realtime)** và mô phỏng trực tiếp trên **Unity 6**.

## Tải bộ dữ liệu ảnh 2D & 3D (Google Drive)

Do bộ dữ liệu ảnh RGB 2D và đám mây điểm 3D `.ply` có dung lượng lớn (~10 GB) vượt giới hạn lưu trữ Git, toàn bộ dữ liệu mẫu được lưu trữ tại Google Drive:

- **Link tải Dataset 2D / 3D:** https://drive.google.com/drive/folders/1SgVTqsZ_txfixqRiVQi5zYIRzL1rIs78

Sau khi tải về và giải nén, đặt dữ liệu vào một trong hai vị trí sau:
- Mặc định: `D:\INTERN\Robot3T\dataset\_3D` (và `_2D`), hoặc
- Đặt ngay trong thư mục dự án `dataset\_3D` rồi chạy Web Server với tham số `--dataset-dir dataset\_3D` (ảnh chụp trực tiếp từ Zivid đặt tại `output_spray_plans\zivid_live`).

## Kiến trúc hệ thống

```text
Zivid 2 M70 (HDR 3D RGB-D)
        │
        ▼
Python Web Control Server (web_server/robot3t_server.py — HTTP :8080)
  ├── YOLO-Pose 12 Landmarks + Contour Refinement (landmarks_3d/)
  ├── P1 (2.5D Zigzag vuông góc sàn) & P3 / P4 / P3+P4 (6-DOF vuông góc mặt vải 3D)
  ├── Shape-Preserving Transfer + Anti-Cliff Safe Margin + Z-Spike Filter
  └── CR10A 6-DOF IK + Safety Gate (robot_pipeline/solve_ik_cr10a.py)
        │  ▲
   UDP :9090 │  │ UDP :9091 (Live Telemetry 10 Hz: J1..J6, TCP, Tilt°)
        ▼  │
Unity 6 Client (dobot_cr10a/)  ◄──►  Web Studio Browser UI (http://127.0.0.1:8080)
```

## Cấu trúc thư mục chính

| Thư mục / File | Vai trò |
|---|---|
| `web_server/` | Máy chủ HTTP REST + giao thức UDP hai chiều (`robot3t_server.py`, `udp_protocol.py`, `static/index.html`) |
| `landmarks_3d/` | Nhận diện 12 mốc 3D (`extractor.py`, `predict_pose_3d.py`), phân loại size (`size_classifier.py`), `P1/P3/P4/P3+P4` (`trajectory_methods.py`, `p4_registration.py`, `spray_planner.py`), benchmark & biểu đồ |
| `robot_pipeline/` | Động học thuận/nghịch CR10A + Safety Gate (`solve_ik_cr10a.py`), cầu nối Zivid SDK (`zivid_capture_bridge.py`), hiệu chuẩn Hand-Eye (`hand_eye_calibration.py`), bộ gửi lệnh TCP (`dobot_cr10a_tcp_sender.py`) |
| `dobot_cr10a/` | Dự án Unity 6: hiển thị Point Cloud / Mặt Mesh 3D + 5 thuật toán vá lỗ (`PLYDirectLoader.cs`), điều khiển robot CR10A (`DobotCR10AIKController.cs`), cầu nối UDP (`UnityUdpClientBridge.cs`) |
| `output_spray_plans/benchmark_p1_p3_p4/` | Kết quả benchmark định lượng (`benchmark_summary.json`, `decision_matrix.md`, biểu đồ mật độ Gauss) |
| `output_spray_plans/report_artifacts/` | Bảng ablation & biểu đồ 300-DPI phục vụ báo cáo |
| `tests/` | Bộ kiểm thử tự động (`pytest` — 30 unit & integration tests) |
| `RUN_WEB_STUDIO.bat` | Khởi chạy nhanh Web Server + tự mở trình duyệt Web Studio |
| `RUN_SPRAY_PLANNER.bat` | Khởi chạy nhanh giao diện PyQt5 (`landmarks_3d/landmark_gui.py`) |

## Hướng dẫn chạy nhanh

### 1. Cài đặt môi trường Python
```powershell
python -m venv .venv_garment
.\.venv_garment\Scripts\pip.exe install -r requirements.txt
# (Tùy chọn nếu cắm camera Zivid 2 M70 thật — cài phiên bản khớp Zivid SDK trên máy)
.\.venv_garment\Scripts\pip.exe install zivid
```

### 2. Chạy Web Studio + Unity UDP (Khuyên dùng)
1. Nháy đúp **`RUN_WEB_STUDIO.bat`** (hoặc chạy `.venv_garment\Scripts\python.exe web_server\robot3t_server.py --open-browser`) → trình duyệt tự mở tại `http://127.0.0.1:8080`.
2. Mở thư mục `dobot_cr10a` bằng **Unity 6** và bấm **Play** → Unity tự lắng nghe UDP `:9090` và gửi Telemetry về `:9091`.
3. Trên Web Studio: chụp Zivid thật (hoặc chọn mẫu PLY) → vẽ nét phun / lưu Mẫu chuẩn → chọn **`P1`** (2.5D vuông góc sàn) hoặc **`P3 / P4 / P3+P4`** (6-DOF vuông góc mặt quần 3D) → bấm **XUẤT IK & GỬI SANG UNITY (UDP)**.

### 3. Chạy kiểm thử tự động
```powershell
.\.venv_garment\Scripts\python.exe -m pytest -q
```
