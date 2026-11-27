# Cấu trúc project đang sử dụng

## Các thư mục chính

| Thư mục | Đang dùng để làm gì? | Có nên xóa? |
|---|---|---|
| `.vscode` | Task VS Code để chạy training bằng Python/GPU. | Không. |
| `.venv_garment` | Môi trường Python có PyTorch, Ultralytics, OpenCV và các thư viện của project. Tên cũ có chữ `garment` nhưng vẫn là môi trường đang chạy training. | Không. |
| `landmarks_3d` | Phần AI chính: giao diện gán 12 mốc, chuẩn bị dataset, train/evaluate/predict pose, tạo quỹ đạo P1/P3. | Không. |
| `output_landmarks` | Nhãn JSON/YOLO-pose/overlay đã hiệu chỉnh cho 250 ảnh. Đây là dữ liệu gốc để dựng lại dataset. | Tuyệt đối không xóa. |
| `output_spray_plans` | Kết quả bảng vẽ: vùng cấm, preview, tọa độ 3D, IK và Unity trace mới nhất. | Giữ các run dùng trong báo cáo. |
| `robot_pipeline` | Chuyển hệ tọa độ Camera -> Robot, giải IK/FK và xuất dữ liệu cho Unity. | Không. |
| `calibration` | Ma trận/cấu hình hiệu chuẩn giữa camera, Unity và robot. | Không. |
| `dobot_cr10a` | Unity project mô phỏng robot Dobot CR10A. Chỉ giữ `Assets`, `Packages`, `ProjectSettings` và thiết lập cần thiết. | Không. |
| `ml_sim` | Mã MATLAB/Simulink kiểm tra động học robot. Cache `slprj` đã được dọn. | Giữ nếu báo cáo còn dùng mô phỏng MATLAB. |
| `tests` | Kiểm thử toán tọa độ, IK và quỹ đạo P1/P3. | Không. |
| `docs` | Tài liệu bàn giao, tài liệu IK/FK và bằng chứng kiểm tra cũ. | Không. |

## File ở thư mục gốc

| File | Ý nghĩa |
|---|---|
| `README.md` | Điểm bắt đầu ngắn gọn của project. |
| `PROJECT_STRUCTURE.md` | Tài liệu này. |
| `yolo26n-pose.pt` | Trọng số nền đang được task training sử dụng. |
| `.gitignore` | Ngăn cache/output tự sinh làm project lộn xộn. |

## Dữ liệu và kết quả quan trọng trong `landmarks_3d`

- `datasets/pants_pose_250`: dataset YOLO-pose đã chia 200/25/25.
- `datasets/pose_250_plan/pose_250_split.csv`: danh sách chia tập cố định để tái lập thí nghiệm.
- `runs/pants_landmarks_yolo26n_pose_250`: log, biểu đồ và trọng số của lần train đang chạy.
- `run_p1_p3.py`: tạo quỹ đạo phun theo P1 hoặc P3 từ 12 landmark và mask 3D.
- `trajectory_methods.py`: thuật toán zigzag P1 và biến dạng template piecewise-affine P3.

## Phần đã đưa ra khỏi project

Code segmentation cũ, các script thử nghiệm ở root, output cũ và cache Unity được
chuyển tới:

`D:\INTERN\Robot3T\archive_unused_2026-11-10`

Việc lưu ngoài project giúp VS Code gọn, không làm mất dữ liệu ngay lập tức. Khi đã
xác nhận project mới chạy ổn, có thể xóa hẳn thư mục archive này để giải phóng dung lượng.
