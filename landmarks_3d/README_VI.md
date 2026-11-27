# Pipeline đúng hướng báo cáo: P1 + P3

Module này dùng mask toàn bộ quần tách từ point cloud Zivid, không thay thế bằng
ba mask chi tiết `knee/pocket/waistband`.

## 1. Mở giao diện hiệu chỉnh 12 mốc

```powershell
cd D:\Download\robot3t_phun-main\robot3t_phun-main
& ".\.venv_garment\Scripts\python.exe" ".\landmarks_3d\landmark_gui.py" `
  --ply-dir "D:\Download\dataset\_3D" `
  --output ".\output_landmarks\gui_labels" `
  --sample 114
```

Giao diện cho phép chọn mẫu, bật/tắt mask và khung xương, kéo từng mốc trên ảnh,
xem tọa độ 2D/3D/độ cao/pháp tuyến, tính lại tự động, reset và lưu:

- `*_landmarks_3d.json`
- `*_yolo_pose.txt`
- `*_landmarks_overlay.png`

Thứ tự 12 mốc luôn cố định theo `PantsLandmarks3D.LANDMARK_NAMES`.

### Tự gán trước cho PLY mới bằng mô hình pose

```powershell
& ".\.venv_garment\Scripts\python.exe" ".\landmarks_3d\auto_label_pose_batch.py" `
  --model ".\landmarks_3d\runs\pants_landmarks_yolo26n_pose\weights\best.pt" `
  --ply-dir "D:\Download\dataset\_3D" `
  --output ".\output_landmarks\gui_labels" `
  --device 0
```

Lệnh chỉ tạo nhãn cho PLY chưa có JSON và không bao giờ ghi đè nhãn cũ. Nhãn
mới có trạng thái `needs_review`. Trong GUI, nhãn này hiện cảnh báo màu vàng;
kéo sửa 12 mốc rồi bấm **LƯU NHÃN** để đổi thành `human_reviewed`.

`prepare_pose_dataset.py` mặc định bỏ qua toàn bộ nhãn `needs_review`, vì vậy
nhãn AI chưa kiểm tra không thể vô tình đi vào lần train tiếp theo.

Với bộ 250 cặp mới, mở đúng hàng đợi 197 nhãn cần duyệt theo thứ tự ưu tiên:

```powershell
& ".\.venv_garment\Scripts\python.exe" ".\landmarks_3d\landmark_gui.py" `
  --ply-dir "D:\INTERN\Robot3T\dataset\_3D" `
  --output ".\output_landmarks\gui_labels" `
  --queue ".\landmarks_3d\datasets\pose_250_plan\review_queue.csv"
```

Hàng đợi xếp validation trước, test kế tiếp, train cuối cùng; trong từng nhóm,
mẫu bị chiếu xa khỏi mask được đưa lên trước. Split cố định nằm trong
`pose_250_split.csv`: 200 train, 25 validation, 25 test.

## 2. Chạy P1 và P3 trên cùng dữ liệu

```powershell
& ".\.venv_garment\Scripts\python.exe" ".\landmarks_3d\run_p1_p3.py" `
  --reference-ply "D:\Download\dataset\_3D\pcl_114.ply" `
  --target-ply "D:\Download\dataset\_3D\pcl_116.ply" `
  --output ".\output_landmarks\p1_p3_114_to_116" `
  --spacing-mm 25 --inset-mm 5 --waypoint-mm 8
```

- **P1**: PCA xác định trục dài, co mask vào trong, quét zigzag và tách các
  đoạn lõm kiểu boustrophedon; đoạn nối ngoài vùng có `spray_on=false`.
- **P3**: mã hóa quỹ đạo mẫu bằng tọa độ barycentric trên lưới tam giác của 12
  mốc, sau đó piecewise-affine warp sang mẫu đích và tra lại XYZ/pháp tuyến.

CSV của hai phương pháp dùng chung cột pixel, XYZ Camera, pháp tuyến, segment và
trạng thái bật/tắt súng để có thể so sánh trên cùng mẫu.

## 3. Giới hạn an toàn

Kết quả đang ở hệ Camera và phục vụ đánh giá/mô phỏng. Không đưa thẳng sang robot
thật trước khi có hand-eye, TCP, khoảng cách súng, kiểm tra va chạm và interlock.

## 4. Tạo dataset và train YOLO-Pose 12 mốc

```powershell
& ".\.venv_garment\Scripts\python.exe" ".\landmarks_3d\prepare_pose_dataset.py"

& ".\.venv_garment\Scripts\python.exe" ".\landmarks_3d\train_pose.py" `
  --epochs 120 --imgsz 640 --batch 2 --device 0
```

Dataset dùng ảnh RGB nguyên bản nhúng trong PLY, không dùng ảnh overlay. Nhãn có
12 keypoint theo đúng thứ tự cố định và `flip_idx` để augmentation lật ngang vẫn
đổi đúng cặp trái/phải.

Đánh giá sai số 2D và 3D trên validation:

```powershell
& ".\.venv_garment\Scripts\python.exe" ".\landmarks_3d\evaluate_pose.py" `
  --model ".\landmarks_3d\runs\pants_landmarks_yolo26n_pose\weights\best.pt" `
  --manifest ".\landmarks_3d\datasets\pants_pose_12\manifest.csv" `
  --output ".\landmarks_3d\runs\pants_landmarks_yolo26n_pose\evaluation_3d"
```

## 5. Dự đoán 12 mốc 3D trên PLY mới

```powershell
& ".\.venv_garment\Scripts\python.exe" ".\landmarks_3d\predict_pose_3d.py" `
  --model ".\landmarks_3d\runs\pants_landmarks_yolo26n_pose\weights\best.pt" `
  --ply "D:\Download\dataset\_3D\pcl_284.ply" `
  --output ".\landmarks_3d\runs\pose_predictions\pcl_284" `
  --device 0
```

JSON đầu ra có tọa độ ảnh, tọa độ 3D, pháp tuyến, độ cao và confidence. Mốc dự
đoán ngoài mask được chiếu về điểm gần nhất trên vải để không lấy nhầm mặt bàn.
Mô hình hiện là baseline 53 mẫu nên kết quả luôn mang cờ `review_required`.

Để dùng trực tiếp mốc học máy cho biến đổi P3, thêm `--pose-model`:

```powershell
& ".\.venv_garment\Scripts\python.exe" ".\landmarks_3d\run_p1_p3.py" `
  --reference-ply "D:\Download\dataset\_3D\pcl_114.ply" `
  --target-ply "D:\Download\dataset\_3D\pcl_284.ply" `
  --pose-model ".\landmarks_3d\runs\pants_landmarks_yolo26n_pose\weights\best.pt" `
  --output ".\output_landmarks\p1_p3_pose"
```
