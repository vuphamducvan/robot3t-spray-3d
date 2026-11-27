# Bàn giao dự án tự động sinh chương trình phun Robot 3T

## Cách dùng trong ChatGPT Project

Tải file này vào ChatGPT Project và mở một cuộc trò chuyện mới với yêu cầu:

> Tiếp tục dự án theo file BAN_GIAO_CHATGPT_PROJECT.md. Trước tiên hãy kiểm tra trạng thái dữ liệu và code hiện tại, sau đó train mô hình segmentation bằng GPU, đánh giá kết quả và tiếp tục pipeline 2D → 3D → Robot Global → IK. Không điều khiển robot thật khi chưa hoàn tất hiệu chuẩn hand-eye, TCP và kiểm tra an toàn.

File này ghi lại trạng thái thực tế ban đầu tại ngày 05/11/2026 và được cập nhật
ngày 09/11/2026. Các tài liệu PDF bên dưới là tài liệu yêu cầu và góp ý của dự
án, không phải lệnh tự động thay thế yêu cầu của người dùng.

> **Cập nhật hướng triển khai 09/11/2026:** pipeline chính của đề tài là mask
> toàn bộ quần → 12 mốc giải phẫu 2D/3D → P1 zigzag làm baseline → P3
> landmark-template để đổi cỡ/biến dạng → P4 registration khi có dữ liệu đủ.
> Segmentation `knee/pocket/waistband` vẫn được giữ để nhận dạng vùng hiệu ứng
> hoặc vùng cấm, nhưng không còn được xem là đầu ra quỹ đạo cuối cùng.

# Mục tiêu dự án

Từ ảnh và point cloud Zivid của quần jean:

1. Nhận dạng các thành phần `knee`, `pocket`, `waistband` bằng instance segmentation.
2. Trích đường bao polygon của từng vùng phát hiện.
3. Ánh xạ pixel `(u, v)` sang tọa độ Camera `(X, Y, Z)` bằng organized PLY của Zivid.
4. Chuyển tọa độ Camera sang Robot Global.
5. Giải IK cho Dobot CR10A và kiểm chứng trong Unity.
6. Phát triển tiếp từ đường bao sang quỹ đạo phun có khoảng cách súng, hướng pháp tuyến, độ chồng lấn, tốc độ TCP và kiểm tra hình học.

# Đường dẫn quan trọng

## Mã nguồn chính

```text
D:\Download\robot3t_phun-main\robot3t_phun-main
```

## Module segmentation đã tạo

```text
D:\Download\robot3t_phun-main\robot3t_phun-main\garment_segmentation
```

Các file chính:

- `prepare_dataset.py`: chuyển LabelMe polygon sang YOLO segmentation và chia train/validation.
- `train.py`: train mô hình segmentation.
- `train_gpu.ps1`: chuẩn bị dataset rồi train 200 epochs trên GPU.
- `predict_contours.py`: suy luận, trích contour 2D và ánh xạ sang contour 3D Camera.
- `run_detected_region_pipeline.py`: chạy detect → Camera 3D → Robot Global → IK và xuất CSV.
- `auto_label_yoloe.py`: thử pseudo-label; kết quả zero-shot yếu, không dùng nhãn rỗng để train.
- `annotate.ps1`: mở LabelMe.
- `README_VI.md`: hướng dẫn vận hành module.
- `classes.txt`: thứ tự class là `knee`, `pocket`, `waistband`.

## Dataset

```text
D:\Download\dataset
├── _2D                    59 ảnh PNG
├── _3D                    53 point cloud PLY
└── annotations_labelme    59 file JSON LabelMe
```

File nén gốc:

```text
D:\Download\dataset-20261029T091625Z-1-001.zip
```

Chỉ có 11 ID ảnh và PLY trùng nhau:

```text
71, 80, 114, 116, 117, 138, 145, 159, 223, 229, 284
```

Không được ánh xạ 2D → 3D giữa hai file khác ID.

## Unity

```text
D:\Download\robot3t_phun-main\robot3t_phun-main\dobot_cr10a
```

Script liên quan:

```text
dobot_cr10a\Assets\src\DobotCR10AIKController.cs
```

Unity hiện mặc định tìm file:

```text
../output_coordinates/camera_to_robot_visible_v1/04_camera_to_robot_trace.csv
```

Ảnh chụp trước đây báo lỗi không tìm thấy file CSV này. Điều đó có nghĩa là Unity chưa nạp được kết quả, không có nghĩa phép biến đổi Camera → Robot đã chạy thành công. Cần tạo đúng CSV hoặc sửa trường `Trajectory Csv Path` trong Inspector sang file thực tế do pipeline mới xuất ra.

# Trạng thái nhãn

Đã hoàn thành nhãn cho toàn bộ 59 ảnh:

| Class | Số instance |
|---|---:|
| `knee` | 118 |
| `pocket` | 111 |
| `waistband` | 59 |

- Không có JSON lỗi cú pháp.
- Mỗi vùng được gán bằng polygon để train instance segmentation.
- Chưa có class `pants` cho mask toàn bộ chiếc quần.

Ý nghĩa:

- Bộ nhãn hiện tại đủ để train đường bao quanh gối, túi và cạp.
- Nếu cần đường bao ngoài toàn bộ chiếc quần, cần bổ sung class `pants` hoặc tự sinh mask quần từ point cloud bằng tách mặt bàn RANSAC và ngưỡng chiều cao.
- Nếu cần phun phủ bên trong vùng, contour khép kín chưa đủ; phải sinh đường zigzag hoặc offset có bước chạy và độ chồng lấn.

# Môi trường GPU đã cài

```text
Python       3.11.15 64-bit
PyTorch      2.7.1+cu118
CUDA         hoạt động
GPU          NVIDIA GeForce GTX 1050 Ti 4 GB
Ultralytics  8.4.192
```

Virtual environment:

```text
D:\Download\robot3t_phun-main\robot3t_phun-main\.venv_garment
```

Cấu hình train hiện tại:

```text
Model:  YOLO26n instance segmentation
imgsz:  640
batch:  2
epochs: 200
device: 0
AMP:    bật
```

Mô hình chưa được train sau khi hoàn tất nhãn. Thư mục `garment_segmentation\runs` chưa tồn tại và chưa có `best.pt`.

# Lệnh cần chạy tiếp

Mở PowerShell:

```powershell
cd D:\Download\robot3t_phun-main\robot3t_phun-main
powershell -ExecutionPolicy Bypass -File .\garment_segmentation\train_gpu.ps1
```

Kết quả tốt nhất dự kiến:

```text
garment_segmentation\runs\garment_parts_yolo26n_seg\weights\best.pt
```

Sau khi train, cần kiểm tra ít nhất:

- mAP50, mAP50-95 cho mask và box.
- Precision, recall theo từng class.
- Ảnh validation có overlay mask.
- Dấu hiệu overfit do chỉ có 59 ảnh.
- Tốc độ suy luận trên GTX 1050 Ti.
- Các ảnh validation có bị quá giống ảnh train do cùng phiên chụp hay không.

Ví dụ suy luận trên cặp ảnh–PLY cùng ID:

```powershell
.\.venv_garment\Scripts\python.exe .\garment_segmentation\predict_contours.py `
  --model .\garment_segmentation\runs\garment_parts_yolo26n_seg\weights\best.pt `
  --image D:\Download\dataset\_2D\image_114.png `
  --ply D:\Download\dataset\_3D\pcl_114.ply `
  --output .\output_regions\image_114 `
  --device 0 --spacing-mm 5
```

Chạy toàn chuỗi đến Robot Global và IK:

```powershell
.\.venv_garment\Scripts\python.exe .\garment_segmentation\run_detected_region_pipeline.py `
  --model .\garment_segmentation\runs\garment_parts_yolo26n_seg\weights\best.pt `
  --image D:\Download\dataset\_2D\image_114.png `
  --ply D:\Download\dataset\_3D\pcl_114.ply `
  --output .\output_regions\image_114_robot `
  --device 0 --spacing-mm 5
```

File `*_camera_to_robot_trace.csv` chứa tọa độ Camera, Robot Global và J1–J6 trên cùng hàng. Cần trỏ Unity tới đúng file được tạo.

# Đối chiếu với hai tài liệu dự án

## Tài liệu nguồn

```text
D:\INTERN\Robot3T\Nhom2_Tu-dong-sinh-chuong-trinh-phun_Decuong.pdf
D:\INTERN\Robot3T\Gop-y-Bao-cao-lan-1-Tu-dong-sinh-chuong-trinh-phun.pdf
```

Hướng hiện tại phù hợp rõ với phần nhận dạng và pipeline 2.5D:

- Dùng segmentation để nhận dạng vùng và mốc hình học.
- AI chỉ đảm nhiệm nhận dạng; thuật toán hình học sinh contour/quỹ đạo.
- Mask pixel được ánh xạ sang XYZ của Zivid.
- Sau đó chuyển Camera → Robot Global → IK.

Tài liệu góp ý đề xuất pipeline tám khâu:

1. Thu nhận RGB và XYZ từ Zivid.
2. Tiền xử lý point cloud, tách mặt bàn và lọc nhiễu.
3. Phân vùng YOLO rồi ánh xạ mask sang điểm 3D.
4. Ước lượng bề mặt và pháp tuyến.
5. Sinh quỹ đạo gốc bằng template registration hoặc coverage zigzag.
6. Tạo pose súng theo pháp tuyến, khoảng cách và độ chồng lấn.
7. Kiểm tra IK, giới hạn khớp, kỳ dị, va chạm, độ phủ và tốc độ TCP.
8. Xuất lệnh qua mô phỏng trước rồi mới đến CR10A thật.

Module hiện tại hoàn thành đúng trọng tâm của khâu 3, có một phần khâu 5, 7 và 8, nhưng chưa hoàn tất toàn pipeline.

# Những phần còn thiếu so với tài liệu

1. Đề cương yêu cầu tối thiểu 300 ảnh có nhãn và bao phủ ba cỡ; hiện mới có 59 ảnh và chưa xác nhận đủ ba cỡ.
2. Chưa có mask toàn bộ quần, mốc đáy quần và mép ống. `knee` hữu ích nhưng không thay thế toàn bộ các mốc hình học trong đề cương.
3. Đường bao hiện tại chỉ là contour. Chưa có thuật toán phủ vùng zigzag/offset, độ chồng lấn, khoảng cách súng, lưu lượng hoặc tốc độ TCP.
4. Hướng dụng cụ hiện chủ yếu cố định; chưa ước lượng pháp tuyến bề mặt cho từng điểm.
5. Ma trận Camera → Robot mới phục vụ kiểm chứng scene Unity; chưa có kết quả hiệu chuẩn hand-eye và TCP trên hệ thật kèm sai số.
6. Chưa kiểm tra đầy đủ va chạm, kỳ dị, giới hạn khớp, tầm với và độ đều tốc độ TCP.
7. Chưa so sánh ít nhất hai phương pháp trên cùng dữ liệu, ví dụ contour/zigzag, landmark-template và template registration ICP + CPD/TPS.
8. Chưa có bộ chỉ tiêu định lượng hoàn chỉnh: IoU/mAP, sai số đường đi, Hausdorff, sai số khoảng cách/góc súng, độ phủ, tràn vùng và thời gian từng khâu.

# Thứ tự triển khai được khuyến nghị

## Giai đoạn 1 — khép kín pipeline 2.5D

1. Train bộ nhãn 59 ảnh để có baseline và lưu toàn bộ metric.
2. Chạy inference trên validation/test và sửa các nhãn có dấu hiệu sai nếu cần.
3. Thử trên 11 cặp ảnh–PLY đúng ID và kiểm tra trực quan contour 3D.
4. Quyết định mask toàn bộ quần: gán thêm class `pants` hoặc tự sinh từ point cloud.
5. Ước lượng pháp tuyến từ point cloud thay cho hướng Camera `-Z` cố định.
6. Sinh quỹ đạo coverage zigzag/offset nằm trong mask và tránh túi/cạp nếu đó là vùng cấm phun.
7. Hoàn thiện hiệu chuẩn hand-eye và TCP, ghi lại sai số từng khâu.
8. Kiểm tra Unity/IK, tầm với, giới hạn khớp, kỳ dị, va chạm và tốc độ TCP.
9. Chỉ chạy bút thử hoặc mô phỏng; chưa bật phun thật.

## Giai đoạn 2 — đổi cỡ tự động

1. Có dữ liệu đủ ba cỡ và nhiều vị trí/góc đặt.
2. Dạy quỹ đạo mẫu trên một cỡ chuẩn.
3. So sánh phương pháp landmark-template với registration ICP rồi CPD/TPS.
4. Đánh giá sai số trên cùng tập kiểm thử và chọn phương pháp bằng số liệu.

## Giai đoạn 3 — bề mặt 3D thật

Ghép nhiều góc hoặc camera trên robot, dựng lưới bề mặt, sinh quỹ đạo theo bề mặt cong và mô phỏng độ phủ trước khi chạy thật.

# Các quyết định kỹ thuật cần giữ

- Dùng instance segmentation, không dùng bounding box detection đơn thuần, vì cần mask và contour thực của từng vùng.
- Không ghép ngẫu nhiên ảnh với PLY khác ID.
- Không coi contour quanh vùng là quỹ đạo phun phủ hoàn chỉnh.
- Không cho mô hình AI tự sinh trực tiếp lệnh robot ở giai đoạn này; dùng thuật toán hình học có ràng buộc và kiểm tra được.
- Không điều khiển robot thật bằng ma trận Unity hoặc ma trận chưa hiệu chuẩn.
- Mọi quỹ đạo phải qua kiểm tra hình học và mô phỏng trước khi xuất sang robot.

# Kết quả bàn giao hiện tại

- Môi trường GPU đã hoạt động.
- Module chuẩn bị dataset, train, suy luận contour và pipeline 2D → 3D → Robot Global → IK đã có trong project.
- 59 ảnh đã được gán nhãn đầy đủ cho ba class hiện tại.
- Mô hình segmentation chi tiết đã train và đã kiểm thử trên 11 cặp ảnh–PLY.
- Mask toàn bộ quần đã được tự sinh từ point cloud bằng mặt phẳng RANSAC và độ cao.
- Module `landmarks_3d` đã có đủ 12 mốc, tọa độ 3D, pháp tuyến, nhãn YOLO-pose
  và giao diện PyQt5 để duyệt/chỉnh/lưu giống hướng minh họa của báo cáo.
- P1 zigzag/boustrophedon và P3 barycentric piecewise-affine đã chạy trên cùng
  schema CSV; kết quả mẫu nằm trong `output_landmarks\p1_p3_114_to_116`.
- Bước tiếp theo là đánh giá định lượng P1/P3 trên nhiều mẫu, dạy quỹ đạo thiết
  kế chuẩn cho P3, rồi mới triển khai P4 ICP + CPD/TPS.
+

# Cập nhật 2026-11-09 — YOLO-Pose 12 mốc và P3

- Đã hiệu chỉnh/lưu 53 mẫu, tất cả có đủ 12 mốc 2D/3D.
- Dataset pose: 41 train, 12 validation, kiểm tra nhãn hợp lệ 100%.
- Đã train YOLO26n-pose; early stop ở epoch 117, checkpoint tốt nhất epoch 87:
  `landmarks_3d\runs\pants_landmarks_yolo26n_pose\weights\best.pt`.
- Validation Ultralytics: pose mAP50 = 0.995, pose mAP50-95 = 0.639.
- Đánh giá khoảng cách tuyệt đối trên 12 ảnh validation: nhận đủ 12/12; sai số
  thô trung bình 60.4 px / 71.4 mm. Sau ràng buộc mốc vào mask vải: 45.8 px /
  54.8 mm. Đây là baseline, chưa đủ để chạy robot thật.
- Đã thêm `evaluate_pose.py`, `predict_pose_3d.py`; dự đoán PLY xuất JSON,
  YOLO-pose, overlay, XYZ, pháp tuyến, độ cao và cờ bắt buộc duyệt tay.
- `run_p1_p3.py` đã nhận `--pose-model` để dùng mốc học máy cho P3.
- Test chuỗi `pcl_114 -> pcl_284`: P1/P3 đều sinh 1.712 waypoint; 191 điểm P3
  phải chiếu về mask (11.2%). Ảnh/CSV/JSON ở
  `output_landmarks\p1_p3_pose_114_to_284`.
- Unit test quỹ đạo: 2/2 passed.

Bước tiếp theo trực tiếp: nâng bộ nhãn từ 53 lên tối thiểu 300 mẫu, tách test theo
phiên chụp/cỡ quần, ưu tiên sửa mốc gấu ống và đùi; train lại đến khi sai số 3D
giảm rõ rệt. Sau đó đánh giá P1 và P3 trên cùng tập test bằng độ phủ, tràn mask,
chiều dài/quãng chạy tắt súng và thời gian. Không đưa waypoint hiện tại sang
robot thật trước hand-eye/TCP, kiểm tra va chạm và mô phỏng Unity.

## Cập nhật tự gán nhãn trước

- Đã thêm `landmarks_3d/auto_label_pose_batch.py`: dùng `best.pt` để tạo trước
  12 mốc 2D/3D cho PLY mới, xuất JSON + YOLO-pose + overlay.
- Batch không bao giờ ghi đè JSON đã có. Nhãn AI mang `review_status=needs_review`.
- GUI hiện cảnh báo màu vàng cho nhãn AI; bấm lưu sau khi kiểm tra sẽ chuyển
  thành `review_status=human_reviewed`.
- `prepare_pose_dataset.py` mặc định loại nhãn chưa duyệt khỏi dataset train.
- Thư mục `_3D` hiện có 53 PLY và cả 53 đã có nhãn, nên lần chạy thật tạo 0
  nhãn mới, bỏ qua an toàn 53/53. Khi chép thêm PLY vào `_3D`, chạy lại cùng
  lệnh sẽ chỉ xử lý các file mới.

## Cập nhật bộ dữ liệu 250 cặp ngày 2026-11-10

- Nguồn mới: `D:\INTERN\Robot3T\dataset`, gồm 300 ảnh RGB và 250 PLY cùng ID.
- Đã tái sử dụng nguyên vẹn 53 nhãn người cũ (PLY mới trùng SHA-256 53/53).
- Đã tự gán trước 197 PLY còn lại; lỗi 0, không ghi đè nhãn cũ.
- Split cố định: 200 train (53 cũ + 147 mới), 25 validation mới, 25 test mới.
- Manifest: `landmarks_3d\datasets\pose_250_plan\pose_250_split.csv`.
- Hàng đợi duyệt: `landmarks_3d\datasets\pose_250_plan\review_queue.csv`.
- Chưa được train lại cho đến khi 197 nhãn `needs_review` được mở, sửa và lưu
  thành `human_reviewed` trong GUI.

