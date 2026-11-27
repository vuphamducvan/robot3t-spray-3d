# Bản nâng cấp hiển thị Camera -> Robot Global -> IK -> TCP

## 1. Bản này thay đổi rõ điều gì so với file gốc?

File gốc đã cho robot chạy quanh đường biên quần. Bản này không dùng việc đó làm
"cải tiến". Thay đổi chính là biến chuỗi tọa độ trước đây khó kiểm chứng thành
một chuỗi có thể xem, đối chiếu và chặn lỗi tại từng waypoint:

```text
Camera Zivid (Xc,Yc,Zc)
        -> ma trận T_camera_to_robot
Robot Global (Xg,Yg,Zg)
        -> IK
J1..J6
        -> Unity quay sáu khớp
TCP thực tế trong Robot Global
```

Trong Game view, bảng mới hiển thị đồng thời năm tầng trên. Trong Scene view:

- hình vuông dây màu tím: điểm camera sau khi áp dụng ma trận;
- vòng tròn dây màu vàng: điểm Robot Global ghi trong CSV;
- chấm cyan: TCP thực tế của mô hình robot;
- đường vàng: quỹ đạo Robot Global dự kiến;
- đường đỏ: vệt đi thực tế của TCP.

Unity chặn nút chạy nếu sai `frame`, `unit`, `transform_id`, sai số chuyển đổi,
trạng thái IK hoặc sai số FK.

## 2. Cài đặt an toàn

Đóng Unity. Giải nén gói này và chép nguyên thư mục vào thư mục gốc dự án, ví dụ:

```text
D:\Download\robot3t_phun-main\robot3t_phun-main\Bo_sung_hien_thi_camera_robot_v2
```

Mở PowerShell tại thư mục gốc dự án:

```powershell
cd "D:\Download\robot3t_phun-main\robot3t_phun-main"
```

Kiểm tra đúng vị trí:

```powershell
Test-Path .\dobot_cr10a\Assets\Scenes\SampleScene.unity
Test-Path .\dobot_cr10a\Assets\PointCloud\garment_3d.obj
Test-Path .\Bo_sung_hien_thi_camera_robot_v2\apply_camera_robot_visual_update.py
```

Ba dòng phải là `True`.

Chạy kiểm tra trước, chưa sửa file:

```powershell
.\.venv_coords\Scripts\python.exe `
  .\Bo_sung_hien_thi_camera_robot_v2\apply_camera_robot_visual_update.py `
  --project . --check
```

Kết quả cần có:

```text
CHECK PASSED - chưa thay đổi file nào.
```

Cài cập nhật:

```powershell
.\.venv_coords\Scripts\python.exe `
  .\Bo_sung_hien_thi_camera_robot_v2\apply_camera_robot_visual_update.py `
  --project .
```

Trình cài sao lưu các file bị thay bằng hậu tố:

```text
.before_camera_robot_visible_v2.bak
```

Nếu trình cài báo `Từ chối ghi đè file đã bị chỉnh khác`, không xóa file và không
ép ghi đè. Đây là cơ chế giữ lại thay đổi của nhóm. Gửi lại đúng ZIP hiện tại để
hợp nhất thủ công.

## 3. Cài thư viện và chạy kiểm thử

```powershell
.\.venv_garment\Scripts\python.exe -m pip install -r .\robot_pipeline\requirements_coordinates.txt
```

```powershell
.\.venv_garment\Scripts\python.exe -m unittest discover `
  -s .\tests -p "test_coordinate_frames.py" -v
```

Kết quả cần là:

```text
Ran 19 tests
OK
```

## 4. Sinh bộ dữ liệu có thể truy vết

```powershell
.\.venv_garment\Scripts\python.exe .\robot_pipeline\run_full_pants_pipeline.py `
  --project . `
  --output-dir .\output_coordinates\camera_to_robot_visible_v1 `
  --spacing-mm 5
```

Nếu thư mục đầu ra đã tồn tại, đổi tên thành `camera_to_robot_visible_v2`; không
xóa kết quả cũ khi chưa sao lưu.

Kết quả đúng phải có 12 dòng `PASS` và cuối cùng là:

```text
CAMERA -> ROBOT VISIBLE PIPELINE PASSED
Physical robot export remains blocked until measured hand-eye and TCP calibration.
```

### Năm file đầu ra và ý nghĩa

| File | Nội dung | Dùng để làm gì |
|---|---|---|
| `01_camera_points_mm.csv` | Xc, Yc, Zc trong `camera_zivid` | Chứng minh dữ liệu đầu vào |
| `02_robot_global_points_mm.csv` | Xg, Yg, Zg sau biến đổi | Đối chiếu tọa độ robot |
| `03_robot_ik.csv` | Robot Global và J1..J6 | Kiểm tra IK/FK |
| `04_camera_to_robot_trace.csv` | Camera, Robot và IK trên cùng hàng | Unity nạp file này |
| `05_validation_report.json` | Ngưỡng, PASS/FAIL và số liệu | Đưa vào báo cáo kỹ thuật |

## 5. Kiểm tra một waypoint bằng PowerShell

```powershell
$trace = Import-Csv .\output_coordinates\camera_to_robot_visible_v1\04_camera_to_robot_trace.csv
$p = $trace[0]
$p | Format-List index,camera_x_mm,camera_y_mm,camera_z_mm,robot_x_mm,robot_y_mm,robot_z_mm,j1_deg,j2_deg,j3_deg,j4_deg,j5_deg,j6_deg,fk_error_mm,status,transform_id
```

Waypoint 0 tham khảo:

```text
Camera: Xc=-581.969, Yc=205.857, Zc=1612.711 mm
Robot : Xg=970.857,  Yg=581.969, Zg=72.289 mm
IK    : J1=-40.65, J2=53.01, J3=64.05, J4=-27.06, J5=-90.00, J6=-130.65 deg
```

Với:

```text
Xg = 765 + Yc
Yg = -Xc
Zg = 1685 - Zc
```

## 6. Cấu hình Unity

Mở project `dobot_cr10a`, sau đó mở:

```text
Assets/Scenes/SampleScene.unity
```

Chờ Unity biên dịch xong và Console không còn lỗi đỏ. Chọn GameObject `manual`
hoặc GameObject đang chứa `Dobot CR10A IK Controller`.

### 6.1. Đường dẫn CSV

Đặt `Trajectory Csv Path` thành:

```text
../output_coordinates/camera_to_robot_visible_v1/04_camera_to_robot_trace.csv
```

### 6.2. Ma trận trong Inspector

Kiểm tra:

```text
Camera To Robot Row 0 = (0,  1,  0, 765)
Camera To Robot Row 1 = (-1, 0,  0, 0)
Camera To Robot Row 2 = (0,  0, -1, 1685)
Expected Transform Id = unity_ef934cdfaac4
Expected Source Frame = camera_zivid
Expected Target Frame = unity_robot_global
Expected Unit = mm
```

### 6.3. Tham chiếu Transform

Kéo thả đúng đối tượng:

| Ô Inspector | Đối tượng cần gán |
|---|---|
| `Robot Manual` | component `manual` điều khiển sáu khớp |
| `Global Reference` | GameObject `Global` ở gốc robot |
| `Tcp Transform` | GameObject `tcp` tại mũi công tác |

### 6.4. Nạp và kiểm chứng

Nhấn dấu ba chấm của component rồi chọn:

```text
Nạp và kiểm chứng Camera -> Robot -> IK
```

Console phải hiện gần giống:

```text
[Camera->Robot] PASS: 905 điểm, Camera->Robot 0.000000 mm, IK 905/905
```

Inspector phải có:

```text
Trace Has Camera Coordinates = True
Trajectory Validated = True
Solved Waypoint Count = 905
```

## 7. Xem sự thay đổi rõ trong mô phỏng

1. Nhấn `Play`.
2. Mở tab `Game`: bảng bên phải hiển thị năm tầng Camera, Transform, Robot,
   IK và TCP thực.
3. Mở tab `Scene` và bật `Gizmos`.
4. Nhấn `<< ĐIỂM ĐẦU` và chờ robot dừng.
5. Kiểm tra hình vuông tím và vòng tròn vàng trùng nhau: phép Camera -> Robot đúng.
6. Kiểm tra chấm cyan nằm trong vòng vàng: góc IK đã đưa TCP đến đúng Robot Global.
7. Trượt qua các waypoint 0, 226, 452, 678 và 904 để kiểm tra nhiều vị trí.
8. Bật `Vệt TCP thực`, đặt tốc độ 0.1x rồi nhấn `CHẠY`.
9. Đường đỏ được vẽ từ `tcpTransform.position`, vì vậy nó là đường TCP thực đã đi,
   không phải đường lý thuyết được vẽ sẵn.
10. Kết thúc phải dừng tại waypoint 904 và Console báo hoàn thành.

## 8. Ảnh cần chụp để đưa vào báo cáo

Chụp tối thiểu bốn ảnh:

1. Game view tại waypoint 0, thấy đủ Camera, Robot, IK và TCP.
2. Scene view thấy vuông tím, vòng vàng và chấm cyan trùng nhau.
3. Giữa quỹ đạo, ví dụ waypoint 452, bảng vẫn PASS.
4. Cuối quỹ đạo tại waypoint 904, vệt TCP đỏ khép kín và robot dừng.

Kèm file `05_validation_report.json` và ảnh
`evidence_v2/camera_to_robot_evidence.png` làm số liệu đối chứng.

## 9. Phần nào của kế hoạch đã được đáp ứng?

| Yêu cầu kế hoạch | Trạng thái bản này |
|---|---|
| Xuất chuỗi TCP 6 bậc tự do | Đã có XYZ, RPY và J1..J6 |
| Thể hiện Camera -> Robot | Đã có ma trận, trace CSV và dashboard Unity |
| Kiểm tra IK toàn bộ quỹ đạo | Đã có, chặn nếu một điểm thất bại |
| Kiểm tra giới hạn biến đổi và dữ liệu | Đã có frame/unit/transform/error gates |
| Đo sai số | Có sai số đổi hệ, FK và TCP runtime |
| Kiểm tra tính liên tục khớp | Có ngưỡng bước góc khớp |
| Hiệu chuẩn Hand-Eye robot thật | Chưa có dữ liệu đo 15-20 tư thế |
| Hiệu chuẩn TCP bút/súng thật | Chưa đo vật lý |
| Va chạm MoveIt/Gazebo | Chưa triển khai; report ghi `NOT_EVALUATED` |
| Điều khiển CR10A thật | Bị chặn cho tới khi hoàn tất ba mục trên |

Kết luận hiện tại chỉ áp dụng cho `camera_zivid -> unity_robot_global` trong scene
Unity. Không đổi nhãn thành `cr10a_base` và không gửi CSV này cho robot thật.
