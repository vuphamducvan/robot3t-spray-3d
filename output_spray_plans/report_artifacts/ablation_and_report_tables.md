# Báo cáo Ablation, Đánh giá 5 PP Vá Lỗ Point Cloud & Tầm với Khuôn Đứng CR10A

## 1. Ablation: Đầu vào 2D phẳng vs 2.5D (Z thật + Pháp tuyến 3D)
| Cấu hình | Sai số khoảng cách E_d (mm) | Sai số góc súng E_θ (°) |
|---|---:|---:|
| 2D phẳng + súng cắm đứng (`fixed_down`) | 15.72 | 29.46 |
| **2.5D Z thật + xoay pháp tuyến (`θmax=25°`)** | **0.003** | **17.01** |

## 2. Ablation: P4 có khởi tạo mốc vs P4 PCA thuần
| Biến thể P4 | E_geo trung bình (mm) |
|---|---:|
| P4 khởi tạo bằng 12 mốc + ICP + TPS | 12.59 |
| P4 chỉ khởi tạo bằng PCA + ICP + TPS | 13.58 |

## 3. Ablation: Nguồn 12 mốc (Hình học vs YOLO-Pose vs YOLO + Bám biên Contour)
| Nguồn mốc | Sai số 12 mốc 3D (mm) | Sai số quỹ đạo P3 E_geo (mm) |
|---|---:|---:|
| Trích xuất hình học (Geometry) | 91.43 | 11.11 |
| YOLO-Pose gốc | 33.51 | 10.32 |
| YOLO-Pose + Tinh chỉnh bám biên | 37.94 | 9.69 |

## 4. Định lượng 5 Phương pháp Vá Lỗ Point Cloud (Che thử ô 34×34 đã biết Z thật)
| Phương pháp | RMSE (mm) | MAE (mm) | P95 (mm) | Thời gian / ô (ms) |
|---|---:|---:|---:|---:|
| KNN_IDW | 1.275 | 0.892 | 2.760 | 15.89 |
| ColorGuided | 1.229 | 0.926 | 2.579 | 23.88 |
| Laplacian | 1.198 | 0.891 | 2.536 | 0.59 |
| MLS_Plane | 2.687 | 2.226 | 4.998 | 305.22 |
| ThinPlate | 2.612 | 2.112 | 4.962 | 1.28 |

## 5. Phân tích tầm với Dobot CR10A 6-DOF trên Khuôn Đứng 3D (Trả lời Phản biện #8)
- Khuôn chân đứng đặt tại `X = 700 mm`, chiều cao `Z = 220–920 mm`, góc bao quanh ống chân `±65°`, khoảng cách súng `d = 120 mm`.
- **Tỷ lệ tư thế khả thi (IK + Giới hạn khớp CR10A):** **`100.0%`** (`132/132` tư thế), góc bao đạt tới **`±65°`**.
- So sánh: cấu hình súng cắm thẳng đứng (3–4 DOF) có sai số góc tới `90°` (không thể phun lên khuôn đứng) → chứng minh sự cần thiết của cobot **6 bậc tự do**.
