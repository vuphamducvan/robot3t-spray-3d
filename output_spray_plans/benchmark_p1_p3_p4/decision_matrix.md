# Kết quả Benchmark & Ma trận Quyết định (P1 vs P3 vs P4 vs P3+P4)

- **Tập dữ liệu:** `10` mẫu test từ `pose_250_split.csv` (mẫu chuẩn: `pcl_22`)
- **Tham số súng phun:** khoảng cách `d = 120 mm`, giới hạn nghiêng `θ_max = 25°`, bước lượt `s = 25 mm`, độ rộng Gauss `σ = 12.5 mm` (`s = 2σ` → dao động lý thuyết ~1.4%)
- **Sai số trung bình 12 mốc YOLO-Pose trên tập test này:** `32.62 mm`
- **Phương án điểm cao nhất:** **P1 Zigzag** (ổn định khi đổi trọng số ±10%: `Có`)

## Bảng chỉ tiêu định lượng trung bình

| Chỉ tiêu | P1 Zigzag | P3 Mốc | P4 ICP+TPS | P3+P4 Kết hợp |
|---|---:|---:|---:|---:|
| E_geo trung bình ± SD (mm) | 9.63 ± 0.25 | 10.44 ± 0.69 | 10.67 ± 0.74 | 9.68 ± 0.49 |
| E_geo P95 (mm) | 17.68 | 25.14 | 26.59 | 19.98 |
| E_geo Hausdorff (mm) | 98.10 | 86.62 | 115.52 | 97.92 |
| E_d sai số khoảng cách (mm) | 0.000 | 0.002 | 0.002 | 0.002 |
| E_θ sai số góc pháp tuyến (°) | 29.74 | 21.46 | 21.64 | 20.01 |
| E_T sai lệch mật độ (% RMS) | 20.58 | 27.05 | 39.06 | 28.39 |
| C độ phủ (%) | 96.92 | 96.09 | 89.02 | 95.09 |
| O tràn ngoài biên (%) | 3.71 | 9.82 | 9.59 | 7.05 |
| R_drop độ bền vững (mm) | 0.00 | 0.00 | 0.00 | 0.00 |
| F khả thi IK+An toàn (%) | 100.0 | 60.0 | 100.0 | 100.0 |
| V_cv độ đều tốc độ TCP (%) | 0.00 | 3.26 | 3.28 | 3.22 |
| t_gen thời gian sinh (s) | 2.08 | 4.13 | 4.19 | 4.73 |
| t_cycle chu kỳ chạy (s) | 82.01 | 114.45 | 115.67 | 112.80 |
| Khoảng hở bàn min (mm) | 109.2 | 94.4 | 90.4 | 91.5 |
| Jacobian σ_min | 0.1948 | 0.0871 | 0.0689 | 0.0844 |
| **Đạt ngưỡng cứng (F≥95%, E_geo≤5/8mm, t≤60s)** | Chưa đạt E_geo | Chưa đạt E_geo | Chưa đạt E_geo | Chưa đạt E_geo |
| **Điểm Ma trận Quyết định (/100)** | **81.56** | **70.88** | **70.72** | **76.67** |

## Kiểm định cặp Wilcoxon (α = 0.05)

- `P1_vs_P3` (e_geo_mean_mm): `p = 0.01953` → Có ý nghĩa thống kê
- `P1_vs_P3` (e_t_rms_percent): `p = 0.001953` → Có ý nghĩa thống kê
- `P1_vs_P4` (e_geo_mean_mm): `p = 0.001953` → Có ý nghĩa thống kê
- `P1_vs_P4` (e_t_rms_percent): `p = 0.001953` → Có ý nghĩa thống kê
- `P1_vs_P3_P4` (e_geo_mean_mm): `p = 1` → Không khác biệt đáng kể
- `P1_vs_P3_P4` (e_t_rms_percent): `p = 0.001953` → Có ý nghĩa thống kê
- `P3_vs_P4` (e_geo_mean_mm): `p = 0.4922` → Không khác biệt đáng kể
- `P3_vs_P4` (e_t_rms_percent): `p = 0.001953` → Có ý nghĩa thống kê
- `P3_vs_P3_P4` (e_geo_mean_mm): `p = 0.03711` → Có ý nghĩa thống kê
- `P3_vs_P3_P4` (e_t_rms_percent): `p = 0.003906` → Có ý nghĩa thống kê
- `P4_vs_P3_P4` (e_geo_mean_mm): `p = 0.001953` → Có ý nghĩa thống kê
- `P4_vs_P3_P4` (e_t_rms_percent): `p = 0.001953` → Có ý nghĩa thống kê
