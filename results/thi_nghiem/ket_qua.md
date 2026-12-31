# Thí nghiệm sau buổi bảo vệ

Sinh tự động bởi thi_nghiem/bang.py từ ket_qua.json (thi_nghiem/chay.py) và co_chat_luong.json (thi_nghiem/co_chat_luong.py). Học trên 2010 đến 2020 (48,658 mẫu), chọn trên 2021 (4,206 mẫu), báo cáo trên test từ 2022 (14,036 mẫu). Nhãn là mưa đo tại trạm từ 1 mm ngày D+1. Mô hình là Gradient Boosting, chọn siêu tham số và bộ hiệu chỉnh bằng Brier trên 2021, trong lưới 15 bộ siêu tham số, cho 14 trạm. Bộ feature tốt nhất theo Brier 2021: Gốc + mọi nhóm mới.

## 1. Cờ của số đo trong GHCN-Daily

| Mục | Giá trị |
|---|---|
| Số đo mưa của 14 trạm | 66,939 |
| Khớp từng giá trị với nhãn đang dùng | 66,939 |
| Cờ nguồn S (Global Summary of the Day, từ bản tin synop) | 66,939 |
| Cờ chất lượng O (không qua kiểm tra giá trị ngoại lai) | 3 |
| Cờ đo B (tổng của hai lần đo 12 giờ) | 74 |

## 2. Mưa đo tại trạm so với mưa của dữ liệu lưới cùng ngày

Ngưỡng lưới khớp tần suất: mỗi trạm chọn một ngưỡng mưa lưới để số ngày mưa theo lưới bằng số ngày mưa theo trạm trên 2010 đến 2020.

| Cách so | Ngày mưa theo trạm | Ngày mưa theo lưới | Khớp | Kappa |
|---|---|---|---|---|
| Lưới từ 1 mm | 32.2% | 56.1% | 69.4% | 0.413 |
| Lưới theo ngưỡng khớp tần suất | 32.2% | 32.1% | 78.1% | 0.498 |

| Trạm mưa | Lưới mưa | Tỷ lệ ngày |
|---|---|---|
| Có | Có | 21.2% |
| Không | Không | 57.0% |
| Có | Không | 11.0% |
| Không | Có | 10.9% |

Theo độ lệch ngày (lưới ngày D so với trạm ngày D+k, ngưỡng khớp tần suất, 66,939 ngày):

| k | Hệ số tương quan | Khớp |
|---|---|---|
| -1 | 0.307 | 70.0% |
| 0 | 0.498 | 78.1% |
| 1 | 0.389 | 73.3% |

| Trạm | Ngày có số đo | Mưa theo trạm | Mưa theo lưới từ 1 mm | Ngưỡng khớp (mm) | Khớp (ngưỡng khớp) | Kappa (ngưỡng khớp) |
|---|---|---|---|---|---|---|
| Hà Nội | 3,451 | 37.3% | 56.3% | 3.6 | 75.4% | 0.476 |
| Hải Phòng | 5,336 | 29.0% | 45.9% | 3.4 | 79.0% | 0.494 |
| Lạng Sơn | 5,333 | 27.5% | 52.3% | 4.8 | 81.2% | 0.523 |
| Cao Bằng | 4,519 | 33.5% | 63.1% | 5.2 | 77.7% | 0.500 |
| Sơn La | 5,348 | 26.5% | 46.2% | 3.8 | 80.1% | 0.500 |
| Thanh Hóa | 5,341 | 25.8% | 41.7% | 3.4 | 81.9% | 0.529 |
| Vinh | 4,445 | 35.9% | 46.8% | 2.0 | 75.5% | 0.474 |
| Đồng Hới | 5,338 | 28.7% | 54.9% | 4.7 | 80.5% | 0.525 |
| Đà Nẵng | 4,570 | 34.1% | 62.7% | 4.6 | 76.8% | 0.483 |
| Quy Nhơn | 4,510 | 35.0% | 62.9% | 4.2 | 77.8% | 0.511 |
| Nha Trang | 4,233 | 29.6% | 62.1% | 7.1 | 74.3% | 0.357 |
| Phan Thiết | 5,323 | 22.2% | 51.3% | 7.3 | 79.9% | 0.405 |
| Phú Quốc | 3,868 | 56.1% | 80.3% | 4.5 | 72.8% | 0.448 |
| Cà Mau | 5,324 | 38.3% | 68.7% | 7.2 | 76.9% | 0.510 |

## 3. Học chỉ trên ngày hai nguồn cùng xác nhận

| Bộ feature | Mẫu train giữ lại | AUROC học đủ | AUROC học ngày khớp | Brier học đủ | Brier học ngày khớp |
|---|---|---|---|---|---|
| 23 feature gốc | 38,006 / 48,658 | 0.810 | 0.804 | 0.1639 | 0.1672 |
| Gốc + mọi nhóm mới | 38,006 / 48,658 | 0.832 | 0.823 | 0.1552 | 0.1602 |

Chấm tách theo ngày đích của test (mô hình học trên toàn bộ train):

| Bộ feature | Tỷ lệ ngày khớp | AUROC ngày khớp | Accuracy ngày khớp | Tỷ lệ ngày lệch | AUROC ngày lệch | Accuracy ngày lệch |
|---|---|---|---|---|---|---|
| 23 feature gốc | 77.7% | 0.892 | 83.5% | 22.3% | 0.458 | 46.2% |
| Gốc + mọi nhóm mới | 77.7% | 0.914 | 85.2% | 22.3% | 0.458 | 46.4% |

## 4. Thêm tín hiệu không gian

Nhóm cột mới: lang_gieng (6 cột: nb_rain_mean, nb_rain_max, nb_rain_l1_mean, nb_rh_mean, nb_cloud_mean, nb_dp_mean); vung (2 cột: net_frac_rain, region_rain_mean); tai_tram (9 cột: x_pmsl, x_td, x_dep, x_rain_h, x_rad, x_gust, x_wu, x_wv, x_elev); dau_gio (4 cột: up_rain, up_dp, pmsl_grad, nb_dpm_mean); toan_mang (28 cột: r_<trạm>, dp_<trạm>).

Ba trạm gần nhất: Hà Nội: Hải Phòng, Thanh Hóa, Lạng Sơn; Hải Phòng: Hà Nội, Lạng Sơn, Thanh Hóa; Lạng Sơn: Cao Bằng, Hải Phòng, Hà Nội; Cao Bằng: Lạng Sơn, Hà Nội, Hải Phòng; Sơn La: Hà Nội, Thanh Hóa, Cao Bằng; Thanh Hóa: Vinh, Hà Nội, Hải Phòng; Vinh: Thanh Hóa, Đồng Hới, Hà Nội; Đồng Hới: Vinh, Đà Nẵng, Thanh Hóa; Đà Nẵng: Đồng Hới, Quy Nhơn, Vinh; Quy Nhơn: Nha Trang, Đà Nẵng, Phan Thiết; Nha Trang: Quy Nhơn, Phan Thiết, Đà Nẵng; Phan Thiết: Nha Trang, Quy Nhơn, Cà Mau; Phú Quốc: Cà Mau, Phan Thiết, Nha Trang; Cà Mau: Phú Quốc, Phan Thiết, Nha Trang.

| Bộ feature | Số cột | AUROC | Khoảng tin cậy AUROC | Brier | Brier skill | Accuracy (0.5) | Precision (0.5) | Recall (0.5) | F1 (0.5) | Ngưỡng F1 chọn trên 2021 | F1 (ngưỡng đó) | Accuracy (ngưỡng đó) | Bộ hiệu chỉnh | Brier 2021 (dùng để chọn) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 23 feature gốc | 23 | 0.810 | từ 0.795 đến 0.824 | 0.1639 | 0.152 | 75.2% | 65.2% | 56.2% | 0.604 | 0.30 | 0.644 | 69.9% | platt | 0.1599 |
| Gốc + láng giềng + toàn vùng | 31 | 0.823 | từ 0.808 đến 0.836 | 0.1593 | 0.176 | 75.8% | 68.1% | 52.8% | 0.595 | 0.30 | 0.658 | 72.2% | none | 0.1580 |
| Gốc + láng giềng + toàn vùng + toàn mạng | 59 | 0.829 | từ 0.813 đến 0.842 | 0.1570 | 0.188 | 76.1% | 68.2% | 54.1% | 0.603 | 0.30 | 0.666 | 73.0% | none | 0.1564 |
| Gốc + biến tải thêm tại trạm | 32 | 0.818 | từ 0.803 đến 0.832 | 0.1607 | 0.169 | 75.8% | 67.1% | 55.1% | 0.605 | 0.35 | 0.656 | 73.6% | platt | 0.1578 |
| Gốc + mọi nhóm mới | 72 | 0.832 | từ 0.818 đến 0.846 | 0.1552 | 0.197 | 76.5% | 69.3% | 54.2% | 0.608 | 0.30 | 0.669 | 73.5% | none | 0.1543 |

Hiệu và mức tăng trong mọi bảng tính trên số chưa làm tròn, nên có thể lệch 0.001 so với phép trừ hai số đã làm tròn.

| Bộ feature | Hiệu AUROC so với gốc | Khoảng tin cậy | Hiệu Brier so với gốc | Khoảng tin cậy |
|---|---|---|---|---|
| Gốc + láng giềng + toàn vùng | 0.012 | từ 0.009 đến 0.015 | -0.0046 | từ -0.0058 đến -0.0033 |
| Gốc + láng giềng + toàn vùng + toàn mạng | 0.018 | từ 0.014 đến 0.022 | -0.0069 | từ -0.0086 đến -0.0053 |
| Gốc + biến tải thêm tại trạm | 0.008 | từ 0.005 đến 0.010 | -0.0032 | từ -0.0043 đến -0.0023 |
| Gốc + mọi nhóm mới | 0.022 | từ 0.018 đến 0.026 | -0.0087 | từ -0.0104 đến -0.0071 |

Theo miền và theo trạm, gốc so với Gốc + mọi nhóm mới:

| Miền | Số mẫu test | AUROC gốc | AUROC mới |
|---|---|---|---|
| Bắc | 4,835 | 0.817 | 0.838 |
| Trung | 6,161 | 0.778 | 0.811 |
| Nam | 3,040 | 0.844 | 0.852 |

| Trạm | Số mẫu test | AUROC gốc | AUROC mới | Mức tăng AUROC | Accuracy gốc | Accuracy mới |
|---|---|---|---|---|---|---|
| Hà Nội | 844 | 0.786 | 0.812 | 0.026 | 72.9% | 73.1% |
| Hải Phòng | 1,046 | 0.804 | 0.833 | 0.029 | 74.1% | 77.2% |
| Lạng Sơn | 1,046 | 0.832 | 0.855 | 0.023 | 78.0% | 80.0% |
| Cao Bằng | 847 | 0.805 | 0.824 | 0.019 | 74.6% | 77.6% |
| Sơn La | 1,052 | 0.847 | 0.854 | 0.007 | 79.6% | 80.5% |
| Thanh Hóa | 1,049 | 0.827 | 0.858 | 0.031 | 79.6% | 80.2% |
| Vinh | 1,018 | 0.749 | 0.793 | 0.044 | 71.1% | 72.2% |
| Đồng Hới | 1,043 | 0.783 | 0.825 | 0.042 | 76.0% | 79.6% |
| Đà Nẵng | 1,049 | 0.767 | 0.793 | 0.026 | 74.3% | 75.5% |
| Quy Nhơn | 1,049 | 0.762 | 0.794 | 0.033 | 70.8% | 70.8% |
| Nha Trang | 953 | 0.780 | 0.799 | 0.019 | 75.8% | 76.4% |
| Phan Thiết | 1,052 | 0.852 | 0.855 | 0.002 | 81.7% | 81.5% |
| Phú Quốc | 932 | 0.755 | 0.778 | 0.023 | 67.1% | 70.5% |
| Cà Mau | 1,056 | 0.843 | 0.853 | 0.009 | 75.5% | 75.1% |

Tầm quan trọng hoán vị của Gốc + mọi nhóm mới trên 2021 (Brier tăng thêm khi xáo trộn một cột):

| Feature | Brier tăng thêm |
|---|---|
| Mưa lưới ngày D | 0.0182 |
| Biến đổi áp suất tại Cao Bằng | 0.0062 |
| Số giờ mưa ngày D | 0.0038 |
| Mây ngày D | 0.0035 |
| Kinh độ | 0.0032 |
| Mưa TB 3 trạm gần | 0.0023 |
| Mùa (sin) | 0.0023 |
| Điểm sương | 0.0021 |
| Mây TB 3 trạm gần | 0.0019 |
| Hướng gió (bắc nam) | 0.0018 |
| Mưa TB cùng miền | 0.0013 |
| Mưa ở trạm đầu gió | 0.0012 |

Kiểm tra thêm: cùng hai bộ feature với Logistic Regression (C chọn theo Brier trên 2021):

| Bộ feature | C | AUROC | Brier |
|---|---|---|---|
| 23 feature gốc | 0.010 | 0.783 | 0.1734 |
| Gốc + mọi nhóm mới | 3.000 | 0.811 | 0.1640 |

Từng năm của test set, Gradient Boosting (2025 chỉ có một phần năm):

| Năm | Số mẫu | AUROC gốc | AUROC mới | Mức tăng |
|---|---|---|---|---|
| 2022 | 4,662 | 0.811 | 0.832 | 0.021 |
| 2023 | 4,266 | 0.799 | 0.822 | 0.023 |
| 2024 | 4,348 | 0.830 | 0.849 | 0.019 |
| 2025 | 760 | 0.762 | 0.796 | 0.034 |

## 5. Theo lượng mưa thật của ngày đích (test)

| Lượng mưa đo được | Số ngày | Tỷ lệ | Báo mưa (gốc) | Báo mưa (mới) | Xác suất TB (gốc) | Xác suất TB (mới) |
|---|---|---|---|---|---|---|
| 0 mm | 8,235 | 58.7% | 12.9% | 10.2% | 0.236 | 0.205 |
| 0.1 đến 0.9 mm | 1,082 | 7.7% | 33.2% | 27.5% | 0.385 | 0.364 |
| 1 đến 2.9 mm | 1,184 | 8.4% | 41.8% | 39.4% | 0.446 | 0.435 |
| 3 đến 9.9 mm | 1,499 | 10.7% | 50.9% | 48.2% | 0.492 | 0.485 |
| 10 đến 49.9 mm | 1,657 | 11.8% | 65.4% | 63.5% | 0.569 | 0.572 |
| từ 50 mm | 379 | 2.7% | 82.3% | 83.6% | 0.678 | 0.693 |

## 6. Mẫu thật

Hà Nội (trạm HA DONG), 14 ngày liên tiếp đầu tiên của năm 2023 có từ 6 đến 8 ngày mưa. Báo mưa khi xác suất từ 50%.

| Ngày đích | Mưa đo được (mm) | Xác suất (gốc) | Kết quả (gốc) | Xác suất (mới) | Kết quả (mới) |
|---|---|---|---|---|---|
| 2023-03-25 | 1.8 | 56.1% | Đúng (mưa) | 66.2% | Đúng (mưa) |
| 2023-03-26 | 2.0 | 58.8% | Đúng (mưa) | 72.0% | Đúng (mưa) |
| 2023-03-27 | 1.0 | 28.0% | Bỏ sót | 41.1% | Bỏ sót |
| 2023-03-28 | 0.0 | 35.8% | Đúng (không mưa) | 38.3% | Đúng (không mưa) |
| 2023-03-29 | 1.5 | 52.1% | Đúng (mưa) | 43.2% | Bỏ sót |
| 2023-03-30 | 0.8 | 43.7% | Đúng (không mưa) | 36.0% | Đúng (không mưa) |
| 2023-03-31 | 1.3 | 39.0% | Bỏ sót | 28.9% | Bỏ sót |
| 2023-04-01 | 1.3 | 52.3% | Đúng (mưa) | 40.2% | Bỏ sót |
| 2023-04-02 | 0.5 | 65.9% | Báo động nhầm | 49.5% | Đúng (không mưa) |
| 2023-04-03 | 0.0 | 39.7% | Đúng (không mưa) | 34.2% | Đúng (không mưa) |
| 2023-04-04 | 0.0 | 15.6% | Đúng (không mưa) | 11.2% | Đúng (không mưa) |
| 2023-04-05 | 0.0 | 22.5% | Đúng (không mưa) | 10.8% | Đúng (không mưa) |
| 2023-04-06 | 0.0 | 11.6% | Đúng (không mưa) | 6.2% | Đúng (không mưa) |
| 2023-04-07 | 0.0 | 36.9% | Đúng (không mưa) | 48.2% | Đúng (không mưa) |

Đúng: gốc 11 trên 14 ngày, mới 10 trên 14 ngày.

Ngày đầu tiên của năm 2023 mà cả 14 trạm có số đo và từ 5 đến 9 trạm mưa: 2023-01-03.

| Trạm | Mưa đo được (mm) | Xác suất (gốc) | Kết quả (gốc) | Xác suất (mới) | Kết quả (mới) |
|---|---|---|---|---|---|
| Hà Nội | 0.0 | 7.0% | Đúng (không mưa) | 25.5% | Đúng (không mưa) |
| Hải Phòng | 3.0 | 35.5% | Bỏ sót | 20.4% | Bỏ sót |
| Lạng Sơn | 0.0 | 18.8% | Đúng (không mưa) | 12.6% | Đúng (không mưa) |
| Cao Bằng | 0.0 | 14.3% | Đúng (không mưa) | 25.3% | Đúng (không mưa) |
| Sơn La | 0.0 | 1.9% | Đúng (không mưa) | 4.0% | Đúng (không mưa) |
| Thanh Hóa | 1.0 | 23.6% | Bỏ sót | 22.1% | Bỏ sót |
| Vinh | 3.0 | 63.7% | Đúng (mưa) | 47.0% | Bỏ sót |
| Đồng Hới | 1.3 | 34.9% | Bỏ sót | 40.9% | Bỏ sót |
| Đà Nẵng | 3.8 | 55.4% | Đúng (mưa) | 63.7% | Đúng (mưa) |
| Quy Nhơn | 0.8 | 26.7% | Đúng (không mưa) | 36.3% | Đúng (không mưa) |
| Nha Trang | 4.1 | 37.2% | Bỏ sót | 25.3% | Bỏ sót |
| Phan Thiết | 0.0 | 11.5% | Đúng (không mưa) | 10.5% | Đúng (không mưa) |
| Phú Quốc | 0.0 | 4.1% | Đúng (không mưa) | 13.0% | Đúng (không mưa) |
| Cà Mau | 1.0 | 16.0% | Bỏ sót | 22.5% | Bỏ sót |

Đúng: gốc 9 trên 14 trạm, mới 8 trên 14 trạm.

Ví dụ tín hiệu láng giềng: trong các ngày test của Hà Nội từ 2023, ngày bộ mới sửa một lần bỏ sót của bộ gốc với chênh xác suất lớn nhất. Ngày D 2023-07-19, ngày đích 2023-07-20, mưa đo được 7.1 mm, xác suất gốc 49.7%, xác suất mới 78.6%.

| Mưa lưới ngày D tại | mm |
|---|---|
| Hà Nội (chính trạm) | 10.0 |
| Hải Phòng | 24.2 |
| Thanh Hóa | 23.7 |
| Lạng Sơn | 18.8 |

Dòng dữ liệu thô của Hà Nội ba ngày D đầu cửa sổ:

| Ngày | Nhiệt độ TB (°C) | Độ ẩm (%) | Áp suất (hPa) | Mây (%) | Gió TB (km/h) | Gió max (km/h) | Mưa lưới (mm) | Mưa đo ngày D (nhãn của ngày D-1) |
|---|---|---|---|---|---|---|---|---|
| 2023-03-24 | 27.4 | 77 | 1003.3 | 13 | 9.0 | 18.8 | 8.2 | - |
| 2023-03-25 | 25.3 | 85 | 1007.4 | 96 | 10.1 | 17.1 | 13.6 | 1.8 |
| 2023-03-26 | 20.9 | 80 | 1010.0 | 98 | 10.4 | 18.1 | 8.4 | 2.0 |

Cùng ba ngày, đúng 23 cột mô hình nhận và nhãn:

| Feature | 2023-03-24 | 2023-03-25 | 2023-03-26 |
|---|---|---|---|
| Nhiệt độ TB | 27.4 | 25.3 | 20.9 |
| Độ ẩm | 77.0 | 85.0 | 80.0 |
| Áp suất | 1003.3 | 1007.4 | 1010.0 |
| Mây | 13.0 | 96.0 | 98.0 |
| Gió TB | 9.0 | 10.1 | 10.4 |
| Gió max | 18.8 | 17.1 | 18.1 |
| Mưa lưới | 8.2 | 13.6 | 8.4 |
| Mưa lưới hôm trước | 0.0 | 8.2 | 13.6 |
| Độ ẩm hôm trước | 72.0 | 77.0 | 85.0 |
| Áp suất hôm trước | 1000.5 | 1003.3 | 1007.4 |
| Nhiệt độ TB hôm trước | 28.7 | 27.4 | 25.3 |
| Mây hôm trước | 11.0 | 13.0 | 96.0 |
| Mưa lưới 2 hôm trước | 0.0 | 0.0 | 8.2 |
| Độ ẩm 2 hôm trước | 72.0 | 72.0 | 77.0 |
| Áp suất 2 hôm trước | 1000.5 | 1000.5 | 1003.3 |
| Nhiệt độ TB 2 hôm trước | 28.3 | 28.7 | 27.4 |
| Mây 2 hôm trước | 41.0 | 11.0 | 13.0 |
| Biến đổi áp suất | 2.8 | 4.1 | 2.6 |
| Mưa lưới 3 ngày | 8.2 | 21.8 | 30.2 |
| Mùa (sin) | 0.990 | 0.992 | 0.994 |
| Mùa (cos) | 0.143 | 0.125 | 0.108 |
| Vĩ độ | 20.967 | 20.967 | 20.967 |
| Kinh độ | 105.767 | 105.767 | 105.767 |
| Nhãn: mưa từ 1 mm ngày D+1 | 1 | 1 | 1 |
