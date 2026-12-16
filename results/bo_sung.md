# Kiểm tra bổ sung

Sinh tự động bởi kiem_tra_bo_sung.py từ bo_sung.json. Hạn 1 ngày, ngưỡng 1 mm, tập kiểm tra, trừ khi ghi khác. Khoảng tin cậy 95% bằng bootstrap theo khối 14 ngày, 1000 lần.

## Khoảng đệm ở ranh giới

| Hạn | Mẫu train bỏ | Mẫu valid bỏ | AUROC không đệm | AUROC có đệm | Brier skill không đệm | Brier skill có đệm |
|---|---|---|---|---|---|---|
| 1 ngày | 8 | 13 | 0.8104 | 0.8106 | 0.1523 | 0.1523 |
| 2 ngày | 16 | 26 | 0.7417 | 0.7411 | 0.0306 | 0.0299 |
| 3 ngày | 24 | 40 | 0.7209 | 0.7211 | 0.0007 | 0.0012 |

## Từng năm của tập kiểm tra

| Năm | Số mẫu | AUROC | Khoảng tin cậy AUROC | Brier skill | Khoảng tin cậy Brier skill |
|---|---|---|---|---|---|
| 2022 | 4662 | 0.811 | từ 0.791 đến 0.829 | 0.166 | từ 0.128 đến 0.201 |
| 2023 | 4266 | 0.799 | từ 0.773 đến 0.823 | 0.135 | từ 0.105 đến 0.173 |
| 2024 | 4348 | 0.830 | từ 0.800 đến 0.853 | 0.158 | từ 0.125 đến 0.189 |
| 2025 | 760 | 0.762 | từ 0.724 đến 0.795 | 0.137 | từ 0.082 đến 0.191 |

## Gradient boosting trừ mạng nơ-ron

Mạng nơ-ron: AUROC 0.800, Brier 0.1676. Hiệu Brier -0.0037, khoảng tin cậy từ -0.0049 đến -0.0024. Hiệu AUROC 0.0103, khoảng tin cậy từ 0.0070 đến 0.0136.

## Nguồn đặc trưng đổi năm 2017

| Giai đoạn | Số ngày có số đo | Mưa theo trạm | Mưa theo nguồn | Khớp |
|---|---|---|---|---|
| 2010 đến 2016 | 31,590 | 30.3% | 53.6% | 69.1% |
| từ 2017 | 35,349 | 33.8% | 58.4% | 69.6% |

Chỉ học trên 2017 đến 2020 (17,095 mẫu): AUROC 0.805, Brier skill 0.142, khoảng tin cậy từ 0.122 đến 0.163. Học đủ 2010 đến 2020: AUROC 0.810, Brier skill 0.152.

## Số đo trạm

66,939 ngày có số đo, 0 giá trị âm, 87 ngày trên 200 mm, 1 lần ba ngày liền cùng một giá trị từ 5 mm. Lớn nhất 408.7 mm ở da-nang ngày 2023-10-13.

## Số liệu minh họa

- Mốc khí hậu ha-noi: thấp nhất 0.133, cao nhất 0.636 ở ngày thứ 205 trong năm.
- Mốc khí hậu da-nang: thấp nhất 0.098, cao nhất 0.698 ở ngày thứ 309 trong năm.
- Mốc khí hậu phu-quoc: thấp nhất 0.146, cao nhất 0.814 ở ngày thứ 266 trong năm.
- Mốc khí hậu cao nhất, theo phần trăm: ha-noi 63.6%, da-nang 69.8%, phu-quoc 81.4%.
- Persistence: hôm nay mưa 0.470, hôm nay khô 0.120 (47.0% và 12.0%).
- Chuỗi Markov, tháng 1 đến 12, hôm nay khô: 0.097, 0.078, 0.113, 0.130, 0.130, 0.140, 0.182, 0.182, 0.195, 0.109, 0.124, 0.093.
- Chuỗi Markov, tháng 1 đến 12, hôm nay mưa: 0.383, 0.280, 0.333, 0.346, 0.395, 0.464, 0.518, 0.532, 0.537, 0.570, 0.529, 0.448.
- Hệ số hồi quy logistic lớn nhất: rh 0.778, cloud 0.556, rain_mm 0.310, doy_s -0.278, rh_l1 -0.221, lon -0.175, t_mean_l1 0.164, t_mean -0.132.
- Mạng nơ-ron: lớp 23, 32, 16, 1, kích hoạt relu, đầu ra logistic, tối ưu adam, alpha 0.1, dừng sớm sau 17 vòng (tối đa 300), 1,313 tham số.
- Gradient boosting, Brier năm 2021 theo số cây: 1 cây 0.2188, 10 cây 0.1856, 25 cây 0.1692, 50 cây 0.1633, 100 cây 0.1608, 150 cây 0.1601, 200 cây 0.1600, 250 cây 0.1600.
- Mạng nơ-ron, tham số từng lớp: 768, 528, 17. Dừng sớm giữ lại 10% tập huấn luyện chọn ngẫu nhiên, chấm độ chính xác trên phần đó sau mỗi vòng, dừng khi quá 10 vòng liền không tốt hơn rồi lấy lại trọng số của vòng tốt nhất, vòng 6.
- Cây đầu tiên: 31 lá, điểm đầu -0.773 (tỷ lệ mưa 31.6% của tập huấn luyện), nút gốc tách rain_mm tại 2.1.
- Cây đầu tiên, ba tầng trên, từ trái sang phải (nhánh trái là điều kiện nhỏ hơn hoặc bằng ngưỡng). Tầng 1: rain_mm tại 2.1 (48,658 mẫu). Tầng 2: rain_mm tại 0.2 (26,835 mẫu), rain_mm tại 9.5 (21,823 mẫu). Tầng 3: cloud tại 87.5 (15,680 mẫu), cloud tại 81.5 (11,155 mẫu), doy_s tại 0.171 (12,510 mẫu), rh tại 89.5 (9,313 mẫu).
- Cây đầu tiên sâu 6 tầng, mỗi lá cộng vào điểm từ -0.076 đến 0.148 (đã nhân tốc độ học).
- Tầm quan trọng hoán vị (Brier tăng thêm): rain_mm 0.0380, cloud 0.0162, rh 0.0088, doy_s 0.0048, lon 0.0041, lat 0.0035, t_mean 0.0025, dp 0.0017.
