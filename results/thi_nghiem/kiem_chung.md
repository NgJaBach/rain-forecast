# Kiểm chứng các feature lân cận

Sinh bởi thi_nghiem/kiem_chung.py. Không đọc test set: ngày cuối được dùng là 2021-12-31. Chấm trên năm năm 2017 đến 2021 (21,301 mẫu), mỗi năm học trên các năm trước, siêu tham số cố định.

## Số liệu thật

| Bộ feature | Số cột | AUROC | Brier | Hiệu AUROC so với 23 feature | Khoảng tin cậy 95% | Hiệu Brier |
|---|---|---|---|---|---|---|
| 23 feature | 23 | 0.8082 | 0.1655 | +0.0000 | - | +0.0000 |
| 31 feature, số liệu thật | 31 | 0.8162 | 0.1622 | +0.0079 | từ +0.0054 đến +0.0104 | -0.0033 |
| 72 feature, số liệu thật | 72 | 0.8234 | 0.1586 | +0.0152 | từ +0.0123 đến +0.0186 | -0.0069 |

## Đối chứng: cột thêm lấy từ cùng ngày của năm khác, 10 lần

| Bộ feature | Hiệu AUROC trung bình | Thấp nhất | Cao nhất | Hiệu Brier trung bình |
|---|---|---|---|---|
| 31 feature, số liệu năm khác | -0.0015 | -0.0028 | -0.0005 | +0.0006 |
| 72 feature, số liệu năm khác | -0.0035 | -0.0044 | -0.0025 | +0.0014 |

## Trạm gần và trạm xa

| Bộ feature | Số cột | AUROC | Brier | Hiệu AUROC so với 23 feature | Khoảng tin cậy 95% | Hiệu Brier |
|---|---|---|---|---|---|---|
| 23 + 3 trạm gần nhất | 29 | 0.8150 | 0.1627 | +0.0068 | từ +0.0046 đến +0.0089 | -0.0027 |
| 23 + 3 trạm xa nhất | 29 | 0.8086 | 0.1653 | +0.0004 | từ -0.0015 đến +0.0022 | -0.0002 |

Gần trừ xa: +0.0065, khoảng tin cậy từ +0.0039 đến +0.0091.

## Số trạm lân cận K

| Bộ feature | Số cột | AUROC | Brier | Hiệu AUROC so với 23 feature | Khoảng tin cậy 95% | Hiệu Brier |
|---|---|---|---|---|---|---|
| 31 feature, K = 1 | 31 | 0.8171 | 0.1616 | +0.0089 | từ +0.0067 đến +0.0112 | -0.0039 |
| 31 feature, K = 2 | 31 | 0.8165 | 0.1618 | +0.0083 | từ +0.0058 đến +0.0105 | -0.0037 |
| 31 feature, K = 3 | 31 | 0.8162 | 0.1622 | +0.0079 | từ +0.0054 đến +0.0104 | -0.0033 |
| 31 feature, K = 5 | 31 | 0.8174 | 0.1616 | +0.0092 | từ +0.0068 đến +0.0117 | -0.0039 |
| 31 feature, K = 8 | 31 | 0.8179 | 0.1614 | +0.0097 | từ +0.0072 đến +0.0123 | -0.0041 |

## Bán kính tìm trạm đầu gió

| Bộ feature | Số cột | AUROC | Brier | Hiệu AUROC so với 23 feature | Khoảng tin cậy 95% | Hiệu Brier |
|---|---|---|---|---|---|---|
| 31 + 2 cột đầu gió, 300 km | 33 | 0.8173 | 0.1617 | +0.0091 | từ +0.0065 đến +0.0114 | -0.0038 |
| 31 + 2 cột đầu gió, 500 km | 33 | 0.8167 | 0.1619 | +0.0085 | từ +0.0062 đến +0.0109 | -0.0036 |
| 31 + 2 cột đầu gió, 800 km | 33 | 0.8172 | 0.1616 | +0.0090 | từ +0.0068 đến +0.0114 | -0.0039 |

## Hiệu AUROC từng năm

| Bộ feature | 2017 | 2018 | 2019 | 2020 | 2021 |
|---|---|---|---|---|---|
| 31 feature | +0.0065 | +0.0089 | +0.0116 | +0.0087 | +0.0034 |
| 72 feature | +0.0144 | +0.0159 | +0.0172 | +0.0162 | +0.0108 |

## 31 feature so với 23 feature, theo miền

| Miền | Số mẫu | AUROC 23 | AUROC 31 | Hiệu | Khoảng tin cậy 95% |
|---|---|---|---|---|---|
| Bắc | 8,045 | 0.796 | 0.808 | +0.0119 | từ +0.0077 đến +0.0160 |
| Trung | 8,438 | 0.800 | 0.807 | +0.0073 | từ +0.0030 đến +0.0117 |
| Nam | 4,818 | 0.833 | 0.836 | +0.0034 | từ -0.0005 đến +0.0070 |

## 31 feature so với 23 feature, theo trạm

| Trạm | Số mẫu | AUROC 23 | AUROC 31 | Hiệu |
|---|---|---|---|---|
| Hà Nội | 1,311 | 0.750 | 0.755 | +0.0052 |
| Hải Phòng | 1,785 | 0.812 | 0.825 | +0.0132 |
| Lạng Sơn | 1,784 | 0.805 | 0.821 | +0.0159 |
| Cao Bằng | 1,378 | 0.758 | 0.770 | +0.0117 |
| Sơn La | 1,787 | 0.822 | 0.832 | +0.0103 |
| Thanh Hóa | 1,783 | 0.831 | 0.828 | -0.0036 |
| Vinh | 1,209 | 0.755 | 0.769 | +0.0138 |
| Đồng Hới | 1,783 | 0.811 | 0.832 | +0.0209 |
| Đà Nẵng | 1,268 | 0.774 | 0.778 | +0.0044 |
| Quy Nhơn | 1,280 | 0.808 | 0.815 | +0.0067 |
| Nha Trang | 1,115 | 0.775 | 0.782 | +0.0075 |
| Phan Thiết | 1,786 | 0.846 | 0.845 | -0.0008 |
| Phú Quốc | 1,254 | 0.696 | 0.701 | +0.0052 |
| Cà Mau | 1,778 | 0.842 | 0.849 | +0.0068 |
