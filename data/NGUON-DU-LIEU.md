# Nguồn và giấy phép của dữ liệu trong thư mục này

Dữ liệu được tải ngày 2026-10-14 bằng `../fetch_data.py`, chỉ dùng cho mục đích học tập (phi thương mại). Các phản hồi gốc của API nằm ở `raw/`, nên dựng lại được `daily_<khóa>.csv.gz` mà không cần mạng.

| File | Nội dung | Nguồn | Điều khoản |
|---|---|---|---|
| `daily_<khóa>.csv.gz`, cột `gauge_mm` | Lượng mưa ngày đo tại trạm (mm) | NOAA National Centers for Environmental Information, GHCN-Daily, biến PRCP | Dữ liệu do NOAA công bố; ghi nguồn khi dùng |
| `daily_<khóa>.csv.gz`, cột `e_*` | Đặc trưng thời tiết theo ngày (ERA5) | Open-Meteo.com, Historical Weather API (dữ liệu ERA5 của Copernicus/ECMWF) | CC BY 4.0, phải ghi nguồn Open-Meteo.com |
| `daily_<khóa>.csv.gz`, cột `nwp_d1_mm` | Mưa ngày do dự báo số trị phát hành trước một ngày | Open-Meteo.com, Previous Runs API | CC BY 4.0, phải ghi nguồn Open-Meteo.com |
| `sample_live.json` | Phản hồi Forecast API của 14 trạm (ảnh chụp) | Open-Meteo.com, Forecast API | CC BY 4.0, phải ghi nguồn Open-Meteo.com |
| `live_consistency.json` | So sánh Forecast API với ERA5 trên ngày chung | Tính từ hai nguồn Open-Meteo trên | CC BY 4.0 |
| `stations.json` | Danh sách 14 trạm, tên và tọa độ lấy từ `ghcnd-stations.txt` của NOAA | NOAA | như trên |

Điều khoản dùng API miễn phí của Open-Meteo (đọc ngày 2026-10-14): chỉ cho mục đích phi thương mại, dưới 10,000 lệnh gọi mỗi ngày, 5,000 mỗi giờ, 600 mỗi phút; chấp nhận giấy phép CC BY 4.0. Sản phẩm hiển thị dòng: "Dữ liệu thời tiết: Open-Meteo.com (CC BY 4.0). Số đo mưa: NOAA GHCN-Daily."

Lưu ý khi tải lại dữ liệu: mỗi lệnh gọi dài ngày được tính theo trọng số, nên tải 14 trạm từ 2010 dễ chạm mức 5,000 mỗi giờ; `fetch_data.py` chạy lại được và dùng lại các phản hồi đã có trong `raw/`.
