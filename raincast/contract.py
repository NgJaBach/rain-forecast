"""Hợp đồng giao diện giữa các phần của dự án dự báo mưa: cột dữ liệu, feature, cách chia tập, chữ ký hàm và
giao diện HTTP. Các module khác lập trình theo file này.

Bài toán
--------
Với mỗi trạm đo mưa của NOAA GHCN-Daily (14 trạm, xem data/stations.json), dự báo xác suất ngày D+h có mưa
đo được tại trạm, từ số liệu thời tiết đến hết ngày D (D là ngày đầy đủ gần nhất), h thuộc HORIZONS.
"Có mưa" nghĩa là lượng mưa ngày đo tại trạm (cột gauge_mm) lớn hơn hoặc bằng một ngưỡng trong
THRESHOLDS_MM: 1 mm (có mưa), 10 mm (mưa vừa), 25 mm (mưa to). Các ngưỡng 10 và 25 là quy ước của dự án,
không phải phân cấp chính thức. Nhãn là số đo tại trạm, KHÔNG phải lượng mưa của ERA5 (đo trên 3,451 ngày
ở trạm Hà Đông: hai nguồn chỉ khớp 70.9% nhãn có mưa, ERA5 báo mưa ở 55.9% số ngày so với 37.3% ở trạm).

Dữ liệu (do fetch_data.py tạo, đọc từ data/)
---------------------------------------------
data/stations.json  : danh sách trạm (key, name, region, lat, lon, ghcn, noaa_name, gauge_first, gauge_last, ...).
data/daily_<key>.csv.gz : mỗi ngày một dòng, chỉ số là ngày (cột "date"), các cột:
    e_t_mean e_t_max e_t_min e_rh e_p e_cloud e_w_mean e_w_max e_rain_mm   (ERA5 qua Open-Meteo, 2010 đến 2025, đủ)
    nwp_d1_mm : mưa ngày do dự báo số trị phát hành TRƯỚC MỘT NGÀY (chỉ có từ 2024-03 đến 2024-12 và có
        thể trống ở nhiều hoặc mọi trạm; chỉ dùng làm mốc so sánh, không dùng làm đặc trưng)
    gauge_mm  : mưa đo tại trạm, mm; trống ở ngày thiếu số đo (từ 3% đến 41% số ngày tùy trạm)
Đơn vị: t_* độ C, rh phần trăm, p hPa (khí áp bề mặt), cloud phần trăm, w_* km/h, rain_mm mm.
Nguồn đặc trưng duy nhất là "era5" (tiền tố e_). Lúc chạy thật, máy chủ lấy các ngày đã qua từ Open-Meteo
Forecast API (past_days) và đặt tên cột như ERA5 (tiền tố e_) để dùng chung hàm đặc trưng. Phép so sánh trực
tiếp (fetch_data.py --consistency, file data/live_consistency.json) cho thấy ngày đã qua của Forecast API và
ERA5 Archive trùng nhau trên những ngày chung; kết quả từng trạm nằm trong file đó.

Đặc trưng (FEATURES, đúng thứ tự cột)
--------------------------------------
7 đặc trưng lõi của ngày D: t_mean rh p cloud w_mean w_max rain_mm
10 đặc trưng trễ: rain_mm_l1 rh_l1 p_l1 t_mean_l1 cloud_l1 rồi rain_mm_l2 rh_l2 p_l2 t_mean_l2 cloud_l2
    (giá trị của ngày D-1 và D-2)
dp = p(D) - p(D-1); rain_3d = rain_mm(D) + rain_mm(D-1) + rain_mm(D-2); doy_s, doy_c = sin và cos của
2*pi*ngày_trong_năm(D)/365.25. Không dùng t_max, t_min làm đặc trưng (chỉ để hiển thị nếu cần).
Mô hình gộp nhiều trạm thêm hai cột lat, lon (GEO_FEATURES) ở cuối.
Lưu ý: dòng ngày D chỉ dùng số liệu của ngày D và các ngày trước; nhãn dùng gauge_mm của ngày D+h.

Quy ước chia thời gian (theo ngày D, cố định, không xáo trộn)
-------------------------------------------------------------
train: D đến hết 2020-12-31; valid: năm 2021; test: từ 2022-01-01 đến hết dữ liệu (2025).
Ngưỡng, siêu tham số và bộ hiệu chỉnh chỉ chọn trên valid. Số trên test chỉ đọc một lần để báo cáo.

Hàm và lớp mà các module cung cấp (chữ ký bắt buộc)
---------------------------------------------------
raincast/data.py
    load_stations(data_dir=None) -> list[Station]
    load_daily(key, data_dir=None) -> pandas.DataFrame           # chỉ số DatetimeIndex tên "date"
raincast/features.py
    build_features(daily, source="era5") -> pandas.DataFrame     # source chỉ nhận "era5" (giữ tham số cho tương lai); đúng cột FEATURES, giữ NaN, cùng chỉ số
    make_xy(daily, source, horizon, threshold, geo=None) -> tuple[DataFrame, ndarray, DatetimeIndex]
        # bỏ dòng thiếu đặc trưng hoặc thiếu nhãn gauge_mm(D+h); y là mảng int 0/1; geo=(lat, lon) thêm hai cột
raincast/splits.py
    split_masks(dates) -> dict[str, ndarray[bool]]                # khóa "train", "valid", "test"
    pooled_dataset(stations, source, horizon, threshold, data_dir=None) -> Dataset
        # gộp mọi trạm, thêm lat, lon; Dataset có X, y, dates, station (mảng khóa trạm), masks
    leave_one_station_out(stations) -> list[tuple[str, list[str]]]  # (trạm giữ lại, các trạm huấn luyện)
raincast/models.py
    Climatology, PersistenceRain, MarkovChain, LogReg, GradBoost, Mlp ; make_model(kind) -> Forecaster
    # kind thuộc MODEL_KINDS = ("climatology", "persistence", "markov", "lr", "gbm", "mlp")
raincast/calibration.py
    PlattCalibrator, IsotonicCalibrator, reliability_bins(y, p, n_bins=10) -> list[dict]
    # bộ hiệu chỉnh: fit(p, y) -> self và predict(p) -> ndarray, với p là xác suất thô của một Forecaster
raincast/metrics.py
    auroc, brier, brier_skill, ece, log_loss, accuracy_at, tpr_fpr_at, block_bootstrap_ci, summarize
raincast/evaluate.py
    run(config) -> dict, main(argv=None) -> int      # ghi results/ (xem dưới)
raincast/live.py
    LiveClient: lấy đặc trưng gần đây từ Open-Meteo, có cache và phương án ngoại tuyến
raincast/server.py
    create_app(bundle, live=None, results_dir=None, ...) -> FastAPI, main(argv=None) -> int
raincast/bench_latency.py
    đo độ trễ dự đoán trong tiến trình
train_bundle.py
    python train_bundle.py --data DIR --out models/bundle.joblib

Giao thức Forecaster
--------------------
class Forecaster(Protocol):
    name: str
    def fit(self, X: DataFrame, y: ndarray) -> "Forecaster": ...
    def predict_proba(self, X: DataFrame) -> ndarray: ...        # xác suất lớp 1, độ dài len(X)
    def explain(self, X: DataFrame) -> DataFrame | None: ...     # None nếu mô hình không cộng tính
Mô hình nhận X có đúng các cột FEATURES (hoặc FEATURES + GEO_FEATURES) và chỉ dùng các cột đó; không
nhận ngày hay khóa trạm. Climatology suy ra ngày trong năm từ doy_s, doy_c; PersistenceRain dùng rain_mm
(mưa ở ngày D, ngưỡng 1 mm); MarkovChain dùng tháng (suy từ doy_s, doy_c) và rain_mm. Mô hình cộng tính
(LogReg) trả explain: DataFrame cùng chỉ số với X, mỗi đặc trưng một cột cộng với cột "bias", sao cho tổng
một hàng bằng logit của xác suất, sai số dưới 1e-6. Mọi mô hình phải pickle được bằng joblib và dự đoán
một dòng dưới 5 ms trên CPU.

Giao diện HTTP của máy chủ (bắt buộc; JSON, UTF-8)
---------------------------------------------------
GET  /                       trả raincast/static/index.html
GET  /static/<tên>           chỉ cho phép index.html và vn_outline.json
GET  /api/health             {"status": "ok", "version": str, "stations": int, "feature_source": "era5"}
GET  /api/stations           {"stations": [{"key","name","region","lat","lon","noaa_name","gauge_first","gauge_last"}]}
GET  /api/model              {"feature_source", "train_period": "2010-01-01..2020-12-31", "horizons": [1,2,3],
                              "thresholds_mm": [1.0,10.0,25.0], "models": {"1|1.0": "lr", ...},
                              "measured": object (nội dung results/summary.json hoặc {}), "attribution": [str],
                              "limits": [str]}
GET  /api/predict?station=KEY[&date=YYYY-MM-DD]
    Không có date: lấy dữ liệu thời gian thực qua LiveClient. Có date: dùng số liệu lưu sẵn của ngày đó
    (nguồn "history", để diễn tập và kiểm thử ngoại tuyến), ngày phải nằm trong dữ liệu.
    {"station": KEY, "station_name": str,
     "base_day": "YYYY-MM-DD",                      # ngày D
     "source": "live" | "cache" | "sample" | "history",
     "fetched_at": ISO 8601 | null,
     "features": {"t_mean","rh","p","cloud","w_mean","w_max","rain_mm"},
     "outlook": [ {"horizon": 1, "date": "YYYY-MM-DD", "p_rain": float, "p_moderate": float, "p_heavy": float,
                   "climatology": float, "verdict": "nhieu_kha_nang" | "it_kha_nang" | "chua_ro",
                   "nwp_mm": float | null,
                   "explain": [{"feature": str, "label": str, "value": float, "contribution": float}]}, ...],
                                                    # 3 phần tử, horizon 1, 2, 3; explain gồm tối đa 6 đặc
                                                    # trưng đóng góp lớn nhất của mô hình cộng tính cho p_rain,
                                                    # sắp theo |contribution| giảm dần, cộng thêm một phần tử
                                                    # {"feature": "bias", ...} cuối cùng
     "observed": [{"date": "YYYY-MM-DD", "gauge_mm": float | null}] | null,   # chỉ khi có date
     "in_sample": bool,                    # true khi ngày gốc (date) nằm trong năm huấn luyện hoặc năm kiểm định; luôn false khi chạy thực
     "warnings": [str], "latency_ms": float}
    verdict: p_rain >= 0.65 là "nhieu_kha_nang", p_rain <= 0.35 là "it_kha_nang", còn lại "chua_ro".
    nwp_mm là lượng mưa dự báo của Open-Meteo cho ngày đó (chỉ hiển thị để so sánh, không là đặc trưng).
POST /api/whatif             {"station": KEY, "horizon": 1|2|3, "overrides": {tên_đặc_trưng_lõi: số}}
    Dùng ngữ cảnh mới nhất của trạm (đã có sau /api/predict hoặc nạp từ cache), thay các đặc trưng lõi bằng
    overrides rồi tính lại đặc trưng dẫn xuất (dp, rain_3d). Trả {"p_rain","p_moderate","p_heavy","explain"}.
GET  /api/history?station=KEY&start=YYYY-MM-DD&end=YYYY-MM-DD
    Đọc results/backtest_<KEY>.json. {"rows": [{"date","gauge_mm","p_rain","nwp_d1_mm"}], "summary": {...}}
    p_rain là dự báo trước một ngày cho ngày "date". Tối đa 400 dòng; vượt quá trả HTTP 400.
GET  /api/reliability?station=KEY|all&horizon=1   {"bins": [{"p_mean","obs_rate","n"}]}  từ results/reliability.json
Lỗi: HTTP 400 tham số sai, 404 trạm hoặc ngày không có, 413 thân yêu cầu quá 10 KB, 429 vượt hạn mức tốc
độ theo địa chỉ, 503 khi không có bất kỳ nguồn dữ liệu nào (kèm thông báo tiếng Việt). Không ghi nhật ký
truy vấn chứa vị trí người dùng (máy chủ không nhận vị trí, chỉ khóa trạm). Không dùng Server-Sent Events.
Trang web phải hiển thị ghi công: "Dữ liệu thời tiết: Open-Meteo.com (CC BY 4.0). Số đo mưa: NOAA GHCN-Daily."

Tệp kết quả (do raincast/evaluate.py ghi vào results/, máy chủ chỉ đọc)
-----------------------------------------------------------------------
results/summary.json         số đo tổng hợp trên test, theo (mô hình, ngưỡng, horizon) và theo trạm
results/chosen.json          lựa chọn trên valid cho từng khóa 'h|thr': {"kind": "lr"|"gbm"|"mlp", "params": {...},
                             "calibrator": "platt"|"isotonic"|"none"}; train_bundle.py dùng file này
results/backtest_<KEY>.json  [{"date": "YYYY-MM-DD", "gauge_mm": float|null, "p_rain": float, "nwp_d1_mm": float|null}]
results/reliability.json     {"<KEY|all>|<h>": [{"p_mean","obs_rate","n"}, ...]}
results/tables.md            các bảng kết quả bằng tiếng Việt, số lấy từ json bằng mã, không gõ tay
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

CORE_FEATURES = ["t_mean", "rh", "p", "cloud", "w_mean", "w_max", "rain_mm"]
LAG_BASES = ["rain_mm", "rh", "p", "t_mean", "cloud"]
FEATURES = (
    CORE_FEATURES
    + [b + "_l1" for b in LAG_BASES]
    + [b + "_l2" for b in LAG_BASES]
    + ["dp", "rain_3d", "doy_s", "doy_c"]
)
GEO_FEATURES = ["lat", "lon"]
SOURCES = ("era5",)
SOURCE_PREFIX = {"era5": "e_"}
HORIZONS = (1, 2, 3)
THRESHOLDS_MM = (1.0, 10.0, 25.0)
MODEL_KINDS = ("climatology", "persistence", "markov", "lr", "gbm", "mlp")
TRAIN_END = "2020-12-31"
VALID_START, VALID_END = "2021-01-01", "2021-12-31"
TEST_START = "2022-01-01"
VERDICT_HIGH, VERDICT_LOW = 0.65, 0.35

FEATURE_LABELS = {
    "t_mean": "Nhiệt độ trung bình", "rh": "Độ ẩm", "p": "Khí áp", "cloud": "Mây che phủ",
    "w_mean": "Gió trung bình", "w_max": "Gió mạnh nhất", "rain_mm": "Mưa hôm nay",
    "rain_mm_l1": "Mưa hôm qua", "rh_l1": "Độ ẩm hôm qua", "p_l1": "Khí áp hôm qua",
    "t_mean_l1": "Nhiệt độ hôm qua", "cloud_l1": "Mây hôm qua",
    "rain_mm_l2": "Mưa hôm kia", "rh_l2": "Độ ẩm hôm kia", "p_l2": "Khí áp hôm kia",
    "t_mean_l2": "Nhiệt độ hôm kia", "cloud_l2": "Mây hôm kia",
    "dp": "Khí áp đổi trong ngày", "rain_3d": "Mưa 3 ngày qua", "doy_s": "Mùa (sin)", "doy_c": "Mùa (cos)",
    "lat": "Vĩ độ", "lon": "Kinh độ", "bias": "Mức nền",
}

DU_AN = Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    """Thư mục dữ liệu ngày (biến môi trường RAINCAST_DATA ghi đè)."""
    return Path(os.environ.get("RAINCAST_DATA", DU_AN / "data"))


def results_dir() -> Path:
    return Path(os.environ.get("RAINCAST_RESULTS", DU_AN / "results"))


def models_dir() -> Path:
    return Path(os.environ.get("RAINCAST_MODELS", DU_AN / "models"))


@dataclass(frozen=True)
class Station:
    key: str
    name: str
    region: str          # "Bắc", "Trung" hoặc "Nam"
    lat: float
    lon: float
    ghcn: str
    noaa_name: str
    gauge_first: Optional[str] = None
    gauge_last: Optional[str] = None


@runtime_checkable
class Calibrator(Protocol):
    def fit(self, p, y): ...

    def predict(self, p): ...


@runtime_checkable
class Forecaster(Protocol):
    name: str

    def fit(self, X, y): ...

    def predict_proba(self, X): ...

    def explain(self, X): ...


@dataclass
class Dataset:
    """Kết quả của splits.pooled_dataset."""
    X: object                 # pandas.DataFrame, cột FEATURES + GEO_FEATURES
    y: object                 # numpy int 0/1
    dates: object             # pandas.DatetimeIndex, ngày D của từng dòng
    station: object           # numpy mảng str, khóa trạm của từng dòng
    masks: Dict[str, object]  # "train", "valid", "test" -> numpy bool


@dataclass
class Bundle:
    """Gói đã huấn luyện mà máy chủ nạp (train_bundle.py tạo, máy chủ chỉ đọc).

    models["<h>|<thr>"] là một Forecaster gộp nhiều trạm (đặc trưng FEATURES + GEO_FEATURES) cho horizon h và
    ngưỡng thr (chuỗi như "1|1.0"); calibrators cùng khóa (có thể None nếu mô hình đã hiệu chỉnh tốt).
    climatology[<trạm>|<thr>] là mảng 367 phần tử (chỉ số = ngày trong năm, 1 đến 366) xác suất theo khí hậu.
    """
    feature_source: str
    stations: List[Station]
    models: Dict[str, Forecaster]
    calibrators: Dict[str, object]
    climatology: Dict[str, object]
    primary_kind: str = "lr"
    horizons: Tuple[int, ...] = HORIZONS
    thresholds_mm: Tuple[float, ...] = THRESHOLDS_MM
    train_period: str = "2010-01-01..2020-12-31"
    measured: Dict[str, object] = field(default_factory=dict)
    meta: Dict[str, str] = field(default_factory=dict)
    # Mô hình cộng tính (hồi quy logistic) chỉ dùng để giải thích, khóa 'h|thr'. Cần khi mô hình chọn cho khóa đó
    # không cộng tính (gbm, mlp): máy chủ lấy phần "Vì sao?" từ đây và ghi cảnh báo rằng đó là mô hình khác.
    explainers: Dict[str, Forecaster] = field(default_factory=dict)


def key_of(horizon: int, threshold: float) -> str:
    """Khóa chuẩn của models và calibrators: 'h|thr' với thr có một chữ số thập phân, ví dụ '1|1.0'."""
    return "%d|%.1f" % (horizon, float(threshold))
