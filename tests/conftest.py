"""Công cụ dùng chung cho kiểm thử.

- Thêm thư mục gốc của dự án vào sys.path để import raincast.
- make_daily(...): dữ liệu ngày giả cùng định dạng với data/daily_<khóa>.csv.gz (có tín hiệu thật để mô hình học).
- synthetic_data_dir: thư mục tạm có stations.json và ba file daily giả, đọc được bằng raincast.data.
- real_data_dir: thư mục dữ liệu thật, bỏ qua kiểm thử nếu chưa tải (python fetch_data.py).
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DU_AN = Path(__file__).resolve().parents[1]
if str(DU_AN) not in sys.path:
    sys.path.insert(0, str(DU_AN))

from raincast.contract import data_dir  # noqa: E402

SYN_STATIONS = [
    ("syn-a", "Trạm giả A", 21.0, 105.8, "Bắc", 1),
    ("syn-b", "Trạm giả B", 16.0, 108.2, "Trung", 2),
    ("syn-c", "Trạm giả C", 10.2, 104.0, "Nam", 3),
]


def make_daily(n_days=5844, seed=0, start="2010-01-01", gauge_missing=0.22):
    """Dữ liệu ngày giả. Mưa ngày kế tiếp phụ thuộc trạng thái ẩn z (độ ẩm, mây cao và khí áp thấp đi kèm z lớn),
    nên đặc trưng của ngày D có ích để dự đoán ngày D+1. Số đo trạm (gauge_mm) khô hơn mưa ERA5 như dữ liệu thật."""
    rng = np.random.RandomState(seed)
    idx = pd.date_range(start, periods=n_days, freq="D", name="date")
    doy = idx.day_of_year.values
    season = np.sin(2 * np.pi * (doy - 120) / 365.25)
    z = np.zeros(n_days)
    for i in range(1, n_days):
        z[i] = 0.7 * z[i - 1] + rng.randn()
    rh = np.clip(75 + 8 * season + 6 * z + rng.randn(n_days) * 3, 20, 100)
    cloud = np.clip(55 + 15 * season + 12 * z + rng.randn(n_days) * 8, 0, 100)
    p = 1010 - 4 * season - 2.5 * z + rng.randn(n_days) * 1.5
    t_mean = 24 + 5 * season + rng.randn(n_days)
    w_mean = np.abs(8 + rng.randn(n_days) * 2)
    w_max = w_mean + np.abs(rng.randn(n_days) * 4) + 3
    p_rain = 1 / (1 + np.exp(-(-0.9 + 0.9 * z + 0.3 * season)))
    wet = rng.rand(n_days) < p_rain
    gauge = np.where(wet, rng.exponential(8.0, n_days) + 1.0, np.where(rng.rand(n_days) < 0.1, rng.rand(n_days) * 0.8, 0.0))
    era_rain = np.where(rng.rand(n_days) < np.clip(p_rain + 0.2, 0, 1), rng.exponential(4.0, n_days) + 0.5, 0.0)
    d = pd.DataFrame(index=idx)
    base = {"t_mean": t_mean, "t_max": t_mean + 4 + rng.rand(n_days) * 2, "t_min": t_mean - 4 - rng.rand(n_days) * 2,
            "rh": rh, "p": p, "cloud": cloud, "w_mean": w_mean, "w_max": w_max, "rain_mm": era_rain}
    for k, v in base.items():
        d["e_" + k] = v
    d["nwp_d1_mm"] = np.where((idx >= pd.Timestamp("2024-03-01")) & (idx <= pd.Timestamp("2024-12-31")),
                              np.clip(gauge * 0.6 + rng.exponential(1.0, n_days) * (rng.rand(n_days) < 0.4), 0, None), np.nan)
    g = gauge.copy()
    g[rng.rand(n_days) < gauge_missing] = np.nan
    d["gauge_mm"] = g
    return d


def write_station_files(folder: Path, keys=None):
    folder.mkdir(parents=True, exist_ok=True)
    meta = []
    for key, name, lat, lon, region, seed in SYN_STATIONS:
        if keys and key not in keys:
            continue
        d = make_daily(seed=seed)
        with gzip.open(folder / ("daily_%s.csv.gz" % key), "wt", encoding="utf-8") as f:
            d.to_csv(f, float_format="%.3f")
        g = d["gauge_mm"].dropna()
        meta.append({"key": key, "name": name, "ghcn": "SYN%05d" % seed, "noaa_name": name.upper(), "lat": lat, "lon": lon,
                     "region": region, "days": len(d), "gauge_days": int(len(g)), "gauge_first": str(g.index.min().date()),
                     "gauge_last": str(g.index.max().date()), "nwp_days": int(d["nwp_d1_mm"].notna().sum())})
    (folder / "stations.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return folder


@pytest.fixture(scope="session")
def synthetic_data_dir(tmp_path_factory):
    return write_station_files(tmp_path_factory.mktemp("syn_data"))


@pytest.fixture
def daily_syn():
    return make_daily(seed=11)


@pytest.fixture(scope="session")
def real_data_dir():
    d = data_dir()
    n = len(list(d.glob("daily_*.csv.gz"))) if d.exists() else 0
    if not (d / "stations.json").exists() or n < 14:
        pytest.skip("chưa có dữ liệu thật đủ 14 trạm tại %s (chạy python fetch_data.py)" % d)
    return d
