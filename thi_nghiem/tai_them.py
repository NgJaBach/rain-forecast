#!/usr/bin/env python3
"""Tải thêm sáu biến theo ngày của ERA5 (Open-Meteo Archive) tại ô lưới của 14 trạm, cho thí nghiệm tín hiệu không gian.

Biến: hướng gió chủ đạo, áp suất quy về mực biển, điểm sương, số giờ có mưa, bức xạ, gió giật. Kèm độ cao của điểm
yêu cầu (trường elevation của phản hồi, lấy từ mô hình độ cao số 90 m). Phản hồi thô lưu ở data/raw_them/ nên chạy lại không tải lại.

Cách chạy, trong thư mục gốc của repo:
    python thi_nghiem/tai_them.py [--pause 80]
Ghi data/them_<khóa>.csv.gz và data/do_cao.json. Mỗi phản hồi 4 năm tính khoảng 104 lệnh gọi theo trọng số
của Open-Meteo, nên mặc định nghỉ 80 giây giữa hai lần gọi để dưới hạn mức 5,000 lệnh gọi mỗi giờ.
"""
import argparse
import json
import sys
import urllib.parse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fetch_data import STATIONS, TZ, Fetcher, chunks  # noqa: E402

BASE = "https://archive-api.open-meteo.com/v1/archive"
DAILY = ("wind_direction_10m_dominant,pressure_msl_mean,dew_point_2m_mean,precipitation_hours,"
         "shortwave_radiation_sum,wind_gusts_10m_max")
NAMES = {"wind_direction_10m_dominant": "x_wdir", "pressure_msl_mean": "x_pmsl", "dew_point_2m_mean": "x_td",
         "precipitation_hours": "x_rain_h", "shortwave_radiation_sum": "x_rad", "wind_gusts_10m_max": "x_gust"}
START, END = "2010-01-01", "2025-08-31"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause", type=float, default=80.0)
    ap.add_argument("--data", default=str(ROOT / "data"))
    a = ap.parse_args()
    data = Path(a.data)
    fetch = Fetcher(data / "raw_them", pause=a.pause)
    elev = {}
    for key, _name, _ghcn, lat, lon, _region, _noaa in STATIONS:
        out = data / ("them_%s.csv.gz" % key)
        frames = []
        for s, e in chunks(START, END, years=4):
            q = "latitude=%s&longitude=%s&start_date=%s&end_date=%s&daily=%s&timezone=%s" % (
                lat, lon, s, e, DAILY, urllib.parse.quote(TZ, safe=""))
            d = json.loads(fetch.get(BASE + "?" + q))
            elev[key] = d.get("elevation")
            frames.append(pd.DataFrame(d["daily"]).set_index("time"))
        df = pd.concat(frames).rename(columns=NAMES)[list(NAMES.values())]
        df.index.name = "date"
        df.to_csv(out, compression="gzip")
        print("%s: %d ngày, độ cao điểm trạm %s m (gọi mới %d, dùng lại %d)" % (key, len(df), elev[key],
                                                                         fetch.calls, fetch.cached), flush=True)
    (data / "do_cao.json").write_text(json.dumps(elev, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
