#!/usr/bin/env python3
"""Kiểm tra sơ bộ xem ngày đo mưa của trạm có lệch giờ so với ngày lịch của dữ liệu thời tiết hay không.

Phần 1 (không cần mạng): tương quan giữa mưa ERA5 ngày D và số đo trạm ngày D+k, với k từ -2 đến 2. Nếu hai ngày
cùng khung giờ thì tương quan ở k = -1 và k = +1 phải gần bằng nhau. Nếu k = +1 cao hơn k = -1 thì khung đo của
trạm bắt đầu sớm hơn nửa đêm.

Phần 2 (cần mạng, gọi Open-Meteo Archive một lần cho mỗi trạm, mưa theo giờ 2022 đến 2024): với mỗi độ dịch s từ -12
đến +12 giờ, cộng mưa theo giờ trong khung 24 giờ bắt đầu lúc 00:00 của ngày D cộng s giờ, rồi tính tương quan hạng
với số đo trạm ngày D. Độ dịch có tương quan lớn nhất cho biết khung đo của trạm.

Cách chạy, trong thư mục du-an:
    python kiem_tra_lech_gio.py [--data data] [--khong-mang]

Chỉ đọc dữ liệu và in kết quả, không ghi file. Đây là phép kiểm sơ bộ, không phải kết quả chính thức của dự án.
"""
import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from raincast.data import load_daily, load_stations  # noqa: E402

TRAM_THU_GIO = ("ha-noi", "da-nang", "ca-mau")
URL = "https://archive-api.open-meteo.com/v1/archive?"


def tuong_quan_theo_lech_ngay(stations, data_dir):
    print("Phần 1: tương quan giữa mưa ERA5 ngày D (từ 1 mm) và số đo trạm ngày D+k (từ 1 mm), 14 trạm gộp")
    for k in (-2, -1, 0, 1, 2):
        xs, ys = [], []
        for s in stations:
            df = load_daily(s.key, data_dir)
            era = (df["e_rain_mm"] >= 1.0).astype(float).where(df["e_rain_mm"].notna())
            gauge = (df["gauge_mm"] >= 1.0).astype(float).where(df["gauge_mm"].notna()).shift(-k)
            ok = era.notna() & gauge.notna()
            xs.append(era[ok].values)
            ys.append(gauge[ok].values)
        x, y = np.concatenate(xs), np.concatenate(ys)
        print("  k = %+d: hệ số tương quan %.3f trên %d ngày" % (k, np.corrcoef(x, y)[0, 1], len(x)))


def lech_gio_theo_gio(stations, data_dir):
    print("Phần 2: độ dịch khung 24 giờ khớp nhất với số đo ngày D (mưa theo giờ, 2022 đến 2024)")
    by_key = {s.key: s for s in stations}
    for key in TRAM_THU_GIO:
        s = by_key[key]
        q = urllib.parse.urlencode({"latitude": s.lat, "longitude": s.lon, "start_date": "2022-01-01",
                                    "end_date": "2024-12-31", "hourly": "precipitation",
                                    "timezone": "Asia/Bangkok"})
        try:
            with urllib.request.urlopen(URL + q, timeout=60) as r:
                d = json.load(r)
        except OSError as exc:
            print("  %s: không tải được (%s)" % (key, exc))
            continue
        hourly = pd.Series(d["hourly"]["precipitation"], index=pd.to_datetime(d["hourly"]["time"])).astype(float)
        gauge = load_daily(key, data_dir)["gauge_mm"].dropna()
        gauge = gauge[(gauge.index >= "2022-01-02") & (gauge.index <= "2024-12-30")]
        scores = []
        for shift in range(-12, 13):
            daily = hourly.shift(-shift).resample("D").sum().reindex(gauge.index)
            ok = daily.notna()
            r_s = pd.Series(daily[ok].values).rank().corr(pd.Series(gauge[ok].values).rank())
            scores.append((shift, float(r_s)))
        zero = dict(scores)[0]
        best = sorted(scores, key=lambda t: -t[1])[:3]
        print("  %s: %d ngày có số đo, tương quan hạng ở độ dịch 0 giờ là %.3f; ba độ dịch tốt nhất (giờ, tương quan): %s"
              % (key, len(gauge), zero, [(a, round(b, 3)) for a, b in best]))
        time.sleep(2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--khong-mang", action="store_true", help="chỉ chạy phần 1")
    args = ap.parse_args(argv)
    stations = load_stations(args.data)
    tuong_quan_theo_lech_ngay(stations, args.data)
    if not args.khong_mang:
        lech_gio_theo_gio(stations, args.data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
