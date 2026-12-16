#!/usr/bin/env python3
"""Tải và gộp dữ liệu thời tiết cho dự án dự báo mưa.

Nguồn:
  - Lượng mưa đo tại trạm: NOAA GHCN-Daily (ncei.noaa.gov), biến PRCP, đơn vị mm. Dùng làm nhãn.
  - Đặc trưng thời tiết ERA5 qua Open-Meteo Archive API (từ 2010; biến theo ngày do máy chủ tổng hợp).
  - Dự báo trước một ngày của mô hình thời tiết số trị qua Open-Meteo Previous Runs API (chỉ từ 2024-03),
    làm mốc so sánh (tùy chọn, chậm: --with-nwp).
  - Kiểm tra nhất quán với dữ liệu thời gian thực: --consistency so sánh phản hồi Forecast API (ngày đã qua)
    với ERA5 Archive trên những ngày chung (ghi data/live_consistency.json).

Dữ liệu Open-Meteo theo giấy phép CC BY 4.0 và điều khoản dùng API miễn phí phi thương mại (dưới 10,000
lệnh gọi mỗi ngày, 5,000 mỗi giờ, 600 mỗi phút; lệnh gọi dài ngày được tính theo trọng số): phải ghi nguồn
Open-Meteo.com trong sản phẩm. Dữ liệu NOAA GHCN-Daily do NOAA công bố.

Cách chạy (cần pandas, numpy; có mạng):
    python fetch_data.py --out data --raw data/raw [--with-nwp]
Chạy lại được: các phản hồi đã tải nằm trong thư mục --raw và không tải lại. Kết quả:
    data/stations.json, data/daily_<khóa>.csv.gz (mỗi trạm một file, mỗi ngày một dòng)
    python fetch_data.py --snapshot     chụp data/sample_live.json (dữ liệu mẫu ngoại tuyến cho máy chủ web)
    python fetch_data.py --consistency  ghi data/live_consistency.json
Cột: date; e_* (ERA5: t_mean t_max t_min rh p cloud w_mean w_max rain_mm); nwp_d1_mm (dự báo trước một
ngày, trống ngoài 2024-03 đến 2024-12); gauge_mm (mưa đo tại trạm, trống ở ngày thiếu số đo).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# (khóa, tên hiển thị, mã trạm GHCN, vĩ độ, kinh độ, vùng, tên trạm theo NOAA)
STATIONS = [
    ("ha-noi", "Hà Nội", "VMM00048825", 20.9670, 105.7670, "Bắc", "HA DONG"),
    ("hai-phong", "Hải Phòng", "VMM00048826", 20.8000, 106.6330, "Bắc", "PHU LIEN"),
    ("lang-son", "Lạng Sơn", "VMM00048830", 21.8330, 106.7670, "Bắc", "LANG SON"),
    ("cao-bang", "Cao Bằng", "VMM00048808", 22.6670, 106.2500, "Bắc", "CAO BANG"),
    ("son-la", "Sơn La", "VMM00048806", 21.3330, 103.9000, "Bắc", "SON LA"),
    ("thanh-hoa", "Thanh Hóa", "VMM00048840", 19.7500, 105.7830, "Trung", "THANH HOA"),
    ("vinh", "Vinh", "VMM00048845", 18.7370, 105.6710, "Trung", "VINH"),
    ("dong-hoi", "Đồng Hới", "VMM00048848", 17.4830, 106.6000, "Trung", "DONG HOI"),
    ("da-nang", "Đà Nẵng", "VMM00048855", 16.0440, 108.1990, "Trung", "DANANG INTL"),
    ("quy-nhon", "Quy Nhơn", "VMW00041011", 13.7667, 109.2167, "Trung", "QUI NHON"),
    ("nha-trang", "Nha Trang", "VMW00041010", 12.2333, 109.2000, "Trung", "NHA TRANG"),
    ("phan-thiet", "Phan Thiết", "VMM00048887", 10.9330, 108.1000, "Nam", "PHAN THIET"),
    ("phu-quoc", "Phú Quốc", "VMM00048917", 10.2170, 103.9670, "Nam", "PHU QUOC"),
    ("ca-mau", "Cà Mau", "VMM00048914", 9.1830, 105.1500, "Nam", "CA MAU"),
]
DAILY = ("temperature_2m_mean,temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean,surface_pressure_mean,"
         "cloud_cover_mean,wind_speed_10m_mean,wind_speed_10m_max,precipitation_sum")
DAILY_COLS = ["temperature_2m_mean", "temperature_2m_max", "temperature_2m_min", "relative_humidity_2m_mean", "surface_pressure_mean",
              "cloud_cover_mean", "wind_speed_10m_mean", "wind_speed_10m_max", "precipitation_sum"]
NAMES = ["t_mean", "t_max", "t_min", "rh", "p", "cloud", "w_mean", "w_max", "rain_mm"]
TZ = "Asia/Bangkok"
ERA5_START, PREV_START, END = "2010-01-01", "2024-03-01", "2025-12-31"
NWP_END = "2024-12-31"  # số đo trạm của đa số trạm kết thúc quanh đây; dự báo mô hình số chỉ để làm mốc so sánh


class Fetcher:
    def __init__(self, raw: Path, pause: float = 0.5):
        self.raw, self.pause, self.calls, self.cached = raw, pause, 0, 0
        raw.mkdir(parents=True, exist_ok=True)

    def get(self, url: str) -> bytes:
        f = self.raw / (hashlib.sha1(url.encode()).hexdigest()[:20] + ".json")
        if f.exists():
            self.cached += 1
            return f.read_bytes()
        last = None
        for attempt in range(7):
            try:
                time.sleep(self.pause)
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "rain-forecast"}), timeout=120) as r:
                    data = r.read()
                self.calls += 1
                json.loads(data)  # kiểm tra đủ và đúng định dạng trước khi lưu
                f.write_bytes(data)
                return data
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:300]
                last = "HTTP %s %s" % (e.code, body)
                if "daily" in body.lower() and "limit" in body.lower():
                    raise SystemExit("Hết hạn mức gọi API trong ngày: %s\nChạy lại sau; phần đã tải được giữ trong %s" % (body, self.raw))
                time.sleep(65 if e.code == 429 else 5 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ConnectionError) as e:
                last = repr(e)
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("Không tải được %s: %s" % (url, last))


def chunks(start: str, end: str, years: int = 3):
    a = pd.Timestamp(start)
    stop = pd.Timestamp(end)
    while a <= stop:
        b = min(a + pd.DateOffset(years=years) - pd.Timedelta(days=1), stop)
        yield a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")
        a = b + pd.Timedelta(days=1)


def daily_frame(fetch: Fetcher, base: str, lat: float, lon: float, start: str, end: str, prefix: str) -> pd.DataFrame:
    """Đặc trưng theo ngày địa phương (Asia/Bangkok), do Open-Meteo tổng hợp sẵn; nhẹ hơn nhiều so với tải theo giờ."""
    frames = []
    for a, b in chunks(start, end, years=4):
        q = "latitude=%s&longitude=%s&start_date=%s&end_date=%s&daily=%s&timezone=%s" % (lat, lon, a, b, DAILY, urllib.parse.quote(TZ, safe=""))
        d = json.loads(fetch.get(base + "?" + q))
        if "daily" not in d:
            raise RuntimeError("Phản hồi không có daily: %s" % str(d)[:200])
        frames.append(pd.DataFrame(d["daily"]).set_index("time"))
    out = pd.concat(frames)[DAILY_COLS]
    out.index = pd.to_datetime(out.index)
    out.columns = [prefix + n for n in NAMES]
    return out.sort_index()


def nwp_series(fetch: Fetcher, lat: float, lon: float) -> pd.Series:
    """Tổng mưa trong ngày của dự báo mô hình số trị phát hành trước một ngày (hourly, một biến). Chậm, nên tách riêng."""
    q = "latitude=%s&longitude=%s&start_date=%s&end_date=%s&hourly=precipitation_previous_day1&timezone=%s" % (
        lat, lon, PREV_START, NWP_END, urllib.parse.quote(TZ, safe=""))
    d = json.loads(fetch.get("https://previous-runs-api.open-meteo.com/v1/forecast?" + q))
    h = pd.DataFrame(d["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    s = h.set_index("time")["precipitation_previous_day1"]
    return s.resample("D").agg(lambda x: x.sum() if x.notna().sum() >= 20 else np.nan).rename("nwp_d1_mm")


def gauge_series(fetch: Fetcher, station: str, start: str, end: str) -> pd.Series:
    url = ("https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries&stations=%s&startDate=%s&endDate=%s"
           "&dataTypes=PRCP&format=json&units=metric" % (station, start, end))
    rows = json.loads(fetch.get(url))
    if not rows:
        return pd.Series(dtype=float, name="gauge_mm")
    g = pd.DataFrame(rows)
    g["DATE"] = pd.to_datetime(g["DATE"])
    return pd.to_numeric(g.set_index("DATE")["PRCP"], errors="coerce").rename("gauge_mm").dropna()


def build(fetch: Fetcher, key, name, gid, lat, lon, region, noaa_name, out: Path, with_nwp: bool) -> dict:
    era = daily_frame(fetch, "https://archive-api.open-meteo.com/v1/archive", lat, lon, ERA5_START, END, "e_")
    gauge = gauge_series(fetch, gid, ERA5_START, END)
    df = era
    if with_nwp:
        df = df.join(nwp_series(fetch, lat, lon), how="left")
    else:
        old = out / ("daily_%s.csv.gz" % key)
        if old.exists():
            prev = pd.read_csv(old, index_col=0, parse_dates=True)
            if "nwp_d1_mm" in prev:
                df = df.join(prev["nwp_d1_mm"], how="left")
    df = df.join(gauge, how="left")
    df.index.name = "date"
    tmp = out / ("daily_%s.tmp.csv.gz" % key)
    df.to_csv(tmp, float_format="%.3f")
    os.replace(tmp, out / ("daily_%s.csv.gz" % key))  # ghi nguyên tử để tiến trình khác không đọc phải file dở
    return {"key": key, "name": name, "ghcn": gid, "noaa_name": noaa_name, "lat": lat, "lon": lon, "region": region,
            "days": int(len(df)), "gauge_days": int(gauge.index.isin(df.index).sum()),
            "gauge_first": str(gauge.index.min().date()) if len(gauge) else None,
            "gauge_last": str(gauge.index.max().date()) if len(gauge) else None,
            "nwp_days": int(df["nwp_d1_mm"].notna().sum()) if "nwp_d1_mm" in df else 0}


def snapshot(out: Path) -> None:
    """Chụp phản hồi Forecast API của mọi trạm vào data/sample_live.json (dữ liệu mẫu cho chế độ ngoại tuyến)."""
    shot = {}
    for key, name, gid, lat, lon, region, noaa in STATIONS:
        q = "latitude=%s&longitude=%s&daily=%s&past_days=4&forecast_days=4&timezone=%s" % (lat, lon, DAILY, urllib.parse.quote(TZ, safe=""))
        last = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request("https://api.open-meteo.com/v1/forecast?" + q, headers={"User-Agent": "rain-forecast"}), timeout=60) as r:
                    d = json.load(r)
                d["_fetched_at"] = pd.Timestamp.now(tz=TZ).isoformat()
                shot[key] = d
                break
            except Exception as e:  # noqa: BLE001 - báo lỗi và thử lại
                last = repr(e)
                time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError("Không chụp được %s: %s" % (key, last))
        time.sleep(0.4)
    (out / "sample_live.json").write_text(json.dumps(shot, ensure_ascii=False), encoding="utf-8")
    print("Đã ghi", out / "sample_live.json", "(%d trạm)" % len(shot))


def get_json(url: str, tries: int = 5, timeout: int = 90):
    """Gọi một URL và trả JSON, thử lại khi lỗi tạm thời (429, 5xx, mạng)."""
    last = None
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "rain-forecast"}), timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = "HTTP %s %s" % (e.code, e.read().decode("utf-8", "replace")[:160])
            if e.code not in (429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            last = repr(e)
        time.sleep(4 * (attempt + 1))
    raise RuntimeError("Không gọi được %s: %s" % (url, last))


def consistency(out: Path, days: int = 60) -> None:
    """So sánh ngày đã qua của Forecast API (nguồn máy chủ web dùng lúc chạy thật) với ERA5 Archive trên ngày chung."""
    rows = {}
    end_era = (pd.Timestamp.now(tz=TZ).normalize() - pd.Timedelta(days=7)).tz_localize(None)
    for key, name, gid, lat, lon, region, noaa in STATIONS:
        qs = "latitude=%s&longitude=%s&daily=%s&timezone=%s" % (lat, lon, DAILY, urllib.parse.quote(TZ, safe=""))
        live = pd.DataFrame(get_json("https://api.open-meteo.com/v1/forecast?%s&past_days=%d&forecast_days=1" % (qs, days))["daily"]).set_index("time")
        live.index = pd.to_datetime(live.index)
        a = live.index.min()
        era = pd.DataFrame(get_json("https://archive-api.open-meteo.com/v1/archive?%s&start_date=%s&end_date=%s" % (qs, a.strftime("%Y-%m-%d"), end_era.strftime("%Y-%m-%d")))["daily"]).set_index("time")
        era.index = pd.to_datetime(era.index)
        common = live.index.intersection(era.index)
        d = {"days_compared": int(len(common)), "first": str(common.min().date()), "last": str(common.max().date())}
        for col, n in zip(DAILY_COLS, NAMES):
            diff = (live.loc[common, col] - era.loc[common, col]).abs()
            d[n] = {"mean_abs_diff": round(float(diff.mean()), 4), "max_abs_diff": round(float(diff.max()), 4)}
        rows[key] = d
        time.sleep(0.5)
    res = {"generated": pd.Timestamp.now(tz=TZ).isoformat(), "stations": rows}
    (out / "live_consistency.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Đã ghi", out / "live_consistency.json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--only", default="", help="danh sách khóa trạm, cách nhau bằng dấu phẩy (mặc định: tất cả)")
    ap.add_argument("--consistency", action="store_true", help="so sánh Forecast API với ERA5 trên ngày chung rồi thoát")
    ap.add_argument("--snapshot", action="store_true", help="chỉ chụp phản hồi Forecast API vào data/sample_live.json rồi thoát")
    ap.add_argument("--with-nwp", action="store_true", help="tải thêm dự báo trước một ngày của mô hình số trị (chậm, vài phút mỗi trạm)")
    args = ap.parse_args(argv)
    out, fetch = Path(args.out), Fetcher(Path(args.raw))
    out.mkdir(parents=True, exist_ok=True)
    if args.snapshot:
        snapshot(out)
        return 0
    if args.consistency:
        consistency(out)
        return 0
    want = {s for s in args.only.split(",") if s}
    meta = []
    for key, name, gid, lat, lon, region, noaa in STATIONS:
        if want and key not in want:
            continue
        t0 = time.time()
        info = build(fetch, key, name, gid, lat, lon, region, noaa, out, args.with_nwp)
        meta.append(info)
        print("%-10s %-10s ngày %d | số đo trạm %d (%s đến %s) | NWP %d | %.0fs | gọi mới %d, dùng cache %d" % (
            key, noaa, info["days"], info["gauge_days"], info["gauge_first"], info["gauge_last"], info["nwp_days"],
            time.time() - t0, fetch.calls, fetch.cached), flush=True)
        (out / "stations.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Xong. Ghi vào", out.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
