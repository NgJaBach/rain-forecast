"""Đo độ trễ dự đoán trong tiến trình (không qua HTTP) của máy chủ dự báo mưa, chạy được trên Windows và Linux.

Mỗi lần đo là một lời gọi Predictor.predict_history(trạm, ngày) của raincast/server.py: dựng đặc trưng, chạy
mọi mô hình (3 horizon x 3 ngưỡng) với bộ hiệu chỉnh, khí hậu và giải thích. Số liệu ngày được nạp trước khi đo.
In một đối tượng JSON (p50, p95, p99 theo mili giây, kích thước gói, bộ nhớ đỉnh, phiên bản) và một dòng tóm tắt.

Chạy: python -m raincast.bench_latency --bundle models/bundle.joblib [--n 300]
      python -m raincast.bench_latency --stub   (gói nhỏ dựng từ dữ liệu giả, không cần dữ liệu thật)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from . import contract
from .contract import HORIZONS, THRESHOLDS_MM, Bundle, key_of

STUB_STATIONS = [("stub-a", "Trạm thử A", 21.0, 105.8, "Bắc"), ("stub-b", "Trạm thử B", 16.0, 108.2, "Trung")]


def _stub_daily(n_days: int, seed: int) -> pd.DataFrame:
    """Dữ liệu ngày giả cùng định dạng data/daily_<khóa>.csv.gz (giống tinh thần tests/conftest.py, nhỏ hơn)."""
    rng = np.random.RandomState(seed)
    idx = pd.date_range("2016-01-01", periods=n_days, freq="D", name="date")
    season = np.sin(2 * np.pi * (idx.day_of_year.values - 120) / 365.25)
    z = np.zeros(n_days)
    for i in range(1, n_days):
        z[i] = 0.7 * z[i - 1] + rng.randn()
    rh = np.clip(75 + 8 * season + 6 * z + rng.randn(n_days) * 3, 20, 100)
    cloud = np.clip(55 + 15 * season + 12 * z + rng.randn(n_days) * 8, 0, 100)
    p = 1010 - 4 * season - 2.5 * z + rng.randn(n_days) * 1.5
    t = 24 + 5 * season + rng.randn(n_days)
    w = np.abs(8 + rng.randn(n_days) * 2)
    wet = rng.rand(n_days) < 1 / (1 + np.exp(-(-0.9 + 0.9 * z + 0.3 * season)))
    gauge = np.where(wet, rng.exponential(8.0, n_days) + 1.0, 0.0)
    gauge[rng.rand(n_days) < 0.2] = np.nan
    d = pd.DataFrame(index=idx)
    for k, v in {"t_mean": t, "t_max": t + 4, "t_min": t - 4, "rh": rh, "p": p, "cloud": cloud, "w_mean": w,
                 "w_max": w + 5, "rain_mm": np.where(wet, rng.exponential(4.0, n_days), 0.0)}.items():
        d["e_" + k] = v
    d["nwp_d1_mm"] = np.nan
    d["gauge_mm"] = gauge
    return d


def build_stub(folder: Path) -> Bundle:
    """Ghi dữ liệu giả vào folder và huấn luyện một gói nhỏ (hồi quy logistic, Platt, khí hậu từng trạm)."""
    from .calibration import PlattCalibrator
    from .data import load_stations
    from .models import make_model
    from .splits import pooled_dataset

    folder.mkdir(parents=True, exist_ok=True)
    meta = []
    for i, (key, name, lat, lon, region) in enumerate(STUB_STATIONS):
        d = _stub_daily(365 * 7, seed=i + 1)
        with gzip.open(folder / ("daily_%s.csv.gz" % key), "wt", encoding="utf-8") as f:
            d.to_csv(f, float_format="%.3f")
        meta.append({"key": key, "name": name, "region": region, "lat": lat, "lon": lon, "ghcn": "STUB%d" % i,
                     "noaa_name": name.upper()})
    (folder / "stations.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    stations = load_stations(folder)
    models, cals, clim = {}, {}, {}
    for h in HORIZONS:
        for thr in THRESHOLDS_MM:
            ds = pooled_dataset(stations, "era5", h, thr, folder)
            tr, va = ds.masks["train"], ds.masks["valid"]
            k = key_of(h, thr)
            models[k] = make_model("lr").fit(ds.X[tr], ds.y[tr])
            cals[k] = PlattCalibrator().fit(models[k].predict_proba(ds.X[va]), ds.y[va])
            if h == 1:
                for st in stations:
                    sel = tr & (ds.station == st.key)
                    clim["%s|%.1f" % (st.key, thr)] = make_model("climatology").fit(ds.X[sel], ds.y[sel]).daily_rates()
    return Bundle(feature_source="era5", stations=stations, models=models, calibrators=cals, climatology=clim,
                  meta={"stub": "true"})


def peak_memory() -> Tuple[Optional[float], str]:
    """Bộ nhớ đỉnh của tiến trình (MB) và cách đo; (None, "không đo được") nếu không có cách nào."""
    try:
        import psutil  # type: ignore
        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None)
        if peak:
            return round(peak / 2 ** 20, 1), "psutil peak_wset (Windows)"
        return round(mi.rss / 2 ** 20, 1), "psutil rss hiện tại (không phải đỉnh)"
    except ImportError:
        pass
    if os.name != "nt":
        try:
            import resource  # chỉ có trên hệ Unix
            r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            mb = r / 2 ** 20 if sys.platform == "darwin" else r / 1024.0
            return round(mb, 1), "resource ru_maxrss"
        except (ImportError, OSError, AttributeError):
            pass
    return None, "không đo được"


def versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
           "processor": platform.processor() or None}
    for mod in ("numpy", "pandas", "sklearn", "scipy", "joblib"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def candidate_pairs(predictor, rng: np.random.RandomState, n: int) -> List[Tuple[str, pd.Timestamp]]:
    """n cặp (trạm, ngày) ngẫu nhiên có trong số liệu lưu sẵn, bỏ 3 ngày đầu để đủ đặc trưng trễ."""
    pool = []
    for key in predictor.stations:
        d = predictor.history_daily(key)
        if d is not None and len(d) > 3:
            pool.append((key, d.index[3:]))
    if not pool:
        raise SystemExit("Không có số liệu ngày nào để đo (kiểm tra --data).")
    out = []
    for _ in range(n):
        key, idx = pool[rng.randint(len(pool))]
        out.append((key, idx[rng.randint(len(idx))]))
    return out


def run(bundle, data_dir, n: int = 300, seed: int = 0, warmup: int = 5) -> dict:
    """Đo n lời gọi Predictor.predict_history; trả các phân vị theo mili giây."""
    from .server import Predictor
    pr = Predictor(bundle, data_dir=data_dir)
    rng = np.random.RandomState(seed)
    pairs = candidate_pairs(pr, rng, n + warmup)
    times = []
    for i, (key, day) in enumerate(pairs):
        t0 = time.perf_counter()
        pr.predict_history(key, day)
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= warmup:
            times.append(dt)
    a = np.asarray(times)
    return {"n": int(len(a)), "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3), "p99_ms": round(float(np.percentile(a, 99)), 3),
            "mean_ms": round(float(a.mean()), 3), "max_ms": round(float(a.max()), 3)}


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(prog="python -m raincast.bench_latency", description="Đo độ trễ dự đoán trong tiến trình.")
    ap.add_argument("--bundle", default=str(contract.models_dir() / "bundle.joblib"))
    ap.add_argument("--data", default=None, help="thư mục data/ (mặc định theo contract.py)")
    ap.add_argument("--stub", action="store_true", help="dựng gói nhỏ từ dữ liệu giả thay vì nạp --bundle")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.n < 1:
        print("Lỗi: --n phải là số nguyên dương.")
        return 2
    import joblib
    with tempfile.TemporaryDirectory(prefix="raincast_bench_") as tmp:
        tmp = Path(tmp)
        if args.stub:
            data_dir = tmp / "data"
            bundle = build_stub(data_dir)
            bpath = tmp / "stub_bundle.joblib"
            joblib.dump(bundle, bpath)
            label = "gói nhỏ dựng từ dữ liệu giả (--stub)"
        else:
            bpath = Path(args.bundle)
            if not bpath.is_file():
                print("Lỗi: không tìm thấy gói mô hình %s (dùng --stub để đo với gói nhỏ)." % bpath)
                return 2
            bundle = joblib.load(bpath)
            data_dir = Path(args.data) if args.data else contract.data_dir()
            label = str(bpath)
        size = bpath.stat().st_size
        res = run(bundle, data_dir, n=args.n, seed=args.seed)
    mem, how = peak_memory()
    out = {"bundle": label, "bundle_bytes": int(size), "calls": "Predictor.predict_history (3 horizon x 3 ngưỡng)",
           **res, "peak_memory_mb": mem, "memory_method": how, "versions": versions()}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("Tóm tắt: %d lần dự báo, p50 %.2f ms, p95 %.2f ms, p99 %.2f ms; gói %.1f KB; bộ nhớ %s."
          % (res["n"], res["p50_ms"], res["p95_ms"], res["p99_ms"], size / 1024.0,
             ("%.1f MB (%s)" % (mem, how)) if mem is not None else how))
    return 0


if __name__ == "__main__":
    sys.exit(main())
