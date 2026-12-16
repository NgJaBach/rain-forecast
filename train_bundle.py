#!/usr/bin/env python3
"""Huấn luyện gói mô hình cho máy chủ web và ghi models/bundle.joblib.

Chạy được trên CPU, trên Linux và Windows (chay.sh và chay.ps1 gọi file này ở lần chạy đầu):

    python train_bundle.py --data data --out models/bundle.joblib

Gói chứa đúng những mô hình mà raincast/evaluate.py đã chọn trên valid (results/chosen.json), học lại theo
cùng quy trình: mô hình học trên train (đến 2020-12-31), bộ hiệu chỉnh học trên valid (2021). Vì thế các số
trong results/ mô tả đúng gói này. Gói không học thêm trên valid hay test.

Gồm cho mỗi khóa "horizon|ngưỡng" (3 horizon x 3 ngưỡng, xem contract.key_of): mô hình đã chọn và bộ hiệu chỉnh;
cho mỗi horizon một mô hình hồi quy logistic dùng riêng để giải thích ("Vì sao?"), vì mô hình gradient boosting
và mạng nơ-ron không có đóng góp cộng tính; cho mỗi trạm và ngưỡng một bảng khí hậu theo ngày trong năm.
Khi chưa có results/chosen.json (chưa chạy evaluate) thì dùng gradient boosting mặc định và hiệu chỉnh Platt cho
mọi khóa và in cảnh báo.

Kết quả: bundle.joblib, bundle_info.json (cấu hình, thời gian, phiên bản) cạnh nó.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402

from raincast.calibration import make_calibrator  # noqa: E402
from raincast.contract import (FEATURES, HORIZONS, THRESHOLDS_MM, TRAIN_END, Bundle, data_dir as default_data_dir,  # noqa: E402
                               key_of, models_dir, results_dir)
from raincast.data import load_daily, load_stations  # noqa: E402
from raincast.evaluate import select_model  # noqa: E402
from raincast.models import make_model  # noqa: E402
from raincast.splits import pooled_dataset  # noqa: E402

MAIN_KEY = key_of(1, 1.0)


def say(msg: str) -> None:
    print(msg, flush=True)


def climatology_table(daily: pd.DataFrame, threshold: float) -> np.ndarray:
    """Bảng 367 phần tử (chỉ số 1 đến 366 là ngày trong năm của NGÀY ĐÍCH) xác suất mưa từ threshold mm,
    học trên số đo trạm đến hết TRAIN_END, làm trơn như mô hình Climatology."""
    g = daily["gauge_mm"].dropna()
    g = g[g.index <= pd.Timestamp(TRAIN_END)]
    if len(g) == 0:
        return np.full(367, np.nan)
    doy = g.index.day_of_year.values.astype(float)
    X = pd.DataFrame(0.0, index=range(len(g)), columns=FEATURES)
    X["doy_s"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_c"] = np.cos(2 * np.pi * doy / 365.25)
    y = (g.values >= float(threshold)).astype(int)
    return make_model("climatology").fit(X, y).daily_rates()


def load_chosen(path: Path):
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        return data, "results/chosen.json"
    say("CẢNH BÁO: chưa có %s (chưa chạy python -m raincast.evaluate). Dùng gradient boosting mặc định và hiệu chỉnh "
        "Platt cho mọi khóa; số trong results/ không mô tả gói này." % path)
    return {key_of(h, t): {"kind": "gbm", "params": {"random_state": 0}, "calibrator": "platt"}
            for h in HORIZONS for t in THRESHOLDS_MM}, "mặc định (gbm, platt)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(default_data_dir()), help="thư mục có stations.json và daily_<khóa>.csv.gz")
    ap.add_argument("--out", default=str(models_dir() / "bundle.joblib"))
    ap.add_argument("--chosen", default=str(results_dir() / "chosen.json"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    t0 = time.time()
    data = Path(args.data)
    stations = load_stations(data)
    chosen, chosen_src = load_chosen(Path(args.chosen))
    say("Huấn luyện gói cho %d trạm; lựa chọn lấy từ %s." % (len(stations), chosen_src))

    models, calibrators, explainers, climatology = {}, {}, {}, {}
    timings = {}
    for h in HORIZONS:
        for thr in THRESHOLDS_MM:
            key = key_of(h, thr)
            spec = chosen.get(key)
            if spec is None:
                raise SystemExit("Thiếu khóa %s trong %s" % (key, args.chosen))
            t = time.time()
            ds = pooled_dataset(stations, "era5", h, thr, data)
            tr, va = ds.masks["train"], ds.masks["valid"]
            X_tr, y_tr = ds.X[tr], ds.y[tr]
            X_va, y_va = ds.X[va], ds.y[va]
            params = dict(spec.get("params") or {})
            model = make_model(spec["kind"], **params).fit(X_tr, y_tr)
            p_va = np.asarray(model.predict_proba(X_va), dtype=float)
            cal = make_calibrator(spec.get("calibrator", "none"))
            if cal is not None:
                cal.fit(p_va, y_va)
                calibrators[key] = cal
            models[key] = model
            if thr == 1.0:
                sel = select_model("lr", X_tr, y_tr, X_va, y_va, ds.dates[va], False, args.seed)
                explainers[key] = sel.model
            timings[key] = round(time.time() - t, 1)
            say("  %-7s %-4s calibrator=%-8s train %d, valid %d (%.1fs)" % (
                key, spec["kind"], spec.get("calibrator", "none"), int(tr.sum()), int(va.sum()), timings[key]))

    for s in stations:
        daily = load_daily(s.key, data)
        for thr in THRESHOLDS_MM:
            climatology["%s|%.1f" % (s.key, thr)] = climatology_table(daily, thr)

    measured = {}
    head = results_dir() / "headline.json"
    if head.is_file():
        measured = json.loads(head.read_text(encoding="utf-8"))

    bundle = Bundle(
        feature_source="era5", stations=stations, models=models, calibrators=calibrators, climatology=climatology,
        primary_kind=str(chosen[MAIN_KEY]["kind"]), measured=measured, explainers=explainers,
        meta={"trained_on": str(data), "chosen_from": chosen_src, "python": platform.python_version(),
              "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out, compress=3)
    info = {"chosen": {k: {"kind": v["kind"], "params": v.get("params"), "calibrator": v.get("calibrator")} for k, v in chosen.items()},
            "chosen_from": chosen_src, "fit_seconds_per_key": timings, "total_seconds": round(time.time() - t0, 1),
            "bundle_mb": round(out.stat().st_size / 1e6, 2), "meta": bundle.meta}
    (out.parent / "bundle_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    say("Đã ghi %s (%.2f MB) trong %.1f giây." % (out, info["bundle_mb"], info["total_seconds"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
