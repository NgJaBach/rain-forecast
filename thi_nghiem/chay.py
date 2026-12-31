#!/usr/bin/env python3
"""Thí nghiệm sau buổi bảo vệ: độ tin cậy của nhãn và tín hiệu không gian. Không sửa mô hình chính của web app.

Giao thức giống raincast.evaluate: học trên 2010 đến 2020, chọn siêu tham số và bộ hiệu chỉnh bằng Brier trên 2021,
đọc test (từ 2022) một lần sau khi chọn xong. Mô hình là HistGradientBoosting với cùng lưới 15 bộ siêu tham số.

Phần A, nhãn:
  A1  so mưa đo tại trạm (nhãn) với mưa của dữ liệu lưới ERA5 cùng ngày: tỷ lệ khớp, kappa; cả ngưỡng 1 mm và
      ngưỡng lưới khớp tần suất (học trên train của từng trạm); tương quan theo độ lệch ngày.
  A2  "nhãn hai nguồn cùng xác nhận": học chỉ trên các ngày hai nguồn khớp, chấm trên toàn bộ test (nhãn trạm).
  A3  sai số theo lượng mưa thật của ngày đích.
Phần B, tín hiệu không gian (thêm cột vào 23 đặc trưng gốc):
  lang_gieng  mưa, độ ẩm, mây, biến đổi áp suất của 3 trạm gần nhất trong ngày D
  vung        tỷ lệ trạm có mưa lưới ngày D trên cả mạng 14 trạm, mưa trung bình các trạm cùng miền
  toan_mang   mưa lưới và biến đổi áp suất ngày D của từng trạm trong 14 trạm (28 cột)
  tai_tram    biến tải thêm tại ô lưới của trạm (data/them_*.csv.gz): áp suất mực biển, điểm sương, số giờ mưa,
              bức xạ, gió giật, hướng gió (hai thành phần), độ cao của điểm trạm (DEM 90 m, hằng số theo trạm)
  dau_gio     mưa và biến đổi áp suất ở các trạm trong bán kính 500 km phía đầu gió (theo hướng gió chủ đạo ngày D), chênh áp suất mực
              biển với 3 trạm gần nhất
Mọi đặc trưng chỉ dùng số liệu đến hết ngày D (dự báo cho D+1).

Cách chạy, trong thư mục gốc của repo:
    python thi_nghiem/chay.py [--n-boot 1000]
Ghi results/thi_nghiem/ket_qua.json, results/thi_nghiem/ket_qua.md và results/thi_nghiem/du_doan_test.csv.gz.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from raincast import metrics  # noqa: E402
from raincast.calibration import make_calibrator  # noqa: E402
from raincast.compat import logistic_regression  # noqa: E402
from raincast.contract import FEATURES, GEO_FEATURES  # noqa: E402
from raincast.data import load_daily, load_stations  # noqa: E402
from raincast.evaluate import (CALIBRATOR_ORDER, _argmin_ordered, _calibrator_scores, _diff_auroc,  # noqa: E402
                               _diff_brier, _paired_ci, param_grid, reference_predict, selection_score,
                               station_climatology)
from raincast.splits import pooled_dataset  # noqa: E402

BASE = FEATURES + GEO_FEATURES
GBM_DEFAULTS = dict(max_iter=250, l2_regularization=2.0, early_stopping=False)
K_NEAR = 3
UPWIND_KM = 500.0
SEED = 0


# ----------------------------------------------------------------------------------------------- đặc trưng mới

def haversine_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(h))


def bearing_deg(a, b):
    """Phương vị từ a tới b, độ tính từ hướng bắc theo chiều kim đồng hồ."""
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    x = math.sin(lo2 - lo1) * math.cos(la2)
    y = math.cos(la1) * math.sin(la2) - math.sin(la1) * math.cos(la2) * math.cos(lo2 - lo1)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def station_tables(stations, data_dir, with_extra):
    """Bảng theo ngày lịch của từng trạm: biến lưới gốc, dp, và (nếu có) biến tải thêm."""
    out = {}
    for s in stations:
        d = load_daily(s.key, data_dir)
        d = d.set_index(pd.to_datetime(d["date"])) if "date" in d.columns else d
        d = d.asfreq("D")
        t = pd.DataFrame(index=d.index)
        for c in ("rain_mm", "rh", "cloud", "p", "t_mean"):
            t[c] = pd.to_numeric(d["e_" + c], errors="coerce")
        t["dp"] = t["p"] - t["p"].shift(1)
        t["gauge_mm"] = pd.to_numeric(d["gauge_mm"], errors="coerce")
        if with_extra:
            x = pd.read_csv(data_dir / ("them_%s.csv.gz" % s.key), parse_dates=["date"]).set_index("date")
            t = t.join(x, how="left")
            t["x_dpm"] = t["x_pmsl"] - t["x_pmsl"].shift(1)
        out[s.key] = t
    return out


def new_features(stations, tables, with_extra, elev):
    """DataFrame chỉ số (khóa trạm, ngày D) với các nhóm cột mới; trả thêm dict nhóm -> danh sách cột."""
    pos = {s.key: (s.lat, s.lon) for s in stations}
    region = {s.key: s.region for s in stations}
    keys = [s.key for s in stations]
    dist = {(a, b): haversine_km(pos[a], pos[b]) for a in keys for b in keys if a != b}
    near = {a: sorted((b for b in keys if b != a), key=lambda b: dist[(a, b)])[:K_NEAR] for a in keys}
    idx = tables[keys[0]].index
    rain_all = pd.DataFrame({k: tables[k]["rain_mm"].reindex(idx) for k in keys})
    frac_rain = (rain_all >= 1.0).sum(axis=1) / rain_all.notna().sum(axis=1)
    groups = {"lang_gieng": ["nb_rain_mean", "nb_rain_max", "nb_rain_l1_mean", "nb_rh_mean", "nb_cloud_mean",
                             "nb_dp_mean"],
              "vung": ["net_frac_rain", "region_rain_mean"]}
    if with_extra:
        groups["tai_tram"] = ["x_pmsl", "x_td", "x_dep", "x_rain_h", "x_rad", "x_gust", "x_wu", "x_wv", "x_elev"]
        groups["dau_gio"] = ["up_rain", "up_dp", "pmsl_grad", "nb_dpm_mean"]
    frames = []
    for k in keys:
        t = tables[k].reindex(idx)
        nb = [tables[b].reindex(idx) for b in near[k]]
        f = pd.DataFrame(index=idx)
        f["nb_rain_mean"] = pd.concat([n["rain_mm"] for n in nb], axis=1).mean(axis=1)
        f["nb_rain_max"] = pd.concat([n["rain_mm"] for n in nb], axis=1).max(axis=1)
        f["nb_rain_l1_mean"] = pd.concat([n["rain_mm"].shift(1) for n in nb], axis=1).mean(axis=1)
        f["nb_rh_mean"] = pd.concat([n["rh"] for n in nb], axis=1).mean(axis=1)
        f["nb_cloud_mean"] = pd.concat([n["cloud"] for n in nb], axis=1).mean(axis=1)
        f["nb_dp_mean"] = pd.concat([n["dp"] for n in nb], axis=1).mean(axis=1)
        f["net_frac_rain"] = frac_rain
        same = [b for b in keys if b != k and region[b] == region[k]]
        f["region_rain_mean"] = rain_all[same].mean(axis=1)
        if with_extra:
            for c in ("x_pmsl", "x_td", "x_rain_h", "x_rad", "x_gust"):
                f[c] = t[c]
            f["x_dep"] = t["t_mean"] - t["x_td"]
            th = np.radians(t["x_wdir"].astype(float))
            f["x_wu"], f["x_wv"] = np.sin(th), np.cos(th)  # hướng gió thổi tới (từ đâu), dạng véc-tơ đơn vị
            f["x_elev"] = float(elev[k])
            # Trạm đầu gió: phương vị từ trạm k tới trạm b gần hướng gió thổi tới trạm k.
            num_r = pd.Series(0.0, index=idx)
            num_p = pd.Series(0.0, index=idx)
            den = pd.Series(0.0, index=idx)
            for b in keys:
                if b == k or dist[(k, b)] > UPWIND_KM:
                    continue
                c = np.cos(np.radians(bearing_deg(pos[k], pos[b])) - th).clip(lower=0.0) ** 2 / dist[(k, b)]
                tb = tables[b].reindex(idx)
                ok = c.notna() & tb["rain_mm"].notna() & tb["x_dpm"].notna()
                num_r += (c * tb["rain_mm"]).where(ok, 0.0)
                num_p += (c * tb["x_dpm"]).where(ok, 0.0)
                den += c.where(ok, 0.0)
            f["up_rain"] = (num_r / den).where(den > 0)
            f["up_dp"] = (num_p / den).where(den > 0)
            f["pmsl_grad"] = t["x_pmsl"] - pd.concat([n["x_pmsl"] for n in nb], axis=1).mean(axis=1)
            f["nb_dpm_mean"] = pd.concat([n["x_dpm"] for n in nb], axis=1).mean(axis=1)
        f["station"] = k
        frames.append(f.reset_index().rename(columns={f.index.name or "index": "date"}))
    allf = pd.concat(frames, ignore_index=True)
    allf["date"] = pd.to_datetime(allf["date"])
    return allf, groups, near


# ----------------------------------------------------------------------------------------------- mô hình

class Chosen:
    def __init__(self, params, model, cal_name, cal, cols, valid_brier):
        self.params, self.model, self.cal_name, self.cal = params, model, cal_name, cal
        self.cols, self.valid_brier = cols, valid_brier

    def predict(self, X):
        p = self.model.predict_proba(X[self.cols].to_numpy(dtype=float))[:, 1]
        if self.cal is not None:
            p = self.cal.predict(p)
        return np.clip(p, 0.0, 1.0)


def fit_select(X, y, dates, tr, va, cols, train_rows=None):
    """Học HistGradientBoosting trên train (hoặc train_rows), chọn bộ siêu tham số và bộ hiệu chỉnh bằng Brier 2021."""
    rows = tr if train_rows is None else train_rows
    Xtr, ytr = X.loc[rows, cols].to_numpy(dtype=float), y[rows]
    Xva, yva, dva = X.loc[va, cols].to_numpy(dtype=float), y[va], dates[va]
    best = None
    for params in param_grid("gbm", False, SEED):
        m = HistGradientBoostingClassifier(**{**GBM_DEFAULTS, **params}).fit(Xtr, ytr)
        p = m.predict_proba(Xva)[:, 1]
        s = selection_score(yva, p, dva)
        if best is None or s < best[0]:
            best = (s, params, m, p)
    _, params, m, p_va = best
    scores = _calibrator_scores(p_va, yva, dva)
    name = _argmin_ordered(scores, CALIBRATOR_ORDER)
    cal = make_calibrator(name)
    if cal is not None:
        cal.fit(p_va, yva)
    return Chosen(params, m, name, cal, cols, scores[name])


def prf(y, p, thr):
    yhat = p >= thr
    tp = int((yhat & (y == 1)).sum())
    fp = int((yhat & (y == 0)).sum())
    fn = int((~yhat & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
    return prec, rec, f1


def best_f1_threshold(y, p):
    grid = np.round(np.arange(0.05, 0.951, 0.05), 2)
    return float(max(grid, key=lambda t: prf(y, p, t)[2]))


def score_block(y, p, ref, dates, thr_valid, n_boot):
    res = metrics.summarize(y, p, p_ref=ref, dates=dates, n_boot=n_boot, block_days=14, seed=SEED)
    pr, rc, f1 = prf(y, p, 0.5)
    pr2, rc2, f12 = prf(y, p, thr_valid)
    acc2 = float(((p >= thr_valid) == (y == 1)).mean())
    res.update({"precision_0.5": pr, "recall_0.5": rc, "f1_0.5": f1, "thr_f1_valid": thr_valid,
                "precision_thr": pr2, "recall_thr": rc2, "f1_thr": f12, "accuracy_thr": acc2})
    return res


def r(v, nd=4):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None
    return round(float(v), nd)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return r(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


# ----------------------------------------------------------------------------------------------- phần A

def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def label_agreement(stations, tables):
    """A1: so mưa trạm với mưa lưới cùng ngày. Ngưỡng lưới khớp tần suất học trên 2010 đến 2020 của từng trạm."""
    rows, thr_match = [], {}
    pooled = {"g": [], "e1": [], "em": []}
    lag = {k: ([], []) for k in (-1, 0, 1)}
    for s in stations:
        t = tables[s.key]
        ok = t["gauge_mm"].notna() & t["rain_mm"].notna()
        g = t.loc[ok, "gauge_mm"] >= 1.0
        e = t.loc[ok, "rain_mm"]
        train = ok & (t.index <= "2020-12-31")
        freq = (t.loc[train, "gauge_mm"] >= 1.0).mean()
        thr = float(np.quantile(t.loc[train, "rain_mm"], 1.0 - freq)) if train.any() else 1.0
        thr_match[s.key] = thr
        e1, em = e >= 1.0, e >= thr
        rows.append({"station": s.key, "name": s.name, "n_days": int(ok.sum()), "gauge_rain": float(g.mean()),
                     "grid_rain_1mm": float(e1.mean()), "agree_1mm": float((g == e1).mean()),
                     "kappa_1mm": kappa(g, e1), "grid_thr_match": thr, "grid_rain_match": float(em.mean()),
                     "agree_match": float((g == em).mean()), "kappa_match": kappa(g, em)})
        pooled["g"].append(g.values)
        pooled["e1"].append(e1.values)
        pooled["em"].append(em.values)
        gb = (t["gauge_mm"] >= 1.0).where(t["gauge_mm"].notna())
        eb = (t["rain_mm"] >= thr).astype(float).where(t["rain_mm"].notna())
        for k in lag:
            gg = gb.shift(-k)
            okk = gg.notna() & eb.notna()
            lag[k][0].append(eb[okk].values)
            lag[k][1].append(gg[okk].astype(float).values)
    g, e1, em = (np.concatenate(pooled[c]) for c in ("g", "e1", "em"))
    tot = {"n_days": int(len(g)), "gauge_rain": float(g.mean()), "grid_rain_1mm": float(e1.mean()),
           "agree_1mm": float((g == e1).mean()), "kappa_1mm": kappa(g, e1), "grid_rain_match": float(em.mean()),
           "agree_match": float((g == em).mean()), "kappa_match": kappa(g, em),
           "both_rain": float((g & em).mean()), "both_dry": float((~g & ~em).mean()),
           "gauge_only": float((g & ~em).mean()), "grid_only": float((~g & em).mean())}
    lags = {}
    for k, (a, b) in lag.items():
        a, b = np.concatenate(a), np.concatenate(b)
        lags[str(k)] = {"corr": float(np.corrcoef(a, b)[0, 1]), "agree": float((a == b).mean()), "n": int(len(a))}
    return {"per_station": rows, "pooled": tot, "lag": lags}, thr_match


def label_confidence(ds, tables, thr_match):
    """Cờ "hai nguồn cùng xác nhận" cho nhãn ngày đích D+1 của từng dòng."""
    conf = np.zeros(len(ds.y), dtype=bool)
    gauge_t = np.full(len(ds.y), np.nan)
    st = np.asarray(ds.station)
    target = pd.DatetimeIndex(ds.dates) + pd.Timedelta(days=1)
    for k in pd.unique(st):
        rows = np.flatnonzero(st == k)
        t = tables[k]
        e = t["rain_mm"].reindex(target[rows]).to_numpy()
        g = t["gauge_mm"].reindex(target[rows]).to_numpy()
        gauge_t[rows] = g
        conf[rows] = (e >= thr_match[k]) == (g >= 1.0)
    return conf, gauge_t


def by_amount(y, p, gauge_t):
    bins = [(0.0, 0.0, "0 mm"), (0.1, 0.9, "0.1 đến 0.9 mm"), (1.0, 2.9, "1 đến 2.9 mm"),
            (3.0, 9.9, "3 đến 9.9 mm"), (10.0, 49.9, "10 đến 49.9 mm"), (50.0, 1e9, "từ 50 mm")]
    out = []
    g = np.round(gauge_t, 1)
    for lo, hi, name in bins:
        m = (g >= lo) & (g <= hi)
        if m.any():
            out.append({"bin": name, "n": int(m.sum()), "share": float(m.mean()), "mean_p": float(p[m].mean()),
                        "pred_rain_0.5": float((p[m] >= 0.5).mean())})
    return out


# ----------------------------------------------------------------------------------------------- chạy

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "results" / "thi_nghiem"))
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    t0 = time.time()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stations = load_stations(data)
    with_extra = all((data / ("them_%s.csv.gz" % s.key)).exists() for s in stations) and (data / "do_cao.json").exists()
    elev = json.loads((data / "do_cao.json").read_text(encoding="utf-8")) if with_extra else {}
    tables = station_tables(stations, data, with_extra)

    ds = pooled_dataset(stations, "era5", 1, 1.0, data)
    X0 = ds.X.copy()
    y = np.asarray(ds.y, dtype=int)
    dates = pd.DatetimeIndex(ds.dates)
    st = np.asarray(ds.station)
    tr, va, te = ds.masks["train"], ds.masks["valid"], ds.masks["test"]

    nf, groups, near = new_features(stations, tables, with_extra, elev)
    key = pd.DataFrame({"station": st, "date": dates})
    extra = key.merge(nf, on=["station", "date"], how="left")
    assert len(extra) == len(X0) and (extra["station"].values == st).all()
    X = pd.concat([X0.reset_index(drop=True), extra.drop(columns=["station", "date"])], axis=1)
    # Toàn mạng: mưa lưới và biến đổi áp suất ngày D của cả 14 trạm, mỗi trạm hai cột (giống nhau cho mọi dòng cùng ngày).
    idx = tables[stations[0].key].index
    net = pd.DataFrame({"date": idx})
    for s in stations:
        net["r_" + s.key] = tables[s.key]["rain_mm"].reindex(idx).to_numpy()
        net["dp_" + s.key] = tables[s.key]["dp"].reindex(idx).to_numpy()
    groups["toan_mang"] = [c for c in net.columns if c != "date"]
    X = pd.concat([X, key.merge(net, on="date", how="left").drop(columns=["station", "date"])], axis=1)

    clims, pooled_clim, _ = station_climatology(X0, y, st, tr)
    ref_te = reference_predict(clims, pooled_clim, X0[te], st[te])

    # Phần A1
    agree, thr_match = label_agreement(stations, tables)
    conf, gauge_t = label_confidence(ds, tables, thr_match)

    # Phần B: các bộ đặc trưng
    spatial = groups["lang_gieng"] + groups["vung"]
    sets = [("goc", "23 đặc trưng gốc", BASE),
            ("lang_gieng_vung", "gốc + láng giềng + toàn vùng", BASE + spatial),
            ("mang_luoi", "gốc + láng giềng + toàn vùng + toàn mạng", BASE + spatial + groups["toan_mang"])]
    if with_extra:
        sets.append(("tai_tram", "gốc + biến tải thêm tại trạm", BASE + groups["tai_tram"]))
        sets.append(("day_du", "gốc + mọi nhóm mới", BASE + sum(groups.values(), [])))
    exps, preds = {}, {}
    for name, label, cols in sets:
        sel = fit_select(X, y, dates, tr, va, cols)
        p_va = sel.predict(X[va])
        thr = best_f1_threshold(y[va], p_va)
        p_te = sel.predict(X[te])
        preds[name] = p_te
        res = score_block(y[te], p_te, ref_te, dates[te], thr, a.n_boot)
        res.update({"label": label, "n_features": len(cols), "params": sel.params, "calibrator": sel.cal_name,
                    "valid_brier": sel.valid_brier})
        if name != "goc":
            ci, _ = _paired_ci(_diff_auroc, y[te], p_te, dates[te], a.n_boot, SEED, s=preds["goc"])
            res["d_auroc"] = metrics.auroc(y[te], p_te) - metrics.auroc(y[te], preds["goc"])
            res["d_auroc_ci"] = ci
            ci, _ = _paired_ci(_diff_brier, y[te], p_te, dates[te], a.n_boot, SEED, q=preds["goc"])
            res["d_brier"] = metrics.brier(y[te], p_te) - metrics.brier(y[te], preds["goc"])
            res["d_brier_ci"] = ci
        exps[name] = res
        exps[name]["_sel"] = sel
        print("%-16s AUROC %.4f  Brier %.4f  (%.0f s)" % (name, res["auroc"], res["brier"], time.time() - t0),
              flush=True)
    best = min((k for k in exps if k != "goc"), key=lambda k: exps[k]["valid_brier"])

    # Từng trạm và từng miền: gốc so với bộ tốt nhất
    region = {s.key: s.region for s in stations}
    per_station = []
    for s in stations:
        m = st[te] == s.key
        per_station.append({"station": s.key, "name": s.name, "region": s.region, "n": int(m.sum()),
                            "auroc_goc": metrics.auroc(y[te][m], preds["goc"][m]),
                            "auroc_moi": metrics.auroc(y[te][m], preds[best][m]),
                            "acc_goc": float(((preds["goc"][m] >= 0.5) == (y[te][m] == 1)).mean()),
                            "acc_moi": float(((preds[best][m] >= 0.5) == (y[te][m] == 1)).mean())})
    per_region = []
    for rg in ("Bắc", "Trung", "Nam"):
        m = np.array([region[k] == rg for k in st[te]])
        per_region.append({"region": rg, "n": int(m.sum()), "auroc_goc": metrics.auroc(y[te][m], preds["goc"][m]),
                           "auroc_moi": metrics.auroc(y[te][m], preds[best][m])})

    # Tầm quan trọng hoán vị trên valid 2021 (không đọc test), Brier tăng thêm
    sel = exps[best]["_sel"]
    Xva = X.loc[va, sel.cols]

    rng = np.random.default_rng(SEED)
    base_b = metrics.brier(y[va], sel.predict(Xva))
    gains = []
    for c in sel.cols:
        inc = []
        for _ in range(5):
            Z = Xva.copy()
            Z[c] = rng.permutation(Z[c].to_numpy())
            inc.append(metrics.brier(y[va], sel.predict(Z)) - base_b)
        gains.append(float(np.mean(inc)))
    imp = sorted(zip(sel.cols, gains), key=lambda t: -t[1])[:12]

    # Phần A2: học chỉ trên ngày có nhãn hai nguồn cùng xác nhận
    a2 = {}
    for name in ("goc", best):
        cols = exps[name]["_sel"].cols
        s2 = fit_select(X, y, dates, tr, va, cols, train_rows=tr & conf)
        p2 = s2.predict(X[te])
        cte = conf[te]
        a2[name] = {
            "train_rows_all": int(tr.sum()), "train_rows_conf": int((tr & conf).sum()),
            "test_conf_share": float(cte.mean()),
            "full_test_auroc_trainall": metrics.auroc(y[te], preds[name]),
            "full_test_auroc_trainconf": metrics.auroc(y[te], p2),
            "full_test_brier_trainall": metrics.brier(y[te], preds[name]),
            "full_test_brier_trainconf": metrics.brier(y[te], p2),
            "conf_test_auroc": metrics.auroc(y[te][cte], preds[name][cte]),
            "conf_test_acc": float(((preds[name][cte] >= 0.5) == (y[te][cte] == 1)).mean()),
            "unconf_test_auroc": metrics.auroc(y[te][~cte], preds[name][~cte]),
            "unconf_test_acc": float(((preds[name][~cte] >= 0.5) == (y[te][~cte] == 1)).mean()),
        }

    # Kiểm tra thêm 1: cùng bộ feature với Logistic Regression (điền trung vị, chuẩn hóa, C chọn theo Brier 2021),
    # để xem mức tăng có phụ thuộc riêng vào Gradient Boosting không.
    lr_check = {}
    for name in ("goc", best):
        cols = exps[name]["_sel"].cols
        A_tr, A_va, A_te = (X.loc[m, cols].to_numpy(dtype=float) for m in (tr, va, te))
        bestlr = None
        for c in param_grid("lr", False, SEED):
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              logistic_regression(c["C"], max_iter=3000)).fit(A_tr, y[tr])
            sc = selection_score(y[va], m.predict_proba(A_va)[:, 1], dates[va])
            if bestlr is None or sc < bestlr[0]:
                bestlr = (sc, c["C"], m)
        p_lr = bestlr[2].predict_proba(A_te)[:, 1]
        lr_check[name] = {"C": bestlr[1], "auroc": metrics.auroc(y[te], p_lr), "brier": metrics.brier(y[te], p_lr)}

    # Kiểm tra thêm 2: từng năm của test set
    by_year = []
    yrs = dates[te].year
    for yr in sorted(set(yrs)):
        m = yrs == yr
        by_year.append({"year": int(yr), "n": int(m.sum()), "auroc_goc": metrics.auroc(y[te][m], preds["goc"][m]),
                        "auroc_moi": metrics.auroc(y[te][m], preds[best][m])})

    # Phần A3: theo lượng mưa thật của ngày đích
    a3 = {name: by_amount(y[te], preds[name], gauge_t[te]) for name in ("goc", best)}

    for k in exps:
        exps[k].pop("_sel")
    result = {
        "note": "results/thi_nghiem do thi_nghiem/chay.py sinh; test từ 2022-01-01, nhãn là mưa đo tại trạm",
        "n_train": int(tr.sum()), "n_valid": int(va.sum()), "n_test": int(te.sum()),
        "with_extra": with_extra, "groups": groups, "near": near, "best": best,
        "label_agreement": agree, "experiments": exps, "per_station": per_station, "per_region": per_region,
        "importance_valid": [{"feature": f, "brier_increase": v} for f, v in imp],
        "confident_labels": a2, "by_amount": a3, "lr_check": lr_check, "by_year": by_year,
        "seconds": time.time() - t0,
    }
    (out / "ket_qua.json").write_text(json.dumps(clean(result), ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame({"date_d": dates[te].strftime("%Y-%m-%d"), "station": st[te], "y": y[te],
                  "gauge_mm_d1": gauge_t[te], "conf": conf[te].astype(int),
                  **{"p_" + k: np.round(v, 4) for k, v in preds.items()}}).to_csv(out / "du_doan_test.csv.gz",
                                                                                  index=False, compression="gzip")
    print("xong sau %.0f s, bộ tốt nhất theo Brier 2021: %s" % (time.time() - t0, best))


if __name__ == "__main__":
    main()
