#!/usr/bin/env python3
"""Phép thử sơ bộ ban đầu: ERA5 so với số đo trạm, và vài mô hình đơn giản.

Chỉ dùng pandas, numpy, scikit-learn; chạy trên CPU, không cần mạng (đọc data/). Cách chạy:

    python pilot_so_bo.py [--data data]

Đây là bản đo nhanh một lần, siêu tham số mặc định chưa chỉnh, không có khoảng tin cậy. Số đo chính thức do
raincast/evaluate.py tạo (có chọn siêu tham số trên valid, bootstrap theo khối, bỏ một trạm).
Chia thời gian: train đến 2020-12-31, valid 2021 (chưa dùng ở đây), test từ 2022-01-01. Nhãn là mưa đo tại trạm
ở ngày D+1 từ 1 mm trở lên; đặc trưng chỉ dùng số liệu ERA5 đến hết ngày D.
"""
import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CORE = ["t_mean", "rh", "p", "cloud", "w_mean", "w_max", "rain_mm"]
LAG = ["rain_mm", "rh", "p", "t_mean", "cloud"]


def features(d):
    d = d.asfreq("D")
    f = pd.DataFrame({c: d["e_" + c] for c in CORE})
    for k in (1, 2):
        for b in LAG:
            f["%s_l%d" % (b, k)] = f[b].shift(k)
    f["dp"] = f["p"] - f["p_l1"]
    f["rain_3d"] = f["rain_mm"] + f["rain_mm_l1"] + f["rain_mm_l2"]
    f["doy_s"] = np.sin(2 * np.pi * d.index.day_of_year / 365.25)
    f["doy_c"] = np.cos(2 * np.pi * d.index.day_of_year / 365.25)
    return f


def ece(y, p, bins=10):
    i = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(y[i == k].mean() - p[i == k].mean()) * (i == k).mean() for k in range(bins) if (i == k).any())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "data"))
    args = ap.parse_args()
    data = Path(args.data)
    meta = json.load(open(data / "stations.json", encoding="utf-8"))

    print("== 1. ERA5 so với số đo trạm, từng trạm (ngày có số đo) ==")
    tot = dict(n=0, g=0, e=0, a=0)
    for m in meta:
        d = pd.read_csv(data / ("daily_%s.csv.gz" % m["key"]), index_col=0, parse_dates=True)
        j = d[["gauge_mm", "e_rain_mm"]].dropna()
        g, e = j["gauge_mm"] >= 1, j["e_rain_mm"] >= 1
        tot["n"] += len(j); tot["g"] += int(g.sum()); tot["e"] += int(e.sum()); tot["a"] += int((g == e).sum())
        print("%-10s n=%5d  ngày mưa: trạm %.1f%%, ERA5 %.1f%%, khớp nhãn %.1f%%, Spearman %.3f" % (
            m["key"], len(j), 100 * g.mean(), 100 * e.mean(), 100 * (g == e).mean(), j.corr(method="spearman").iloc[0, 1]))
    print("Cả 14 trạm: n=%d, trạm %.1f%%, ERA5 %.1f%%, khớp %.1f%%" % (tot["n"], 100 * tot["g"] / tot["n"], 100 * tot["e"] / tot["n"], 100 * tot["a"] / tot["n"]))

    frames = []
    for m in meta:
        d = pd.read_csv(data / ("daily_%s.csv.gz" % m["key"]), index_col=0, parse_dates=True).asfreq("D")
        f = features(d)
        y = d["gauge_mm"].shift(-1)
        f["y"] = (y >= 1.0).astype(float).where(y.notna())
        f["nwp"] = d["nwp_d1_mm"].shift(-1)  # dự báo phát hành trước một ngày cho chính ngày D+1
        f["lat"], f["lon"], f["st"] = m["lat"], m["lon"], m["key"]
        frames.append(f.dropna(subset=[c for c in f.columns if c != "nwp"]))
    X = pd.concat(frames).sort_index()
    feat = [c for c in X.columns if c not in ("y", "nwp", "st")]
    tr, te = X.index <= "2020-12-31", X.index >= "2022-01-01"
    print("\n== 2. Mô hình gộp 14 trạm, nhãn mưa >= 1 mm ngày D+1: train %d dòng, test %d dòng, tỷ lệ mưa train %.3f test %.3f ==" % (
        tr.sum(), te.sum(), X.loc[tr, "y"].mean(), X.loc[te, "y"].mean()))
    yt = X.loc[te, "y"].values.astype(int)
    doy = X.index.day_of_year
    clim = (X[tr].assign(doy=doy[tr]).groupby(["st", "doy"])["y"].mean().unstack("st").reindex(range(1, 367)).interpolate(limit_direction="both")
            .rolling(21, center=True, min_periods=1).mean())
    pc = np.array([clim.at[d_, s_] for d_, s_ in zip(doy[te], X.loc[te, "st"])])
    res = {}

    def rep(name, p):
        res[name] = p
        print("%-34s AUROC=%.3f Brier=%.4f ECE=%.3f Brier skill vs khí hậu=%.3f" % (name, roc_auc_score(yt, p), brier_score_loss(yt, p), ece(yt, p), 1 - brier_score_loss(yt, p) / brier_score_loss(yt, pc)))
    rep("khí hậu (từng trạm, ngày)", pc)
    p_rain = (X.loc[te, "rain_mm"] >= 1).astype(float).values
    r1 = X.loc[tr & (X["rain_mm"] >= 1).values, "y"].mean(); r0 = X.loc[tr & (X["rain_mm"] < 1).values, "y"].mean()
    rep("persistence (ERA5 mưa hôm nay)", np.where(p_rain == 1, r1, r0))
    lr_kw = {"alpha": 1 / 0.3} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C": 0.3}   # scikit-learn 1.10 đổi C thành alpha
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, **lr_kw)).fit(X.loc[tr, feat], X.loc[tr, "y"])
    rep("hồi quy logistic", lr.predict_proba(X.loc[te, feat])[:, 1])
    gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250, l2_regularization=2.0, random_state=0).fit(X.loc[tr, feat], X.loc[tr, "y"])
    rep("gradient boosting", gb.predict_proba(X.loc[te, feat])[:, 1])

    print("\n== 3. Mốc so với dự báo số trị trước một ngày (chỉ ngày có nwp_d1_mm, 2024-03 đến 2024-12) ==")
    T = X[te].copy(); T["p_lr"] = res["hồi quy logistic"]; T = T.dropna(subset=["nwp"])
    if len(T) > 50:
        print("n=%d dòng (%d trạm); tỷ lệ mưa %.3f" % (len(T), T["st"].nunique(), T["y"].mean()))
        print("AUROC của lượng mưa dự báo số trị dùng làm điểm: %.3f | AUROC hồi quy logistic: %.3f" % (roc_auc_score(T["y"], T["nwp"]), roc_auc_score(T["y"], T["p_lr"])))
        print("độ chính xác khi gọi mưa nếu dự báo số trị >= 1 mm: %.3f | hồi quy logistic ở ngưỡng 0.5: %.3f" % (((T["nwp"] >= 1).astype(int) == T["y"]).mean(), ((T["p_lr"] >= 0.5).astype(int) == T["y"]).mean()))
    else:
        print("không đủ dòng có dự báo số trị")


if __name__ == "__main__":
    main()
