#!/usr/bin/env python3
"""Kiểm chứng các feature lân cận: mức tăng đến từ thời tiết thật hay chỉ từ việc có thêm cột?

Chỉ dùng số liệu đến hết 2021, KHÔNG đọc test set (từ 2022). Giao thức chốt trước khi chạy:

  Cách chấm     năm lần gối nhau: học trên 2010 đến Y-1, dự báo cả năm Y, với Y từ 2017 đến 2021 (từ 2017 nguồn của
                dữ liệu lưới không đổi). Ghép dự báo của năm năm rồi tính AUROC và Brier, so với bộ 23 feature trên
                đúng những ngày đó. Khoảng tin cậy 95% bằng paired bootstrap theo khối 14 ngày.
  Mô hình       Gradient Boosting, siêu tham số cố định cho mọi bộ feature (độ sâu 6, learning rate 0.06, 250 cây),
                là bộ đã chọn cho 23 feature, nên không bộ nào được chỉnh riêng.
  1. Đối chứng  giữ nguyên số cột, nhưng số liệu của các cột thêm lấy từ cùng ngày cùng tháng của một năm khác. Phân bố,
                mùa và quan hệ giữa các cột vẫn giữ, chỉ thời tiết của đúng ngày đó bị mất. Lặp với 10 hoán vị năm.
  2. Khoảng cách  6 cột từ 3 trạm gần nhất so với 6 cột từ 3 trạm xa nhất.
  3. Số trạm K  bộ 31 feature với K = 1, 2, 3, 5, 8 trạm gần nhất.
  4. Bán kính   feature trạm đầu gió (up_rain, up_dp) với bán kính 300, 500, 800 km, thêm vào bộ 31 feature.

Mọi mô hình học trên CPU. Cách chạy, trong thư mục gốc của repo:
    .venv/bin/python thi_nghiem/kiem_chung.py
Ghi results/thi_nghiem/kiem_chung.json và kiem_chung.md.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "thi_nghiem")]
import chay  # noqa: E402
from raincast import metrics  # noqa: E402
from raincast.data import load_stations  # noqa: E402
from raincast.evaluate import _diff_auroc, _diff_brier, _paired_ci  # noqa: E402
from raincast.splits import pooled_dataset  # noqa: E402

YEARS = [2017, 2018, 2019, 2020, 2021]
PARAMS = dict(chay.GBM_DEFAULTS, max_depth=6, learning_rate=0.06, random_state=0)
KS, RADII, N_PLACEBO, N_BOOT, WORKERS = [1, 2, 3, 5, 8], [300, 500, 800], 10, 1000, 6
G = {}


def neighbour_cols(stations, tables, near):
    """Sáu cột láng giềng của chay.new_features, với danh sách trạm tùy chọn."""
    frames = []
    idx = tables[stations[0].key].index
    for s in stations:
        nb = [tables[b].reindex(idx) for b in near[s.key]]
        pick = lambda c, lag=0: pd.concat([n[c].shift(lag) for n in nb], axis=1)  # noqa: E731
        frames.append(pd.DataFrame({"station": s.key, "date": idx, "nb_rain_mean": pick("rain_mm").mean(axis=1).values,
                                    "nb_rain_max": pick("rain_mm").max(axis=1).values,
                                    "nb_rain_l1_mean": pick("rain_mm", 1).mean(axis=1).values,
                                    "nb_rh_mean": pick("rh").mean(axis=1).values,
                                    "nb_cloud_mean": pick("cloud").mean(axis=1).values,
                                    "nb_dp_mean": pick("dp").mean(axis=1).values}))
    return pd.concat(frames, ignore_index=True)


def derangement(rng, years):
    while True:
        p = rng.permutation(years)
        if (p != years).all():
            return dict(zip(years, p))


def oof(job):
    """Dự báo của một bộ feature cho năm năm 2017 đến 2021, mỗi năm học trên các năm trước."""
    name, X = job
    y, yr = G["y"], G["year"]
    p = np.full(len(y), np.nan)
    for Y in YEARS:
        tr, ev = yr < Y, yr == Y
        p[ev] = HistGradientBoostingClassifier(**PARAMS).fit(X[tr], y[tr]).predict_proba(X[ev])[:, 1]
    return name, p


def ci_job(job):
    """Khoảng tin cậy ghép cặp của hiệu AUROC và hiệu Brier giữa hai dự báo trên cùng những ngày."""
    name, y, p, q, d = job
    return name, _paired_ci(_diff_auroc, y, p, d, N_BOOT, 0, s=q)[0], _paired_ci(_diff_brier, y, p, d, N_BOOT, 0, q=q)[0]


def main():
    t0 = time.time()
    data, out = ROOT / "data", ROOT / "results" / "thi_nghiem"
    stations = load_stations(data)
    keys = [s.key for s in stations]
    elev = json.loads((data / "do_cao.json").read_text(encoding="utf-8"))
    tables = chay.station_tables(stations, data, True)
    ds = pooled_dataset(stations, "era5", 1, 1.0, data)
    keep = ds.masks["train"] | ds.masks["valid"]           # bỏ hẳn test set ngay từ đầu
    dates = pd.DatetimeIndex(ds.dates)[keep]
    assert dates.max() <= pd.Timestamp("2021-12-31")
    st = np.asarray(ds.station)[keep]
    y = np.asarray(ds.y, dtype=int)[keep]
    base = ds.X.loc[keep, chay.BASE].to_numpy(dtype=float)
    key = pd.DataFrame({"station": st, "date": dates})
    G.update(y=y, year=dates.year.to_numpy())

    pos = {s.key: (s.lat, s.lon) for s in stations}
    order = {a: sorted((b for b in keys if b != a), key=lambda b: chay.haversine_km(pos[a], pos[b])) for a in keys}

    nf, groups, near = chay.new_features(stations, tables, True, elev)
    idx = tables[keys[0]].index
    net = pd.DataFrame({"date": idx})
    for k in keys:
        net["r_" + k] = tables[k]["rain_mm"].reindex(idx).to_numpy()
        net["dp_" + k] = tables[k]["dp"].reindex(idx).to_numpy()
    full = nf.merge(net, on="date", how="left")
    groups["toan_mang"] = [c for c in net.columns if c != "date"]
    near8 = groups["lang_gieng"] + groups["vung"]
    all49 = sum(groups.values(), [])
    assert len(near8) == 8 and len(all49) == 49

    def cols(frame, names, when=None):
        k = key if when is None else pd.DataFrame({"station": st, "date": when})
        m = k.merge(frame[["station", "date"] + names], on=["station", "date"], how="left")
        assert len(m) == len(key)
        return m[names].to_numpy(dtype=float)

    chk = neighbour_cols(stations, tables, near).merge(nf[["station", "date"] + groups["lang_gieng"]],
                                                       on=["station", "date"], suffixes=("", "_c"))
    for c in groups["lang_gieng"]:
        assert np.allclose(chk[c], chk[c + "_c"], equal_nan=True), c

    A8, A49 = cols(full, near8), cols(full, all49)
    jobs = [("goc", base), ("that_31", np.hstack([base, A8])), ("that_72", np.hstack([base, A49]))]
    yrs = np.arange(2010, 2022)
    for r in range(N_PLACEBO):
        mp = derangement(np.random.default_rng(100 + r), yrs)
        when = pd.DatetimeIndex([pd.Timestamp(mp[d.year], d.month, min(d.day, 28) if d.month == 2 else d.day) for d in dates])
        jobs.append(("doi_chung_31_%d" % r, np.hstack([base, cols(full, near8, when)])))
        jobs.append(("doi_chung_72_%d" % r, np.hstack([base, cols(full, all49, when)])))
    for nm, sel in (("gan", {a: order[a][:3] for a in keys}), ("xa", {a: order[a][-3:] for a in keys})):
        jobs.append(("3_tram_" + nm, np.hstack([base, cols(neighbour_cols(stations, tables, sel), groups["lang_gieng"])])))
    A2 = cols(full, groups["vung"])
    for K in KS:
        f = neighbour_cols(stations, tables, {a: order[a][:K] for a in keys})
        jobs.append(("K_%d" % K, np.hstack([base, cols(f, groups["lang_gieng"]), A2])))
    for R in RADII:
        chay.UPWIND_KM = float(R)
        f, _, _ = chay.new_features(stations, tables, True, elev)
        jobs.append(("R_%d" % R, np.hstack([base, A8, cols(f, ["up_rain", "up_dp"])])))
    chay.UPWIND_KM = 500.0
    print("%d bộ feature, %.0f s chuẩn bị" % (len(jobs), time.time() - t0), flush=True)

    with ProcessPoolExecutor(WORKERS) as ex:
        P = dict(ex.map(oof, jobs))
    print("học xong sau %.0f s" % (time.time() - t0), flush=True)

    ev = G["year"] >= YEARS[0]
    ye, de = y[ev], dates[ev]
    b = P["goc"][ev]
    region = {s.key: s.region for s in stations}
    rg = np.array([region[k] for k in st[ev]])
    ci_jobs = [(n, ye, P[n][ev], b, de) for n, _ in jobs if n != "goc" and not n.startswith("doi_chung")]
    ci_jobs.append(("gan_tru_xa", ye, P["3_tram_gan"][ev], P["3_tram_xa"][ev], de))
    ci_jobs += [("mien_" + m, ye[rg == m], P["that_31"][ev][rg == m], b[rg == m], de[rg == m]) for m in ("Bắc", "Trung", "Nam")]
    with ProcessPoolExecutor(WORKERS) as ex:
        CI = {n: (a, c) for n, a, c in ex.map(ci_job, ci_jobs)}
    res = {}
    for name, X in jobs:
        p = P[name][ev]
        e = {"n_features": X.shape[1], "auroc": metrics.auroc(ye, p), "brier": metrics.brier(ye, p)}
        e["d_auroc"], e["d_brier"] = e["auroc"] - metrics.auroc(ye, b), e["brier"] - metrics.brier(ye, b)
        if name != "goc" and not name.startswith("doi_chung"):
            e["d_auroc_ci"], e["d_brier_ci"] = CI[name]
        e["d_auroc_nam"] = {str(Y): metrics.auroc(ye[de.year == Y], p[de.year == Y])
                            - metrics.auroc(ye[de.year == Y], b[de.year == Y]) for Y in YEARS}
        res[name] = e
    for n in ("31", "72"):
        v = np.array([[res["doi_chung_%s_%d" % (n, r)][m] for m in ("d_auroc", "d_brier")] for r in range(N_PLACEBO)])
        res["doi_chung_" + n] = {"d_auroc_mean": v[:, 0].mean(), "d_auroc_min": v[:, 0].min(), "d_auroc_max": v[:, 0].max(),
                                 "d_brier_mean": v[:, 1].mean(), "d_brier_min": v[:, 1].min(), "d_brier_max": v[:, 1].max()}
    res["gan_tru_xa"] = {"d_auroc": res["3_tram_gan"]["auroc"] - res["3_tram_xa"]["auroc"],
                         "ci": CI["gan_tru_xa"][0]}
    p31 = P["that_31"][ev]
    res["theo_mien"] = {m: {"n": int((rg == m).sum()), "auroc_23": metrics.auroc(ye[rg == m], b[rg == m]),
                            "auroc_31": metrics.auroc(ye[rg == m], p31[rg == m]), "ci": CI["mien_" + m][0]} for m in ("Bắc", "Trung", "Nam")}
    res["theo_tram"] = {s.name: {"n": int((st[ev] == s.key).sum()), "auroc_23": metrics.auroc(ye[st[ev] == s.key], b[st[ev] == s.key]),
                                 "auroc_31": metrics.auroc(ye[st[ev] == s.key], p31[st[ev] == s.key])} for s in stations}
    full_out = {"n_cham": int(ev.sum()), "years": YEARS, "params": {k: v for k, v in PARAMS.items()},
                "ngay_cuoi_dung": str(dates.max().date()), "ket_qua": res}
    (out / "kiem_chung.json").write_text(json.dumps(chay.clean(full_out), ensure_ascii=False, indent=1), encoding="utf-8")

    def f(v, s=True):
        return ("%+.4f" if s else "%.4f") % v

    def row(lbl, n):
        e = res[n]
        ci = "từ %s đến %s" % tuple(f(x) for x in e["d_auroc_ci"]) if "d_auroc_ci" in e else "-"
        return "| %s | %d | %s | %s | %s | %s | %s |" % (lbl, e["n_features"], f(e["auroc"], False), f(e["brier"], False),
                                                          f(e["d_auroc"]), ci, f(e["d_brier"]))
    head = ["| Bộ feature | Số cột | AUROC | Brier | Hiệu AUROC so với 23 feature | Khoảng tin cậy 95% | Hiệu Brier |",
            "|---|---|---|---|---|---|---|"]
    md = ["# Kiểm chứng các feature lân cận", "",
          "Sinh bởi thi_nghiem/kiem_chung.py. Không đọc test set: ngày cuối được dùng là %s. Chấm trên năm năm 2017 đến 2021 "
          "(%s mẫu), mỗi năm học trên các năm trước, siêu tham số cố định." % (full_out["ngay_cuoi_dung"], format(int(ev.sum()), ",")),
          "", "## Số liệu thật", ""] + head + [row("23 feature", "goc"), row("31 feature, số liệu thật", "that_31"),
                                                row("72 feature, số liệu thật", "that_72")]
    md += ["", "## Đối chứng: cột thêm lấy từ cùng ngày của năm khác, 10 lần", "",
           "| Bộ feature | Hiệu AUROC trung bình | Thấp nhất | Cao nhất | Hiệu Brier trung bình |", "|---|---|---|---|---|"]
    for n in ("31", "72"):
        e = res["doi_chung_" + n]
        md.append("| %s feature, số liệu năm khác | %s | %s | %s | %s |" % (n, f(e["d_auroc_mean"]), f(e["d_auroc_min"]),
                                                                            f(e["d_auroc_max"]), f(e["d_brier_mean"])))
    md += ["", "## Trạm gần và trạm xa", ""] + head + [row("23 + 3 trạm gần nhất", "3_tram_gan"), row("23 + 3 trạm xa nhất", "3_tram_xa")]
    g = res["gan_tru_xa"]
    md += ["", "Gần trừ xa: %s, khoảng tin cậy từ %s đến %s." % (f(g["d_auroc"]), f(g["ci"][0]), f(g["ci"][1]))]
    md += ["", "## Số trạm lân cận K", ""] + head + [row("31 feature, K = %d" % K, "K_%d" % K) for K in KS]
    md += ["", "## Bán kính tìm trạm đầu gió", ""] + head + [row("31 + 2 cột đầu gió, %d km" % R, "R_%d" % R) for R in RADII]
    md += ["", "## Hiệu AUROC từng năm", "", "| Bộ feature | " + " | ".join(map(str, YEARS)) + " |", "|---|" + "---|" * len(YEARS)]
    for lbl, n in (("31 feature", "that_31"), ("72 feature", "that_72")):
        md.append("| %s | " % lbl + " | ".join(f(res[n]["d_auroc_nam"][str(Y)]) for Y in YEARS) + " |")
    md += ["", "## 31 feature so với 23 feature, theo miền", "", "| Miền | Số mẫu | AUROC 23 | AUROC 31 | Hiệu | Khoảng tin cậy 95% |",
           "|---|---|---|---|---|---|"]
    for m, e in res["theo_mien"].items():
        md.append("| %s | %s | %.3f | %.3f | %s | từ %s đến %s |" % (m, format(e["n"], ","), e["auroc_23"], e["auroc_31"],
                                                                     f(e["auroc_31"] - e["auroc_23"]), f(e["ci"][0]), f(e["ci"][1])))
    md += ["", "## 31 feature so với 23 feature, theo trạm", "", "| Trạm | Số mẫu | AUROC 23 | AUROC 31 | Hiệu |", "|---|---|---|---|---|"]
    for m, e in res["theo_tram"].items():
        md.append("| %s | %s | %.3f | %.3f | %s |" % (m, format(e["n"], ","), e["auroc_23"], e["auroc_31"], f(e["auroc_31"] - e["auroc_23"])))
    (out / "kiem_chung.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print("xong sau %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
