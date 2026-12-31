#!/usr/bin/env python3
"""Vì sao biến đổi khí áp tại Cao Bằng là feature quan trọng thứ hai? Kiểm tra giả thuyết không khí lạnh.

Giả thuyết: không khí lạnh tràn xuống từ phía bắc làm khí áp ở Cao Bằng (trạm phía bắc của mạng) tăng nhanh, rồi gây mưa
ở miền Trung vào ngày hôm sau. Phép này làm SAU khi thấy feature nổi lên trong ket_qua.md, nên là phân tích khám phá.

  1. Quan hệ trong số liệu, không dùng mô hình. Mùa lạnh (tháng 10 đến tháng 3). Ngày khí áp tăng mạnh là ngày D có khí áp
     tại Cao Bằng cao hơn ngày D-1 từ 3 hPa. So tỷ lệ mưa ngày D+1 tại trạm sau các ngày này với sau các ngày còn lại của
     cùng tháng. Tính trên 2010 đến 2021, rồi lặp lại trên 2022 đến 2024. Khoảng tin cậy 95%: bootstrap theo khối 14 ngày.
  2. Thêm đúng một cột (khí áp Cao Bằng) vào bộ 23 và 31 feature, chấm như kiem_chung.py (2017 đến 2021, không đọc test).
     Đối chứng: thay bằng biến đổi khí áp tại Cà Mau, trạm xa nhất về phía nam.

Chạy: .venv/bin/python thi_nghiem/khong_khi_lanh.py   Ghi results/thi_nghiem/khong_khi_lanh.json và .md.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "thi_nghiem")]
import chay  # noqa: E402
import kiem_chung as kc  # noqa: E402
from raincast import metrics  # noqa: E402
from raincast.data import load_stations  # noqa: E402
from raincast.splits import pooled_dataset  # noqa: E402

COLD, THR, REGIONS = [10, 11, 12, 1, 2, 3], 3.0, ("Bắc", "Trung", "Nam")


def excess(d):
    """Tỷ lệ mưa D+1 sau ngày khí áp tăng mạnh, và tỷ lệ của các ngày còn lại, cùng tỷ trọng trạm và tháng."""
    a, b = d[d.s], d[~d.s]
    n = a.groupby(["k", "m"]).size()
    ref = b.groupby(["k", "m"]).r.mean().reindex(n.index)
    ok = ref.notna()
    return a.r.mean(), float((n[ok] * ref[ok]).sum() / n[ok].sum()), len(a)


def boot(d, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    days = (d.date - pd.Timestamp("2010-01-01")).dt.days.to_numpy() // 14
    blocks = [g for _, g in d.groupby(days)]
    v = []
    for _ in range(n):
        x = pd.concat([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        p, q, _ = excess(x)
        v.append(p - q)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def bjob(j):
    return j[0], boot(j[1])


def main():
    data, out = ROOT / "data", ROOT / "results" / "thi_nghiem"
    S = load_stations(data)
    T = chay.station_tables(S, data, False)
    dp = T["cao-bang"]["dp"]
    parts = []
    for s in S:
        t = T[s.key]
        g = t["gauge_mm"].shift(-1)
        parts.append(pd.DataFrame({"date": t.index, "k": s.key, "ten": s.name, "mien": s.region, "m": t.index.month,
                                   "s": (dp.reindex(t.index) >= THR).values, "r": (g >= 1).astype(float).where(g.notna()).values,
                                   "kho": (t["rain_mm"] < 1).values, "dpna": dp.reindex(t.index).isna().values}))
    D = pd.concat(parts, ignore_index=True)
    D = D[D.m.isin(COLD) & D.r.notna() & ~D.dpna]
    periods = {"2010 đến 2021": D[D.date <= "2021-12-31"], "2022 đến 2024": D[(D.date >= "2022-01-01") & (D.date <= "2024-12-31")]}
    days = dp[(dp.index.month.isin(COLD)) & (dp.index <= "2021-12-31")].dropna()
    res = {"nguong_hPa": THR, "ngay_tang_manh": int((days >= THR).sum()), "ngay_mua_lanh": int(len(days)), "mien": {}, "tram": {}, "kho": {}}
    jobs = [((p, m), d[d.mien == m]) for p, d in periods.items() for m in REGIONS]
    jobs += [(("kho", m), periods["2010 đến 2021"].query("kho and mien == @m")) for m in REGIONS]
    with ProcessPoolExecutor(6) as ex:
        ci = dict(ex.map(bjob, jobs))
    for (p, m), d in jobs:
        a, b, n = excess(d)
        (res["kho"] if p == "kho" else res["mien"].setdefault(p, {}))[m] = {"sau_tang": a, "ngay_khac": b, "n": n, "ci": ci[(p, m)]}
    for s in S:
        a, b, n = excess(periods["2010 đến 2021"].query("k == @s.key"))
        res["tram"][s.name] = {"mien": s.region, "sau_tang": a, "ngay_khac": b, "n": n}
    res["nguong_khac"] = {}
    for thr in (4.0, 5.0):
        x = periods["2010 đến 2021"].copy()
        x["s"] = x.date.map(dp).to_numpy() >= thr
        res["nguong_khac"][str(thr)] = {m: dict(zip(("sau_tang", "ngay_khac", "n"), excess(x[x.mien == m]))) for m in REGIONS}

    # 2. thêm đúng một cột vào mô hình
    ds = pooled_dataset(S, "era5", 1, 1.0, data)
    keep = ds.masks["train"] | ds.masks["valid"]
    dates, st = pd.DatetimeIndex(ds.dates)[keep], np.asarray(ds.station)[keep]
    y = np.asarray(ds.y, dtype=int)[keep]
    kc.G.update(y=y, year=dates.year.to_numpy())
    nf, groups, _ = chay.new_features(S, T, False, {})
    A8 = pd.DataFrame({"station": st, "date": dates}).merge(nf, on=["station", "date"], how="left")[groups["lang_gieng"] + groups["vung"]].to_numpy(float)
    B = ds.X.loc[keep, chay.BASE].to_numpy(float)
    cb, cm = (T[k]["dp"].reindex(dates).to_numpy(float)[:, None] for k in ("cao-bang", "ca-mau"))
    sets = [("23", B), ("23_cao_bang", np.hstack([B, cb])), ("23_ca_mau", np.hstack([B, cm])), ("31", np.hstack([B, A8])),
            ("31_cao_bang", np.hstack([B, A8, cb])), ("31_ca_mau", np.hstack([B, A8, cm]))]
    with ProcessPoolExecutor(6) as ex:
        P = dict(ex.map(kc.oof, sets))
        ev = kc.G["year"] >= 2017
        rg = np.array([{s.key: s.region for s in S}[k] for k in st])
        cj = []
        for name, ref in (("23_cao_bang", "23"), ("23_ca_mau", "23"), ("31_cao_bang", "31"), ("31_ca_mau", "31")):
            for m in ("Cả nước",) + REGIONS:
                w = ev & ((rg == m) | (m == "Cả nước"))
                cj.append(((name, m), y[w], P[name][w], P[ref][w], dates[w]))
        res["mo_hinh"] = {}
        for (name, m), a, _ in ex.map(kc.ci_job, cj):
            w = ev & ((rg == m) | (m == "Cả nước"))
            au = metrics.auroc(y[w], P[name][w])
            res["mo_hinh"].setdefault(name, {})[m] = {"auroc": au, "hieu": au - metrics.auroc(y[w], P[name.split("_")[0]][w]), "ci": a}
    (out / "khong_khi_lanh.json").write_text(json.dumps(chay.clean(res), ensure_ascii=False, indent=1), encoding="utf-8")

    pc = lambda v: "%.1f%%" % (100 * v)  # noqa: E731
    diem = lambda v: "%+.1f" % (100 * v)  # noqa: E731
    md = ["# Khí áp tăng mạnh tại Cao Bằng và mưa ngày hôm sau", "",
          "Sinh bởi thi_nghiem/khong_khi_lanh.py. Mùa lạnh, tháng 10 đến tháng 3. Ngày D có khí áp tại Cao Bằng tăng từ 3 hPa so với ngày D-1: "
          "%d trong %s ngày mùa lạnh giai đoạn 2010 đến 2021 (%s)." % (res["ngay_tang_manh"], format(res["ngay_mua_lanh"], ","),
                                                                     pc(res["ngay_tang_manh"] / res["ngay_mua_lanh"])), "",
          "| Giai đoạn | Miền | Số mẫu sau ngày khí áp tăng | Tỷ lệ mưa D+1 sau ngày khí áp tăng | Các ngày khác cùng tháng | Chênh (điểm %) | Khoảng tin cậy 95% |",
          "|---|---|---|---|---|---|---|"]
    for p, by in list(res["mien"].items()) + [("2010 đến 2021, lưới khô ngày D", res["kho"])]:
        for m, e in by.items():
            md.append("| %s | %s | %s | %s | %s | %s | từ %s đến %s |" % (p, m, format(e["n"], ","), pc(e["sau_tang"]), pc(e["ngay_khac"]),
                      diem(e["sau_tang"] - e["ngay_khac"]), diem(e["ci"][0]), diem(e["ci"][1])))
    md += ["", "| Trạm (2010 đến 2021) | Miền | Số mẫu | Sau ngày khí áp tăng | Các ngày khác cùng tháng |", "|---|---|---|---|---|"]
    md += ["| %s | %s | %d | %s | %s |" % (k, e["mien"], e["n"], pc(e["sau_tang"]), pc(e["ngay_khac"])) for k, e in res["tram"].items()]
    md += ["", "Ngưỡng khác: " + ". ".join("từ %s hPa: " % t + ", ".join("%s %s so với %s" % (m, pc(e["sau_tang"]), pc(e["ngay_khac"]))
                                                                             for m, e in by.items()) for t, by in res["nguong_khac"].items()) + ".",
           "", "## Thêm đúng một cột vào mô hình (2017 đến 2021, không đọc test)", "",
           "| Bộ feature | Vùng | AUROC | Hiệu so với bộ chưa thêm cột | Khoảng tin cậy 95% |", "|---|---|---|---|---|"]
    for n, by in res["mo_hinh"].items():
        for m, e in by.items():
            md.append("| %s | %s | %.4f | %+.4f | từ %+.4f đến %+.4f |" % (n, m, e["auroc"], e["hieu"], e["ci"][0], e["ci"][1]))
    (out / "khong_khi_lanh.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
