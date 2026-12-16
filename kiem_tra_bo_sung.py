#!/usr/bin/env python3
"""Các phép kiểm tra bổ sung cho phần giới hạn của kết quả, và số liệu minh họa cách mô hình hoạt động.

Không sửa mã đánh giá hay các tệp kết quả cũ. Học lại đúng mô hình đã chọn (results/chosen.json) theo cùng quy trình
của raincast/evaluate.py, nên số gốc khớp results/tables.md, rồi đo thêm:

1. Khoảng đệm ở ranh giới: bỏ mẫu có ngày đích D+h rơi sang tập sau, học lại, so kết quả trên tập kiểm tra.
2. Từng năm của tập kiểm tra (hạn 1 ngày, 1 mm): AUROC và Brier skill kèm khoảng tin cậy.
3. Gradient boosting trừ mạng nơ-ron, ghép cặp trên cùng mẫu kiểm tra: hiệu Brier và hiệu AUROC kèm khoảng tin cậy.
4. Nguồn đặc trưng đổi năm 2017: Open-Meteo Best Match lấy mưa, mây, gió từ ERA5 đến hết 2016 rồi từ nguồn khác (đã
   kiểm bằng cách tải ERA5 thuần cho Hà Nội, Đà Nẵng, Cà Mau, ghi ở docs/development/2026-10-20_session.md). Phép đo:
   tỷ lệ ngày mưa của hai giai đoạn, và mô hình chỉ học trên 2017 đến 2020.
5. Kiểm tra sơ bộ số đo trạm: giá trị âm, ngày trên 200 mm, ba ngày liền cùng một giá trị từ 5 mm.
6. Số liệu minh họa: mốc khí hậu theo ngày trong năm, persistence, chuỗi Markov, hệ số hồi quy logistic,
   cấu trúc mạng nơ-ron, Brier năm 2021 theo số cây, cây đầu tiên và tầm quan trọng hoán vị của gradient boosting.

Chạy trong thư mục du-an (CPU, khoảng một phút):
    python kiem_tra_bo_sung.py [--data data] [--out results]
Kết quả: results/bo_sung.json (đủ chữ số) và results/bo_sung.md (bảng làm tròn).
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

from raincast import metrics  # noqa: E402
from raincast.calibration import make_calibrator  # noqa: E402
from raincast.contract import TRAIN_END, VALID_END  # noqa: E402
from raincast.data import load_daily, load_stations  # noqa: E402
from raincast.evaluate import reference_predict, station_climatology  # noqa: E402
from raincast.models import make_model  # noqa: E402
from raincast.splits import pooled_dataset  # noqa: E402

DOI_NGUON = "2017-01-01"     # ngày đầu Best Match không còn lấy mưa, mây, gió từ ERA5 (đã kiểm ở ba trạm)


def fit_chosen(spec, X_tr, y_tr, X_va, y_va):
    m = make_model(spec["kind"], **spec["params"]).fit(X_tr, y_tr)
    cal = make_calibrator(spec["calibrator"])
    if cal is not None:
        cal.fit(np.asarray(m.predict_proba(X_va), dtype=float), y_va)
    return m, cal


def predict(m, cal, X):
    p = np.asarray(m.predict_proba(X), dtype=float)
    return np.asarray(cal.predict(p), dtype=float) if cal is not None else p


def summ(y, p, ref, dates, n_boot=0):
    out = metrics.summarize(y, p, p_ref=ref, dates=dates, n_boot=n_boot)
    return {k: out[k] for k in ("n", "base_rate", "auroc", "brier", "brier_skill", "ece", "auroc_ci", "brier_skill_ci")
            if k in out}


def d_brier(yb, pb, q):
    return metrics.brier(yb, pb) - metrics.brier(yb, q)


def d_auroc(yb, pb, q):
    return metrics.auroc(yb, pb) - metrics.auroc(yb, q)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args(argv)
    data, out_dir = Path(args.data), Path(args.out)
    stations = load_stations(data)
    chosen = json.loads((out_dir / "chosen.json").read_text(encoding="utf-8"))
    t0 = time.time()
    res = {"ghi_chu": "sinh bởi kiem_tra_bo_sung.py; mô hình học lại theo results/chosen.json"}

    # 1. khoảng đệm ở ranh giới
    keep = {}
    for h in (1, 2, 3):
        spec = chosen["%d|1.0" % h]
        ds = pooled_dataset(stations, "era5", h, 1.0, data)
        X, y, dates, st = ds.X, np.asarray(ds.y), pd.DatetimeIndex(ds.dates), np.asarray(ds.station)
        tr, va, te = ds.masks["train"], ds.masks["valid"], ds.masks["test"]
        clims, pooled, _ = station_climatology(X, y, st, tr)
        ref = reference_predict(clims, pooled, X[te], st[te])
        m, cal = fit_chosen(spec, X[tr], y[tr], X[va], y[va])
        p = predict(m, cal, X[te])
        tgt = dates + pd.Timedelta(days=h)
        tr2 = tr & np.asarray(tgt <= pd.Timestamp(TRAIN_END))
        va2 = va & np.asarray(tgt <= pd.Timestamp(VALID_END))
        m2, cal2 = fit_chosen(spec, X[tr2], y[tr2], X[va2], y[va2])
        res["khoang_dem_h%d" % h] = {
            "so_mau_train_bo": int(tr.sum() - tr2.sum()), "so_mau_valid_bo": int(va.sum() - va2.sum()),
            "khong_dem": summ(y[te], p, ref, dates[te]), "co_dem": summ(y[te], predict(m2, cal2, X[te]), ref, dates[te])}
        if h == 1:
            keep = dict(X=X, y=y, dates=dates, st=st, tr=tr, va=va, te=te, ref=ref, p=p, m=m, spec=spec)
        print("khoảng đệm h=%d xong (%.0f s)" % (h, time.time() - t0), flush=True)

    X, y, dates, st, tr, va, te, ref, p = (keep[k] for k in ("X", "y", "dates", "st", "tr", "va", "te", "ref", "p"))
    yt, dt = y[te], dates[te]
    res["goc_h1"] = summ(yt, p, ref, dt, n_boot=1000)

    # 2. từng năm của tập kiểm tra
    res["tung_nam"] = {str(yr): summ(yt[np.asarray(dt.year == yr)], p[np.asarray(dt.year == yr)],
                                     ref[np.asarray(dt.year == yr)], dt[np.asarray(dt.year == yr)], n_boot=1000)
                       for yr in sorted(set(dt.year))}

    # 3. gradient boosting trừ mạng nơ-ron (mạng nơ-ron ở khóa 1|1.0: alpha 0.1, không hiệu chỉnh)
    mlp = make_model("mlp", alpha=0.1, random_state=0).fit(X[tr], y[tr])
    q = np.asarray(mlp.predict_proba(X[te]), dtype=float)
    net = mlp.model_.named_steps["mlp"]
    res["gbm_tru_mlp"] = {"auroc_mlp": metrics.auroc(yt, q), "brier_mlp": metrics.brier(yt, q),
                          "hieu_brier": d_brier(yt, p, q), "hieu_brier_ci": list(metrics.block_bootstrap_ci(d_brier, yt, p, dt, q=q)),
                          "hieu_auroc": d_auroc(yt, p, q), "hieu_auroc_ci": list(metrics.block_bootstrap_ci(d_auroc, yt, p, dt, q=q))}
    print("gbm trừ mlp xong (%.0f s)" % (time.time() - t0), flush=True)

    # 4. nguồn đặc trưng đổi năm 2017
    rows = []
    for s in stations:
        d = load_daily(s.key, data)
        ok = d["gauge_mm"].notna() & d["e_rain_mm"].notna()
        d = d[ok]
        rows.append(pd.DataFrame({"truoc": d.index < pd.Timestamp(DOI_NGUON), "tram": d["gauge_mm"] >= 1.0,
                                  "nguon": d["e_rain_mm"] >= 1.0}))
    g = pd.concat(rows)
    per = {}
    for name, msk in (("2010_2016", g["truoc"]), ("tu_2017", ~g["truoc"])):
        sub = g[msk]
        per[name] = {"so_ngay": int(len(sub)), "ty_le_mua_tram": float(sub["tram"].mean()),
                     "ty_le_mua_nguon": float(sub["nguon"].mean()), "ty_le_khop": float((sub["tram"] == sub["nguon"]).mean())}
    late = tr & np.asarray(dates >= pd.Timestamp(DOI_NGUON))
    m3, cal3 = fit_chosen(keep["spec"], X[late], y[late], X[va], y[va])
    per["chi_hoc_2017_2020"] = {"so_mau_train": int(late.sum()), "kiem_tra": summ(yt, predict(m3, cal3, X[te]), ref, dt, n_boot=1000)}
    res["doi_nguon_2017"] = per
    print("đổi nguồn 2017 xong (%.0f s)" % (time.time() - t0), flush=True)

    # 5. kiểm tra sơ bộ số đo trạm
    tot = big = neg = rep = 0
    mx = []
    for s in stations:
        gm = load_daily(s.key, data)["gauge_mm"].dropna()
        tot += len(gm)
        big += int((gm > 200).sum())
        neg += int((gm < 0).sum())
        w = gm.where(gm >= 5)
        rep += int((w.eq(w.shift(1)) & w.eq(w.shift(2))).sum())
        mx.append({"tram": s.key, "lon_nhat_mm": float(gm.max()), "ngay": str(gm.idxmax().date())})
    res["so_do_tram"] = {"so_ngay": tot, "am": neg, "tren_200_mm": big, "ba_ngay_lien_cung_gia_tri_tu_5_mm": rep,
                         "lon_nhat": sorted(mx, key=lambda r: -r["lon_nhat_mm"])[:3]}

    # 6. số liệu minh họa
    cols = list(X.columns)
    viz = {}
    clims_all = station_climatology(X, y, st, tr)[0]
    viz["khi_hau_theo_ngay"] = {k: [float(v) for v in clims_all[k].rates_] for k in ("ha-noi", "da-nang", "phu-quoc")}
    pers = make_model("persistence").fit(X[tr], y[tr])
    viz["persistence"] = {"p_hom_nay_mua": pers.p_wet_, "p_hom_nay_kho": pers.p_dry_}
    mk = make_model("markov").fit(X[tr], y[tr])
    viz["markov"] = {"hom_nay_kho": [float(mk.table_[i, 0]) for i in range(1, 13)],
                     "hom_nay_mua": [float(mk.table_[i, 1]) for i in range(1, 13)]}
    lr = make_model("lr", C=chosen_c(out_dir)).fit(X[tr], y[tr])
    viz["lr_he_so"] = {r.feature: float(r.coef) for r in lr.coefficients().itertuples()}
    viz["mlp"] = {"lop": [len(cols)] + list(net.hidden_layer_sizes) + [1], "kich_hoat": net.activation,
                  "dau_ra": net.out_activation_, "toi_uu": net.solver, "alpha": float(net.alpha),
                  "so_vong": int(net.n_iter_), "so_vong_toi_da": int(net.max_iter),
                  "so_tham_so": int(sum(w.size for w in net.coefs_) + sum(b.size for b in net.intercepts_)),
                  "tham_so_tung_lop": [int(w.size + b.size) for w, b in zip(net.coefs_, net.intercepts_)],
                  "ty_le_giu_lai": float(net.validation_fraction), "so_vong_khong_tien_bo": int(net.n_iter_no_change),
                  "vong_tot_nhat": int(np.argmax(net.validation_scores_)) + 1}
    gb = keep["m"].model_
    viz["gbm_brier_2021_theo_so_cay"] = {}
    for i, pp in enumerate(gb.staged_predict_proba(X[va].to_numpy()), 1):
        if i in (1, 10, 25, 50, 100, 150, 200, 250):
            viz["gbm_brier_2021_theo_so_cay"][str(i)] = metrics.brier(y[va], pp[:, 1])
    nodes = gb._predictors[0][0].nodes
    viz["gbm_cay_dau"] = {"so_la": int(sum(1 for nd in nodes if nd["is_leaf"])), "diem_dau": float(np.ravel(gb._baseline_prediction)[0]),
                          "nut": [{"id": i, "la": bool(nodes[i]["is_leaf"]),
                                   "cot": None if nodes[i]["is_leaf"] else cols[int(nodes[i]["feature_idx"])],
                                   "nguong": float(nodes[i]["num_threshold"]), "trai": int(nodes[i]["left"]),
                                   "phai": int(nodes[i]["right"]), "so_mau": int(nodes[i]["count"]),
                                   "gia_tri": float(nodes[i]["value"])} for i in range(len(nodes))]}
    pi = permutation_importance(gb, X[te].to_numpy(), yt, scoring="neg_brier_score", n_repeats=5, random_state=0)
    viz["gbm_hoan_vi"] = {cols[i]: [float(pi.importances_mean[i]), float(pi.importances_std[i])] for i in range(len(cols))}
    res["minh_hoa"] = viz
    res["thoi_gian_s"] = round(time.time() - t0, 1)
    (out_dir / "bo_sung.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "bo_sung.md").write_text(bang(res), encoding="utf-8")
    print("ghi %s và %s (%.0f s)" % (out_dir / "bo_sung.json", out_dir / "bo_sung.md", res["thoi_gian_s"]))
    return 0


def chosen_c(out_dir):
    """C của hồi quy logistic chọn trên năm 2021 ở khóa 1|1.0 (results/summary.json)."""
    s = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    return float(s["results"]["1|1.0"]["selection"]["lr"]["params"]["C"])


def _ci(v, nd=3):
    return "từ %.*f đến %.*f" % (nd, v[0], nd, v[1])


def bang(r):
    """Bảng làm tròn (Markdown) từ bo_sung.json."""
    L = ["# Kiểm tra bổ sung", "", "Sinh tự động bởi kiem_tra_bo_sung.py từ bo_sung.json. Hạn 1 ngày, ngưỡng 1 mm, "
         "tập kiểm tra, trừ khi ghi khác. Khoảng tin cậy 95% bằng bootstrap theo khối 14 ngày, 1000 lần.", "",
         "## Khoảng đệm ở ranh giới", "",
         "| Hạn | Mẫu train bỏ | Mẫu valid bỏ | AUROC không đệm | AUROC có đệm | Brier skill không đệm | Brier skill có đệm |",
         "|---|---|---|---|---|---|---|"]
    for h in (1, 2, 3):
        b = r["khoang_dem_h%d" % h]
        L.append("| %d ngày | %d | %d | %.4f | %.4f | %.4f | %.4f |" % (
            h, b["so_mau_train_bo"], b["so_mau_valid_bo"], b["khong_dem"]["auroc"], b["co_dem"]["auroc"],
            b["khong_dem"]["brier_skill"], b["co_dem"]["brier_skill"]))
    L += ["", "## Từng năm của tập kiểm tra", "", "| Năm | Số mẫu | AUROC | Khoảng tin cậy AUROC | Brier skill | Khoảng tin cậy Brier skill |",
          "|---|---|---|---|---|---|"]
    for yr, s in r["tung_nam"].items():
        L.append("| %s | %d | %.3f | %s | %.3f | %s |" % (yr, s["n"], s["auroc"], _ci(s["auroc_ci"]), s["brier_skill"],
                                                         _ci(s["brier_skill_ci"])))
    g = r["gbm_tru_mlp"]
    L += ["", "## Gradient boosting trừ mạng nơ-ron", "",
          "Mạng nơ-ron: AUROC %.3f, Brier %.4f. Hiệu Brier %.4f, khoảng tin cậy %s. Hiệu AUROC %.4f, khoảng tin cậy %s." % (
              g["auroc_mlp"], g["brier_mlp"], g["hieu_brier"], _ci(g["hieu_brier_ci"], 4), g["hieu_auroc"],
              _ci(g["hieu_auroc_ci"], 4))]
    dn = r["doi_nguon_2017"]
    L += ["", "## Nguồn đặc trưng đổi năm 2017", "", "| Giai đoạn | Số ngày có số đo | Mưa theo trạm | Mưa theo nguồn | Khớp |",
          "|---|---|---|---|---|"]
    for name, lab in (("2010_2016", "2010 đến 2016"), ("tu_2017", "từ 2017")):
        s = dn[name]
        L.append("| %s | %s | %.1f%% | %.1f%% | %.1f%% |" % (lab, "{:,}".format(s["so_ngay"]), 100 * s["ty_le_mua_tram"],
                                                          100 * s["ty_le_mua_nguon"], 100 * s["ty_le_khop"]))
    c = dn["chi_hoc_2017_2020"]
    L += ["", "Chỉ học trên 2017 đến 2020 (%s mẫu): AUROC %.3f, Brier skill %.3f, khoảng tin cậy %s. Học đủ 2010 đến 2020: "
          "AUROC %.3f, Brier skill %.3f." % ("{:,}".format(c["so_mau_train"]), c["kiem_tra"]["auroc"], c["kiem_tra"]["brier_skill"],
                                             _ci(c["kiem_tra"]["brier_skill_ci"]), r["goc_h1"]["auroc"], r["goc_h1"]["brier_skill"])]
    sd = r["so_do_tram"]
    top = sd["lon_nhat"][0]
    L += ["", "## Số đo trạm", "", "%s ngày có số đo, %d giá trị âm, %d ngày trên 200 mm, %d lần ba ngày liền cùng một giá trị "
          "từ 5 mm. Lớn nhất %.1f mm ở %s ngày %s." % ("{:,}".format(sd["so_ngay"]), sd["am"], sd["tren_200_mm"],
                                                    sd["ba_ngay_lien_cung_gia_tri_tu_5_mm"], top["lon_nhat_mm"], top["tram"], top["ngay"])]
    v = r["minh_hoa"]
    L += ["", "## Số liệu minh họa", ""]
    for k, curve in v["khi_hau_theo_ngay"].items():
        i = int(np.argmax(curve))
        L.append("- Mốc khí hậu %s: thấp nhất %.3f, cao nhất %.3f ở ngày thứ %d trong năm." % (k, min(curve), curve[i], i + 1))
    L.append("- Mốc khí hậu cao nhất, theo phần trăm: %s." % ", ".join(
        "%s %.1f%%" % (k, 100 * max(c)) for k, c in v["khi_hau_theo_ngay"].items()))
    L.append("- Persistence: hôm nay mưa %.3f, hôm nay khô %.3f (%.1f%% và %.1f%%)." % (
        v["persistence"]["p_hom_nay_mua"], v["persistence"]["p_hom_nay_kho"], 100 * v["persistence"]["p_hom_nay_mua"],
        100 * v["persistence"]["p_hom_nay_kho"]))
    L.append("- Chuỗi Markov, tháng 1 đến 12, hôm nay khô: %s." % ", ".join("%.3f" % x for x in v["markov"]["hom_nay_kho"]))
    L.append("- Chuỗi Markov, tháng 1 đến 12, hôm nay mưa: %s." % ", ".join("%.3f" % x for x in v["markov"]["hom_nay_mua"]))
    top_lr = sorted(v["lr_he_so"].items(), key=lambda t: -abs(t[1]))[:8]
    L.append("- Hệ số hồi quy logistic lớn nhất: %s." % ", ".join("%s %.3f" % t for t in top_lr))
    n = v["mlp"]
    L.append("- Mạng nơ-ron: lớp %s, kích hoạt %s, đầu ra %s, tối ưu %s, alpha %g, dừng sớm sau %d vòng (tối đa %d), %s tham số."
             % (", ".join(str(x) for x in n["lop"]), n["kich_hoat"], n["dau_ra"], n["toi_uu"], n["alpha"], n["so_vong"],
                n["so_vong_toi_da"], "{:,}".format(n["so_tham_so"])))
    L.append("- Gradient boosting, Brier năm 2021 theo số cây: %s." % ", ".join(
        "%s cây %.4f" % (k, x) for k, x in v["gbm_brier_2021_theo_so_cay"].items()))
    L.append("- Mạng nơ-ron, tham số từng lớp: %s. Dừng sớm giữ lại %.0f%% tập huấn luyện chọn ngẫu nhiên, chấm độ chính xác "
             "trên phần đó sau mỗi vòng, dừng khi quá %d vòng liền không tốt hơn rồi lấy lại trọng số của vòng tốt nhất, vòng %d."
             % (", ".join("{:,}".format(x) for x in n["tham_so_tung_lop"]), 100 * n["ty_le_giu_lai"], n["so_vong_khong_tien_bo"],
                n["vong_tot_nhat"]))
    cay = v["gbm_cay_dau"]
    root = cay["nut"][0]
    L.append("- Cây đầu tiên: %d lá, điểm đầu %.3f (tỷ lệ mưa %.1f%% của tập huấn luyện), nút gốc tách %s tại %.1f." % (
        cay["so_la"], cay["diem_dau"], 100 / (1 + np.exp(-cay["diem_dau"])), root["cot"], root["nguong"]))
    nut = {nd["id"]: nd for nd in cay["nut"]}
    tang, hang = [], [0]
    for _ in range(3):
        tang.append(", ".join("%s tại %g (%s mẫu)" % (nut[i]["cot"], round(nut[i]["nguong"], 3), "{:,}".format(nut[i]["so_mau"]))
                              for i in hang if not nut[i]["la"]))
        hang = [c for i in hang if not nut[i]["la"] for c in (nut[i]["trai"], nut[i]["phai"])]
    L.append("- Cây đầu tiên, ba tầng trên, từ trái sang phải (nhánh trái là điều kiện nhỏ hơn hoặc bằng ngưỡng). %s." % ". ".join(
        "Tầng %d: %s" % (i + 1, t) for i, t in enumerate(tang)))

    def sau(i):
        return 0 if nut[i]["la"] else 1 + max(sau(nut[i]["trai"]), sau(nut[i]["phai"]))
    la = [nd["gia_tri"] for nd in cay["nut"] if nd["la"]]
    L.append("- Cây đầu tiên sâu %d tầng, mỗi lá cộng vào điểm từ %.3f đến %.3f (đã nhân tốc độ học)." % (sau(0), min(la), max(la)))
    top_pi = sorted(v["gbm_hoan_vi"].items(), key=lambda t: -t[1][0])[:8]
    L.append("- Tầm quan trọng hoán vị (Brier tăng thêm): %s." % ", ".join("%s %.4f" % (k, a[0]) for k, a in top_pi))
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
