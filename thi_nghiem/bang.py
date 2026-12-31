#!/usr/bin/env python3
"""Viết results/thi_nghiem/ket_qua.md (tiếng Việt) từ ket_qua.json, du_doan_test.csv.gz và co_chat_luong.json.

Mọi số trong bảng do mã này định dạng từ các tệp trên, không chép tay. Phần "Mẫu thật" chọn ngày theo quy tắc cố định
ghi ngay trong bảng.
Cách chạy, trong thư mục gốc của repo, sau chay.py và co_chat_luong.py:
    python thi_nghiem/bang.py
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from raincast.data import load_daily, load_stations  # noqa: E402
from raincast.evaluate import param_grid  # noqa: E402
from raincast.features import make_xy  # noqa: E402

LABEL = {"goc": "23 feature gốc", "lang_gieng_vung": "Gốc + láng giềng + toàn vùng",
         "mang_luoi": "Gốc + láng giềng + toàn vùng + toàn mạng",
         "tai_tram": "Gốc + biến tải thêm tại trạm", "day_du": "Gốc + mọi nhóm mới"}
FEAT = {"rain_mm": "Mưa lưới ngày D", "rh": "Độ ẩm ngày D", "cloud": "Mây ngày D", "lon": "Kinh độ", "lat": "Vĩ độ",
        "doy_s": "Mùa (sin)", "doy_c": "Mùa (cos)", "t_mean": "Nhiệt độ ngày D", "p": "Áp suất ngày D",
        "dp": "Biến đổi áp suất", "rain_3d": "Mưa lưới 3 ngày", "nb_rain_mean": "Mưa TB 3 trạm gần",
        "nb_rain_max": "Mưa lớn nhất 3 trạm gần", "nb_rain_l1_mean": "Mưa hôm trước 3 trạm gần",
        "nb_rh_mean": "Độ ẩm TB 3 trạm gần", "nb_cloud_mean": "Mây TB 3 trạm gần", "nb_dp_mean": "Biến đổi áp suất 3 trạm gần",
        "net_frac_rain": "Tỷ lệ trạm có mưa", "region_rain_mean": "Mưa TB cùng miền", "x_pmsl": "Áp suất mực biển",
        "x_td": "Điểm sương", "x_dep": "Độ hụt điểm sương", "x_rain_h": "Số giờ mưa ngày D", "x_rad": "Bức xạ",
        "x_gust": "Gió giật", "x_wu": "Hướng gió (đông tây)", "x_wv": "Hướng gió (bắc nam)", "x_elev": "Độ cao điểm trạm (DEM 90 m)",
        "up_rain": "Mưa ở trạm đầu gió", "up_dp": "Biến đổi áp suất đầu gió", "pmsl_grad": "Chênh áp với 3 trạm gần",
        "nb_dpm_mean": "Biến đổi áp mực biển 3 trạm gần", "w_mean": "Gió TB ngày D", "w_max": "Gió max ngày D"}


FEAT_SAMPLE = {"t_mean": "Nhiệt độ TB", "rh": "Độ ẩm", "p": "Áp suất", "cloud": "Mây", "w_mean": "Gió TB",
               "w_max": "Gió max", "rain_mm": "Mưa lưới", "dp": "Biến đổi áp suất", "rain_3d": "Mưa lưới 3 ngày",
               "doy_s": "Mùa (sin)", "doy_c": "Mùa (cos)", "lat": "Vĩ độ", "lon": "Kinh độ"}
for _b, _n in (("rain_mm", "Mưa lưới"), ("rh", "Độ ẩm"), ("p", "Áp suất"), ("t_mean", "Nhiệt độ TB"), ("cloud", "Mây")):
    FEAT_SAMPLE[_b + "_l1"] = _n + " hôm trước"
    FEAT_SAMPLE[_b + "_l2"] = _n + " 2 hôm trước"


def fname(c, stations):
    if c.startswith("r_"):
        return "Mưa lưới tại %s" % stations[c[2:]].name
    if c.startswith("dp_"):
        return "Biến đổi áp suất tại %s" % stations[c[3:]].name
    return FEAT.get(c, c)


def pct(v, nd=1):
    return "-" if v is None else "%.*f%%" % (nd, 100 * v)


def f(v, nd=3):
    return "-" if v is None or v != v else "%.*f" % (nd, v)


def ci(c, nd=3):
    return "-" if not c else "từ %s đến %s" % (f(c[0], nd), f(c[1], nd))


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def outcome(p, y):
    if p >= 0.5:
        return "Đúng (mưa)" if y else "Báo động nhầm"
    return "Bỏ sót" if y else "Đúng (không mưa)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "results" / "thi_nghiem"))
    a = ap.parse_args()
    d = Path(a.dir)
    R = json.loads((d / "ket_qua.json").read_text(encoding="utf-8"))
    P = pd.read_csv(d / "du_doan_test.csv.gz", parse_dates=["date_d"])
    P["date"] = P["date_d"] + pd.Timedelta(days=1)
    Q = json.loads((d / "co_chat_luong.json").read_text(encoding="utf-8")) if (d / "co_chat_luong.json").exists() else None
    best = R["best"]
    stations = {s.key: s for s in load_stations(ROOT / "data")}
    md = ["# Thí nghiệm sau buổi bảo vệ", "",
          "Sinh tự động bởi thi_nghiem/bang.py từ ket_qua.json (thi_nghiem/chay.py) và co_chat_luong.json "
          "(thi_nghiem/co_chat_luong.py). Học trên 2010 đến 2020 (%s mẫu), chọn trên 2021 (%s mẫu), báo cáo trên test "
          "từ 2022 (%s mẫu). Nhãn là mưa đo tại trạm từ 1 mm ngày D+1. Mô hình là Gradient Boosting, chọn siêu tham số "
          "và bộ hiệu chỉnh bằng Brier trên 2021, trong lưới %d bộ siêu tham số, cho 14 trạm. Bộ feature tốt nhất theo "
          "Brier 2021: %s." % (f"{R['n_train']:,}", f"{R['n_valid']:,}", f"{R['n_test']:,}",
                               len(param_grid("gbm", False, 0)), LABEL[best]), ""]

    # 1. Nguồn gốc nhãn
    if Q:
        t = Q["total"]
        md += ["## 1. Cờ của số đo trong GHCN-Daily", "",
               table(["Mục", "Giá trị"], [
                   ["Số đo mưa của 14 trạm", f"{t['n']:,}"],
                   ["Khớp từng giá trị với nhãn đang dùng", f"{t['match_label']:,}"],
                   ["Cờ nguồn S (Global Summary of the Day, từ bản tin synop)", f"{t['source'].get('S', 0):,}"],
                   ["Cờ chất lượng O (không qua kiểm tra giá trị ngoại lai)", f"{t['quality_flags'].get('O', 0):,}"],
                   ["Cờ đo B (tổng của hai lần đo 12 giờ)", f"{t['measurement_flags'].get('B', 0):,}"]]), ""]

    # 2. Khớp hai nguồn
    la = R["label_agreement"]
    p = la["pooled"]
    md += ["## 2. Mưa đo tại trạm so với mưa của dữ liệu lưới cùng ngày", "",
           "Ngưỡng lưới khớp tần suất: mỗi trạm chọn một ngưỡng mưa lưới để số ngày mưa theo lưới bằng số ngày mưa theo "
           "trạm trên 2010 đến 2020.", "",
           table(["Cách so", "Ngày mưa theo trạm", "Ngày mưa theo lưới", "Khớp", "Kappa"], [
               ["Lưới từ 1 mm", pct(p["gauge_rain"]), pct(p["grid_rain_1mm"]), pct(p["agree_1mm"]), f(p["kappa_1mm"])],
               ["Lưới theo ngưỡng khớp tần suất", pct(p["gauge_rain"]), pct(p["grid_rain_match"]), pct(p["agree_match"]),
                f(p["kappa_match"])]]), "",
           table(["Trạm mưa", "Lưới mưa", "Tỷ lệ ngày"], [
               ["Có", "Có", pct(p["both_rain"])], ["Không", "Không", pct(p["both_dry"])],
               ["Có", "Không", pct(p["gauge_only"])], ["Không", "Có", pct(p["grid_only"])]]), "",
           "Theo độ lệch ngày (lưới ngày D so với trạm ngày D+k, ngưỡng khớp tần suất, %s ngày):" % f"{p['n_days']:,}", "",
           table(["k", "Hệ số tương quan", "Khớp"], [[k, f(v["corr"]), pct(v["agree"])] for k, v in la["lag"].items()]), "",
           table(["Trạm", "Ngày có số đo", "Mưa theo trạm", "Mưa theo lưới từ 1 mm", "Ngưỡng khớp (mm)", "Khớp (ngưỡng khớp)",
                  "Kappa (ngưỡng khớp)"],
                 [[s["name"], f"{s['n_days']:,}", pct(s["gauge_rain"]), pct(s["grid_rain_1mm"]), f(s["grid_thr_match"], 1),
                   pct(s["agree_match"]), f(s["kappa_match"])] for s in la["per_station"]]), ""]

    # 3. Nhãn hai nguồn cùng xác nhận
    md += ["## 3. Học chỉ trên ngày hai nguồn cùng xác nhận", ""]
    rows = []
    for k, c in R["confident_labels"].items():
        rows.append([LABEL[k], f"{c['train_rows_conf']:,} / {c['train_rows_all']:,}", f(c["full_test_auroc_trainall"]),
                     f(c["full_test_auroc_trainconf"]), f(c["full_test_brier_trainall"], 4),
                     f(c["full_test_brier_trainconf"], 4)])
    md += [table(["Bộ feature", "Mẫu train giữ lại", "AUROC học đủ", "AUROC học ngày khớp", "Brier học đủ",
                  "Brier học ngày khớp"], rows), "",
           "Chấm tách theo ngày đích của test (mô hình học trên toàn bộ train):", ""]
    rows = []
    for k, c in R["confident_labels"].items():
        rows.append([LABEL[k], pct(c["test_conf_share"]), f(c["conf_test_auroc"]), pct(c["conf_test_acc"]),
                     pct(1 - c["test_conf_share"]), f(c["unconf_test_auroc"]), pct(c["unconf_test_acc"])])
    md += [table(["Bộ feature", "Tỷ lệ ngày khớp", "AUROC ngày khớp", "Accuracy ngày khớp", "Tỷ lệ ngày lệch",
                  "AUROC ngày lệch", "Accuracy ngày lệch"], rows), ""]

    # 4. Tín hiệu không gian
    md += ["## 4. Thêm tín hiệu không gian", "",
           "Nhóm cột mới: " + "; ".join("%s (%d cột: %s)" % (g, len(c), ", ".join(c) if g != "toan_mang" else "r_<trạm>, dp_<trạm>")
                              for g, c in R["groups"].items()) + ".",
           "", "Ba trạm gần nhất: " + "; ".join("%s: %s" % (stations[k].name, ", ".join(stations[b].name for b in v))
                                               for k, v in R["near"].items()) + ".", ""]
    rows = []
    for k, e in R["experiments"].items():
        rows.append([LABEL[k], e["n_features"], f(e["auroc"]), ci(e["auroc_ci"]), f(e["brier"], 4), f(e["brier_skill"]),
                     pct(e["accuracy_at_0.5"]), pct(e["precision_0.5"]), pct(e["recall_0.5"]), f(e["f1_0.5"]),
                     f(e["thr_f1_valid"], 2), f(e["f1_thr"]), pct(e["accuracy_thr"]), e["calibrator"],
                     f(e["valid_brier"], 4)])
    md += [table(["Bộ feature", "Số cột", "AUROC", "Khoảng tin cậy AUROC", "Brier", "Brier skill",
                  "Accuracy (0.5)", "Precision (0.5)", "Recall (0.5)", "F1 (0.5)", "Ngưỡng F1 chọn trên 2021",
                  "F1 (ngưỡng đó)", "Accuracy (ngưỡng đó)", "Bộ hiệu chỉnh", "Brier 2021 (dùng để chọn)"],
                 rows), "",
           "Hiệu và mức tăng trong mọi bảng tính trên số chưa làm tròn, nên có thể lệch 0.001 so với phép trừ hai số đã "
           "làm tròn.", "",
           table(["Bộ feature", "Hiệu AUROC so với gốc", "Khoảng tin cậy", "Hiệu Brier so với gốc", "Khoảng tin cậy"],
                 [[LABEL[k], f(e["d_auroc"]), ci(e["d_auroc_ci"]), f(e["d_brier"], 4), ci(e["d_brier_ci"], 4)]
                  for k, e in R["experiments"].items() if k != "goc"]), "",
           "Theo miền và theo trạm, gốc so với %s:" % LABEL[best], "",
           table(["Miền", "Số mẫu test", "AUROC gốc", "AUROC mới"],
                 [[x["region"], f"{x['n']:,}", f(x["auroc_goc"]), f(x["auroc_moi"])] for x in R["per_region"]]), "",
           table(["Trạm", "Số mẫu test", "AUROC gốc", "AUROC mới", "Mức tăng AUROC", "Accuracy gốc", "Accuracy mới"],
                 [[x["name"], f"{x['n']:,}", f(x["auroc_goc"]), f(x["auroc_moi"]), f(x["auroc_moi"] - x["auroc_goc"]),
                   pct(x["acc_goc"]), pct(x["acc_moi"])] for x in R["per_station"]]), "",
           "Tầm quan trọng hoán vị của %s trên 2021 (Brier tăng thêm khi xáo trộn một cột):" % LABEL[best], "",
           table(["Feature", "Brier tăng thêm"],
                 [[fname(x["feature"], stations), f(x["brier_increase"], 4)] for x in R["importance_valid"]]), ""]

    md += ["Kiểm tra thêm: cùng hai bộ feature với Logistic Regression (C chọn theo Brier trên 2021):", "",
           table(["Bộ feature", "C", "AUROC", "Brier"],
                 [[LABEL[k], f(v["C"], 3), f(v["auroc"]), f(v["brier"], 4)] for k, v in R["lr_check"].items()]), "",
           "Từng năm của test set, Gradient Boosting (2025 chỉ có một phần năm):", "",
           table(["Năm", "Số mẫu", "AUROC gốc", "AUROC mới", "Mức tăng"],
                 [[x["year"], f"{x['n']:,}", f(x["auroc_goc"]), f(x["auroc_moi"]), f(x["auroc_moi"] - x["auroc_goc"])]
                  for x in R["by_year"]]), ""]

    # 5. Theo lượng mưa thật
    md += ["## 5. Theo lượng mưa thật của ngày đích (test)", "",
           table(["Lượng mưa đo được", "Số ngày", "Tỷ lệ", "Báo mưa (gốc)", "Báo mưa (mới)", "Xác suất TB (gốc)",
                  "Xác suất TB (mới)"],
                 [[g["bin"], f"{g['n']:,}", pct(g["share"]), pct(g["pred_rain_0.5"]), pct(n["pred_rain_0.5"]),
                   f(g["mean_p"]), f(n["mean_p"])] for g, n in zip(R["by_amount"]["goc"], R["by_amount"][best])]), ""]

    # 6. Mẫu thật
    pb = "p_" + best
    hn = P[(P["station"] == "ha-noi") & (P["date"] >= "2023-01-01") & P["gauge_mm_d1"].notna()].sort_values("date")
    win = None
    for i in range(len(hn) - 13):
        w = hn.iloc[i:i + 14]
        if (w["date"].diff().dropna() == pd.Timedelta(days=1)).all() and 6 <= w["y"].sum() <= 8:
            win = w
            break
    md += ["## 6. Mẫu thật", "",
           "Hà Nội (trạm HA DONG), 14 ngày liên tiếp đầu tiên của năm 2023 có từ 6 đến 8 ngày mưa. Báo mưa khi xác suất "
           "từ 50%.", "",
           table(["Ngày đích", "Mưa đo được (mm)", "Xác suất (gốc)", "Kết quả (gốc)", "Xác suất (mới)", "Kết quả (mới)"],
                 [[r.date.strftime("%Y-%m-%d"), f(r.gauge_mm_d1, 1), pct(r.p_goc), outcome(r.p_goc, r.y),
                   pct(getattr(r, pb)), outcome(getattr(r, pb), r.y)] for r in win.itertuples()]), "",
           "Đúng: gốc %d trên 14 ngày, mới %d trên 14 ngày." % (
               sum(outcome(r.p_goc, r.y).startswith("Đúng") for r in win.itertuples()),
               sum(outcome(getattr(r, pb), r.y).startswith("Đúng") for r in win.itertuples())), ""]
    g = P[P["date"] >= "2023-01-01"].groupby("date").agg(n=("y", "size"), mua=("y", "sum"))
    day = g[(g["n"] == len(stations)) & g["mua"].between(5, 9)].index[0]
    dd = P[P["date"] == day]
    order = list(stations)
    dd = dd.set_index("station").loc[order].reset_index()
    md += ["Ngày đầu tiên của năm 2023 mà cả 14 trạm có số đo và từ 5 đến 9 trạm mưa: %s." % day.strftime("%Y-%m-%d"), "",
           table(["Trạm", "Mưa đo được (mm)", "Xác suất (gốc)", "Kết quả (gốc)", "Xác suất (mới)", "Kết quả (mới)"],
                 [[stations[r.station].name, f(r.gauge_mm_d1, 1), pct(r.p_goc), outcome(r.p_goc, r.y),
                   pct(getattr(r, pb)), outcome(getattr(r, pb), r.y)] for r in dd.itertuples()]), "",
           "Đúng: gốc %d trên 14 trạm, mới %d trên 14 trạm." % (
               sum(outcome(r.p_goc, r.y).startswith("Đúng") for r in dd.itertuples()),
               sum(outcome(getattr(r, pb), r.y).startswith("Đúng") for r in dd.itertuples())), ""]

    # Ví dụ tín hiệu láng giềng: ngày test của Hà Nội mà bộ mới sửa đúng một lần bỏ sót của bộ gốc, chênh lớn nhất.
    near = R["near"]["ha-noi"]
    fix = hn[(hn["y"] == 1) & (hn["p_goc"] < 0.5) & (hn[pb] >= 0.5)].copy()
    rows, example = [], {}
    if len(fix):
        fix["gain"] = fix[pb] - fix["p_goc"]
        ex = fix.sort_values("gain", ascending=False).iloc[0]
        dD = ex["date_d"]
        own = load_daily("ha-noi", ROOT / "data").loc[dD]
        example = {"date_d": dD.strftime("%Y-%m-%d"), "date": ex["date"].strftime("%Y-%m-%d"),
                   "gauge": f(ex["gauge_mm_d1"], 1), "p_goc": pct(ex["p_goc"]), "p_moi": pct(ex[pb])}
        rows.append(["Hà Nội (chính trạm)", f(own["e_rain_mm"], 1)])
        for b in near:
            rows.append([stations[b].name, f(load_daily(b, ROOT / "data").loc[dD, "e_rain_mm"], 1)])
        md += ["Ví dụ tín hiệu láng giềng: trong các ngày test của Hà Nội từ 2023, ngày bộ mới sửa một lần bỏ sót của bộ gốc "
               "với chênh xác suất lớn nhất. Ngày D %s, ngày đích %s, mưa đo được %s mm, xác suất gốc %s, xác suất mới %s." % (
                   dD.strftime("%Y-%m-%d"), ex["date"].strftime("%Y-%m-%d"), f(ex["gauge_mm_d1"], 1), pct(ex["p_goc"]),
                   pct(ex[pb])), "",
               table(["Mưa lưới ngày D tại", "mm"], rows), ""]
    # Mẫu đầu vào thật: 3 ngày D đầu của cửa sổ Hà Nội, dòng thô và đúng 23 cột mô hình nhận.
    days = [win["date_d"].iloc[i] for i in range(3)]
    st_hn = stations["ha-noi"]
    daily = load_daily("ha-noi", ROOT / "data")
    raw_cols = [("e_t_mean", "Nhiệt độ TB (°C)", 1), ("e_rh", "Độ ẩm (%)", 0), ("e_p", "Áp suất (hPa)", 1),
                ("e_cloud", "Mây (%)", 0), ("e_w_mean", "Gió TB (km/h)", 1), ("e_w_max", "Gió max (km/h)", 1),
                ("e_rain_mm", "Mưa lưới (mm)", 1), ("gauge_mm", "Mưa đo ngày D (nhãn của ngày D-1)", 1)]
    raw_rows = [[x.strftime("%Y-%m-%d")] + [f(daily.loc[x, c], nd) for c, _, nd in raw_cols] for x in days]
    X, yy, dts = make_xy(daily, "era5", 1, 1.0, geo=(st_hn.lat, st_hn.lon))
    lab = pd.Series(yy, index=dts)
    feat_rows = [[FEAT_SAMPLE.get(c, c)] + [f(X.loc[x, c], 3 if c in ("doy_s", "doy_c", "lat", "lon") else 1)
                                            for x in days] for c in X.columns]
    feat_rows.append(["Nhãn: mưa từ 1 mm ngày D+1"] + [str(int(lab.loc[x])) for x in days])
    md += ["Dòng dữ liệu thô của Hà Nội ba ngày D đầu cửa sổ:", "",
           table(["Ngày"] + [n for _, n, _ in raw_cols], raw_rows), "",
           "Cùng ba ngày, đúng 23 cột mô hình nhận và nhãn:", "",
           table(["Feature"] + [x.strftime("%Y-%m-%d") for x in days], feat_rows), ""]
    mau = {"window": [[r.date.strftime("%Y-%m-%d"), f(r.gauge_mm_d1, 1), pct(r.p_goc), outcome(r.p_goc, r.y),
                       pct(getattr(r, pb)), outcome(getattr(r, pb), r.y)] for r in win.itertuples()],
           "day": day.strftime("%Y-%m-%d"),
           "day_rows": [[stations[r.station].name, f(r.gauge_mm_d1, 1), pct(r.p_goc), outcome(r.p_goc, r.y),
                         pct(getattr(r, pb)), outcome(getattr(r, pb), r.y)] for r in dd.itertuples()],
           "raw_head": ["Ngày"] + [n for _, n, _ in raw_cols], "raw_rows": raw_rows,
           "feat_head": ["Feature"] + [x.strftime("%Y-%m-%d") for x in days], "feat_rows": feat_rows,
           "neighbour_rows": rows, "neighbour_example": example,
           "importance": [[fname(x["feature"], stations), f(x["brier_increase"], 4)] for x in R["importance_valid"]]}
    (d / "mau.json").write_text(json.dumps(mau, ensure_ascii=False, indent=1), encoding="utf-8")
    (d / "ket_qua.md").write_text("\n".join(md), encoding="utf-8")
    print(d / "ket_qua.md")


if __name__ == "__main__":
    main()
