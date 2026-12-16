"""Kiểm thử phần dữ liệu: nạp dữ liệu, đặc trưng theo lịch, nhãn theo horizon và ngưỡng, chia thời gian, tập gộp."""
import gzip
import json

import numpy as np
import pandas as pd
import pytest

from raincast import contract
from raincast.contract import FEATURES, GEO_FEATURES, Station
from raincast.data import DAILY_COLUMNS, load_daily, load_stations
from raincast.features import build_features, make_xy
from raincast.splits import leave_one_station_out, pooled_dataset, split_masks


# ---------------------------------------------------------------- tiện ích

def _write_daily(folder, key, df):
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / ("daily_%s.csv.gz" % key), "wt", encoding="utf-8") as f:
        df.to_csv(f, float_format="%.3f")


def _small_daily(dates, gauge, seed=0):
    """Khung nhỏ có số dễ kiểm tay: e_rain_mm = 10*i, e_p = 1000 + i, e_rh = 50 + i, ... với i là số thứ tự ngày lịch."""
    idx = pd.DatetimeIndex(pd.to_datetime(dates), name="date")
    base = pd.Timestamp(idx[0])
    i = np.array([(d - base).days for d in idx], dtype=float)
    d = pd.DataFrame(index=idx)
    d["e_t_mean"] = 20 + i
    d["e_t_max"] = 25 + i
    d["e_t_min"] = 15 + i
    d["e_rh"] = 50 + i
    d["e_p"] = 1000 + i
    d["e_cloud"] = 30 + i
    d["e_w_mean"] = 5 + i
    d["e_w_max"] = 9 + i
    d["e_rain_mm"] = 10 * i
    d["nwp_d1_mm"] = np.nan
    d["gauge_mm"] = np.asarray(gauge, dtype=float)
    return d


# ---------------------------------------------------------------- data.py

def test_load_stations_and_daily_on_synthetic(synthetic_data_dir):
    sts = load_stations(synthetic_data_dir)
    assert [s.key for s in sts] == ["syn-a", "syn-b", "syn-c"]
    assert all(isinstance(s, Station) for s in sts)
    assert isinstance(sts[0].lat, float) and sts[0].region == "Bắc"
    d = load_daily("syn-a", synthetic_data_dir)
    assert isinstance(d.index, pd.DatetimeIndex) and d.index.name == "date"
    assert d.index.is_monotonic_increasing and d.index.is_unique
    for c in DAILY_COLUMNS:
        assert c in d.columns and d[c].dtype == np.float64
    assert len(d) == 5844


def test_load_stations_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_data.py"):
        load_stations(tmp_path)


def test_load_stations_uses_env_default(tmp_path, monkeypatch, synthetic_data_dir):
    monkeypatch.setenv("RAINCAST_DATA", str(synthetic_data_dir))
    assert len(load_stations()) == 3
    assert len(load_daily("syn-b")) == 5844


def test_load_daily_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_data.py"):
        load_daily("khong-co", tmp_path)


def test_load_daily_rejects_bad_key(tmp_path):
    with pytest.raises(ValueError):
        load_daily("../stations", tmp_path)


def test_load_daily_missing_column_named(tmp_path):
    d = _small_daily(pd.date_range("2020-01-01", periods=5), [0, 1, 2, 3, 4])
    _write_daily(tmp_path, "thieu", d.drop(columns=["e_cloud", "gauge_mm"]))
    with pytest.raises(ValueError) as ei:
        load_daily("thieu", tmp_path)
    assert "e_cloud" in str(ei.value) and "gauge_mm" in str(ei.value)


def test_load_daily_rejects_unsorted_or_duplicate(tmp_path):
    d = _small_daily(pd.date_range("2020-01-01", periods=5), [0, 1, 2, 3, 4])
    _write_daily(tmp_path, "lon-xon", d.iloc[[1, 0, 2, 3, 4]])
    with pytest.raises(ValueError):
        load_daily("lon-xon", tmp_path)
    _write_daily(tmp_path, "trung", pd.concat([d, d.iloc[[2]]]).sort_index())
    with pytest.raises(ValueError):
        load_daily("trung", tmp_path)


def test_load_daily_rejects_wrong_index_name(tmp_path):
    d = _small_daily(pd.date_range("2020-01-01", periods=5), [0, 1, 2, 3, 4])
    d.index.name = "ngay"
    _write_daily(tmp_path, "ten-sai", d)
    with pytest.raises(ValueError):
        load_daily("ten-sai", tmp_path)


def test_load_stations_ignores_extra_fields(tmp_path):
    (tmp_path / "stations.json").write_text(json.dumps([
        {"key": "x", "name": "X", "region": "Nam", "lat": 10, "lon": 106, "ghcn": "G", "noaa_name": "XX",
         "days": 3, "gauge_days": 2}]), encoding="utf-8")
    (s,) = load_stations(tmp_path)
    assert s.key == "x" and s.lat == 10.0 and s.gauge_first is None
    (tmp_path / "stations.json").write_text(json.dumps([{"key": "x", "name": "X"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_stations(tmp_path)


# ---------------------------------------------------------------- features.py

def test_build_features_columns_and_index(daily_syn):
    F = build_features(daily_syn, "era5")
    assert list(F.columns) == FEATURES
    assert F.index.equals(daily_syn.index)
    assert F.index.name == "date"
    # Hai dòng đầu thiếu đặc trưng trễ, phần còn lại đủ (dữ liệu giả không thiếu ERA5).
    assert F.iloc[:2].isna().any(axis=1).all()
    assert not F.iloc[2:].isna().any().any()
    with pytest.raises(ValueError):
        build_features(daily_syn, "gauge")
    with pytest.raises(ValueError):
        build_features(daily_syn, "live")


def test_build_features_does_not_need_gauge(daily_syn):
    live_like = daily_syn[[c for c in daily_syn.columns if c.startswith("e_")]].iloc[-5:]
    F = build_features(live_like)
    assert list(F.columns) == FEATURES and len(F) == 5
    assert not F.iloc[-1].isna().any()


def test_build_features_missing_core_column(daily_syn):
    with pytest.raises(ValueError, match="e_rh"):
        build_features(daily_syn.drop(columns=["e_rh"]))


def test_lags_follow_calendar_with_gap():
    # 10 ngày lịch, bỏ hẳn dòng 2020-01-05 (chỉ số i = 4).
    full = pd.date_range("2020-01-01", periods=10, freq="D")
    d = _small_daily(full, np.arange(10.0))
    gapped = d.drop(index=pd.Timestamp("2020-01-05"))
    F = build_features(gapped)
    assert F.index.equals(pd.DatetimeIndex(full, name="date"))  # lịch đủ ngày, ngày thiếu thành NaN
    assert np.isnan(F.loc["2020-01-05", "rain_mm"]) and np.isnan(F.loc["2020-01-05", "p"])
    # 2020-01-06 (i=5): trễ 1 là ngày thiếu, trễ 2 là 2020-01-04 (i=3), không phải dòng liền trước trong file.
    r = F.loc["2020-01-06"]
    assert r["rain_mm"] == 50.0
    assert np.isnan(r["rain_mm_l1"]) and np.isnan(r["p_l1"]) and np.isnan(r["dp"])
    assert r["rain_mm_l2"] == 30.0 and r["p_l2"] == 1003.0 and r["rh_l2"] == 53.0
    assert r["t_mean_l2"] == 23.0 and r["cloud_l2"] == 33.0
    assert np.isnan(r["rain_3d"])
    # 2020-01-07 (i=6): trễ 1 là i=5, trễ 2 là ngày thiếu.
    r = F.loc["2020-01-07"]
    assert r["rain_mm_l1"] == 50.0 and r["p_l1"] == 1005.0 and r["dp"] == pytest.approx(1.0)
    assert np.isnan(r["rain_mm_l2"]) and np.isnan(r["rain_3d"])
    # 2020-01-08 (i=7): đủ cả ba ngày.
    r = F.loc["2020-01-08"]
    assert r["rain_mm_l1"] == 60.0 and r["rain_mm_l2"] == 50.0
    assert r["rain_3d"] == pytest.approx(70 + 60 + 50)
    assert r["t_mean_l1"] == 26.0 and r["cloud_l1"] == 36.0 and r["rh_l1"] == 56.0
    # Ngày trong năm: 2020-01-08 là ngày 8.
    assert r["doy_s"] == pytest.approx(np.sin(2 * np.pi * 8 / 365.25))
    assert r["doy_c"] == pytest.approx(np.cos(2 * np.pi * 8 / 365.25))


def test_nan_inside_value_propagates_only_to_dependent_rows():
    full = pd.date_range("2021-03-01", periods=8, freq="D")
    d = _small_daily(full, np.zeros(8))
    d.loc[full[4], "e_p"] = np.nan  # chỉ khí áp ngày i=4 thiếu
    F = build_features(d)
    assert np.isnan(F.loc[full[4], "p"]) and np.isnan(F.loc[full[4], "dp"])
    assert np.isnan(F.loc[full[5], "p_l1"]) and np.isnan(F.loc[full[5], "dp"])
    assert np.isnan(F.loc[full[6], "p_l2"]) and not np.isnan(F.loc[full[6], "dp"])
    assert F.loc[full[4], "rain_mm"] == 40.0 and F.loc[full[4], "rain_3d"] == pytest.approx(40 + 30 + 20)
    assert not F.loc[full[7]].isna().any()


def test_no_future_leakage_by_truncation(daily_syn):
    F_full = build_features(daily_syn)
    for cutoff in ["2013-06-15", "2016-01-01", "2019-12-31"]:
        trunc = daily_syn.loc[:cutoff]
        F_trunc = build_features(trunc)
        pd.testing.assert_frame_equal(F_full.loc[:cutoff], F_trunc)
        # Đổi toàn bộ số liệu sau mốc cũng không làm thay đổi đặc trưng đến mốc.
        noisy = daily_syn.copy()
        after = noisy.index > pd.Timestamp(cutoff)
        noisy.loc[after, [c for c in noisy.columns if c.startswith("e_")]] = 999.0
        pd.testing.assert_frame_equal(build_features(noisy).loc[:cutoff], F_full.loc[:cutoff])


def test_make_xy_hand_checked_targets():
    # 10 ngày; gauge của từng ngày i (một ngày thiếu ở i=6). Đặc trưng đủ từ i=2.
    gauge = [0.0, 0.0, 0.5, 1.0, 12.0, 30.0, np.nan, 9.9, 10.0, 0.0]
    full = pd.date_range("2022-05-01", periods=10, freq="D")
    d = _small_daily(full, gauge)
    expected = {}
    for h in (1, 2, 3):
        for thr in (1.0, 10.0):
            rows = [i for i in range(2, 10) if i + h < 10 and not np.isnan(gauge[i + h])]
            expected[(h, thr)] = (rows, [int(gauge[i + h] >= thr) for i in rows])
    # Kiểm tay vài giá trị để chắc phép tính kỳ vọng ở trên đúng nghĩa:
    assert expected[(1, 1.0)] == ([2, 3, 4, 6, 7, 8], [1, 1, 1, 1, 1, 0])
    assert expected[(1, 10.0)] == ([2, 3, 4, 6, 7, 8], [0, 1, 1, 0, 1, 0])
    assert expected[(2, 1.0)] == ([2, 3, 5, 6, 7], [1, 1, 1, 1, 0])
    assert expected[(3, 10.0)] == ([2, 4, 5, 6], [1, 0, 1, 0])
    for (h, thr), (rows, ys) in expected.items():
        X, y, dates = make_xy(d, "era5", h, thr)
        assert list(X.columns) == FEATURES
        assert list(dates) == [full[i] for i in rows], (h, thr)
        assert X.index.equals(dates)
        assert y.dtype.kind == "i" and set(np.unique(y)) <= {0, 1}
        assert list(y) == ys, (h, thr)
        # Đặc trưng là của ngày D, không phải ngày D+h.
        assert list(X["rain_mm"]) == [10.0 * i for i in rows]


def test_make_xy_gap_in_rows_uses_calendar_shift():
    # Bỏ hẳn dòng i=5: nhãn của ngày i=4 với h=1 phải thiếu (không lấy ngày i=6).
    full = pd.date_range("2022-05-01", periods=10, freq="D")
    gauge = [float(i) for i in range(10)]
    d = _small_daily(full, gauge).drop(index=full[5])
    X, y, dates = make_xy(d, "era5", 1, 5.0)
    assert full[4] not in dates
    # i=6, 7 thiếu đặc trưng trễ vì ngày i=5 không có; i=8 đủ; i=9 không có nhãn.
    assert list(dates) == [full[2], full[3], full[8]]
    assert list(y) == [0, 0, 1]
    X3, y3, d3 = make_xy(d, "era5", 3, 5.0)
    # i=2 nhắm ngày i=5 (thiếu) nên bị bỏ; i=3 nhắm i=6 (6 >= 5); i=4 nhắm i=7 (7 >= 5).
    assert list(d3) == [full[3], full[4]] and list(y3) == [1, 1]


def test_make_xy_dropping_rule_and_geo(daily_syn):
    X, y, dates = make_xy(daily_syn, "era5", 1, 1.0)
    assert not X.isna().any().any()
    assert len(X) == len(y) == len(dates)
    g = daily_syn["gauge_mm"]
    target = g.shift(-1)  # daily_syn đủ ngày nên dịch theo dòng cũng là dịch theo lịch
    expected_keep = target.notna() & build_features(daily_syn).notna().all(axis=1)
    assert len(X) == int(expected_keep.sum())
    assert np.array_equal(y, (target[expected_keep] >= 1.0).astype(int).values)
    Xg, yg, dg = make_xy(daily_syn, "era5", 1, 1.0, geo=(21.0, 105.8))
    assert list(Xg.columns) == FEATURES + GEO_FEATURES
    assert (Xg["lat"] == 21.0).all() and (Xg["lon"] == 105.8).all()
    assert np.array_equal(yg, y) and dg.equals(dates)
    with pytest.raises(ValueError):
        make_xy(daily_syn, "era5", 0, 1.0)
    with pytest.raises(ValueError):
        make_xy(daily_syn, "ecmwf", 1, 1.0)
    with pytest.raises(ValueError):
        make_xy(daily_syn.drop(columns=["gauge_mm"]), "era5", 1, 1.0)


# ---------------------------------------------------------------- splits.py

def test_split_masks_boundaries_and_unsorted():
    dates = pd.to_datetime(["2021-01-01", "2020-12-31", "2022-01-01", "2021-12-31", "2010-01-01",
                            "2025-12-30", "2021-06-15", "2020-12-31"])
    m = split_masks(dates)
    assert set(m) == {"train", "valid", "test"}
    assert list(m["train"]) == [False, True, False, False, True, False, False, True]
    assert list(m["valid"]) == [True, False, False, True, False, False, True, False]
    assert list(m["test"]) == [False, False, True, False, False, True, False, False]
    total = m["train"].astype(int) + m["valid"].astype(int) + m["test"].astype(int)
    assert (total == 1).all()
    for v in m.values():
        assert v.dtype == bool and len(v) == len(dates)
    # Chấp nhận mảng numpy và danh sách chuỗi.
    m2 = split_masks(np.array(dates.values))
    assert all(np.array_equal(m[k], m2[k]) for k in m)
    m3 = split_masks(["2020-12-31", "2021-01-01"])
    assert list(m3["train"]) == [True, False] and list(m3["valid"]) == [False, True]


def test_split_constants_match_contract():
    assert contract.TRAIN_END == "2020-12-31" and contract.TEST_START == "2022-01-01"


def test_pooled_dataset_synthetic(synthetic_data_dir):
    sts = load_stations(synthetic_data_dir)
    ds = pooled_dataset(sts, "era5", 1, 1.0, data_dir=synthetic_data_dir)
    assert list(ds.X.columns) == FEATURES + GEO_FEATURES
    n = len(ds.X)
    assert len(ds.y) == len(ds.dates) == len(ds.station) == n
    assert ds.X.index.equals(pd.RangeIndex(n))
    assert set(np.unique(ds.station)) == {"syn-a", "syn-b", "syn-c"}
    assert ds.y.dtype.kind == "i" and set(np.unique(ds.y)) == {0, 1}
    # Sắp theo ngày rồi theo trạm.
    order = pd.DataFrame({"d": ds.dates, "s": ds.station})
    assert order.equals(order.sort_values(["d", "s"]).reset_index(drop=True))
    # Từng trạm khớp make_xy riêng, đúng lat, lon.
    for st in sts:
        sel = ds.station == st.key
        X, y, dates = make_xy(load_daily(st.key, synthetic_data_dir), "era5", 1, 1.0, geo=(st.lat, st.lon))
        assert sel.sum() == len(X)
        assert np.array_equal(ds.y[sel], y)
        assert pd.DatetimeIndex(ds.dates[sel]).equals(pd.DatetimeIndex(dates))
        np.testing.assert_allclose(ds.X.loc[sel, FEATURES].values, X[FEATURES].values)
        assert (ds.X.loc[sel, "lat"] == st.lat).all() and (ds.X.loc[sel, "lon"] == st.lon).all()
    # Mặt nạ.
    tot = sum(ds.masks[k].astype(int) for k in ("train", "valid", "test"))
    assert (tot == 1).all()
    assert (ds.dates[ds.masks["valid"]].year == 2021).all()
    assert ds.dates[ds.masks["train"]].max() <= pd.Timestamp("2020-12-31")
    assert ds.dates[ds.masks["test"]].min() >= pd.Timestamp("2022-01-01")
    # Nhận khóa chuỗi thay cho Station.
    ds2 = pooled_dataset(["syn-c", "syn-a"], "era5", 2, 10.0, data_dir=synthetic_data_dir)
    assert set(np.unique(ds2.station)) == {"syn-a", "syn-c"}
    with pytest.raises(ValueError):
        pooled_dataset(["khong-co"], "era5", 1, 1.0, data_dir=synthetic_data_dir)
    with pytest.raises(ValueError):
        pooled_dataset([], "era5", 1, 1.0, data_dir=synthetic_data_dir)


def test_leave_one_station_out(synthetic_data_dir):
    sts = load_stations(synthetic_data_dir)
    folds = leave_one_station_out(sts)
    assert folds == [("syn-a", ["syn-b", "syn-c"]), ("syn-b", ["syn-a", "syn-c"]),
                     ("syn-c", ["syn-a", "syn-b"])]
    assert leave_one_station_out(["a", "b"]) == [("a", ["b"]), ("b", ["a"])]
    with pytest.raises(ValueError):
        leave_one_station_out(["a", "a"])


# ---------------------------------------------------------------- dữ liệu thật

def test_real_data(real_data_dir):
    sts = load_stations(real_data_dir)
    assert len(sts) == 14
    lines = []
    for st in sts:
        d = load_daily(st.key, real_data_dir)
        assert d.index.min() >= pd.Timestamp("2010-01-01")
        # ERA5 đủ ngày, không có dòng trống ở các cột đặc trưng lõi.
        assert len(d) == len(pd.date_range(d.index.min(), d.index.max(), freq="D"))
        cov = d["gauge_mm"].notna().mean()
        lines.append("coverage %s = %.4f (%d/%d ngày)" % (st.key, cov, d["gauge_mm"].notna().sum(), len(d)))
    ds = pooled_dataset(sts, "era5", 1, 1.0, data_dir=real_data_dir)
    for k in ("train", "valid", "test"):
        assert ds.masks[k].sum() > 0
        lines.append("pooled h1 thr1 rows %s = %d" % (k, int(ds.masks[k].sum())))
    for thr in (1.0, 10.0, 25.0):
        dt = pooled_dataset(sts, "era5", 1, thr, data_dir=real_data_dir)
        assert len(dt.y) == len(ds.y)
        lines.append("pos rate h1 thr%g all = %.4f; train %.4f valid %.4f test %.4f" % (
            thr, dt.y.mean(), dt.y[dt.masks["train"]].mean(), dt.y[dt.masks["valid"]].mean(),
            dt.y[dt.masks["test"]].mean()))
    for h in (1, 3):
        dh = pooled_dataset(sts, "era5", h, 1.0, data_dir=real_data_dir)
        te = dh.masks["test"]
        counts = pd.Series(dh.station[te]).value_counts()
        lines.append("test rows h%d per station = %s" % (
            h, ", ".join("%s:%d" % (s.key, int(counts.get(s.key, 0))) for s in sts)))
    print("\n".join(lines))
