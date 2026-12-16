"""Kiểm thử raincast/models.py và raincast/calibration.py trên dữ liệu giả (không cần dữ liệu thật, không ghi vào repo)."""
import time

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from conftest import make_daily
from raincast.calibration import (IsotonicCalibrator, PlattCalibrator, make_calibrator,
                                  reliability_bins)
from raincast.contract import CORE_FEATURES, FEATURES, GEO_FEATURES, LAG_BASES, MODEL_KINDS, Forecaster
from raincast.models import (Climatology, LogReg, MarkovChain, PersistenceRain, doy_from_features,
                             make_model, month_from_doy)

LEARNED = ("lr", "gbm", "mlp")


# ------------------------------------------------------------------------------------------------------------
# Dữ liệu giả: dựng lại đặc trưng của hợp đồng từ make_daily, độc lập với raincast.features
# ------------------------------------------------------------------------------------------------------------

def _features(daily):
    d = daily.asfreq("D")          # chỉ số ngày liên tục, dịch theo lịch
    f = pd.DataFrame({c: d["e_" + c] for c in CORE_FEATURES}, index=d.index)
    for k in (1, 2):
        for b in LAG_BASES:
            f["%s_l%d" % (b, k)] = f[b].shift(k)
    f["dp"] = f["p"] - f["p_l1"]
    f["rain_3d"] = f["rain_mm"] + f["rain_mm_l1"] + f["rain_mm_l2"]
    doy = d.index.day_of_year.to_numpy()
    f["doy_s"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_c"] = np.cos(2 * np.pi * doy / 365.25)
    return f[FEATURES], d


def _xy(seed=0, horizon=1, threshold=1.0, geo=None):
    f, d = _features(make_daily(seed=seed))
    target = d["gauge_mm"].shift(-horizon)
    ok = f.notna().all(axis=1) & target.notna()
    X = f[ok].copy()
    if geo is not None:
        X["lat"], X["lon"] = geo
    y = (target[ok] >= threshold).astype(int).to_numpy()
    return X, y


def _brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def _ece(y, p, n_bins=10):
    bins = reliability_bins(y, p, n_bins)
    n = sum(b["n"] for b in bins)
    return sum(b["n"] / n * abs(b["p_mean"] - b["obs_rate"]) for b in bins)


@pytest.fixture(scope="module")
def split():
    X, y = _xy(seed=0)
    cut = int(len(X) * 0.7)           # theo thời gian, không xáo trộn
    return X.iloc[:cut], y[:cut], X.iloc[cut:], y[cut:]


@pytest.fixture(scope="module")
def fitted(split):
    Xtr, ytr, _, _ = split
    return {k: make_model(k).fit(Xtr, ytr) for k in MODEL_KINDS}


# ------------------------------------------------------------------------------------------------------------
# Mô hình
# ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_protocol_shape_range(kind, fitted, split):
    m = fitted[kind]
    _, _, Xte, _ = split
    assert isinstance(m, Forecaster)
    assert m.name == kind
    p = m.predict_proba(Xte)
    assert isinstance(p, np.ndarray) and p.shape == (len(Xte),)
    assert np.all(np.isfinite(p)) and p.min() >= 0 and p.max() <= 1


@pytest.mark.parametrize("kind", [k for k in MODEL_KINDS if k != "climatology"])
def test_beats_climatology_on_holdout(kind, fitted, split):
    _, _, Xte, yte = split
    b_clim = _brier(yte, fitted["climatology"].predict_proba(Xte))
    b = _brier(yte, fitted[kind].predict_proba(Xte))
    assert b < b_clim, "%s Brier %.4f không tốt hơn khí hậu %.4f" % (kind, b, b_clim)


def test_climatology_beats_constant_on_strong_season():
    # mùa trong make_daily yếu (hệ số 0.3) nên ở đó khí hậu có thể thua hằng số; ở đây cài mùa mạnh
    rng = np.random.RandomState(5)
    idx = pd.date_range("2010-01-01", "2019-12-31", freq="D")
    doy = idx.day_of_year.to_numpy()
    X = pd.DataFrame(rng.randn(len(idx), len(FEATURES)), index=idx, columns=FEATURES)
    X["doy_s"], X["doy_c"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    y = (rng.rand(len(idx)) < 0.45 + 0.35 * np.sin(2 * np.pi * (doy - 120) / 365.25)).astype(int)
    tr = idx.year <= 2016
    m = Climatology().fit(X[tr], y[tr])
    b_const = _brier(y[~tr], np.full((~tr).sum(), y[tr].mean()))
    assert _brier(y[~tr], m.predict_proba(X[~tr])) < b_const


def test_doy_recovery_and_month():
    idx = pd.date_range("2012-01-01", "2013-12-31", freq="D")   # có năm nhuận
    doy = idx.day_of_year.to_numpy()
    rec = doy_from_features(np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25))
    expect = np.where(doy == 366, 1, doy)
    np.testing.assert_array_equal(rec, expect)
    non_leap = idx[idx.year == 2013]
    np.testing.assert_array_equal(month_from_doy(rec[idx.year == 2013]), non_leap.month.to_numpy())
    assert doy_from_features([np.nan], [1.0])[0] == 0


def test_climatology_window_and_rates():
    # nhãn 1 đúng vào các ngày 100 đến 120 mỗi năm; cửa sổ 21 ngày làm trơn quanh đó
    idx = pd.date_range("2010-01-01", "2015-12-31", freq="D")
    doy = idx.day_of_year.to_numpy()
    X = pd.DataFrame(0.0, index=idx, columns=FEATURES)
    X["doy_s"], X["doy_c"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    y = ((doy >= 100) & (doy <= 120)).astype(int)
    m = Climatology().fit(X, y)
    r = m.daily_rates()
    assert r.shape == (367,)
    assert r[110] == pytest.approx(1.0, abs=0.02)
    assert r[20] == 0.0 and r[300] == 0.0
    assert r[95] == pytest.approx(6 / 21, abs=0.01)   # cửa sổ ngày 85 đến 105: 6 trên 21 ngày có nhãn 1
    assert r[366] == r[1]
    assert r[0] == pytest.approx(y.mean())
    p = m.predict_proba(X)
    np.testing.assert_allclose(p, r[np.where(doy == 366, 1, doy)])


def test_persistence_rates(split):
    Xtr, ytr, Xte, _ = split
    m = PersistenceRain().fit(Xtr, ytr)
    wet = Xtr["rain_mm"].to_numpy() >= 1
    assert m.p_wet_ == pytest.approx(ytr[wet].mean())
    assert m.p_dry_ == pytest.approx(ytr[~wet].mean())
    p = m.predict_proba(Xte)
    assert set(np.unique(p)) <= {m.p_wet_, m.p_dry_}


def test_markov_laplace():
    # tháng 1 (ngày 10): ba ngày mưa hôm nay, nhãn 1,1,0 ; một ngày khô, nhãn 0
    doy = np.array([10, 10, 10, 10])
    X = pd.DataFrame(0.0, index=range(4), columns=FEATURES)
    X["doy_s"], X["doy_c"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    X["rain_mm"] = [5.0, 2.0, 1.0, 0.0]
    y = np.array([1, 1, 0, 0])
    m = MarkovChain().fit(X, y)
    p = m.predict_proba(X)
    np.testing.assert_allclose(p, [(2 + 1) / (3 + 2)] * 3 + [(0 + 1) / (1 + 2)])
    # tháng không có dữ liệu: Laplace thuần cho 0.5
    X2 = X.iloc[:1].copy()
    d = 200
    X2["doy_s"], X2["doy_c"] = np.sin(2 * np.pi * d / 365.25), np.cos(2 * np.pi * d / 365.25)
    assert m.predict_proba(X2)[0] == pytest.approx(0.5)


@pytest.mark.parametrize("kind", MODEL_KINDS)
@pytest.mark.parametrize("const", [0, 1])
def test_single_class(kind, const, split):
    Xtr, _, Xte, _ = split
    m = make_model(kind).fit(Xtr, np.full(len(Xtr), const))
    p = m.predict_proba(Xte)
    np.testing.assert_array_equal(p, np.full(len(Xte), float(const)))
    e = m.explain(Xte.iloc[:3])
    if kind == "lr":
        assert np.all(np.isfinite(e.to_numpy()))
        np.testing.assert_allclose(expit(e.sum(axis=1).to_numpy()), const, atol=1e-6)
    else:
        assert e is None


@pytest.mark.parametrize("geo", [None, (21.0, 105.8)])
def test_lr_explain_additive(geo):
    X, y = _xy(seed=3, geo=geo)
    m = LogReg().fit(X, y)
    e = m.explain(X)
    cols = FEATURES + (GEO_FEATURES if geo else [])
    assert list(e.columns) == cols + ["bias"]
    assert e.index.equals(X.index)
    s = e.sum(axis=1).to_numpy()
    np.testing.assert_allclose(s, m.decision_function(X), atol=1e-6, rtol=0)
    np.testing.assert_allclose(m.predict_proba(X), expit(s), atol=1e-12, rtol=0)
    p = m.predict_proba(X)
    np.testing.assert_allclose(s, np.log(p / (1 - p)), atol=1e-6, rtol=0)
    co = m.coefficients()
    assert list(co.columns) == ["feature", "coef"] and list(co["feature"]) == cols
    np.testing.assert_array_equal(co["coef"].to_numpy(), m.coef_)


def test_lr_matches_sklearn_pipeline(split):
    from raincast.compat import logistic_regression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Xtr, ytr, Xte, _ = split
    ref = make_pipeline(StandardScaler(), logistic_regression(0.3, max_iter=3000)).fit(Xtr.to_numpy(), ytr)
    m = LogReg().fit(Xtr, ytr)
    np.testing.assert_allclose(m.predict_proba(Xte), ref.predict_proba(Xte.to_numpy())[:, 1], atol=1e-8)


@pytest.mark.parametrize("kind", [k for k in MODEL_KINDS if k != "lr"])
def test_explain_none(kind, fitted, split):
    assert fitted[kind].explain(split[2].iloc[:5]) is None


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_joblib_roundtrip(kind, fitted, split, tmp_path):
    Xte = split[2]
    path = tmp_path / ("%s.joblib" % kind)
    joblib.dump(fitted[kind], path)
    m2 = joblib.load(path)
    np.testing.assert_array_equal(m2.predict_proba(Xte), fitted[kind].predict_proba(Xte))
    assert m2.name == kind


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_uses_only_contract_columns(kind, fitted, split):
    _, _, Xte, yte = split
    m = fitted[kind]
    p = m.predict_proba(Xte)
    leak = Xte.copy()
    leak.insert(0, "gauge_mm", yte * 50.0)        # cột lạ (rò nhãn) phải bị bỏ qua
    leak = leak[list(leak.columns[::-1])]         # đảo thứ tự cột
    np.testing.assert_array_equal(m.predict_proba(leak), p)


def test_geo_columns_used_when_present():
    X, y = _xy(seed=4, geo=(16.0, 108.2))
    for kind in LEARNED:
        m = make_model(kind).fit(X, y)
        assert m.columns_ == FEATURES + GEO_FEATURES
        with pytest.raises(ValueError):
            m.predict_proba(X[FEATURES])


def test_input_errors(split):
    Xtr, ytr, _, _ = split
    with pytest.raises(ValueError, match="thiếu"):
        make_model("lr").fit(Xtr.drop(columns=["rh"]), ytr)
    with pytest.raises(TypeError):
        make_model("lr").fit(Xtr.to_numpy(), ytr)
    with pytest.raises(ValueError):
        make_model("gbm").fit(Xtr, ytr[:-1])
    with pytest.raises(ValueError):
        make_model("markov").fit(Xtr, np.full(len(Xtr), 2))
    with pytest.raises(RuntimeError):
        make_model("mlp").predict_proba(Xtr)


@pytest.mark.parametrize("kind", LEARNED + ("climatology", "persistence", "markov"))
def test_nan_rows_handled(kind, split):
    Xtr, ytr, Xte, _ = split
    rng = np.random.RandomState(1)
    Xn, Xt = Xtr.copy(), Xte.copy()
    for c in ("rh", "cloud", "p_l1", "rain_mm"):
        Xn.loc[rng.rand(len(Xn)) < 0.05, c] = np.nan
        Xt.loc[rng.rand(len(Xt)) < 0.05, c] = np.nan
    m = make_model(kind).fit(Xn, ytr)
    p = m.predict_proba(Xt)
    assert np.all(np.isfinite(p)) and p.min() >= 0 and p.max() <= 1


def test_make_model():
    for kind in MODEL_KINDS:
        assert make_model(kind).name == kind
    with pytest.raises(ValueError) as ei:
        make_model("rf")
    for kind in MODEL_KINDS:
        assert kind in str(ei.value)
    with pytest.raises(ValueError):
        make_model("lr", gamma=1.0)
    assert make_model("lr", C=1.5).C == 1.5
    m = make_model("lr")
    assert (m.C, m.max_iter) == (0.3, 3000)
    g = make_model("gbm", max_iter=10)
    assert g.params["max_iter"] == 10 and g.params["max_depth"] == 3
    assert make_model("mlp").params["hidden_layer_sizes"] == (32, 16)


def test_gbm_runs_full_iterations(split):
    Xtr, ytr, _, _ = split
    big = pd.concat([Xtr] * 4)          # trên 10,000 dòng, chỗ mặc định "auto" sẽ bật dừng sớm
    m = make_model("gbm").fit(big, np.tile(ytr, 4))
    assert m.model_.n_iter_ == 250


def _timing_data(n=20000, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.randn(n, len(FEATURES)), columns=FEATURES)
    logit = 1.2 * X["rh"] - 0.8 * X["p"] + 0.5 * X["cloud"] - 0.3
    y = (rng.rand(n) < expit(logit)).astype(int).to_numpy()
    return X, y


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_single_row_latency(kind):
    X, y = _timing_data()
    m = make_model(kind).fit(X, y)
    row = X.iloc[[7]]
    m.predict_proba(row)
    ts = []
    for _ in range(50):
        t = time.perf_counter()
        m.predict_proba(row)
        ts.append(time.perf_counter() - t)
    assert np.median(ts) * 1000 < 5.0


def test_lr_fit_100k_under_30s():
    X, y = _timing_data(n=100000, seed=1)
    t = time.perf_counter()
    m = make_model("lr").fit(X, y)
    assert time.perf_counter() - t < 30.0
    # tín hiệu cài sẵn được học đúng chiều
    co = m.coefficients().set_index("feature")["coef"]
    assert co["rh"] > 0 and co["p"] < 0 and co["cloud"] > 0


# ------------------------------------------------------------------------------------------------------------
# Hiệu chỉnh
# ------------------------------------------------------------------------------------------------------------

def _overconfident(n=20000, seed=0):
    rng = np.random.RandomState(seed)
    p_true = rng.beta(2, 3, n)
    y = (rng.rand(n) < p_true).astype(int)
    lg = np.log(p_true / (1 - p_true))
    p_raw = expit(3.0 * lg + 0.4)                 # quá tự tin và lệch
    return p_raw, y


@pytest.mark.parametrize("cls", [PlattCalibrator, IsotonicCalibrator])
def test_calibrator_monotone_range_and_reduces_ece(cls, tmp_path):
    p_raw, y = _overconfident()
    half = len(y) // 2
    cal = cls().fit(p_raw[:half], y[:half])
    grid = np.concatenate([[0.0, 1e-9], np.linspace(0, 1, 2001), [1 - 1e-9, 1.0]])
    grid.sort()
    q = cal.predict(grid)
    assert isinstance(q, np.ndarray) and q.shape == grid.shape
    assert q.min() >= 0 and q.max() <= 1
    assert np.all(np.diff(q) >= -1e-12)
    ece_raw = _ece(y[half:], p_raw[half:])
    ece_cal = _ece(y[half:], cal.predict(p_raw[half:]))
    assert ece_cal < ece_raw / 2, "ECE thô %.4f, sau hiệu chỉnh %.4f" % (ece_raw, ece_cal)
    joblib.dump(cal, tmp_path / "c.joblib")
    np.testing.assert_array_equal(joblib.load(tmp_path / "c.joblib").predict(grid), q)


def test_platt_negative_slope_clamped():
    p_raw, y = _overconfident(seed=2)
    cal = PlattCalibrator().fit(1 - p_raw, y)       # xác suất ngược chiều nhãn
    assert cal.slope_clamped_
    q = cal.predict(np.linspace(0, 1, 11))
    np.testing.assert_allclose(q, y.mean(), atol=1e-9)


@pytest.mark.parametrize("cls", [PlattCalibrator, IsotonicCalibrator])
def test_calibrator_single_class_and_errors(cls):
    p = np.linspace(0.1, 0.9, 50)
    for c in (0, 1):
        q = cls().fit(p, np.full(50, c)).predict(p)
        np.testing.assert_allclose(q, float(c))
    with pytest.raises(RuntimeError):
        cls().predict(p)
    with pytest.raises(ValueError):
        cls().fit(p, np.zeros(49))
    with pytest.raises(ValueError):
        cls().fit(np.array([0.2, np.nan]), np.array([0, 1]))


def test_make_calibrator():
    assert isinstance(make_calibrator("platt"), PlattCalibrator)
    assert isinstance(make_calibrator("isotonic"), IsotonicCalibrator)
    assert make_calibrator("none") is None
    with pytest.raises(ValueError, match="platt"):
        make_calibrator("beta")


def test_reliability_bins():
    rng = np.random.RandomState(0)
    p = rng.rand(1000)
    p[:5] = [0.0, 1.0, 0.1, 0.0999999, 0.5]
    y = (rng.rand(1000) < p).astype(int)
    bins = reliability_bins(y, p, n_bins=10)
    assert sum(b["n"] for b in bins) == 1000
    assert len(bins) == 10
    for k, b in enumerate(bins):
        assert set(b) == {"p_mean", "obs_rate", "n"}
        assert k / 10 <= b["p_mean"] <= (k + 1) / 10
        assert 0 <= b["obs_rate"] <= 1 and isinstance(b["n"], int)
    # khoảng rỗng bị bỏ, 1.0 vào khoảng cuối
    b2 = reliability_bins([0, 1, 1, 0], [0.05, 1.0, 0.95, 0.07], n_bins=10)
    assert [b["n"] for b in b2] == [2, 2]
    assert b2[1]["obs_rate"] == 1.0 and b2[0]["obs_rate"] == 0.0
    assert sum(b["n"] for b in reliability_bins(y, p, n_bins=7)) == 1000
    with pytest.raises(ValueError):
        reliability_bins([0, 1], [0.2, 1.2])
    with pytest.raises(ValueError):
        reliability_bins([0, 1], [0.2, 0.3], n_bins=0)
