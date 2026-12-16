"""Kiểm thử máy chủ (raincast/server.py) và dữ liệu thời gian thực (raincast/live.py) mà không dùng mạng.

Gói mô hình nhỏ được huấn luyện thật trên dữ liệu giả của conftest (hồi quy logistic cho mọi khóa h|thr, hiệu
chỉnh Platt, bảng khí hậu từng trạm). LiveClient dùng hàm fetch giả trả JSON kiểu Open-Meteo và đồng hồ giả.
"""
import json
import logging
import math
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from raincast import contract, live as live_mod, server
from raincast.calibration import PlattCalibrator
from raincast.contract import CORE_FEATURES, FEATURE_LABELS, HORIZONS, THRESHOLDS_MM, Bundle, Station, key_of
from raincast.data import load_daily, load_stations
from raincast.live import LOCAL_TZ, LiveClient, LiveUnavailable, parse_response
from raincast.models import make_model
from raincast.splits import pooled_dataset

FIX = Path(__file__).resolve().parent / "fixtures"
NOW = datetime(2026, 10, 14, 10, 30, tzinfo=LOCAL_TZ)


def fixture(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------------------------
# Gói mô hình nhỏ và dữ liệu giả
# --------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="session")
def mini_bundle(synthetic_data_dir):
    stations = load_stations(synthetic_data_dir)
    models, cals, clim = {}, {}, {}
    for h in HORIZONS:
        for thr in THRESHOLDS_MM:
            ds = pooled_dataset(stations, "era5", h, thr, synthetic_data_dir)
            tr, va = ds.masks["train"], ds.masks["valid"]
            m = make_model("lr").fit(ds.X[tr], ds.y[tr])
            cal = PlattCalibrator().fit(m.predict_proba(ds.X[va]), ds.y[va])
            models[key_of(h, thr)] = m
            cals[key_of(h, thr)] = cal
            if h == 1:
                for st in stations:
                    sel = (ds.station == st.key) & tr
                    c = make_model("climatology").fit(ds.X[sel], ds.y[sel])
                    clim["%s|%.1f" % (st.key, thr)] = c.daily_rates()
    return Bundle(feature_source="era5", stations=stations, models=models, calibrators=cals, climatology=clim)


class Clock:
    def __init__(self, t=NOW):
        self.t = t

    def __call__(self):
        return self.t


def om_response(today=NOW.date(), rh=None, precip=None, past=4, fut=4):
    """Phản hồi kiểu Open-Meteo Forecast API: past ngày trước hôm nay và fut ngày từ hôm nay."""
    days = [today + timedelta(days=i) for i in range(-past, fut)]
    n = len(days)
    rh = rh if rh is not None else [80, 82, 85, 88] + [90] * (n - 4)
    precip = precip if precip is not None else [2.0, 0.0, 5.5, 1.2, 0.3, 7.0, 0.0, 12.5][:n] + [0.0] * max(0, n - 8)
    return {
        "latitude": 21.0, "longitude": 105.8, "timezone": "Asia/Bangkok",
        "daily": {
            "time": [d.isoformat() for d in days],
            "temperature_2m_mean": [26.0 + 0.1 * i for i in range(n)],
            "temperature_2m_max": [30.0] * n, "temperature_2m_min": [22.0] * n,
            "relative_humidity_2m_mean": rh[:n],
            "surface_pressure_mean": [1010.0 - 0.5 * i for i in range(n)],
            "cloud_cover_mean": [60.0] * n,
            "wind_speed_10m_mean": [8.0] * n, "wind_speed_10m_max": [15.0] * n,
            "precipitation_sum": precip[:n],
        },
    }


class FakeFetch:
    def __init__(self, resp=None, fail=False):
        self.resp = resp if resp is not None else om_response()
        self.fail = fail
        self.calls = []

    def __call__(self, url, timeout):
        self.calls.append(url)
        if self.fail:
            raise OSError("mạng giả bị ngắt")
        return json.dumps(self.resp).encode("utf-8")


def make_live(tmp_path, fetch=None, clock=None, sample=None, offline=False, ttl_s=10800):
    sample_path = tmp_path / "sample_live.json"
    if sample is not None:
        sample_path.write_text(json.dumps(sample), encoding="utf-8")
    return LiveClient(tmp_path / "cache", ttl_s=ttl_s, sample_path=sample_path, fetch=fetch or FakeFetch(),
                      now=clock or Clock(), offline=offline)


def make_client(bundle, data_dir, tmp_path, live=None, rate=100000, results=None, **kw):
    app = server.create_app(bundle, live=live, results_dir=results or (tmp_path / "results"), data_dir=data_dir,
                            rate_per_minute=rate, **kw)
    return TestClient(app)


@pytest.fixture
def client(mini_bundle, synthetic_data_dir, tmp_path):
    return make_client(mini_bundle, synthetic_data_dir, tmp_path, live=make_live(tmp_path))


def check_probs(item):
    for k in ("p_rain", "p_moderate", "p_heavy"):
        assert isinstance(item[k], float) and 0.0 <= item[k] <= 1.0, (k, item[k])
    assert item["p_rain"] >= item["p_moderate"] >= item["p_heavy"]


def check_explain(expl):
    assert 2 <= len(expl) <= server.EXPLAIN_TOP + 1
    fx = fixture("predict_sample.json")["outlook"][0]["explain"][0]
    for e in expl:
        assert set(e) == set(fx)
        assert e["label"] == FEATURE_LABELS[e["feature"]]
    assert expl[-1]["feature"] == "bias" and expl[-1]["value"] == 1.0
    body = expl[:-1]
    assert all(e["feature"] in contract.FEATURES + contract.GEO_FEATURES for e in body)
    mags = [abs(e["contribution"]) for e in body]
    assert mags == sorted(mags, reverse=True)


# --------------------------------------------------------------------------------------------------------------
# Các API thông tin
# --------------------------------------------------------------------------------------------------------------

def test_health_stations_model_shapes(client, mini_bundle):
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json() == {"status": "ok", "version": server.APP_VERSION, "stations": 3, "feature_source": "era5"}
    s = client.get("/api/stations").json()
    fx = fixture("stations_sample.json")["stations"][0]
    assert len(s["stations"]) == 3 and all(set(x) == set(fx) for x in s["stations"])
    assert s["stations"][0]["key"] == "syn-a" and isinstance(s["stations"][0]["lat"], float)
    m = client.get("/api/model").json()
    fm = fixture("model_sample.json")
    assert set(m) == set(fm)
    assert m["models"] == {key_of(hh, t): "lr" for hh in HORIZONS for t in THRESHOLDS_MM}
    assert m["horizons"] == [1, 2, 3] and m["thresholds_mm"] == [1.0, 10.0, 25.0]
    assert m["measured"] == {} and m["train_period"] == "2010-01-01..2020-12-31"
    assert any("Open-Meteo.com (CC BY 4.0)" in a for a in m["attribution"])
    assert any("NOAA GHCN-Daily" in a for a in m["attribution"])
    assert all(isinstance(x, str) for x in m["limits"])


def test_model_reads_headline_json(mini_bundle, synthetic_data_dir, tmp_path):
    """/api/model đọc bản tóm tắt gọn headline.json, không đọc summary.json hàng trăm KB."""
    res = tmp_path / "results"
    res.mkdir()
    (res / "summary.json").write_text('{"big": {"auroc": 0.5}}', encoding="utf-8")
    (res / "headline.json").write_text('{"lr": {"auroc": NaN, "n": 5}}', encoding="utf-8")
    c = make_client(mini_bundle, synthetic_data_dir, tmp_path, results=res)
    r = c.get("/api/model")
    assert r.status_code == 200 and "NaN" not in r.text
    assert r.json()["measured"] == {"lr": {"auroc": None, "n": 5}}


# --------------------------------------------------------------------------------------------------------------
# /api/predict
# --------------------------------------------------------------------------------------------------------------

def test_predict_live_shape_and_rules(client):
    r = client.get("/api/predict", params={"station": "syn-a"})
    assert r.status_code == 200, r.text
    b = r.json()
    fx = fixture("predict_sample.json")
    assert set(b) == set(fx)
    assert b["source"] == "live" and b["base_day"] == "2026-10-13"
    assert b["station"] == "syn-a" and b["station_name"] == "Trạm giả A"
    assert isinstance(b["fetched_at"], str) and b["fetched_at"].startswith("2026-10-14T10:30")
    assert b["observed"] is None and isinstance(b["latency_ms"], float) and b["latency_ms"] >= 0
    assert set(b["features"]) == set(CORE_FEATURES)
    assert b["features"]["rh"] == 88.0 and b["features"]["rain_mm"] == 1.2
    assert [o["horizon"] for o in b["outlook"]] == [1, 2, 3]
    assert [o["date"] for o in b["outlook"]] == ["2026-10-14", "2026-10-15", "2026-10-16"]
    assert [o["nwp_mm"] for o in b["outlook"]] == [0.3, 7.0, 0.0]
    for o in b["outlook"]:
        assert set(o) == set(fx["outlook"][0])
        check_probs(o)
        assert 0.0 <= o["climatology"] <= 1.0
        p = o["p_rain"]
        want = "nhieu_kha_nang" if p >= 0.65 else ("it_kha_nang" if p <= 0.35 else "chua_ro")
        assert o["verdict"] == want
        check_explain(o["explain"])
    assert all(isinstance(w, str) for w in b["warnings"])


def test_predict_matches_direct_model_computation(client, mini_bundle):
    """Xác suất của máy chủ bằng mô hình cộng bộ hiệu chỉnh trên cùng dòng đặc trưng (trước cực tiểu chạy)."""
    b = client.get("/api/predict", params={"station": "syn-b"}).json()
    from raincast.features import build_features
    d = parse_response(om_response(), NOW, "live").daily
    X1 = build_features(d).loc[[pd.Timestamp("2026-10-13")]].copy()
    X1["lat"], X1["lon"] = 16.0, 108.2
    k = key_of(1, 1.0)
    p = mini_bundle.calibrators[k].predict(mini_bundle.models[k].predict_proba(X1))[0]
    assert abs(b["outlook"][0]["p_rain"] - round(float(p), 4)) < 1e-9
    clim = mini_bundle.climatology["syn-b|1.0"][pd.Timestamp("2026-10-14").day_of_year]
    assert abs(b["outlook"][0]["climatology"] - round(float(clim), 4)) < 1e-9


def test_predict_date_history(client, synthetic_data_dir):
    r = client.get("/api/predict", params={"station": "syn-c", "date": "2023-07-10"})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["source"] == "history" and b["base_day"] == "2023-07-10" and b["fetched_at"] is None
    d = load_daily("syn-c", synthetic_data_dir)
    assert [o["date"] for o in b["observed"]] == ["2023-07-11", "2023-07-12", "2023-07-13"]
    for o in b["observed"]:
        g = d.loc[pd.Timestamp(o["date"]), "gauge_mm"]
        assert (o["gauge_mm"] is None) == bool(np.isnan(g))
        if o["gauge_mm"] is not None:
            assert abs(o["gauge_mm"] - g) < 1e-6
    assert b["features"]["rh"] == round(float(d.loc["2023-07-10", "e_rh"]), 3)
    for o in b["outlook"]:
        check_probs(o)
        check_explain(o["explain"])
    # nwp_mm lấy từ nwp_d1_mm của ngày đích (chỉ có từ 2024-03 đến 2024-12 trong dữ liệu giả)
    assert all(o["nwp_mm"] is None for o in b["outlook"])
    b2 = client.get("/api/predict", params={"station": "syn-c", "date": "2024-06-10"}).json()
    assert all(isinstance(o["nwp_mm"], float) for o in b2["outlook"])


@pytest.mark.parametrize("params,code", [
    ({"station": "syn-a", "date": "1999-01-01"}, 404),
    ({"station": "syn-a", "date": "2031-01-01"}, 404),
    ({"station": "syn-a", "date": "2023-13-01"}, 400),
    ({"station": "syn-a", "date": "10/07/2023"}, 400),
    ({"station": "khong-co"}, 404),
    ({"station": "../etc/passwd"}, 404),
    ({}, 400),
])
def test_predict_errors(client, params, code):
    r = client.get("/api/predict", params=params)
    assert r.status_code == code
    assert isinstance(r.json()["detail"], str) and r.json()["detail"]


def test_monotone_running_minimum_and_missing_explain(mini_bundle):
    class Const:
        name = "stub"

        def __init__(self, p, expl=None):
            self.p = p

        def predict_proba(self, X):
            return np.full(len(X), self.p)

        def explain(self, X):
            return None

    models = {}
    for h in HORIZONS:
        models[key_of(h, 1.0)] = Const(0.3)
        models[key_of(h, 10.0)] = Const(0.5)
        models[key_of(h, 25.0)] = Const(float("nan"))
    b = Bundle(feature_source="era5", stations=mini_bundle.stations, models=models, calibrators={}, climatology={})
    pr = server.Predictor(b)
    X1 = pd.DataFrame([[0.0] * (len(contract.FEATURES) + 2)], columns=contract.FEATURES + contract.GEO_FEATURES)
    probs = pr.probabilities(X1, 1)
    assert probs == {"p_rain": 0.3, "p_moderate": 0.3, "p_heavy": None}
    assert pr.explain(X1, 1) == []
    assert pr.climatology("syn-a", pd.Timestamp("2026-10-14")) is None


def test_verdict_boundaries():
    assert server.verdict_of(0.65) == "nhieu_kha_nang"
    assert server.verdict_of(0.6499) == "chua_ro"
    assert server.verdict_of(0.35) == "it_kha_nang"
    assert server.verdict_of(0.3501) == "chua_ro"
    assert server.verdict_of(None) == "chua_ro" and server.verdict_of(float("nan")) == "chua_ro"


# --------------------------------------------------------------------------------------------------------------
# /api/whatif
# --------------------------------------------------------------------------------------------------------------

def test_whatif_humidity_direction(client, mini_bundle):
    assert client.get("/api/predict", params={"station": "syn-a"}).status_code == 200
    lo = client.post("/api/whatif", json={"station": "syn-a", "horizon": 1, "overrides": {"rh": 40}})
    hi = client.post("/api/whatif", json={"station": "syn-a", "horizon": 1, "overrides": {"rh": 99}})
    assert lo.status_code == 200 and hi.status_code == 200, hi.text
    lo, hi = lo.json(), hi.json()
    assert set(hi) == set(fixture("whatif_sample.json"))
    check_probs(hi)
    check_explain(hi["explain"])
    coef = dict(zip(mini_bundle.models["1|1.0"].columns_, mini_bundle.models["1|1.0"].coef_))
    assert coef["rh"] > 0  # dữ liệu giả: độ ẩm cao đi kèm mưa
    assert hi["p_rain"] > lo["p_rain"]
    rh_item = [e for e in hi["explain"] if e["feature"] == "rh"]
    if rh_item:
        assert rh_item[0]["value"] == 99.0


def test_whatif_recomputes_derived_features(client):
    """Đổi khí áp và mưa ngày D phải đổi dp và rain_3d (thấy qua đóng góp hoặc xác suất)."""
    client.get("/api/predict", params={"station": "syn-b"})
    base = client.post("/api/whatif", json={"station": "syn-b", "horizon": 2, "overrides": {}}).json()
    pred = client.get("/api/predict", params={"station": "syn-b"}).json()
    assert abs(base["p_rain"] - pred["outlook"][1]["p_rain"]) < 1e-9
    changed = client.post("/api/whatif", json={"station": "syn-b", "horizon": 2,
                                               "overrides": {"p": 990.0, "rain_mm": 60.0}}).json()
    assert changed["p_rain"] != base["p_rain"]


def test_whatif_without_prior_predict_loads_context(mini_bundle, synthetic_data_dir, tmp_path):
    c = make_client(mini_bundle, synthetic_data_dir, tmp_path, live=make_live(tmp_path))
    r = c.post("/api/whatif", json={"station": "syn-c", "horizon": 3, "overrides": {"cloud": 95}})
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("body,code", [
    ({"station": "syn-a", "horizon": 4, "overrides": {}}, 400),
    ({"station": "syn-a", "horizon": "1", "overrides": {}}, 400),
    ({"station": "syn-a", "horizon": 1, "overrides": {"dp": 3}}, 400),
    ({"station": "syn-a", "horizon": 1, "overrides": {"rh": 150}}, 400),
    ({"station": "syn-a", "horizon": 1, "overrides": {"rh": "cao"}}, 400),
    ({"station": "syn-a", "horizon": 1, "overrides": [1, 2]}, 400),
    ({"station": "khong-co", "horizon": 1, "overrides": {}}, 404),
    ([1, 2, 3], 400),
])
def test_whatif_errors(client, body, code):
    r = client.post("/api/whatif", json=body)
    assert r.status_code == code, r.text
    assert r.json()["detail"]


def test_whatif_invalid_json_and_nan(client):
    r = client.post("/api/whatif", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    r = client.post("/api/whatif", content=b'{"station": "syn-a", "horizon": 1, "overrides": {"rh": NaN}}',
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 400


# --------------------------------------------------------------------------------------------------------------
# Bảo vệ: 413, 429, 503, trang tĩnh, nhật ký
# --------------------------------------------------------------------------------------------------------------

def test_body_too_large_413(client):
    big = {"station": "syn-a", "horizon": 1, "overrides": {}, "pad": "x" * 11000}
    r = client.post("/api/whatif", json=big)
    assert r.status_code == 413 and "quá lớn" in r.json()["detail"]


def test_body_too_large_without_content_length(mini_bundle, synthetic_data_dir, tmp_path):
    """Thân gửi theo từng khúc (không có Content-Length) vẫn bị chặn trong handler."""
    c = make_client(mini_bundle, synthetic_data_dir, tmp_path, live=make_live(tmp_path), max_body=100)

    def gen():
        yield b'{"station": "syn-a", "pad": "'
        yield b"y" * 500
        yield b'"}'

    r = c.post("/api/whatif", content=gen(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_rate_limit_429(mini_bundle, synthetic_data_dir, tmp_path):
    c = make_client(mini_bundle, synthetic_data_dir, tmp_path, rate=3)
    codes = [c.get("/api/health").status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[3:] == [429, 429]
    assert "Retry-After" in c.get("/api/health").headers


def test_token_bucket_refills_and_separates_clients():
    t = [0.0]
    b = server.TokenBucket(60, clock=lambda: t[0])
    assert all(b.allow("a") for _ in range(60))
    assert not b.allow("a")
    assert b.allow("b")
    t[0] += 1.0
    assert b.allow("a") and not b.allow("a")


def test_503_when_no_source(mini_bundle, synthetic_data_dir, tmp_path):
    lv = make_live(tmp_path, fetch=FakeFetch(fail=True))
    c = make_client(mini_bundle, synthetic_data_dir, tmp_path, live=lv)
    r = c.get("/api/predict", params={"station": "syn-a"})
    assert r.status_code == 503 and "dữ liệu" in r.json()["detail"]
    r = c.post("/api/whatif", json={"station": "syn-a", "horizon": 1, "overrides": {"rh": 90}})
    assert r.status_code == 503
    c2 = make_client(mini_bundle, synthetic_data_dir, tmp_path, live=None)
    assert c2.get("/api/predict", params={"station": "syn-a"}).status_code == 503
    # tham số date vẫn chạy khi không có nguồn thời gian thực
    assert c2.get("/api/predict", params={"station": "syn-a", "date": "2022-05-05"}).status_code == 200


def test_static_whitelist(client):
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert client.get("/static/index.html").status_code == 200
    o = client.get("/static/vn_outline.json")
    assert o.status_code == 200 and o.headers["content-type"].startswith("application/json")
    for bad in ("/static/contract.py", "/static/../server.py", "/static/%2e%2e/live.py", "/static/",
                "/static/static/index.html", "/docs", "/redoc", "/openapi.json", "/raincast/server.py"):
        assert client.get(bad).status_code == 404, bad
    assert "access-control-allow-origin" not in {k.lower() for k in r.headers}
    assert r.headers["x-content-type-options"] == "nosniff"


def test_no_cors_preflight(client):
    r = client.options("/api/predict", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in {k.lower() for k in r.headers}


def test_no_request_body_or_query_in_logs(client, caplog, capsys):
    marker = "BIMATTHUNGHIEM42"
    with caplog.at_level(logging.DEBUG):
        client.post("/api/whatif", json={"station": "syn-a", "horizon": 1, "overrides": {"rh": 90}, "x": marker})
        client.get("/api/predict", params={"station": marker})
        client.get("/api/predict", params={"station": "syn-a", "date": marker})
    out = capsys.readouterr()
    # bản ghi của thư viện httpx là phía máy khách kiểm thử (TestClient), không phải của máy chủ
    server_side = "\n".join(r.getMessage() for r in caplog.records if not r.name.startswith("httpx"))
    assert marker not in server_side and marker not in out.out and marker not in out.err


# --------------------------------------------------------------------------------------------------------------
# /api/history và /api/reliability
# --------------------------------------------------------------------------------------------------------------

def write_results(res: Path):
    res.mkdir(parents=True, exist_ok=True)
    days = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    rows = [{"date": d.strftime("%Y-%m-%d"), "gauge_mm": (None if i % 5 == 0 else float(i % 7)),
             "p_rain": round((i % 10) / 10, 2), "nwp_d1_mm": (float("nan") if i % 3 == 0 else 1.5)}
            for i, d in enumerate(days)]
    (res / "backtest_syn-a.json").write_text(json.dumps(rows), encoding="utf-8")  # json ghi NaN
    rel = {"all|1": [{"p_mean": 0.1, "obs_rate": 0.12, "n": 50}, {"p_mean": 0.5, "obs_rate": float("nan"), "n": 3}],
           "syn-a|2": [{"p_mean": 0.2, "obs_rate": 0.25, "n": 40}]}
    (res / "reliability.json").write_text(json.dumps(rel), encoding="utf-8")
    return rows


def test_history_and_reliability(mini_bundle, synthetic_data_dir, tmp_path):
    res = tmp_path / "results"
    rows = write_results(res)
    c = make_client(mini_bundle, synthetic_data_dir, tmp_path, results=res)
    r = c.get("/api/history", params={"station": "syn-a", "start": "2024-08-01", "end": "2024-08-31"})
    assert r.status_code == 200 and "NaN" not in r.text
    b = r.json()
    fx = fixture("history_sample.json")
    assert set(b) == set(fx)
    assert len(b["rows"]) == 31 and all(set(x) == set(fx["rows"][0]) for x in b["rows"])
    assert b["rows"][0]["date"] == "2024-08-01" and b["rows"][-1]["date"] == "2024-08-31"
    assert set(fx["summary"]) <= set(b["summary"])
    sel = [x for x in rows if "2024-08-01" <= x["date"] <= "2024-08-31"]
    obs = [x for x in sel if x["gauge_mm"] is not None]
    assert b["summary"]["n_rows"] == 31 and b["summary"]["n_observed"] == len(obs)
    assert b["summary"]["rain_days_observed"] == sum(1 for x in obs if x["gauge_mm"] >= 1)
    want = np.mean([(x["p_rain"] - (x["gauge_mm"] >= 1)) ** 2 for x in obs])
    assert abs(b["summary"]["brier"] - round(float(want), 4)) < 1e-9
    assert any(x["nwp_d1_mm"] is None for x in b["rows"])
    # mặc định khi thiếu start, end: 90 ngày cuối của file
    d = c.get("/api/history", params={"station": "syn-a"}).json()
    assert len(d["rows"]) == 90 and d["rows"][-1]["date"] == "2024-12-31"
    assert c.get("/api/history", params={"station": "syn-a", "start": "2023-01-01", "end": "2024-12-31"}).status_code == 400
    assert c.get("/api/history", params={"station": "syn-a", "start": "2024-05-01", "end": "2024-04-01"}).status_code == 400
    assert c.get("/api/history", params={"station": "syn-a", "start": "abc", "end": "2024-04-01"}).status_code == 400
    assert c.get("/api/history", params={"station": "syn-b", "start": "2024-01-01", "end": "2024-01-31"}).status_code == 404
    assert c.get("/api/history", params={"station": "zzz", "start": "2024-01-01", "end": "2024-01-31"}).status_code == 404

    rl = c.get("/api/reliability", params={"station": "all", "horizon": 1})
    assert rl.status_code == 200 and "NaN" not in rl.text
    fr = fixture("reliability_sample.json")
    assert set(rl.json()) == set(fr) and all(set(x) == set(fr["bins"][0]) for x in rl.json()["bins"])
    assert rl.json()["bins"][1]["obs_rate"] is None
    assert c.get("/api/reliability", params={"station": "syn-a", "horizon": 2}).status_code == 200
    assert c.get("/api/reliability", params={"station": "syn-a", "horizon": 1}).status_code == 404
    assert c.get("/api/reliability", params={"station": "all", "horizon": 9}).status_code == 400
    assert c.get("/api/reliability", params={"station": "all", "horizon": "x"}).status_code == 400
    assert c.get("/api/reliability", params={"station": "zzz", "horizon": 1}).status_code == 404


def test_history_reliability_404_when_results_absent(client):
    r = client.get("/api/history", params={"station": "syn-a", "start": "2024-01-01", "end": "2024-01-31"})
    assert r.status_code == 404 and "evaluate.py" in r.json()["detail"]
    r = client.get("/api/reliability", params={"station": "all", "horizon": 1})
    assert r.status_code == 404 and "reliability.json" in r.json()["detail"]


# --------------------------------------------------------------------------------------------------------------
# LiveClient: thứ tự nguồn, ngày gốc, bộ nhớ đệm
# --------------------------------------------------------------------------------------------------------------

ST = Station(key="syn-a", name="Trạm giả A", region="Bắc", lat=21.0, lon=105.8, ghcn="SYN00001", noaa_name="A")


def test_live_fresh_then_cache_then_stale_cache(tmp_path):
    clock = Clock()
    f = FakeFetch()
    lv = make_live(tmp_path, fetch=f, clock=clock)
    d = lv.get_recent(ST)
    assert d.source == "live" and d.base_day == "2026-10-13" and len(f.calls) == 1
    assert list(d.daily.columns) == live_mod.LIVE_COLUMNS and d.daily.index.name == "date"
    assert d.daily.index[-1] == pd.Timestamp("2026-10-13") and len(d.daily) == 4
    assert d.nwp == {"2026-10-14": 0.3, "2026-10-15": 7.0, "2026-10-16": 0.0, "2026-10-17": 12.5}
    assert (tmp_path / "cache" / "syn-a.json").is_file()
    assert not [p for p in (tmp_path / "cache").iterdir() if p.suffix == ".tmp"]
    # trong ttl: dùng bộ nhớ đệm, không gọi mạng
    clock.t = NOW + timedelta(hours=2)
    d2 = lv.get_recent(ST)
    assert d2.source == "cache" and len(f.calls) == 1 and d2.base_day == "2026-10-13"
    # quá ttl, mạng hỏng: bộ nhớ đệm cũ, ngày gốc vẫn là ngày đầy đủ cuối cùng trong phản hồi đã lưu
    clock.t = NOW + timedelta(days=2)
    f.fail = True
    d3 = lv.get_recent(ST)
    assert d3.source == "cache" and len(f.calls) == 2 and d3.base_day == "2026-10-13" and d3.notes
    # quá ttl, mạng tốt: lấy mới, ngày gốc là hôm qua theo đồng hồ
    f.fail = False
    f.resp = om_response(today=(NOW + timedelta(days=2)).date())
    d4 = lv.get_recent(ST)
    assert d4.source == "live" and d4.base_day == "2026-10-15"


def test_live_url_only_station_coordinates(tmp_path):
    f = FakeFetch()
    make_live(tmp_path, fetch=f).get_recent(ST)
    url = f.calls[0]
    assert url.startswith("https://api.open-meteo.com/v1/forecast?")
    q = dict(x.split("=", 1) for x in url.split("?", 1)[1].split("&"))
    assert set(q) == {"latitude", "longitude", "daily", "past_days", "forecast_days", "timezone"}
    assert float(q["latitude"]) == 21.0 and float(q["longitude"]) == 105.8
    assert q["past_days"] == "4" and q["forecast_days"] == "4" and q["timezone"] == "Asia%2FBangkok"
    assert "precipitation_sum" in q["daily"] and "relative_humidity_2m_mean" in q["daily"]


def test_live_sample_fallback_with_old_snapshot(tmp_path):
    snap_time = NOW - timedelta(days=5)
    resp = om_response(today=snap_time.date())
    resp["_fetched_at"] = snap_time.isoformat()
    lv = make_live(tmp_path, fetch=FakeFetch(fail=True), sample={"syn-a": resp})
    d = lv.get_recent(ST)
    assert d.source == "sample" and d.base_day == (snap_time.date() - timedelta(days=1)).isoformat()
    assert d.fetched_at.startswith(snap_time.date().isoformat())
    assert min(d.nwp) == snap_time.date().isoformat()
    other = Station(key="syn-b", name="B", region="Trung", lat=16.0, lon=108.2, ghcn="x", noaa_name="B")
    with pytest.raises(LiveUnavailable):
        lv.get_recent(other)


def test_live_unavailable_and_offline(tmp_path):
    f = FakeFetch(fail=True)
    with pytest.raises(LiveUnavailable) as ei:
        make_live(tmp_path, fetch=f).get_recent(ST)
    assert "Trạm giả A" in str(ei.value)
    f2 = FakeFetch()
    with pytest.raises(LiveUnavailable):
        make_live(tmp_path / "x", fetch=f2, offline=True).get_recent(ST)
    assert f2.calls == []


@pytest.mark.parametrize("bad", [
    b"not json", b"[]", b'{"error": true, "reason": "x"}', b'{"daily": {"time": "2026"}}',
    json.dumps(om_response(past=2)).encode(),
])
def test_live_bad_responses_fall_through(tmp_path, bad):
    class Raw:
        calls = []

        def __call__(self, url, timeout):
            self.calls.append(url)
            return bad

    with pytest.raises(LiveUnavailable):
        make_live(tmp_path, fetch=Raw()).get_recent(ST)
    assert not (tmp_path / "cache" / "syn-a.json").exists()


def test_live_corrupt_cache_ignored(tmp_path):
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "syn-a.json").write_text("{hỏng", encoding="utf-8")
    d = make_live(tmp_path).get_recent(ST)
    assert d.source == "live"


def test_stale_sample_warning_in_predict(mini_bundle, synthetic_data_dir, tmp_path):
    snap_time = NOW - timedelta(days=6)
    resp = om_response(today=snap_time.date())
    resp["_fetched_at"] = snap_time.isoformat()
    lv = make_live(tmp_path, fetch=FakeFetch(fail=True), sample={"syn-a": resp})
    c = make_client(mini_bundle, synthetic_data_dir, tmp_path, live=lv)
    b = c.get("/api/predict", params={"station": "syn-a"}).json()
    base = (snap_time.date() - timedelta(days=1)).isoformat()
    assert b["source"] == "sample" and b["base_day"] == base
    assert any("cũ hơn hôm qua" in w and base in w for w in b["warnings"])
    assert any("mẫu" in w for w in b["warnings"])
    assert b["outlook"][0]["date"] == snap_time.date().isoformat()


def test_nan_safety_in_live_features(mini_bundle, synthetic_data_dir, tmp_path):
    resp = om_response(rh=[80, None, 85, None, 90, 90, 90, 90], precip=[None] * 8)
    lv = make_live(tmp_path, fetch=FakeFetch(resp=resp))
    c = make_client(mini_bundle, synthetic_data_dir, tmp_path, live=lv)
    r = c.get("/api/predict", params={"station": "syn-a"})
    assert r.status_code == 200 and "NaN" not in r.text and "Infinity" not in r.text
    b = r.json()
    assert b["features"]["rh"] is None and b["features"]["rain_mm"] is None
    assert all(o["nwp_mm"] is None for o in b["outlook"])
    for o in b["outlook"]:
        check_probs(o)
    assert any("Thiếu số liệu" in w for w in b["warnings"])
    w = c.post("/api/whatif", json={"station": "syn-a", "horizon": 1, "overrides": {"rh": 70}})
    assert w.status_code == 200 and "NaN" not in w.text


def test_clean_json():
    obj = {"a": float("nan"), "b": [np.float32(1.5), np.int64(2), float("inf")], "c": np.bool_(True),
           "d": pd.Timestamp("2026-10-14"), "e": None}
    out = server.clean_json(obj)
    assert out == {"a": None, "b": [1.5, 2, None], "c": True, "d": "2026-10-14T00:00:00", "e": None}
    json.dumps(out, allow_nan=False)


# --------------------------------------------------------------------------------------------------------------
# Dòng lệnh, nhập mạng
# --------------------------------------------------------------------------------------------------------------

def test_host_defaults_and_lan():
    p = server.build_parser()
    a = p.parse_args([])
    assert a.host == "127.0.0.1" and a.port == 8000 and server.resolve_host(a) == "127.0.0.1"
    assert server.resolve_host(p.parse_args(["--lan"])) == "0.0.0.0"
    assert server.resolve_host(p.parse_args(["--host", "127.0.0.1", "--lan"])) == "0.0.0.0"


def test_main_runs_uvicorn_without_access_log(mini_bundle, tmp_path, monkeypatch, capsys):
    import joblib
    import uvicorn
    path = tmp_path / "bundle.joblib"
    joblib.dump(mini_bundle, path)
    seen = {}

    def fake_run(app, **kw):
        seen["app"] = app
        seen.update(kw)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    assert server.main(["--bundle", str(path), "--lan", "--offline", "--cache", str(tmp_path / "c"), "--port", "8123"]) == 0
    assert seen["host"] == "0.0.0.0" and seen["port"] == 8123 and seen["access_log"] is False
    out = capsys.readouterr().out
    assert "CẢNH BÁO" in out and "http://127.0.0.1:8123/" in out
    seen.clear()
    assert server.main(["--bundle", str(path), "--offline", "--cache", str(tmp_path / "c")]) == 0
    assert seen["host"] == "127.0.0.1" and "CẢNH BÁO" not in capsys.readouterr().out
    # --offline: không gọi mạng; lấy dữ liệu mẫu nếu có
    with TestClient(seen["app"]) as c:
        r = c.get("/api/health")
        assert r.status_code == 200
    assert server.main(["--bundle", str(tmp_path / "khong-co.joblib")]) == 2


def test_only_live_imports_network_modules():
    pkg = Path(server.__file__).resolve().parent
    pat = re.compile(r"^\s*(import|from)\s+(urllib\.request|http\.client|urllib3|requests|httpx|socket)\b|"
                     r"^\s*from\s+urllib\s+import\s+.*\brequest\b|^\s*from\s+http\s+import\s+.*\bclient\b",
                     re.M)
    offenders = []
    for f in sorted(pkg.rglob("*.py")):
        if f.name == "live.py":
            continue
        if pat.search(f.read_text(encoding="utf-8")):
            offenders.append(f.name)
    assert offenders == []


def test_no_forbidden_dash_characters():
    du_an = Path(server.__file__).resolve().parents[1]
    for rel in ("raincast/live.py", "raincast/server.py", "raincast/bench_latency.py", "requirements.txt",
                "chay.sh", "chay.ps1", "tests/test_api.py"):
        p = du_an / rel
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            assert chr(0x2014) not in txt and chr(0x2013) not in txt, rel


# --------------------------------------------------------------------------------------------------------------
# Dữ liệu thật (bỏ qua khi chưa có)
# --------------------------------------------------------------------------------------------------------------

def test_real_sample_live_parses(real_data_dir):
    path = real_data_dir / "sample_live.json"
    if not path.exists():
        pytest.skip("chưa có data/sample_live.json")
    stations = load_stations(real_data_dir)
    lv = LiveClient(None, sample_path=path, fetch=FakeFetch(fail=True), offline=True)
    for st in stations:
        d = lv.get_recent(st)
        assert d.source == "sample" and len(d.daily) >= 3
        assert d.daily.notna().all().all(), st.key
        fetched = datetime.fromisoformat(d.fetched_at).date()
        assert d.base_day == (fetched - timedelta(days=1)).isoformat(), st.key


# --------------------------------------------------------------------------------------------------------------
# bench_latency, requirements, bộ khởi chạy (kiểm tra tĩnh; chay.ps1 không chạy được trên máy Linux)
# --------------------------------------------------------------------------------------------------------------

def test_bench_latency_stub(capsys):
    from raincast import bench_latency
    assert bench_latency.main(["--stub", "--n", "20"]) == 0
    out = capsys.readouterr().out
    obj = json.loads(out[:out.rindex("}") + 1])
    for k in ("p50_ms", "p95_ms", "p99_ms", "bundle_bytes", "peak_memory_mb", "memory_method", "versions"):
        assert k in obj
    assert obj["n"] == 20 and 0 < obj["p50_ms"] <= obj["p95_ms"] <= obj["p99_ms"]
    assert obj["bundle_bytes"] > 0 and obj["versions"]["sklearn"]
    assert "Tóm tắt" in out
    assert bench_latency.main(["--bundle", "khong-co.joblib"]) == 2


def test_requirements_lower_bounds_only():
    du_an = Path(server.__file__).resolve().parents[1]
    lines = [l.strip() for l in (du_an / "requirements.txt").read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    names = {re.split(r"[<>=!~ ]", l)[0].lower() for l in lines}
    assert names == {"fastapi", "uvicorn", "scikit-learn", "numpy", "pandas", "scipy", "joblib"}
    assert all(">=" in l and "==" not in l and "<" not in l for l in lines)


def test_launchers_static():
    du_an = Path(server.__file__).resolve().parents[1]
    sh = (du_an / "chay.sh").read_text(encoding="utf-8")
    raw = (du_an / "chay.ps1").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "chay.ps1 cần BOM UTF-8 để PowerShell 5.1 đọc đúng tiếng Việt"
    ps = raw.decode("utf-8-sig")
    for txt in (sh, ps):
        assert "train_bundle.py" in txt and "--data" in txt and "models/bundle.joblib" in txt
        assert "raincast.server" in txt and "requirements.txt" in txt and ".venv" in txt
        assert "127.0.0.1" in txt
        low = txt.lower()
        assert "cloudflared" not in low and "tailscale" not in low and "ngrok" not in low
    assert "--lan" in sh and "--offline" in sh
    assert "[switch]$Lan" in ps and "[switch]$Offline" in ps and "'--lan'" in ps and "'--offline'" in ps
    # PowerShell coi dấu nháy cong là dấu nháy chuỗi; không được có trong script
    for ch in ("“", "”", "‘", "’"):
        assert ch not in ps


# --------------------------------------------------------------------------------------------------------------
# Giải thích khi mô hình chọn không cộng tính, cảnh báo ngoài mẫu, giờ dễ đọc
# --------------------------------------------------------------------------------------------------------------

class NoExplain:
    """Mô hình giả giống gbm: có xác suất nhưng không có đóng góp cộng tính."""
    name = "gbm"

    def __init__(self, inner):
        self.inner = inner

    def predict_proba(self, X):
        return self.inner.predict_proba(X)

    def explain(self, X):
        return None


@pytest.fixture
def gbm_like_bundle(mini_bundle):
    models = {k: NoExplain(m) for k, m in mini_bundle.models.items()}
    explainers = {k: m for k, m in mini_bundle.models.items() if k.endswith("|1.0")}
    return Bundle(feature_source="era5", stations=mini_bundle.stations, models=models, calibrators=mini_bundle.calibrators,
                  climatology=mini_bundle.climatology, primary_kind="gbm", explainers=explainers)


def test_explain_falls_back_to_explainer_with_warning(gbm_like_bundle, synthetic_data_dir, tmp_path):
    c = make_client(gbm_like_bundle, synthetic_data_dir, tmp_path, live=make_live(tmp_path))
    body = c.get("/api/predict", params={"station": "syn-a"}).json()
    for o in body["outlook"]:
        check_explain(o["explain"])
    assert any("hồi quy logistic" in w and "gbm" in w for w in body["warnings"])


def test_explain_empty_without_explainer(gbm_like_bundle, synthetic_data_dir, tmp_path):
    b = Bundle(feature_source="era5", stations=gbm_like_bundle.stations, models=gbm_like_bundle.models,
               calibrators=gbm_like_bundle.calibrators, climatology=gbm_like_bundle.climatology, primary_kind="gbm")
    c = make_client(b, synthetic_data_dir, tmp_path, live=make_live(tmp_path))
    body = c.get("/api/predict", params={"station": "syn-a"}).json()
    assert all(o["explain"] == [] for o in body["outlook"])
    assert not any("hồi quy logistic" in w for w in body["warnings"])


def test_history_date_warns_when_in_training_or_valid_period(client):
    old = client.get("/api/predict", params={"station": "syn-a", "date": "2015-07-10"}).json()
    assert any("giai đoạn huấn luyện" in w for w in old["warnings"])
    val = client.get("/api/predict", params={"station": "syn-a", "date": "2021-07-10"}).json()
    assert any("kiểm định" in w for w in val["warnings"])
    new = client.get("/api/predict", params={"station": "syn-a", "date": "2023-07-10"}).json()
    assert not any("đẹp hơn thực tế" in w for w in new["warnings"])
    assert old["in_sample"] is True and val["in_sample"] is True and new["in_sample"] is False
    assert client.get("/api/predict", params={"station": "syn-a"}).json()["in_sample"] is False


def test_history_summary_notes_non_independent_days():
    rows = [{"date": "2021-05-01", "gauge_mm": 3.0, "p_rain": 0.7}, {"date": "2022-05-01", "gauge_mm": 0.0, "p_rain": 0.2}]
    assert "kiểm tra độc lập" in server.history_summary(rows)["text"]
    assert "kiểm tra độc lập" not in server.history_summary(rows[1:])["text"]
    assert server.history_summary(rows)["in_sample_days"] == 1 and server.history_summary(rows[1:])["in_sample_days"] == 0


def test_fmt_time_is_readable():
    assert server.fmt_time("2026-10-14T19:54:26.246714+07:00") == "19:54 ngày 2026-10-14"
    assert server.fmt_time(None) == "không rõ"
    assert server.fmt_time("không phải giờ") == "không phải giờ"
