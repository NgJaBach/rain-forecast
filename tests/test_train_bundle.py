"""Kiểm thử train_bundle.py: huấn luyện gói trên dữ liệu giả, nạp lại bằng joblib và phục vụ một dự báo qua máy chủ.

Đây là đường nối giữa evaluate (chosen.json), mô hình, hiệu chỉnh, bảng khí hậu và máy chủ; không dùng mạng.
"""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import train_bundle
from raincast import server
from raincast.contract import FEATURES, GEO_FEATURES, HORIZONS, THRESHOLDS_MM, key_of
from raincast.live import LiveClient


def write_chosen(path, gbm_keys=()):
    chosen = {}
    for h in HORIZONS:
        for t in THRESHOLDS_MM:
            k = key_of(h, t)
            if k in gbm_keys:
                chosen[k] = {"kind": "gbm", "params": {"max_depth": 2, "learning_rate": 0.1, "max_iter": 30, "random_state": 0}, "calibrator": "platt"}
            else:
                chosen[k] = {"kind": "lr", "params": {"C": 0.3}, "calibrator": "platt" if h == 1 else "none"}
    path.write_text(json.dumps(chosen), encoding="utf-8")


@pytest.fixture(scope="module")
def built(synthetic_data_dir, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bundle")
    chosen = tmp / "chosen.json"
    write_chosen(chosen, gbm_keys={key_of(1, 1.0)})
    out = tmp / "models" / "bundle.joblib"
    mp = pytest.MonkeyPatch()
    mp.setenv("RAINCAST_RESULTS", str(tmp / "no-results"))
    try:
        rc = train_bundle.main(["--data", str(synthetic_data_dir), "--out", str(out), "--chosen", str(chosen)])
    finally:
        mp.undo()
    return {"rc": rc, "out": out, "bundle": joblib.load(out), "tmp": tmp}


def test_main_returns_zero_and_writes_only_expected_files(built):
    assert built["rc"] == 0
    assert {p.name for p in built["out"].parent.iterdir()} == {"bundle.joblib", "bundle_info.json"}
    info = json.loads((built["out"].parent / "bundle_info.json").read_text(encoding="utf-8"))
    assert info["chosen_from"] == "results/chosen.json" and info["bundle_mb"] > 0


def test_bundle_has_every_key(built):
    b = built["bundle"]
    keys = {key_of(h, t) for h in HORIZONS for t in THRESHOLDS_MM}
    assert set(b.models) == keys
    assert {k for k in b.calibrators} == {k for k in keys if k.startswith("1|")}
    assert set(b.explainers) == {key_of(h, 1.0) for h in HORIZONS}
    assert b.primary_kind == "gbm" and b.feature_source == "era5"
    for s in b.stations:
        for t in THRESHOLDS_MM:
            table = b.climatology["%s|%.1f" % (s.key, t)]
            assert len(table) == 367 and np.isfinite(table[1:]).all()


def test_explainers_are_additive_and_gbm_is_not(built):
    b = built["bundle"]
    key = key_of(1, 1.0)
    # Một dòng đặc trưng thực tế (gần giá trị trung bình của dữ liệu giả), để xác suất không bão hòa về đúng 0 hoặc 1.
    base = {"t_mean": 24.0, "rh": 75.0, "p": 1010.0, "cloud": 55.0, "w_mean": 8.0, "w_max": 14.0, "rain_mm": 2.0, "dp": 0.0,
            "rain_3d": 4.0, "doy_s": 0.3, "doy_c": -0.4, "lat": 16.0, "lon": 108.0}
    row = pd.DataFrame([[base.get(c, base.get(c.rsplit("_l", 1)[0], 0.0)) for c in FEATURES + GEO_FEATURES]], columns=FEATURES + GEO_FEATURES)
    assert b.models[key].name == "gbm" and b.models[key].explain(row) is None
    ex = b.explainers[key]
    assert ex.name == "lr"
    E = ex.explain(row)
    p = float(ex.predict_proba(row)[0])
    assert 0.0 < p < 1.0
    assert abs(E.sum(axis=1).iloc[0] - np.log(p / (1 - p))) < 1e-6


def test_bundle_serves_a_prediction_with_explain_warning(built, synthetic_data_dir, tmp_path):
    live = LiveClient(tmp_path / "cache", offline=True, sample_path=tmp_path / "none.json")
    app = server.create_app(built["bundle"], live=live, results_dir=tmp_path / "res", data_dir=synthetic_data_dir, rate_per_minute=100000)
    c = TestClient(app)
    body = c.get("/api/predict", params={"station": "syn-a", "date": "2023-07-10"}).json()
    assert [o["horizon"] for o in body["outlook"]] == [1, 2, 3]
    for o in body["outlook"]:
        assert 0 <= o["p_heavy"] <= o["p_moderate"] <= o["p_rain"] <= 1
        assert o["climatology"] is not None
        assert o["explain"] and o["explain"][-1]["feature"] == "bias"
    assert any("hồi quy logistic" in w and "gbm" in w for w in body["warnings"])


def test_missing_chosen_falls_back_with_warning(synthetic_data_dir, tmp_path, capsys):
    out = tmp_path / "b" / "bundle.joblib"
    mp = pytest.MonkeyPatch()
    mp.setenv("RAINCAST_RESULTS", str(tmp_path / "none"))
    try:
        # Chỉ kiểm hàm đọc lựa chọn: không huấn luyện lại cả gói.
        chosen, src = train_bundle.load_chosen(tmp_path / "missing.json")
    finally:
        mp.undo()
    assert src.startswith("mặc định") and len(chosen) == 9
    assert "CẢNH BÁO" in capsys.readouterr().out
