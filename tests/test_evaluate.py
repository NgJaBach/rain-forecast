"""Kiểm thử raincast/evaluate.py: chạy giao thức nhanh trên dữ liệu giả (tmp_path), không ghi vào repo.

Kiểm thử dữ liệu thật dùng fixture real_data_dir nên bỏ qua khi chưa có dữ liệu; không khẳng định ngưỡng độ chính
xác nào trên dữ liệu thật, chỉ in số đo để báo cáo.
"""
import json
import time

import numpy as np
import pandas as pd
import pytest

from raincast import evaluate
from raincast.contract import MODEL_KINDS, TEST_START, VALID_START, key_of

THRESHOLDS = [1.0, 10.0]


def _config(data_dir, out_dir, **kw):
    cfg = {"data_dir": str(data_dir), "out_dir": str(out_dir), "stations": None, "horizons": [1],
           "thresholds": THRESHOLDS, "kinds": list(MODEL_KINDS), "quick": True, "seed": 0}
    cfg.update(kw)
    return cfg


@pytest.fixture(scope="module")
def syn_run(synthetic_data_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("eval_out")
    t0 = time.perf_counter()
    summary = evaluate.run(_config(synthetic_data_dir, out))
    return {"summary": summary, "out": out, "seconds": time.perf_counter() - t0}


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_runs_fast_and_writes_files(syn_run, synthetic_data_dir):
    out = syn_run["out"]
    for name in ("summary.json", "chosen.json", "reliability.json", "tables.md", "headline.json"):
        assert (out / name).exists(), name
    keys = [s["key"] for s in _load(synthetic_data_dir / "stations.json")]
    for k in keys:
        assert (out / ("backtest_%s.json" % k)).exists()
    assert syn_run["seconds"] < 60, syn_run["seconds"]
    # Chỉ ghi trong out_dir: không có tệp nào ngoài danh sách trên.
    allowed = {"summary.json", "chosen.json", "reliability.json", "tables.md", "headline.json"} | {"backtest_%s.json" % k for k in keys}
    assert {p.name for p in out.iterdir()} == allowed


def test_summary_structure(syn_run):
    s = _load(syn_run["out"] / "summary.json")
    for top in ("results", "pooled_vs_station", "loso", "live_consistency", "nwp_baseline", "by_horizon", "meta"):
        assert top in s, top
    assert set(s["results"]) == {key_of(1, t) for t in THRESHOLDS}
    for key, block in s["results"].items():
        assert set(block["test"]) == set(MODEL_KINDS)
        for kind, m in block["test"].items():
            for f in ("n", "base_rate", "auroc", "brier", "brier_skill", "ece", "log_loss", "auroc_ci", "brier_ci"):
                assert f in m, (key, kind, f)
            assert m["n"] == block["n_test"]
            lo, hi = m["brier_ci"]
            assert lo <= m["brier"] <= hi
        assert block["chosen"] in ("lr", "gbm", "mlp")
        assert set(block["per_station"]) == set(s["meta"]["stations"])
        for kind, sel in block["selection"].items():
            assert sel["calibrator"] in ("none", "platt", "isotonic")
    assert s["meta"]["quick"] is True and s["meta"]["n_boot"] == 100
    assert s["by_horizon"]["1.0"][0]["horizon"] == 1
    # Không có live_consistency.json trong thư mục dữ liệu giả: phải ghi là không có.
    assert s["live_consistency"]["present"] is False
    nb = s["nwp_baseline"]
    assert nb["n"] > 0 and nb["nwp"]["auroc"] is not None
    assert nb["first_target_day"] >= "2024-03-01" and nb["last_target_day"] <= "2024-12-31"


def test_chosen_json_keys(syn_run):
    c = _load(syn_run["out"] / "chosen.json")
    assert set(c) == {key_of(1, t) for t in THRESHOLDS}
    for k, v in c.items():
        assert set(v) == {"kind", "params", "calibrator"}
        assert v["kind"] in ("lr", "gbm", "mlp")
        assert v["calibrator"] in ("none", "platt", "isotonic")
        assert isinstance(v["params"], dict)


def test_lr_beats_climatology_on_synthetic(syn_run):
    t = syn_run["summary"]["results"]["1|1.0"]["test"]
    assert t["lr"]["brier"] < t["climatology"]["brier"]
    assert t["lr"]["auroc"] > t["climatology"]["auroc"]
    assert t["lr"]["brier_skill"] > 0


def test_pooled_vs_station_and_loso_present(syn_run):
    s = syn_run["summary"]
    pv = s["pooled_vs_station"]
    assert "skipped" not in pv
    assert pv["overall"]["pooled"]["n"] > 0
    assert len(pv["overall"]["brier_pooled_minus_per_station_ci"]) == 2
    for k in s["meta"]["stations"]:
        assert "pooled" in pv["stations"][k] and "per_station" in pv["stations"][k]
    lo = s["loso"]
    assert set(lo["results"]) == {"lr", "gbm"}
    for kind in ("lr", "gbm"):
        for k in s["meta"]["stations"]:
            m = lo["results"][kind][k]
            assert m["n"] > 0 and "brier_skill" in m and m["reference"] == "khí hậu của trạm"


def test_backtest_rows_chronological_in_valid_or_test(syn_run, synthetic_data_dir):
    for st in _load(synthetic_data_dir / "stations.json"):
        rows = _load(syn_run["out"] / ("backtest_%s.json" % st["key"]))
        assert rows, st["key"]
        dates = [r["date"] for r in rows]
        assert dates == sorted(dates) and len(set(dates)) == len(dates)
        assert dates[0] > VALID_START             # ngày đích D+1 với D từ 2021-01-01
        for r in rows:
            assert set(r) == {"date", "gauge_mm", "p_rain", "nwp_d1_mm"}
            assert 0.0 <= r["p_rain"] <= 1.0
            assert r["gauge_mm"] is not None       # chỉ ngày có nhãn
        assert any(d >= TEST_START for d in dates)
        assert any(d < TEST_START for d in dates)
        assert any(r["nwp_d1_mm"] is not None for r in rows)


def test_reliability_keys(syn_run):
    rel = _load(syn_run["out"] / "reliability.json")
    assert "all|1" in rel
    for k in syn_run["summary"]["meta"]["stations"]:
        assert "%s|1" % k in rel
    for b in rel["all|1"]:
        assert set(b) == {"p_mean", "obs_rate", "n"}


def test_tables_numbers_come_from_json(syn_run):
    text = (syn_run["out"] / "tables.md").read_text(encoding="utf-8")
    b = syn_run["summary"]["results"]["1|1.0"]
    assert "%.4f" % b["test"]["lr"]["brier"] in text
    assert "%.3f" % b["test"]["gbm"]["auroc"] in text
    assert chr(0x2014) not in text and chr(0x2013) not in text


def test_reproducible_with_fixed_seed(synthetic_data_dir, tmp_path):
    cfg = dict(kinds=["lr", "gbm", "mlp"], thresholds=[1.0])
    a = evaluate.run(_config(synthetic_data_dir, tmp_path / "a", **cfg))
    b = evaluate.run(_config(synthetic_data_dir, tmp_path / "b", **cfg))
    for k in ("results", "pooled_vs_station", "loso", "nwp_baseline", "by_horizon"):
        assert a[k] == b[k], k
    for name in ("chosen.json", "reliability.json", "backtest_syn-a.json", "tables.md"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name


def test_selection_never_sees_test_rows(synthetic_data_dir, tmp_path, monkeypatch):
    calls = {"n": 0, "rows": 0}
    original = evaluate.selection_score

    def guarded(y, p, dates):
        d = pd.DatetimeIndex(dates)
        if (d >= pd.Timestamp(TEST_START)).any():
            raise AssertionError("phép chọn nhận dòng test")
        if (d < pd.Timestamp(VALID_START)).any():
            raise AssertionError("phép chọn nhận dòng train")
        calls["n"] += 1
        calls["rows"] += len(d)
        return original(y, p, dates)

    monkeypatch.setattr(evaluate, "selection_score", guarded)
    evaluate.run(_config(synthetic_data_dir, tmp_path / "o", kinds=["climatology", "lr", "gbm"], thresholds=[1.0]))
    assert calls["n"] > 0


def test_selection_score_refuses_test_and_train_dates():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.2, 0.7, 0.6, 0.3])
    ok = pd.date_range("2021-03-01", periods=4, freq="D")
    assert evaluate.selection_score(y, p, ok) == pytest.approx(np.mean((p - y) ** 2))
    with pytest.raises(ValueError):
        evaluate.selection_score(y, p, pd.date_range("2022-01-01", periods=4, freq="D"))
    with pytest.raises(ValueError):
        evaluate.selection_score(y, p, pd.date_range("2020-12-30", periods=4, freq="D"))


def test_live_consistency_copied_when_present(tmp_path):
    payload = {"generated": "x", "stations": {"syn-a": {"days_compared": 3, "rh": {"max_abs_diff": 0.0}}}}
    (tmp_path / "live_consistency.json").write_text(json.dumps(payload), encoding="utf-8")
    out = evaluate._read_live_consistency(tmp_path)
    assert out["present"] is True and out["stations"] == payload["stations"]


def test_main_cli(synthetic_data_dir, tmp_path):
    rc = evaluate.main(["--data", str(synthetic_data_dir), "--out", str(tmp_path / "cli"), "--stations", "syn-a,syn-b",
                        "--quick", "--horizons", "1", "--thresholds", "1", "--kinds", "lr", "--n-boot", "20"])
    assert rc == 0
    s = _load(tmp_path / "cli" / "summary.json")
    assert s["meta"]["stations"] == ["syn-a", "syn-b"]
    assert "skipped" in s["loso"] or set(s["loso"]["results"]) == {"lr"}
    assert evaluate.main(["--data", str(synthetic_data_dir), "--out", str(tmp_path / "bad"), "--stations", "khong-co"]) == 2


def test_real_data_quick_lr(real_data_dir, tmp_path):
    t0 = time.perf_counter()
    s = evaluate.run({"data_dir": str(real_data_dir), "out_dir": str(tmp_path / "real"), "horizons": [1],
                      "thresholds": [1.0], "kinds": ["lr"], "quick": True, "seed": 0})
    dt = time.perf_counter() - t0
    m = s["results"]["1|1.0"]["test"]["lr"]
    print("\nREAL quick lr h=1 thr=1.0 stations=%s n_test=%d auroc=%.4f %s brier=%.4f %s brier_skill=%.4f %s "
          "ref_brier=%.4f runtime_s=%.1f" % (",".join(s["meta"]["stations"]), m["n"], m["auroc"], m["auroc_ci"],
                                              m["brier"], m["brier_ci"], m["brier_skill"], m["brier_skill_ci"],
                                              s["results"]["1|1.0"]["reference"]["brier"], dt))
    nb = s["nwp_baseline"]
    print("REAL nwp n=%s model_auroc=%s nwp_auroc=%s diff_ci=%s" % (
        nb.get("n"), nb.get("model", {}).get("auroc"), nb.get("nwp", {}).get("auroc"),
        nb.get("auroc_model_minus_nwp_ci")))
    print("REAL live_consistency present=%s" % s["live_consistency"]["present"])
    assert m["n"] > 0
    assert s["live_consistency"]["present"] is True


def test_headline_is_compact_and_matches_summary(syn_run):
    """headline.json là bản gọn của summary.json cho trang web: số lấy đúng từ summary, nhỏ hơn nhiều."""
    out = syn_run["out"]
    head, summ = _load(out / "headline.json"), _load(out / "summary.json")
    assert (out / "headline.json").stat().st_size < (out / "summary.json").stat().st_size
    key = head["khoa_chinh"]
    assert head["test_rows"] == summ["results"][key]["n_test"]
    for kind, m in head["mo_hinh"].items():
        assert m["auroc"] == summ["results"][key]["test"][kind]["auroc"]
    assert set(head["mo_hinh_chon"]) == set(_load(out / "chosen.json"))
    assert head["theo_horizon"] and all("brier_skill_ci" in r for r in head["theo_horizon"])
