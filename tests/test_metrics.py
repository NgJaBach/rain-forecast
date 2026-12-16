"""Kiểm thử raincast/metrics.py: đối chiếu với scikit-learn, ca tính tay, bootstrap theo khối, chi phí."""
import json
import time

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as skm

from raincast import metrics as M


def _random_case(seed, n=2000, ties=True):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.35).astype(int)
    p = np.clip(0.3 * y + rng.random(n) * 0.7, 0, 1)
    if ties:
        p = np.round(p, 1)  # nhiều giá trị bằng nhau, cả giữa hai lớp
    return y, p


# ---------------------------------------------------------------------------
# Đối chiếu với scikit-learn
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("ties", [True, False])
def test_against_sklearn(seed, ties):
    y, p = _random_case(seed, ties=ties)
    assert M.auroc(y, p) == pytest.approx(skm.roc_auc_score(y, p), abs=1e-12)
    assert M.brier(y, p) == pytest.approx(skm.brier_score_loss(y, p), abs=1e-12)
    q = np.clip(p, 0.01, 0.99)  # trong khoảng không bị kẹp, hai cách kẹp cho cùng kết quả
    assert M.log_loss(y, q) == pytest.approx(skm.log_loss(y, q), abs=1e-12)
    for t in (0.3, 0.5, 0.7):
        assert M.accuracy_at(y, p, t) == pytest.approx(skm.accuracy_score(y, (p >= t).astype(int)), abs=1e-12)


def test_auroc_ties_by_hand():
    # mọi điểm bằng nhau: 0.5; một cặp hòa giữa hai lớp tính 0.5
    assert M.auroc([0, 1, 0, 1], [0.3, 0.3, 0.3, 0.3]) == pytest.approx(0.5)
    # cặp (dương, âm): (0.8, 0.2)=1, (0.8, 0.5)=1, (0.5, 0.2)=1, (0.5, 0.5)=0.5 -> 3.5/4
    assert M.auroc([1, 1, 0, 0], [0.8, 0.5, 0.2, 0.5]) == pytest.approx(0.875)
    assert M.auroc([True, False], [0.9, 0.1]) == 1.0
    assert M.auroc([1, 0], [0.1, 0.9]) == 0.0


def test_tpr_fpr_against_sklearn_confusion():
    y, p = _random_case(5)
    for t in (0.2, 0.5, 0.8):
        tn, fp, fn, tp = skm.confusion_matrix(y, (p >= t).astype(int), labels=[0, 1]).ravel()
        tpr, fpr = M.tpr_fpr_at(y, p, t)
        assert tpr == pytest.approx(tp / (tp + fn))
        assert fpr == pytest.approx(fp / (fp + tn))


def test_log_loss_clipping():
    # p = 0 với y = 1 bị kẹp về 1e-6, không ra vô hạn
    assert M.log_loss([1], [0.0]) == pytest.approx(-np.log(1e-6))
    assert M.log_loss([0], [1.0]) == pytest.approx(-np.log(1e-6), rel=1e-6)
    assert M.log_loss([1, 0], [1.0, 0.0]) == pytest.approx(-np.log(1 - 1e-6))


def test_brier_skill():
    y, p = _random_case(3, ties=False)
    clim = np.full(len(y), y.mean())
    expect = 1 - skm.brier_score_loss(y, p) / skm.brier_score_loss(y, clim)
    assert M.brier_skill(y, p, clim) == pytest.approx(expect, abs=1e-12)
    assert M.brier_skill(y, p, float(y.mean())) == pytest.approx(expect, abs=1e-12)  # tham chiếu vô hướng
    assert M.brier_skill(y, clim, clim) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        M.brier_skill([0, 1], [0.5, 0.5], [0.0, 1.0])  # tham chiếu hoàn hảo


# ---------------------------------------------------------------------------
# ECE trên ca tính tay
# ---------------------------------------------------------------------------

def test_ece_hand_cases():
    # dự báo hằng 0.9 trên tỷ lệ mưa 50%: |0.9 - 0.5| = 0.4
    assert M.ece([0, 1] * 50, [0.9] * 100) == pytest.approx(0.4)
    # hiệu chỉnh hoàn hảo theo từng khoảng: 0.25 với 1 trên 4 ngày mưa, 0.75 với 3 trên 4
    y = [1, 0, 0, 0, 1, 1, 1, 0]
    p = [0.25] * 4 + [0.75] * 4
    assert M.ece(y, p) == pytest.approx(0.0, abs=1e-12)
    # hai khoảng lệch: khoảng [0.1, 0.2) có p 0.1 và tỷ lệ 0 (lệch 0.1), khoảng cuối có p 1.0 và tỷ lệ 0.5
    assert M.ece([0, 0, 1, 0], [0.1, 0.1, 1.0, 1.0]) == pytest.approx(0.5 * 0.1 + 0.5 * 0.5)
    # p = 1.0 rơi vào khoảng cuối, không tràn
    assert M.ece([1], [1.0]) == 0.0
    # một khoảng: ECE bằng |trung bình p - tỷ lệ mưa|
    assert M.ece([0, 1, 1], [0.2, 0.4, 0.9], n_bins=1) == pytest.approx(abs(0.5 - 2 / 3))


def test_ece_calibrated_sample_near_zero():
    rng = np.random.default_rng(7)
    p = rng.random(200_000)
    y = (rng.random(p.size) < p).astype(int)
    assert M.ece(y, p) < 0.01


# ---------------------------------------------------------------------------
# Bootstrap theo khối
# ---------------------------------------------------------------------------

def _pooled_case(n_days=730, n_st=3, seed=0, gap=0.2):
    """Dữ liệu kiểu gộp nhiều trạm: mỗi ngày tối đa n_st dòng, một phần dòng bị thiếu như ngày thiếu số đo."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2022-01-01", periods=n_days, freq="D")
    dates = np.repeat(days.values, n_st)
    keep = rng.random(dates.size) >= gap
    dates = dates[keep]
    n = dates.size
    y = (rng.random(n) < 0.35).astype(int)
    p = np.clip(0.25 * y + rng.random(n) * 0.75, 0, 1)
    perm = rng.permutation(n)  # thứ tự dòng không theo ngày: hàm phải tự gom theo ngày
    return y[perm], p[perm], pd.DatetimeIndex(dates[perm])


@pytest.mark.parametrize("fn", [M.auroc, M.brier, M.log_loss])
def test_bootstrap_ci_contains_point_and_reproducible(fn):
    y, p, d = _pooled_case()
    est = fn(y, p)
    lo, hi = M.block_bootstrap_ci(fn, y, p, d, n=300, seed=1)
    assert lo <= est <= hi
    assert lo < hi
    assert (lo, hi) == M.block_bootstrap_ci(fn, y, p, d, n=300, seed=1)
    assert (lo, hi) != M.block_bootstrap_ci(fn, y, p, d, n=300, seed=2)


def test_bootstrap_accepts_list_and_string_dates():
    y, p, d = _pooled_case(n_days=120)
    a = M.block_bootstrap_ci(M.brier, y, p, d, n=50, seed=0)
    b = M.block_bootstrap_ci(M.brier, list(y), list(p), [str(x.date()) for x in d], n=50, seed=0)
    assert a == b


def test_bootstrap_keeps_dates_and_blocks_together():
    """Mẹo đếm: p mã hóa chỉ số ngày; trong mỗi mẫu, số lần một ngày xuất hiện phải bằng (số dòng gốc của ngày)
    nhân (số lần khối của nó được chọn), và mọi ngày trong cùng một khối có cùng hệ số nhân đó."""
    block_days = 14
    y, _, d = _pooled_case(n_days=200, n_st=4, seed=3, gap=0.3)
    day_num = (d.values.astype("datetime64[D]").astype(np.int64))
    day_id = day_num - day_num.min()
    n_ids = int(day_id.max()) + 1
    p = (day_id + 0.5) / n_ids  # mỗi ngày một giá trị p riêng, giải mã lại được
    orig = np.bincount(day_id, minlength=n_ids)
    block_of_day = np.arange(n_ids) // block_days
    n_blocks = len(np.unique(block_of_day[orig > 0]))
    seen = []

    def check(yb, pb):
        ids = np.floor(np.asarray(pb) * n_ids).astype(int)
        cnt = np.bincount(ids, minlength=n_ids)
        present = orig > 0
        mult = np.zeros(n_ids)
        mult[present] = cnt[present] / orig[present]
        assert np.all(cnt[~present] == 0)
        assert np.allclose(mult, np.round(mult))  # ngày đi trọn vẹn (mọi trạm của ngày đó)
        for b in np.unique(block_of_day[present]):
            m = mult[(block_of_day == b) & present]
            assert np.all(m == m[0])  # cả khối cùng hệ số
        # tổng số lần chọn khối bằng số khối có dữ liệu
        per_block = [mult[(block_of_day == b) & present][0] for b in np.unique(block_of_day[present])]
        assert sum(per_block) == n_blocks
        seen.append(len(pb))
        return float(np.mean(pb))

    M.block_bootstrap_ci(check, y, p, d, block_days=block_days, n=200, seed=0)
    assert len(seen) == 200
    assert len(set(seen)) > 1  # khối có số dòng khác nhau nên độ dài mẫu thay đổi


def test_bootstrap_pairs_per_row_kwargs():
    y, p, d = _pooled_case(n_days=300)
    # p_ref trùng p: mọi mẫu ghép cặp cho Brier skill đúng bằng 0
    lo, hi = M.block_bootstrap_ci(M.brier_skill, y, p, d, n=100, seed=0, p_ref=p)
    assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(0.0, abs=1e-12)
    # đối số vô hướng truyền nguyên
    lo, hi = M.block_bootstrap_ci(M.accuracy_at, y, p, d, n=100, seed=0, threshold=0.6)
    assert lo <= M.accuracy_at(y, p, 0.6) <= hi


def test_bootstrap_errors():
    y, p, d = _pooled_case(n_days=60)
    with pytest.raises(ValueError):
        M.block_bootstrap_ci(M.brier, y, p, d[:-1], n=10)
    with pytest.raises(ValueError):
        M.block_bootstrap_ci(M.brier, y, p, d, block_days=1000, n=10)  # chỉ một khối
    with pytest.raises(ValueError):
        M.block_bootstrap_ci(M.brier, y, p, d, block_days=0, n=10)
    with pytest.raises(ValueError):
        M.block_bootstrap_ci(M.brier, y, p, d, n=0)
    # AUROC: mọi mẫu chỉ có một lớp thì báo lỗi thay vì trả khoảng giả
    y1 = np.zeros(len(y), dtype=int)
    with pytest.raises(ValueError):
        M.block_bootstrap_ci(M.auroc, y1, p, d, block_days=7, n=50)


def test_bootstrap_timing_30k_rows():
    rng = np.random.default_rng(0)
    n = 30_000
    days = pd.date_range("2022-01-01", periods=n // 14 + 1, freq="D")
    d = pd.DatetimeIndex(np.repeat(days.values, 14)[:n])
    y = (rng.random(n) < 0.3).astype(int)
    p = np.clip(0.3 * y + rng.random(n) * 0.7, 0, 1)
    t0 = time.perf_counter()
    lo, hi = M.block_bootstrap_ci(M.auroc, y, p, d, n=1000, seed=0)
    dt = time.perf_counter() - t0
    print("TIMING block_bootstrap_ci auroc n=1000 rows=30000: %.2f s" % dt)
    assert lo <= M.auroc(y, p) <= hi
    assert dt < 20.0


# ---------------------------------------------------------------------------
# summarize
# ---------------------------------------------------------------------------

def test_summarize_keys_and_values():
    y, p, d = _pooled_case(n_days=400)
    clim = np.full(len(y), y.mean())
    s = M.summarize(y, p, p_ref=clim, dates=d, n_boot=100)
    for k in ("n", "base_rate", "auroc", "brier", "brier_skill", "ece", "log_loss", "accuracy_at_0.5",
              "auroc_ci", "brier_ci", "brier_skill_ci"):
        assert k in s
    assert s["n"] == len(y)
    assert s["auroc"] == pytest.approx(M.auroc(y, p))
    assert s["brier_skill"] == pytest.approx(M.brier_skill(y, p, clim))
    assert s["auroc_ci"][0] <= s["auroc"] <= s["auroc_ci"][1]
    assert s["brier_ci"][0] <= s["brier"] <= s["brier_ci"][1]
    # summarize dùng cùng bootstrap với block_bootstrap_ci
    assert tuple(s["brier_ci"]) == pytest.approx(M.block_bootstrap_ci(M.brier, y, p, d, n=100, seed=0))
    json.dumps(s)  # ghi JSON được

    s0 = M.summarize(y, p)
    assert "brier_skill" not in s0 and "auroc_ci" not in s0


def test_summarize_single_class_and_errors():
    s = M.summarize([0, 0, 0], [0.1, 0.2, 0.3])
    assert s["auroc"] is None and s["base_rate"] == 0.0
    with pytest.raises(ValueError):
        M.summarize([0, 1], [0.2, 0.8], n_boot=10)  # thiếu dates
    with pytest.raises(ValueError):
        M.summarize([], [])


# ---------------------------------------------------------------------------
# Chi phí kỳ vọng và ngưỡng Bayes
# ---------------------------------------------------------------------------

def test_expected_cost_hand_example():
    y = [1, 1, 0, 0, 1]
    p = [0.9, 0.2, 0.6, 0.1, 0.5]
    # ngưỡng 0.5: hành động ở dòng 0, 2, 4; bỏ lỡ mưa ở dòng 1 (FN), mang ô thừa ở dòng 2 (FP)
    assert M.expected_cost(y, p, cost_fn=10, cost_fp=2, threshold=0.5) == pytest.approx((10 + 2) / 5)
    # ngưỡng 0: luôn hành động, 2 ngày khô bị tính FP
    assert M.expected_cost(y, p, 10, 2, 0.0) == pytest.approx(2 * 2 / 5)
    # ngưỡng trên 1: không bao giờ hành động, 3 ngày mưa bị tính FN
    assert M.expected_cost(y, p, 10, 2, 1.01) == pytest.approx(3 * 10 / 5)
    assert M.bayes_threshold(cost_fn=10, cost_fp=2) == pytest.approx(2 / 12)
    assert M.bayes_threshold(1, 1) == 0.5
    assert M.bayes_threshold(0, 5) == 1.0


@pytest.mark.parametrize("c_fn,c_fp", [(4.0, 1.0), (1.0, 1.0), (1.0, 3.0)])
def test_bayes_threshold_minimises_cost_on_calibrated_sample(c_fn, c_fp):
    rng = np.random.default_rng(11)
    p = rng.random(200_000)
    y = (rng.random(p.size) < p).astype(int)  # p hiệu chỉnh đúng
    t_star = M.bayes_threshold(c_fn, c_fp)
    grid = np.linspace(0, 1, 101)
    costs = np.array([M.expected_cost(y, p, c_fn, c_fp, t) for t in grid])
    c_star = M.expected_cost(y, p, c_fn, c_fp, t_star)
    assert c_star <= costs.min() + 2e-3
    assert abs(grid[int(np.argmin(costs))] - t_star) <= 0.05
    # đối chiếu giải tích với p đều trên [0, 1]: c_fn t^2 / 2 + c_fp (1 - t)^2 / 2
    assert c_star == pytest.approx(c_fn * t_star ** 2 / 2 + c_fp * (1 - t_star) ** 2 / 2, abs=5e-3)


def test_cost_errors():
    with pytest.raises(ValueError):
        M.bayes_threshold(0, 0)
    with pytest.raises(ValueError):
        M.bayes_threshold(-1, 1)
    with pytest.raises(ValueError):
        M.expected_cost([1, 0], [0.5, 0.5], float("nan"), 1, 0.5)


# ---------------------------------------------------------------------------
# Đầu vào hỏng
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fn", [M.auroc, M.brier, M.ece, M.log_loss, M.accuracy_at])
def test_bad_inputs(fn):
    with pytest.raises(ValueError):
        fn([], [])
    with pytest.raises(ValueError):
        fn([0, 1], [0.5])
    with pytest.raises(ValueError):
        fn([0, 2], [0.5, 0.5])
    with pytest.raises(ValueError):
        fn([0, 1], [0.5, 1.5])
    with pytest.raises(ValueError):
        fn([0, 1], [0.5, float("nan")])
    with pytest.raises(ValueError):
        fn([[0, 1]], [[0.5, 0.5]])


def test_single_class_errors():
    with pytest.raises(ValueError, match="hai lớp"):
        M.auroc([1, 1, 1], [0.2, 0.5, 0.9])
    with pytest.raises(ValueError):
        M.tpr_fpr_at([0, 0], [0.2, 0.9], 0.5)
    # các chỉ số không cần hai lớp vẫn tính được
    assert M.brier([1, 1], [1.0, 0.5]) == pytest.approx(0.125)
    assert M.ece([0, 0], [0.0, 0.0]) == 0.0
    with pytest.raises(ValueError):
        M.ece([0, 1], [0.1, 0.9], n_bins=0)


def test_real_data_smoke(real_data_dir):
    """Chạy trên một trạm thật: khí hậu theo tháng của train làm dự báo, chỉ để kiểm hàm chạy được với ngày thật."""
    d = pd.read_csv(real_data_dir / "daily_hai-phong.csv.gz", parse_dates=["date"], index_col="date")
    g = d["gauge_mm"].dropna()
    y = (g.values >= 1.0).astype(int)
    train = g.index <= pd.Timestamp("2020-12-31")
    rate = pd.Series(y[train], index=g.index[train]).groupby(g.index[train].month).mean()
    p = rate.reindex(g.index.month).values
    test = g.index >= pd.Timestamp("2022-01-01")
    s = M.summarize(y[test], p[test], p_ref=float(y[train].mean()), dates=g.index[test], n_boot=200)
    assert s["auroc_ci"][0] <= s["auroc"] <= s["auroc_ci"][1]
    print("REAL hai-phong monthly-climatology test:", json.dumps(s))
