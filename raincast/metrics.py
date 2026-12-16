"""Chỉ số đánh giá dự báo xác suất mưa (chỉ dùng numpy, scipy và pandas).

Quy ước: y là nhãn 0/1 (1 là có mưa đo tại trạm vượt ngưỡng), p là xác suất dự báo lớp 1, nằm trong
đoạn [0, 1]. Quy tắc quyết định là "hành động (báo mưa, mang ô) khi p >= ngưỡng".

Các hàm nhận list hoặc mảng numpy. Đầu vào rỗng, độ dài lệch nhau, nhãn khác 0/1, xác suất ngoài [0, 1]
hoặc NaN, và trường hợp chỉ có một lớp với chỉ số cần cả hai lớp (AUROC, TPR/FPR) gây ValueError kèm
thông báo tiếng Việt.

Khoảng tin cậy dùng bootstrap theo khối ngày liên tục (block_bootstrap_ci): mọi dòng có ngày nằm trong
cùng một khối được lấy lại cùng nhau, nên các trạm của cùng một ngày luôn đi chung và tự tương quan theo
thời gian trong một khối được giữ nguyên.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ArrayLike = Union[Sequence[float], np.ndarray]

LOG_LOSS_EPS = 1e-6

__all__ = [
    "auroc", "brier", "brier_skill", "ece", "log_loss", "accuracy_at", "tpr_fpr_at",
    "block_bootstrap_ci", "summarize", "expected_cost", "bayes_threshold",
]


# ---------------------------------------------------------------------------
# Kiểm tra đầu vào
# ---------------------------------------------------------------------------

def _as_labels(y: ArrayLike) -> np.ndarray:
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError("nhãn y phải là dãy một chiều")
    if y_arr.size == 0:
        raise ValueError("dữ liệu rỗng: không có dòng nào để tính chỉ số")
    if y_arr.dtype == bool:
        return y_arr.astype(np.float64)
    try:
        y_f = y_arr.astype(np.float64)
    except (TypeError, ValueError):
        raise ValueError("nhãn y phải là số 0 hoặc 1") from None
    if not np.all((y_f == 0.0) | (y_f == 1.0)):
        raise ValueError("nhãn y chỉ được là 0 (không mưa) hoặc 1 (có mưa)")
    return y_f


def _as_probs(p: ArrayLike, name: str = "p") -> np.ndarray:
    try:
        p_arr = np.asarray(p, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("xác suất %s phải là số" % name) from None
    if p_arr.ndim != 1:
        raise ValueError("xác suất %s phải là dãy một chiều" % name)
    if p_arr.size == 0:
        raise ValueError("dữ liệu rỗng: không có xác suất %s nào" % name)
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("xác suất %s có giá trị NaN hoặc vô hạn" % name)
    if np.any(p_arr < 0.0) or np.any(p_arr > 1.0):
        raise ValueError("xác suất %s phải nằm trong đoạn [0, 1]" % name)
    return p_arr


def _check(y: ArrayLike, p: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
    y_arr = _as_labels(y)
    p_arr = _as_probs(p)
    if y_arr.size != p_arr.size:
        raise ValueError("số nhãn (%d) khác số xác suất (%d)" % (y_arr.size, p_arr.size))
    return y_arr, p_arr


def _need_both_classes(y_arr: np.ndarray, what: str) -> None:
    n_pos = float(y_arr.sum())
    if n_pos == 0.0 or n_pos == y_arr.size:
        raise ValueError("%s cần cả hai lớp (có mưa và không mưa), dữ liệu chỉ có một lớp" % what)


# ---------------------------------------------------------------------------
# Lõi tính toán không kiểm tra (dùng trong vòng bootstrap)
# ---------------------------------------------------------------------------

def _auroc_raw(y: np.ndarray, p: np.ndarray) -> float:
    """AUROC theo hạng (thống kê Mann-Whitney), giá trị bằng nhau nhận hạng trung bình; nan nếu một lớp."""
    n = y.size
    n_pos = float(y.sum())
    n_neg = n - n_pos
    if n_pos == 0.0 or n_neg == 0.0:
        return float("nan")
    ranks = rankdata(p, method="average")
    r_pos = float(ranks[y == 1.0].sum())
    return (r_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def _brier_raw(y: np.ndarray, p: np.ndarray) -> float:
    d = p - y
    return float(np.dot(d, d) / d.size)


def _brier_skill_raw(y: np.ndarray, p: np.ndarray, p_ref: np.ndarray) -> float:
    b_ref = _brier_raw(y, p_ref)
    if b_ref == 0.0:
        return float("nan")
    return 1.0 - _brier_raw(y, p) / b_ref


# ---------------------------------------------------------------------------
# Chỉ số điểm
# ---------------------------------------------------------------------------

def auroc(y: ArrayLike, p: ArrayLike) -> float:
    """Diện tích dưới đường ROC, tính theo hạng (Mann-Whitney U chia n_pos * n_neg).

    Các xác suất bằng nhau nhận hạng trung bình, tương đương tính một cặp hòa là 0.5. Cần cả hai lớp.
    """
    y_arr, p_arr = _check(y, p)
    _need_both_classes(y_arr, "AUROC")
    return float(_auroc_raw(y_arr, p_arr))


def brier(y: ArrayLike, p: ArrayLike) -> float:
    """Điểm Brier: trung bình (p - y)^2. Càng nhỏ càng tốt."""
    y_arr, p_arr = _check(y, p)
    return _brier_raw(y_arr, p_arr)


def brier_skill(y: ArrayLike, p: ArrayLike, p_ref: Union[ArrayLike, float]) -> float:
    """Điểm Brier so với dự báo tham chiếu: 1 - brier(y, p) / brier(y, p_ref).

    p_ref thường là khí hậu theo ngày trong năm; có thể là một số (cùng xác suất cho mọi dòng) hoặc một
    dãy cùng độ dài với y. Dương là tốt hơn tham chiếu, 0 là ngang, âm là kém hơn. Gây ValueError nếu
    brier của tham chiếu bằng 0 (tham chiếu hoàn hảo, tỷ số không xác định).
    """
    y_arr, p_arr = _check(y, p)
    if np.ndim(p_ref) == 0:
        ref = _as_probs(np.full(y_arr.size, float(p_ref)), "p_ref")
    else:
        ref = _as_probs(p_ref, "p_ref")
    if ref.size != y_arr.size:
        raise ValueError("số xác suất tham chiếu (%d) khác số nhãn (%d)" % (ref.size, y_arr.size))
    b_ref = _brier_raw(y_arr, ref)
    if b_ref == 0.0:
        raise ValueError("brier của dự báo tham chiếu bằng 0, không tính được Brier skill")
    return 1.0 - _brier_raw(y_arr, p_arr) / b_ref


def ece(y: ArrayLike, p: ArrayLike, n_bins: int = 10) -> float:
    """Sai số hiệu chỉnh kỳ vọng với n_bins khoảng đều nhau trên [0, 1].

    Khoảng thứ k là [k/n_bins, (k+1)/n_bins), khoảng cuối gồm cả 1.0. ECE = tổng theo khoảng của
    (số dòng trong khoảng / tổng số dòng) * |trung bình p - tỷ lệ có mưa|. Khoảng rỗng không đóng góp.
    """
    y_arr, p_arr = _check(y, p)
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins phải là số nguyên dương")
    n_bins = int(n_bins)
    idx = np.minimum((p_arr * n_bins).astype(np.int64), n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins).astype(np.float64)
    sum_p = np.bincount(idx, weights=p_arr, minlength=n_bins)
    sum_y = np.bincount(idx, weights=y_arr, minlength=n_bins)
    return float(np.abs(sum_p - sum_y).sum() / y_arr.size)


def log_loss(y: ArrayLike, p: ArrayLike) -> float:
    """Log loss (entropy chéo nhị phân, logarit tự nhiên), p được kẹp vào [1e-6, 1 - 1e-6]."""
    y_arr, p_arr = _check(y, p)
    q = np.clip(p_arr, LOG_LOSS_EPS, 1.0 - LOG_LOSS_EPS)
    return float(-np.mean(y_arr * np.log(q) + (1.0 - y_arr) * np.log1p(-q)))


def accuracy_at(y: ArrayLike, p: ArrayLike, threshold: float = 0.5) -> float:
    """Tỷ lệ dự đoán đúng với quy tắc "dự đoán có mưa khi p >= threshold"."""
    y_arr, p_arr = _check(y, p)
    pred = (p_arr >= float(threshold)).astype(np.float64)
    return float(np.mean(pred == y_arr))


def tpr_fpr_at(y: ArrayLike, p: ArrayLike, threshold: float) -> Tuple[float, float]:
    """(TPR, FPR) với quy tắc "dự đoán có mưa khi p >= threshold".

    TPR = số ngày mưa được báo / số ngày mưa; FPR = số ngày khô bị báo mưa / số ngày khô. Cần cả hai lớp.
    """
    y_arr, p_arr = _check(y, p)
    _need_both_classes(y_arr, "TPR và FPR")
    act = p_arr >= float(threshold)
    pos = y_arr == 1.0
    tpr = float(np.sum(act & pos) / np.sum(pos))
    fpr = float(np.sum(act & ~pos) / np.sum(~pos))
    return tpr, fpr


# ---------------------------------------------------------------------------
# Quyết định theo chi phí
# ---------------------------------------------------------------------------

def _check_costs(cost_fn: float, cost_fp: float) -> Tuple[float, float]:
    try:
        c_fn, c_fp = float(cost_fn), float(cost_fp)
    except (TypeError, ValueError):
        raise ValueError("chi phí phải là số") from None
    if not (math.isfinite(c_fn) and math.isfinite(c_fp)) or c_fn < 0 or c_fp < 0:
        raise ValueError("chi phí phải là số hữu hạn không âm")
    if c_fn + c_fp == 0:
        raise ValueError("hai chi phí không được cùng bằng 0")
    return c_fn, c_fp


def expected_cost(y: ArrayLike, p: ArrayLike, cost_fn: float, cost_fp: float, threshold: float) -> float:
    """Chi phí trung bình mỗi dòng (mỗi ngày) của quy tắc "hành động khi p >= threshold".

    cost_fn: chi phí khi trời mưa mà không hành động (bị ướt); cost_fp: chi phí khi hành động mà trời không
    mưa (mang ô thừa). Hành động đúng lúc có mưa và không hành động lúc trời khô đều có chi phí 0.
    """
    y_arr, p_arr = _check(y, p)
    c_fn, c_fp = _check_costs(cost_fn, cost_fp)
    act = p_arr >= float(threshold)
    pos = y_arr == 1.0
    n_fn = float(np.sum(pos & ~act))
    n_fp = float(np.sum(~pos & act))
    return (c_fn * n_fn + c_fp * n_fp) / y_arr.size


def bayes_threshold(cost_fn: float, cost_fp: float) -> float:
    """Ngưỡng Bayes cost_fp / (cost_fp + cost_fn).

    Với xác suất đã hiệu chỉnh p (đúng là xác suất có mưa), hành động có chi phí kỳ vọng (1 - p) * cost_fp,
    không hành động có chi phí kỳ vọng p * cost_fn; hành động có lợi khi và chỉ khi p >= cost_fp / (cost_fp +
    cost_fn). Vì vậy đây là ngưỡng tối ưu cho expected_cost khi xác suất đã hiệu chỉnh; với xác suất chưa
    hiệu chỉnh thì không còn bảo đảm này.
    """
    c_fn, c_fp = _check_costs(cost_fn, cost_fp)
    return c_fp / (c_fp + c_fn)


# ---------------------------------------------------------------------------
# Bootstrap theo khối ngày
# ---------------------------------------------------------------------------

def _day_numbers(dates, n_rows: int) -> np.ndarray:
    """Đổi ngày (DatetimeIndex, chuỗi, datetime64, ...) thành số ngày nguyên."""
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(dates))
    except (TypeError, ValueError, OverflowError):
        raise ValueError("không đọc được cột ngày (dates)") from None
    if len(idx) != n_rows:
        raise ValueError("số ngày (%d) khác số nhãn (%d)" % (len(idx), n_rows))
    if idx.hasnans:
        raise ValueError("cột ngày (dates) có giá trị trống")
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.values.astype("datetime64[D]").astype(np.int64)


def _block_layout(dates, n_rows: int, block_days: int):
    """Chia các dòng vào khối ngày liên tục cố định, bắt đầu từ ngày nhỏ nhất.

    Trả (order, starts, counts): order sắp dòng theo khối, khối thứ b chiếm order[starts[b]:starts[b]+counts[b]].
    Chỉ giữ khối có ít nhất một dòng (khối rỗng do thiếu số đo bị bỏ khỏi tập lấy lại).
    """
    if isinstance(block_days, bool) or not isinstance(block_days, (int, np.integer)) or block_days < 1:
        raise ValueError("block_days phải là số nguyên dương")
    day = _day_numbers(dates, n_rows)
    block = (day - day.min()) // int(block_days)
    order = np.argsort(block, kind="stable")
    _, starts, counts = np.unique(block[order], return_index=True, return_counts=True)
    return order, starts.astype(np.int64), counts.astype(np.int64)


def _replicate_indices(rng: np.random.Generator, order, starts, counts) -> np.ndarray:
    """Chỉ số dòng của một mẫu bootstrap: chọn có hoàn lại đúng số khối, ghép mọi dòng của từng khối."""
    n_blocks = starts.size
    pick = rng.integers(0, n_blocks, size=n_blocks)
    c = counts[pick]
    total = int(c.sum())
    ends = np.cumsum(c)
    offset = np.arange(total, dtype=np.int64) - np.repeat(ends - c, c)
    return order[np.repeat(starts[pick], c) + offset]


def _is_per_row(v, n_rows: int) -> bool:
    if isinstance(v, (str, bytes)) or np.ndim(v) == 0:
        return False
    return np.ndim(v) >= 1 and len(v) == n_rows


def _bootstrap_stats(fns: Dict[str, Callable], y, p, dates, block_days: int, n: int, seed: int,
                     kw_per_fn: Optional[Dict[str, dict]] = None) -> Dict[str, np.ndarray]:
    """Tính nhiều chỉ số trên cùng các mẫu bootstrap theo khối; mẫu lỗi hoặc NaN ghi là NaN."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("số lần bootstrap n phải là số nguyên dương")
    order, starts, counts = _block_layout(dates, y.size, block_days)
    if starts.size < 2:
        raise ValueError("cần ít nhất 2 khối ngày để bootstrap theo khối (hiện có %d)" % starts.size)
    kw_per_fn = kw_per_fn or {}
    split = {}
    for name in fns:
        kw = kw_per_fn.get(name, {})
        rows = {k: np.asarray(v) for k, v in kw.items() if _is_per_row(v, y.size)}
        fixed = {k: v for k, v in kw.items() if k not in rows}
        split[name] = (rows, fixed)
    rng = np.random.default_rng(seed)
    out = {name: np.full(int(n), np.nan) for name in fns}
    for b in range(int(n)):
        ix = _replicate_indices(rng, order, starts, counts)
        yb, pb = y[ix], p[ix]
        for name, fn in fns.items():
            rows, fixed = split[name]
            kb = dict(fixed)
            for k, v in rows.items():
                kb[k] = v[ix]
            try:
                val = float(fn(yb, pb, **kb))
            except ValueError:
                continue
            out[name][b] = val
    return out


def _percentile_ci(stats: np.ndarray, alpha: float, what: str) -> Tuple[float, float]:
    ok = stats[np.isfinite(stats)]
    if ok.size < max(1, stats.size // 2):
        raise ValueError("quá nhiều mẫu bootstrap không tính được %s (%d trên %d mẫu hợp lệ)"
                         % (what, ok.size, stats.size))
    lo, hi = np.percentile(ok, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def block_bootstrap_ci(fn: Callable, y: ArrayLike, p: ArrayLike, dates, block_days: int = 14, n: int = 1000,
                       seed: int = 0, alpha: float = 0.05, **kw) -> Tuple[float, float]:
    """Khoảng tin cậy (1 - alpha) theo phân vị của fn(y, p, **kw) bằng bootstrap theo khối ngày.

    Trục thời gian được chia thành các khối block_days ngày lịch liên tục, bắt đầu từ ngày nhỏ nhất. Mọi dòng có
    ngày rơi vào cùng một khối di chuyển cùng nhau (các trạm của cùng một ngày luôn đi chung). Mỗi mẫu chọn có
    hoàn lại đúng số khối có dữ liệu. Khối rỗng (không có dòng nào) không tham gia.

    Đối số từ khóa trong kw có độ dài bằng len(y) (ví dụ p_ref của brier_skill) được lấy lại theo cùng chỉ số
    với y và p (ghép cặp); đối số vô hướng (ví dụ threshold, n_bins) truyền nguyên.

    Mẫu làm fn gây ValueError (ví dụ AUROC khi mẫu chỉ có một lớp) bị bỏ qua; nếu hơn một nửa số mẫu bị bỏ thì
    gây ValueError. Cần ít nhất 2 khối có dữ liệu.
    """
    y_arr, p_arr = _check(y, p)
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha phải nằm trong khoảng (0, 1)")
    stats = _bootstrap_stats({"m": fn}, y_arr, p_arr, dates, block_days, n, seed, {"m": kw})["m"]
    return _percentile_ci(stats, float(alpha), getattr(fn, "__name__", "chỉ số"))


# ---------------------------------------------------------------------------
# Tổng hợp
# ---------------------------------------------------------------------------

def summarize(y: ArrayLike, p: ArrayLike, p_ref: Optional[Union[ArrayLike, float]] = None, dates=None,
              n_boot: int = 0, block_days: int = 14, seed: int = 0) -> Dict[str, object]:
    """Bảng chỉ số của một tập dự báo, giá trị kiểu Python (ghi JSON được).

    Khóa: n, base_rate, auroc, brier, ece, log_loss, accuracy_at_0.5; brier_skill khi có p_ref. Khi n_boot > 0
    (cần dates): auroc_ci, brier_ci dạng [thấp, cao] (95%, bootstrap theo khối block_days ngày) và
    brier_skill_ci nếu có p_ref (p_ref được lấy lại ghép cặp với p).

    Khác các hàm đơn lẻ: nếu dữ liệu chỉ có một lớp (ví dụ một trạm không có ngày mưa to nào trong test),
    auroc và auroc_ci là None thay vì gây lỗi; brier_skill là None nếu brier của tham chiếu bằng 0. Dữ liệu
    rỗng hoặc sai định dạng vẫn gây ValueError.
    """
    y_arr, p_arr = _check(y, p)
    two_classes = 0.0 < float(y_arr.sum()) < y_arr.size
    res: Dict[str, object] = {
        "n": int(y_arr.size),
        "base_rate": float(y_arr.mean()),
        "auroc": float(_auroc_raw(y_arr, p_arr)) if two_classes else None,
        "brier": _brier_raw(y_arr, p_arr),
    }
    ref = None
    if p_ref is not None:
        ref = np.full(y_arr.size, float(p_ref)) if np.ndim(p_ref) == 0 else p_ref
        ref = _as_probs(ref, "p_ref")
        if ref.size != y_arr.size:
            raise ValueError("số xác suất tham chiếu (%d) khác số nhãn (%d)" % (ref.size, y_arr.size))
        bs = _brier_skill_raw(y_arr, p_arr, ref)
        res["brier_skill"] = float(bs) if math.isfinite(bs) else None
    res["ece"] = ece(y_arr, p_arr)
    res["log_loss"] = log_loss(y_arr, p_arr)
    res["accuracy_at_0.5"] = accuracy_at(y_arr, p_arr, 0.5)
    if n_boot and n_boot > 0:
        if dates is None:
            raise ValueError("cần dates để tính khoảng tin cậy bootstrap theo khối")
        fns: Dict[str, Callable] = {"brier": _brier_raw}
        kws: Dict[str, dict] = {}
        if two_classes:
            fns["auroc"] = _auroc_raw
        if ref is not None and res["brier_skill"] is not None:
            fns["brier_skill"] = _brier_skill_raw
            kws["brier_skill"] = {"p_ref": ref}
        stats = _bootstrap_stats(fns, y_arr, p_arr, dates, block_days, n_boot, seed, kws)
        res["auroc_ci"] = list(_percentile_ci(stats["auroc"], 0.05, "AUROC")) if "auroc" in stats else None
        res["brier_ci"] = list(_percentile_ci(stats["brier"], 0.05, "Brier"))
        if "brier_skill" in stats:
            res["brier_skill_ci"] = list(_percentile_ci(stats["brier_skill"], 0.05, "Brier skill"))
        elif ref is not None:
            res["brier_skill_ci"] = None
    return res
