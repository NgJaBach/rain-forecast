"""Hiệu chỉnh xác suất (Platt, isotonic) và bảng độ tin cậy, dùng cho xác suất thô của một Forecaster.

Bộ hiệu chỉnh chỉ được học trên tập valid. Cả hai trả mảng trong [0, 1] và không giảm
theo xác suất thô, pickle được bằng joblib.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

from .compat import logistic_regression

P_CLIP = 1e-4
CALIBRATOR_KINDS = ("platt", "isotonic", "none")


def _as_p(p) -> np.ndarray:
    a = np.asarray(p, dtype=float).ravel()
    if np.isnan(a).any():
        raise ValueError("xác suất đầu vào có giá trị trống (NaN)")
    return a


def _as_y(y, n: int) -> np.ndarray:
    a = np.asarray(y).ravel()
    if a.shape[0] != n:
        raise ValueError("y có %d phần tử nhưng p có %d" % (a.shape[0], n))
    if a.dtype == bool:
        a = a.astype(int)
    if not np.all(np.isin(a, (0, 1))):
        raise ValueError("y chỉ được chứa 0 và 1")
    return a.astype(int)


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, P_CLIP, 1 - P_CLIP)
    return np.log(q / (1 - q))


class PlattCalibrator:
    """Hiệu chỉnh Platt: hồi quy logistic một biến trên logit(clip(p, 1e-4, 1 - 1e-4)).

    Gần như không chính quy hóa (C lớn). Nếu hệ số góc học được âm (xác suất thô ngược chiều nhãn), hệ số góc
    được đặt bằng 0 và bộ hiệu chỉnh trả tỷ lệ chung, để giữ tính không giảm. Nếu y chỉ có một lớp, trả hằng số."""

    def __init__(self, C: float = 1e6):
        self.C = float(C)
        self.a_: float = 0.0
        self.b_: float = 0.0
        self.constant_: Optional[float] = None
        self.slope_clamped_: bool = False
        self._fitted = False

    def fit(self, p, y):
        pp = _as_p(p)
        yy = _as_y(y, len(pp))
        if len(yy) == 0:
            raise ValueError("không có dữ liệu để hiệu chỉnh")
        self.constant_ = None
        self.slope_clamped_ = False
        u = np.unique(yy)
        if len(u) == 1:
            self.constant_ = float(u[0])
        else:
            lr = logistic_regression(self.C, max_iter=1000)
            lr.fit(_logit(pp)[:, None], yy)
            self.a_ = float(lr.coef_[0, 0])
            self.b_ = float(lr.intercept_[0])
            if self.a_ < 0:
                base = float(np.clip(yy.mean(), 1e-12, 1 - 1e-12))
                self.a_ = 0.0
                self.b_ = float(np.log(base / (1 - base)))
                self.slope_clamped_ = True
        self._fitted = True
        return self

    def predict(self, p) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("bộ hiệu chỉnh Platt chưa được học (gọi fit trước)")
        pp = _as_p(p)
        if self.constant_ is not None:
            return np.full(len(pp), self.constant_, dtype=float)
        return expit(self.a_ * _logit(pp) + self.b_)


class IsotonicCalibrator:
    """Hiệu chỉnh isotonic (hàm bậc thang không giảm), kẹp đầu ra trong [0, 1], ngoài khoảng học thì kẹp biên."""

    def __init__(self):
        self.iso_: Optional[IsotonicRegression] = None

    def fit(self, p, y):
        pp = _as_p(p)
        yy = _as_y(y, len(pp))
        if len(yy) == 0:
            raise ValueError("không có dữ liệu để hiệu chỉnh")
        self.iso_ = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
        self.iso_.fit(pp, yy.astype(float))
        return self

    def predict(self, p) -> np.ndarray:
        if self.iso_ is None:
            raise RuntimeError("bộ hiệu chỉnh isotonic chưa được học (gọi fit trước)")
        pp = _as_p(p)
        return np.clip(np.asarray(self.iso_.predict(pp), dtype=float), 0.0, 1.0)


def make_calibrator(kind: str):
    """Tạo bộ hiệu chỉnh theo tên trong results/chosen.json: "platt", "isotonic" hoặc "none" (trả None)."""
    if kind == "platt":
        return PlattCalibrator()
    if kind == "isotonic":
        return IsotonicCalibrator()
    if kind == "none":
        return None
    raise ValueError("bộ hiệu chỉnh không hợp lệ: %r; các loại hợp lệ: %s" % (kind, ", ".join(CALIBRATOR_KINDS)))


def reliability_bins(y, p, n_bins: int = 10) -> List[Dict[str, float]]:
    """Bảng độ tin cậy: chia [0, 1] thành n_bins khoảng đều, mỗi khoảng khác rỗng cho một phần tử
    {"p_mean": xác suất trung bình, "obs_rate": tỷ lệ nhãn 1, "n": số dòng}, theo thứ tự khoảng tăng dần.
    Khoảng thứ k là [k/n_bins, (k+1)/n_bins), riêng khoảng cuối gồm cả 1."""
    if int(n_bins) < 1:
        raise ValueError("n_bins phải là số nguyên dương")
    n_bins = int(n_bins)
    pp = _as_p(p)
    yy = _as_y(y, len(pp))
    if ((pp < 0) | (pp > 1)).any():
        raise ValueError("xác suất phải nằm trong [0, 1]")
    idx = np.minimum((pp * n_bins).astype(int), n_bins - 1)
    out = []
    for k in range(n_bins):
        sel = idx == k
        n = int(sel.sum())
        if n == 0:
            continue
        out.append({"p_mean": float(pp[sel].mean()), "obs_rate": float(yy[sel].mean()), "n": n})
    return out
