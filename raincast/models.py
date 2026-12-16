"""Sáu mô hình dự báo xác suất mưa (chỉ scikit-learn, chỉ CPU), theo giao thức Forecaster trong contract.py.

Mọi mô hình nhận X là DataFrame có đúng các cột FEATURES (có thể thêm lat, lon ở cuối) và chỉ dùng các cột đó;
y là mảng 0/1. predict_proba trả xác suất lớp 1. Nếu y chỉ có một lớp, mô hình dự đoán hằng số đó, không lỗi.
Ba đường cơ sở (khí hậu, persistence, chuỗi Markov) và ba mô hình học máy (hồi quy logistic, gradient
boosting, mạng nơ-ron nhỏ). Chỉ hồi quy logistic là cộng tính nên chỉ nó trả explain khác None.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .compat import logistic_regression
from .contract import FEATURES, GEO_FEATURES, MODEL_KINDS

DAYS_IN_YEAR = 365.25
N_DOY_BINS = 365            # ngày trong năm suy ra từ doy_s, doy_c nằm trong 1 đến 365 (ngày 366 rơi vào ngày 1)
RAIN_TODAY_MM = 1.0         # ngưỡng "hôm nay có mưa" của persistence và Markov, áp lên rain_mm (mưa ERA5 ngày D)
_MONTH_OF_DOY = pd.date_range("2001-01-01", periods=N_DOY_BINS, freq="D").month.to_numpy()  # năm không nhuận
_CLIP_LOGIT = 1e-9


# --------------------------------------------------------------------------------------------------------------
# Hàm phụ dùng chung
# --------------------------------------------------------------------------------------------------------------

def doy_from_features(doy_s, doy_c) -> np.ndarray:
    """Suy ngày trong năm (số nguyên 1 đến 365) từ doy_s = sin, doy_c = cos của 2*pi*ngày/365.25 bằng arctan2.

    Ngày 366 của năm nhuận cho góc lớn hơn 2*pi một chút nên được làm tròn về ngày 1 (cách nhau đúng một ngày
    trên vòng năm). Giá trị NaN được trả về 0 (không xác định)."""
    s = np.asarray(doy_s, dtype=float)
    c = np.asarray(doy_c, dtype=float)
    ang = np.arctan2(s, c)
    x = np.mod(ang * DAYS_IN_YEAR / (2 * np.pi), DAYS_IN_YEAR)
    d = np.rint(np.nan_to_num(x, nan=-1.0)).astype(int)
    d[d == 0] = N_DOY_BINS          # chỉ xảy ra khi x dưới 0.5, tức sát mốc 365.25
    d[d > N_DOY_BINS] = N_DOY_BINS
    d[~np.isfinite(x)] = 0
    return d


def month_from_doy(doy) -> np.ndarray:
    """Tháng (1 đến 12) của ngày trong năm (1 đến 365) theo lịch năm không nhuận; 0 nếu ngày không xác định."""
    d = np.asarray(doy, dtype=int)
    out = np.zeros(d.shape, dtype=int)
    ok = (d >= 1) & (d <= N_DOY_BINS)
    out[ok] = _MONTH_OF_DOY[d[ok] - 1]
    return out


def _check_y(y, n: int) -> np.ndarray:
    a = np.asarray(y).ravel()
    if a.shape[0] != n:
        raise ValueError("y có %d phần tử nhưng X có %d dòng" % (a.shape[0], n))
    if a.dtype == bool:
        a = a.astype(int)
    if not np.all(np.isin(a, (0, 1))):
        raise ValueError("y chỉ được chứa 0 và 1")
    return a.astype(int)


def _check_frame(X) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X phải là pandas.DataFrame có các cột FEATURES (có thể thêm lat, lon)")
    return X


def _fit_columns(X: pd.DataFrame) -> List[str]:
    """Cột mô hình dùng: FEATURES, thêm lat, lon nếu X có cả hai."""
    missing = [c for c in FEATURES if c not in X.columns]
    if missing:
        raise ValueError("X thiếu các cột đặc trưng: %s" % ", ".join(missing))
    cols = list(FEATURES)
    if all(g in X.columns for g in GEO_FEATURES):
        cols += list(GEO_FEATURES)
    return cols


def _matrix(X, cols: List[str]) -> np.ndarray:
    X = _check_frame(X)
    missing = [c for c in cols if c not in X.columns]
    if missing:
        raise ValueError("X thiếu các cột mô hình đã học: %s" % ", ".join(missing))
    return X[cols].to_numpy(dtype=float)


def _column(X, name: str) -> np.ndarray:
    X = _check_frame(X)
    if name not in X.columns:
        raise ValueError("X thiếu cột %s" % name)
    return X[name].to_numpy(dtype=float)


class _Base:
    """Phần chung: hằng số khi y chỉ có một lớp, kiểm tra đầu vào."""
    name = "base"

    def __init__(self):
        self.constant_: Optional[float] = None
        self.columns_: Optional[List[str]] = None
        self.n_train_: int = 0

    def _start_fit(self, X, y):
        X = _check_frame(X)
        yy = _check_y(y, len(X))
        if len(yy) == 0:
            raise ValueError("không có dòng nào để huấn luyện")
        self.columns_ = _fit_columns(X)
        self.n_train_ = int(len(yy))
        u = np.unique(yy)
        self.constant_ = float(u[0]) if len(u) == 1 else None
        return X, yy

    def _check_fitted(self):
        if self.columns_ is None:
            raise RuntimeError("mô hình %s chưa được huấn luyện (gọi fit trước)" % self.name)

    def _constant_proba(self, X) -> np.ndarray:
        return np.full(len(_check_frame(X)), self.constant_, dtype=float)

    def explain(self, X) -> Optional[pd.DataFrame]:
        """Mô hình không cộng tính: không có giải thích theo từng đặc trưng."""
        return None

    def __repr__(self):
        return "%s(name=%r)" % (type(self).__name__, self.name)


# --------------------------------------------------------------------------------------------------------------
# Đường cơ sở
# --------------------------------------------------------------------------------------------------------------

class Climatology(_Base):
    """Khí hậu theo ngày trong năm: tỷ lệ ngày có nhãn 1 trong cửa sổ vòng 21 ngày quanh ngày đó.

    Ngày trong năm suy từ doy_s, doy_c bằng arctan2. Nếu X gộp nhiều trạm, đây là khí hậu chung của các trạm
    đó (mô hình không nhìn lat, lon); muốn khí hậu từng trạm thì huấn luyện mỗi trạm một mô hình."""
    name = "climatology"

    def __init__(self, window: int = 21):
        super().__init__()
        if window < 1 or window % 2 == 0:
            raise ValueError("window phải là số lẻ dương")
        self.window = int(window)
        self.rates_: Optional[np.ndarray] = None   # 365 phần tử, chỉ số = ngày - 1
        self.base_rate_: float = float("nan")

    def fit(self, X, y):
        X, yy = self._start_fit(X, y)
        doy = doy_from_features(_column(X, "doy_s"), _column(X, "doy_c"))
        ok = doy > 0
        self.base_rate_ = float(yy.mean())
        n = np.bincount(doy[ok] - 1, minlength=N_DOY_BINS).astype(float)
        pos = np.bincount(doy[ok] - 1, weights=yy[ok], minlength=N_DOY_BINS).astype(float)
        half = self.window // 2
        n_s = np.zeros(N_DOY_BINS)
        pos_s = np.zeros(N_DOY_BINS)
        for k in range(-half, half + 1):
            n_s += np.roll(n, k)
            pos_s += np.roll(pos, k)
        rates = np.full(N_DOY_BINS, self.base_rate_)
        has = n_s > 0
        rates[has] = pos_s[has] / n_s[has]
        self.rates_ = rates
        return self

    def predict_proba(self, X) -> np.ndarray:
        self._check_fitted()
        if self.constant_ is not None:
            return self._constant_proba(X)
        doy = doy_from_features(_column(X, "doy_s"), _column(X, "doy_c"))
        out = np.full(len(doy), self.base_rate_)
        ok = doy > 0
        out[ok] = self.rates_[doy[ok] - 1]
        return out

    def daily_rates(self) -> np.ndarray:
        """Mảng 367 phần tử theo quy ước Bundle.climatology: chỉ số 1 đến 366 là ngày trong năm.

        Phần tử 366 bằng phần tử 1 (ngày 366 được suy về ngày 1, xem doy_from_features); phần tử 0 là tỷ lệ
        chung trên toàn tập huấn luyện."""
        self._check_fitted()
        if self.constant_ is not None:
            return np.full(N_DOY_BINS + 2, self.constant_, dtype=float)
        out = np.empty(N_DOY_BINS + 2, dtype=float)
        out[0] = self.base_rate_
        out[1:N_DOY_BINS + 1] = self.rates_
        out[N_DOY_BINS + 1] = self.rates_[0]
        return out


class PersistenceRain(_Base):
    """Persistence: hai xác suất học từ y, một cho ngày D có rain_mm từ 1 mm trở lên, một cho ngày D khô.

    rain_mm là mưa ERA5 của ngày D (đặc trưng), không phải số đo trạm. Ngưỡng 1 mm cố định cho mọi ngưỡng nhãn.
    Nhóm nào không có dòng huấn luyện, hoặc dòng có rain_mm trống, nhận tỷ lệ chung."""
    name = "persistence"

    def __init__(self):
        super().__init__()
        self.p_wet_: float = float("nan")
        self.p_dry_: float = float("nan")
        self.base_rate_: float = float("nan")

    def fit(self, X, y):
        X, yy = self._start_fit(X, y)
        r = _column(X, "rain_mm")
        self.base_rate_ = float(yy.mean())
        wet = r >= RAIN_TODAY_MM
        dry = r < RAIN_TODAY_MM          # NaN không thuộc nhóm nào
        self.p_wet_ = float(yy[wet].mean()) if wet.any() else self.base_rate_
        self.p_dry_ = float(yy[dry].mean()) if dry.any() else self.base_rate_
        return self

    def predict_proba(self, X) -> np.ndarray:
        self._check_fitted()
        if self.constant_ is not None:
            return self._constant_proba(X)
        r = _column(X, "rain_mm")
        out = np.full(len(r), self.base_rate_)
        out[r >= RAIN_TODAY_MM] = self.p_wet_
        out[r < RAIN_TODAY_MM] = self.p_dry_
        return out


class MarkovChain(_Base):
    """Chuỗi Markov một bước theo tháng: P(nhãn 1 | tháng, hôm nay có mưa hay không), làm trơn Laplace.

    Tháng suy từ doy_s, doy_c; "hôm nay có mưa" là rain_mm (mưa ERA5 ngày D) từ 1 mm trở lên. Ước lượng
    (số ca 1 + alpha) / (số ca + 2 alpha). Dòng có rain_mm trống dùng xác suất theo tháng (gộp hai trạng thái)."""
    name = "markov"

    def __init__(self, alpha: float = 1.0):
        super().__init__()
        if alpha < 0:
            raise ValueError("alpha phải không âm")
        self.alpha = float(alpha)
        self.table_: Optional[np.ndarray] = None   # dạng (13, 2): hàng = tháng (0 là không xác định), cột = khô, mưa
        self.month_rate_: Optional[np.ndarray] = None
        self.base_rate_: float = float("nan")

    def fit(self, X, y):
        X, yy = self._start_fit(X, y)
        month = month_from_doy(doy_from_features(_column(X, "doy_s"), _column(X, "doy_c")))
        r = _column(X, "rain_mm")
        self.base_rate_ = float(yy.mean())
        a = self.alpha
        table = np.full((13, 2), self.base_rate_)
        month_rate = np.full(13, self.base_rate_)
        for m in range(1, 13):
            in_m = month == m
            nm = int(in_m.sum())
            if nm + 2 * a > 0:
                month_rate[m] = (yy[in_m].sum() + a) / (nm + 2 * a)
            for s, sel in ((0, r < RAIN_TODAY_MM), (1, r >= RAIN_TODAY_MM)):
                cell = in_m & sel
                nc = int(cell.sum())
                if nc + 2 * a > 0:
                    table[m, s] = (yy[cell].sum() + a) / (nc + 2 * a)
        self.table_ = table
        self.month_rate_ = month_rate
        return self

    def predict_proba(self, X) -> np.ndarray:
        self._check_fitted()
        if self.constant_ is not None:
            return self._constant_proba(X)
        month = month_from_doy(doy_from_features(_column(X, "doy_s"), _column(X, "doy_c")))
        r = _column(X, "rain_mm")
        out = self.month_rate_[month].astype(float)
        wet = r >= RAIN_TODAY_MM
        dry = r < RAIN_TODAY_MM
        out[wet] = self.table_[month[wet], 1]
        out[dry] = self.table_[month[dry], 0]
        out[month == 0] = self.base_rate_
        return out


# --------------------------------------------------------------------------------------------------------------
# Mô hình học máy
# --------------------------------------------------------------------------------------------------------------

class LogReg(_Base):
    """Hồi quy logistic trên đặc trưng chuẩn hóa (StandardScaler), mô hình cộng tính có giải thích.

    Ô trống được điền bằng trung vị của tập huấn luyện trước khi chuẩn hóa. explain trả đóng góp
    coef * giá_trị_chuẩn_hóa của từng đặc trưng cùng cột "bias" (hệ số chặn); tổng một hàng bằng logit của
    predict_proba. Nếu y chỉ có một lớp, mọi đóng góp bằng 0 và bias là logit của hằng số kẹp vào
    [1e-9, 1 - 1e-9] (predict_proba vẫn trả đúng hằng số 0 hoặc 1)."""
    name = "lr"

    def __init__(self, C: float = 0.3, max_iter: int = 3000):
        super().__init__()
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.median_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def fit(self, X, y):
        X, yy = self._start_fit(X, y)
        A = _matrix(X, self.columns_)
        med = np.nanmedian(np.where(np.isnan(A).all(axis=0), 0.0, A), axis=0) if len(A) else np.zeros(A.shape[1])
        self.median_ = np.nan_to_num(med, nan=0.0)
        A = self._impute(A)
        scaler = StandardScaler().fit(A)
        self.mean_ = scaler.mean_.astype(float)
        self.scale_ = scaler.scale_.astype(float)
        if self.constant_ is not None:
            self.coef_ = np.zeros(len(self.columns_))
            c = min(max(self.constant_, _CLIP_LOGIT), 1 - _CLIP_LOGIT)
            self.intercept_ = float(np.log(c / (1 - c)))
            return self
        Z = (A - self.mean_) / self.scale_
        clf = logistic_regression(self.C, max_iter=self.max_iter)
        clf.fit(Z, yy)
        self.coef_ = clf.coef_[0].astype(float)
        self.intercept_ = float(clf.intercept_[0])
        self.n_iter_ = int(np.max(clf.n_iter_))
        return self

    def _impute(self, A: np.ndarray) -> np.ndarray:
        bad = np.isnan(A)
        if bad.any():
            A = np.where(bad, self.median_[None, :], A)
        return A

    def _standardized(self, X) -> np.ndarray:
        self._check_fitted()
        A = self._impute(_matrix(X, self.columns_))
        return (A - self.mean_) / self.scale_

    def decision_function(self, X) -> np.ndarray:
        """Logit của xác suất: tổng các đóng góp cộng bias."""
        return self._standardized(X) @ self.coef_ + self.intercept_

    def predict_proba(self, X) -> np.ndarray:
        if self.constant_ is not None:
            self._check_fitted()
            return self._constant_proba(X)
        return expit(self.decision_function(X))

    def explain(self, X) -> pd.DataFrame:
        """Đóng góp từng đặc trưng vào logit (coef * giá trị chuẩn hóa) và cột "bias"; cùng chỉ số với X."""
        Z = self._standardized(X)
        out = pd.DataFrame(Z * self.coef_[None, :], index=X.index, columns=list(self.columns_))
        out["bias"] = self.intercept_
        return out

    def coefficients(self) -> pd.DataFrame:
        """Bảng hệ số trên thang chuẩn hóa: cột feature, coef (theo thứ tự cột của mô hình), cho báo cáo."""
        self._check_fitted()
        return pd.DataFrame({"feature": list(self.columns_), "coef": self.coef_.astype(float)})


class GradBoost(_Base):
    """Gradient boosting dạng histogram của scikit-learn; xử lý ô trống (NaN) sẵn trong cây. Không có explain.

    early_stopping đặt False: mặc định "auto" của scikit-learn bật dừng sớm khi có trên 10,000 dòng, dùng 10%
    dòng huấn luyện chọn ngẫu nhiên (xáo trộn theo thời gian) và có thể dừng trước max_iter. Tắt đi để luôn
    chạy đủ max_iter vòng và không có phép tách ngẫu nhiên nào; muốn bật lại thì truyền early_stopping=True."""
    name = "gbm"
    DEFAULTS: Dict[str, object] = dict(max_depth=3, learning_rate=0.05, max_iter=250, l2_regularization=2.0,
                                       random_state=0, early_stopping=False)

    def __init__(self, **params):
        super().__init__()
        self.params = dict(self.DEFAULTS)
        self.params.update(params)
        self.model_: Optional[HistGradientBoostingClassifier] = None

    def fit(self, X, y):
        X, yy = self._start_fit(X, y)
        if self.constant_ is not None:
            return self
        self.model_ = HistGradientBoostingClassifier(**self.params)
        self.model_.fit(_matrix(X, self.columns_), yy)
        return self

    def predict_proba(self, X) -> np.ndarray:
        self._check_fitted()
        if self.constant_ is not None:
            return self._constant_proba(X)
        return self.model_.predict_proba(_matrix(X, self.columns_))[:, 1]


class Mlp(_Base):
    """Mạng nơ-ron nhỏ: điền trung vị, StandardScaler rồi MLPClassifier hai tầng ẩn (32, 16). Không có explain.

    early_stopping của scikit-learn tách ngẫu nhiên 10% tập huấn luyện làm tập dừng sớm (không theo thời gian);
    việc này chỉ ảnh hưởng số vòng lặp trong tập huấn luyện, không chạm tới valid hay test."""
    name = "mlp"
    DEFAULTS: Dict[str, object] = dict(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=True, random_state=0,
                                       max_iter=300)

    def __init__(self, **params):
        super().__init__()
        self.params = dict(self.DEFAULTS)
        self.params.update(params)
        self.model_: Optional[Pipeline] = None

    def fit(self, X, y):
        X, yy = self._start_fit(X, y)
        if self.constant_ is not None:
            return self
        self.model_ = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("mlp", MLPClassifier(**self.params)),
        ])
        self.model_.fit(_matrix(X, self.columns_), yy)
        return self

    def predict_proba(self, X) -> np.ndarray:
        self._check_fitted()
        if self.constant_ is not None:
            return self._constant_proba(X)
        return self.model_.predict_proba(_matrix(X, self.columns_))[:, 1]


# --------------------------------------------------------------------------------------------------------------
# Nhà máy
# --------------------------------------------------------------------------------------------------------------

_REGISTRY = {
    "climatology": Climatology,
    "persistence": PersistenceRain,
    "markov": MarkovChain,
    "lr": LogReg,
    "gbm": GradBoost,
    "mlp": Mlp,
}
assert tuple(_REGISTRY) == tuple(MODEL_KINDS)


def make_model(kind: str, **params):
    """Tạo một Forecaster chưa huấn luyện theo kind (thuộc MODEL_KINDS); params chuyển cho hàm khởi tạo."""
    if kind not in _REGISTRY:
        raise ValueError("loại mô hình không hợp lệ: %r; các loại hợp lệ: %s" % (kind, ", ".join(MODEL_KINDS)))
    try:
        return _REGISTRY[kind](**params)
    except TypeError as e:
        raise ValueError("tham số không hợp lệ cho mô hình %s: %s" % (kind, e)) from e
