"""Dựng đặc trưng theo lịch (đúng cột FEATURES) và cặp (X, y) cho một trạm, một horizon, một ngưỡng.

Mọi phép dịch (trễ, nhãn) làm trên chỉ số ngày liên tục: trước hết dữ liệu được đưa về lịch đủ ngày từ
ngày đầu đến ngày cuối, ngày thiếu thành NaN, nên trễ một ngày luôn là đúng ngày hôm trước chứ không phải
dòng có số liệu liền trước. Dòng ngày D chỉ dùng số liệu của ngày D và các ngày trước; nhãn dùng gauge_mm
của ngày D+h.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .contract import CORE_FEATURES, FEATURES, GEO_FEATURES, LAG_BASES, SOURCE_PREFIX, SOURCES

DAYS_PER_YEAR = 365.25


def _calendar(daily: pd.DataFrame) -> pd.DataFrame:
    """Đưa khung dữ liệu về lịch đủ ngày (tần suất ngày) giữa ngày đầu và ngày cuối."""
    if not isinstance(daily, pd.DataFrame):
        raise TypeError("daily phải là pandas.DataFrame")
    try:
        idx = pd.DatetimeIndex(daily.index)
    except (TypeError, ValueError) as exc:
        raise ValueError("Chỉ số của daily phải là ngày") from exc
    if idx.hasnans:
        raise ValueError("Chỉ số ngày có giá trị trống")
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize()
    if not idx.is_unique:
        raise ValueError("Chỉ số ngày bị trùng")
    d = daily.copy()
    d.index = idx
    d = d.sort_index()
    if len(d) == 0:
        full = pd.DatetimeIndex([], name="date")
    else:
        full = pd.date_range(d.index[0], d.index[-1], freq="D", name="date")
    return d.reindex(full)


def _check_source(source: str) -> str:
    if source not in SOURCES:
        raise ValueError("Nguồn đặc trưng không hợp lệ: %r (chỉ nhận: %s)" % (source, ", ".join(SOURCES)))
    return SOURCE_PREFIX[source]


def _features_on_calendar(cal: pd.DataFrame, prefix: str) -> pd.DataFrame:
    missing = [prefix + c for c in CORE_FEATURES if prefix + c not in cal.columns]
    if missing:
        raise ValueError("Thiếu cột đặc trưng: %s" % ", ".join(missing))
    out = pd.DataFrame(index=cal.index)
    for c in CORE_FEATURES:
        out[c] = pd.to_numeric(cal[prefix + c], errors="coerce").astype("float64")
    # Chỉ số đã liên tục theo ngày nên shift(k) đúng là k ngày lịch trước.
    for lag in (1, 2):
        for b in LAG_BASES:
            out["%s_l%d" % (b, lag)] = out[b].shift(lag)
    out["dp"] = out["p"] - out["p_l1"]
    # Cộng thường giữa các Series: NaN nếu một trong ba ngày thiếu.
    out["rain_3d"] = out["rain_mm"] + out["rain_mm_l1"] + out["rain_mm_l2"]
    ang = 2.0 * np.pi * out.index.day_of_year.values.astype("float64") / DAYS_PER_YEAR
    out["doy_s"] = np.sin(ang)
    out["doy_c"] = np.cos(ang)
    return out[FEATURES]


def build_features(daily: pd.DataFrame, source: str = "era5") -> pd.DataFrame:
    """Trả DataFrame đúng các cột FEATURES theo thứ tự, chỉ số là lịch đủ ngày tên "date", giữ NaN.

    Nếu daily không thiếu ngày nào thì chỉ số trùng với chỉ số của daily. Không cần cột gauge_mm (dùng
    được cho số liệu thời gian thực đã đổi tên sang tiền tố e_).
    """
    prefix = _check_source(source)
    return _features_on_calendar(_calendar(daily), prefix)


def make_xy(daily: pd.DataFrame, source: str, horizon: int, threshold: float,
            geo: Optional[Tuple[float, float]] = None) -> Tuple[pd.DataFrame, np.ndarray, pd.DatetimeIndex]:
    """Cặp (X, y, dates) cho một trạm.

    X: đặc trưng của ngày D (cột FEATURES, thêm lat, lon nếu có geo), chỉ số là ngày D.
    y: 1 nếu gauge_mm của ngày D+horizon (dịch theo lịch) lớn hơn hoặc bằng threshold, ngược lại 0.
    Bỏ dòng thiếu bất kỳ đặc trưng nào hoặc thiếu nhãn. dates là chỉ số ngày D của các dòng giữ lại.
    """
    prefix = _check_source(source)
    if isinstance(horizon, bool) or int(horizon) != horizon or int(horizon) < 1:
        raise ValueError("horizon phải là số nguyên dương, nhận %r" % (horizon,))
    horizon = int(horizon)
    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError("threshold phải là số hữu hạn")
    if "gauge_mm" not in daily.columns:
        raise ValueError("Thiếu cột gauge_mm (nhãn đo tại trạm)")
    cal = _calendar(daily)
    X = _features_on_calendar(cal, prefix)
    gauge = pd.to_numeric(cal["gauge_mm"], errors="coerce").astype("float64")
    target = gauge.shift(-horizon)  # giá trị của ngày D+horizon theo lịch
    keep = X.notna().all(axis=1) & target.notna()
    X = X.loc[keep].copy()
    y = (target.loc[keep].values >= threshold).astype(int)
    if geo is not None:
        lat, lon = geo
        X[GEO_FEATURES[0]] = float(lat)
        X[GEO_FEATURES[1]] = float(lon)
    dates = pd.DatetimeIndex(X.index, name="date")
    X.index = dates
    return X, y, dates
