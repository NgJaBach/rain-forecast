"""Chia theo thời gian (train, valid, test), tập gộp nhiều trạm và danh sách bỏ một trạm.

Chia theo ngày D cố định trong contract.py, không xáo trộn: train đến hết TRAIN_END, valid từ VALID_START
đến VALID_END, test từ TEST_START. Các mặt nạ dùng được cho ngày chưa sắp xếp (tập gộp nhiều trạm).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .contract import (FEATURES, GEO_FEATURES, TEST_START, TRAIN_END, VALID_END, VALID_START, Dataset,
                       Station)
from .data import load_daily, load_stations
from .features import make_xy

StationLike = Union[Station, str]


def split_masks(dates) -> Dict[str, np.ndarray]:
    """Ba mặt nạ bool rời nhau theo ngày D: "train" (D <= TRAIN_END), "valid" (năm 2021), "test" (D >= TEST_START).

    Không đòi hỏi ngày đã sắp xếp hay không trùng (tập gộp có nhiều trạm cùng một ngày).
    """
    idx = pd.DatetimeIndex(dates)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    if idx.hasnans:
        raise ValueError("Danh sách ngày có giá trị trống")
    d = idx.normalize()
    train = np.asarray(d <= pd.Timestamp(TRAIN_END), dtype=bool)
    valid = np.asarray((d >= pd.Timestamp(VALID_START)) & (d <= pd.Timestamp(VALID_END)), dtype=bool)
    test = np.asarray(d >= pd.Timestamp(TEST_START), dtype=bool)
    if (train & valid).any() or (train & test).any() or (valid & test).any():
        raise AssertionError("Mặt nạ chia thời gian bị chồng nhau, kiểm tra hằng số trong contract.py")
    return {"train": train, "valid": valid, "test": test}


def _as_stations(stations: Sequence[StationLike], data_dir: Optional[Union[str, Path]]) -> List[Station]:
    """Nhận danh sách Station hoặc khóa trạm; khóa được tra trong stations.json."""
    items = list(stations)
    if not items:
        raise ValueError("Danh sách trạm rỗng")
    if all(isinstance(s, Station) for s in items):
        out = items
    else:
        known = {s.key: s for s in load_stations(data_dir)}
        out = []
        for s in items:
            if isinstance(s, Station):
                out.append(s)
            elif isinstance(s, str):
                if s not in known:
                    raise ValueError("Không có trạm với khóa %r trong stations.json" % s)
                out.append(known[s])
            else:
                raise TypeError("Phần tử trạm phải là Station hoặc khóa chuỗi, nhận %r" % (type(s),))
    keys = [s.key for s in out]
    if len(set(keys)) != len(keys):
        raise ValueError("Danh sách trạm có khóa trùng")
    return out


def pooled_dataset(stations: Sequence[StationLike], source: str, horizon: int, threshold: float,
                   data_dir: Optional[Union[str, Path]] = None) -> Dataset:
    """Gộp mọi trạm qua make_xy (thêm lat, lon), sắp theo ngày rồi theo khóa trạm.

    X có cột FEATURES + GEO_FEATURES và chỉ số RangeIndex 0..n-1; y là mảng int 0/1; dates là ngày D;
    station là mảng khóa trạm; masks từ split_masks(dates).
    """
    sts = _as_stations(stations, data_dir)
    xs, ys, ds, ks = [], [], [], []
    for st in sts:
        daily = load_daily(st.key, data_dir)
        X, y, dates = make_xy(daily, source, horizon, threshold, geo=(st.lat, st.lon))
        xs.append(X.reset_index(drop=True))
        ys.append(np.asarray(y, dtype=int))
        ds.append(np.asarray(dates.values, dtype="datetime64[ns]"))
        ks.append(np.full(len(X), st.key, dtype=object))
    X = pd.concat(xs, axis=0, ignore_index=True)[FEATURES + GEO_FEATURES]
    y = np.concatenate(ys)
    d = np.concatenate(ds)
    k = np.concatenate(ks)
    # Sắp ổn định: khóa chính là ngày, khóa phụ là khóa trạm.
    order = np.lexsort((k.astype(str), d))
    X = X.iloc[order].reset_index(drop=True)
    y = y[order]
    dates = pd.DatetimeIndex(d[order], name="date")
    station = k[order].astype(str)
    return Dataset(X=X, y=y, dates=dates, station=station, masks=split_masks(dates))


def leave_one_station_out(stations: Sequence[StationLike]) -> List[Tuple[str, List[str]]]:
    """[(khóa trạm giữ lại, [khóa các trạm còn lại theo thứ tự đầu vào])] cho từng trạm."""
    keys = [s.key if isinstance(s, Station) else str(s) for s in stations]
    if len(set(keys)) != len(keys):
        raise ValueError("Danh sách trạm có khóa trùng")
    return [(k, [o for o in keys if o != k]) for k in keys]
