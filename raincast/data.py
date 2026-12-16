"""Nạp danh sách trạm (data/stations.json) và số liệu ngày của từng trạm (data/daily_<khóa>.csv.gz).

Dữ liệu do fetch_data.py tạo. Mô-đun này chỉ đọc, không tải gì từ mạng.
"""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd

from .contract import CORE_FEATURES, SOURCE_PREFIX, Station, data_dir as _default_data_dir

ERA5_COLUMNS = [SOURCE_PREFIX["era5"] + c for c in
                ["t_mean", "t_max", "t_min", "rh", "p", "cloud", "w_mean", "w_max", "rain_mm"]]
DAILY_COLUMNS = ERA5_COLUMNS + ["nwp_d1_mm", "gauge_mm"]
_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_STATION_FIELDS = [f.name for f in dataclasses.fields(Station)]
_REQUIRED_STATION_FIELDS = [f.name for f in dataclasses.fields(Station)
                            if f.default is dataclasses.MISSING]

# Bảo đảm danh sách cột lõi khớp hợp đồng (mỗi đặc trưng lõi có một cột e_ tương ứng).
assert all(SOURCE_PREFIX["era5"] + c in ERA5_COLUMNS for c in CORE_FEATURES)


def _resolve_dir(data_dir: Optional[Union[str, Path]]) -> Path:
    return Path(data_dir) if data_dir is not None else _default_data_dir()


def load_stations(data_dir: Optional[Union[str, Path]] = None) -> List[Station]:
    """Đọc stations.json, trả danh sách Station theo đúng thứ tự trong file.

    Các trường thừa trong file (days, gauge_days, nwp_days, ...) bị bỏ qua.
    """
    path = _resolve_dir(data_dir) / "stations.json"
    if not path.exists():
        raise FileNotFoundError(
            "Không tìm thấy %s. Hãy tạo dữ liệu bằng lệnh: python fetch_data.py" % path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("stations.json phải là một danh sách trạm: %s" % path)
    out: List[Station] = []
    seen = set()
    for i, rec in enumerate(raw):
        if not isinstance(rec, dict):
            raise ValueError("Phần tử thứ %d của stations.json không phải đối tượng JSON" % i)
        missing = [k for k in _REQUIRED_STATION_FIELDS if k not in rec]
        if missing:
            raise ValueError("Trạm thứ %d trong stations.json thiếu trường: %s" % (i, ", ".join(missing)))
        kw = {k: rec[k] for k in _STATION_FIELDS if k in rec}
        kw["key"] = str(kw["key"])
        kw["lat"] = float(kw["lat"])
        kw["lon"] = float(kw["lon"])
        if kw["key"] in seen:
            raise ValueError("Khóa trạm bị trùng trong stations.json: %s" % kw["key"])
        seen.add(kw["key"])
        out.append(Station(**kw))
    return out


def load_daily(key: str, data_dir: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Đọc daily_<key>.csv.gz, kiểm tra đủ cột và chỉ số ngày, trả DataFrame (chỉ số DatetimeIndex tên "date").

    Các cột trong DAILY_COLUMNS được ép về số thực (float64), ô trống là NaN.
    """
    if not isinstance(key, str) or not _KEY_RE.match(key):
        raise ValueError("Khóa trạm không hợp lệ: %r" % (key,))
    path = _resolve_dir(data_dir) / ("daily_%s.csv.gz" % key)
    if not path.exists():
        raise FileNotFoundError(
            "Không tìm thấy %s. Hãy tạo dữ liệu bằng lệnh: python fetch_data.py" % path)
    try:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    except Exception as exc:  # file hỏng hoặc không phải CSV nén gzip
        raise ValueError("Không đọc được %s: %s" % (path, exc)) from exc
    missing = [c for c in DAILY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("File %s thiếu cột: %s" % (path.name, ", ".join(missing)))
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Cột đầu của %s phải là ngày (YYYY-MM-DD)" % path.name)
    if df.index.name != "date":
        raise ValueError("Chỉ số của %s phải tên là 'date', đang là %r" % (path.name, df.index.name))
    if df.index.hasnans:
        raise ValueError("File %s có ngày trống ở chỉ số" % path.name)
    if not df.index.is_unique:
        raise ValueError("File %s có ngày bị trùng" % path.name)
    if not df.index.is_monotonic_increasing:
        raise ValueError("Ngày trong %s chưa được sắp tăng dần" % path.name)
    for c in DAILY_COLUMNS:
        try:
            df[c] = pd.to_numeric(df[c], errors="raise").astype("float64")
        except (ValueError, TypeError) as exc:
            raise ValueError("Cột %s của %s có giá trị không phải số" % (c, path.name)) from exc
    return df
