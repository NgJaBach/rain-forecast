"""Lấy số liệu thời tiết mấy ngày gần đây của một trạm từ Open-Meteo Forecast API, có bộ nhớ đệm và phương án ngoại tuyến.

Thứ tự nguồn trong LiveClient.get_recent: bộ nhớ đệm còn mới (trẻ hơn ttl_s), gọi API (ghi lại bộ nhớ đệm), bộ nhớ
đệm cũ, dữ liệu mẫu data/sample_live.json, cuối cùng là lỗi LiveUnavailable. Mọi lỗi mạng hay lỗi đọc dữ liệu đều
được bắt và chuyển sang nguồn kế tiếp. Chỉ gửi tọa độ cố định của trạm, không ghi nhật ký gì (nhất là tọa độ).

Các ngày đã qua của Forecast API được đổi tên cột sang tiền tố e_ như ERA5 (contract.py) để dùng chung hàm đặc
trưng; phép so sánh trong data/live_consistency.json cho thấy hai nguồn trùng nhau trên những ngày chung.
Đây là mô-đun duy nhất của raincast được phép dùng urllib.request.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import pandas as pd

from .contract import DU_AN, Station

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
# Asia/Bangkok là UTC+7 cố định (không có giờ mùa hè). Dùng độ lệch cố định để khỏi cần gói tzdata trên Windows.
TZ_NAME = "Asia/Bangkok"
LOCAL_TZ = timezone(timedelta(hours=7), TZ_NAME)
# Tên biến theo ngày của Open-Meteo -> tên cột theo hợp đồng (tiền tố e_ như ERA5).
API_TO_COLUMN = {
    "temperature_2m_mean": "e_t_mean",
    "temperature_2m_max": "e_t_max",
    "temperature_2m_min": "e_t_min",
    "relative_humidity_2m_mean": "e_rh",
    "surface_pressure_mean": "e_p",
    "cloud_cover_mean": "e_cloud",
    "wind_speed_10m_mean": "e_w_mean",
    "wind_speed_10m_max": "e_w_max",
    "precipitation_sum": "e_rain_mm",
}
DAILY_VARS = list(API_TO_COLUMN)
LIVE_COLUMNS = list(API_TO_COLUMN.values())
PAST_DAYS = 4
FORECAST_DAYS = 4
MIN_ROWS = 3                  # cần ngày D, D-1, D-2 để có đủ đặc trưng trễ
MAX_RESPONSE_BYTES = 1_000_000
SAMPLE_PATH = DU_AN / "data" / "sample_live.json"
FETCHED_AT_KEY = "_fetched_at"

FetchFn = Callable[[str, float], Union[bytes, str, dict]]


class LiveUnavailable(RuntimeError):
    """Không có nguồn dữ liệu nào (API, bộ nhớ đệm, dữ liệu mẫu) dùng được cho trạm."""


@dataclass
class LiveData:
    """Số liệu gần đây của một trạm.

    base_day: ngày D (YYYY-MM-DD), ngày đầy đủ gần nhất trong phản hồi.
    daily: DataFrame chỉ số ngày (tên "date"), cột LIVE_COLUMNS (tiền tố e_), các ngày đến hết base_day.
    nwp: ngày (YYYY-MM-DD) -> lượng mưa dự báo của Open-Meteo (mm, có thể None) cho các ngày sau base_day.
    source: "live", "cache" hoặc "sample". fetched_at: thời điểm lấy phản hồi (ISO 8601) hoặc None.
    notes: ghi chú tiếng Việt cho người dùng (ví dụ dùng bộ nhớ đệm vì không gọi được API).
    """
    base_day: str
    daily: pd.DataFrame
    nwp: Dict[str, Optional[float]]
    source: str
    fetched_at: Optional[str]
    notes: List[str] = field(default_factory=list)


def default_fetch(url: str, timeout_s: float) -> bytes:
    """Gọi HTTP GET bằng urllib, giới hạn kích thước phản hồi. Lỗi được ném ra để LiveClient chuyển nguồn."""
    req = urllib.request.Request(url, headers={"User-Agent": "rain-forecast", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 (địa chỉ cố định https)
        data = resp.read(MAX_RESPONSE_BYTES + 1)
    if len(data) > MAX_RESPONSE_BYTES:
        raise ValueError("phản hồi quá lớn")
    return data


def forecast_url(station: Station) -> str:
    """Địa chỉ Forecast API cho trạm: chỉ chứa tọa độ cố định của trạm và các tham số cố định."""
    q = urllib.parse.urlencode({
        "latitude": "%.4f" % float(station.lat),
        "longitude": "%.4f" % float(station.lon),
        "daily": ",".join(DAILY_VARS),
        "past_days": PAST_DAYS,
        "forecast_days": FORECAST_DAYS,
        "timezone": TZ_NAME,
    })
    return FORECAST_URL + "?" + q


def _to_local(dt: datetime) -> datetime:
    """Đổi sang giờ Việt Nam; thời điểm không có múi giờ được coi là UTC."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(LOCAL_TZ)


def _parse_time(text) -> Optional[datetime]:
    if not isinstance(text, str) or not text:
        return None
    try:
        return _to_local(datetime.fromisoformat(text))
    except ValueError:
        return None


def _num(v) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def parse_response(resp: dict, fetched_at: datetime, source: str) -> LiveData:
    """Dựng LiveData từ một phản hồi Forecast API.

    base_day là dòng cuối cùng có ngày trước ngày lấy dữ liệu (theo giờ Việt Nam), tức là ngày đầy đủ gần nhất
    tại thời điểm lấy. Ném ValueError nếu phản hồi sai dạng hoặc không đủ MIN_ROWS ngày đến hết base_day.
    """
    if not isinstance(resp, dict):
        raise ValueError("phản hồi không phải đối tượng JSON")
    daily = resp.get("daily")
    if not isinstance(daily, dict) or not isinstance(daily.get("time"), list):
        raise ValueError("phản hồi thiếu mục daily.time")
    times = daily["time"]
    n = len(times)
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(times, format="%Y-%m-%d"), name="date")
    except (ValueError, TypeError) as exc:
        raise ValueError("ngày trong phản hồi không hợp lệ") from exc
    if idx.hasnans or not idx.is_unique:
        raise ValueError("ngày trong phản hồi bị trống hoặc trùng")
    frame = pd.DataFrame(index=idx)
    for api_name, col in API_TO_COLUMN.items():
        vals = daily.get(api_name)
        if not isinstance(vals, list) or len(vals) != n:
            if col == "e_rain_mm" or api_name in ("temperature_2m_max", "temperature_2m_min"):
                vals = [None] * n
            else:
                raise ValueError("phản hồi thiếu biến %s" % api_name)
        frame[col] = [_num(v) for v in vals]
    frame = frame.astype("float64").sort_index()
    fetch_day = pd.Timestamp(_to_local(fetched_at).date())
    past = frame.loc[frame.index < fetch_day]
    if len(past) < MIN_ROWS:
        raise ValueError("phản hồi có ít hơn %d ngày đã qua" % MIN_ROWS)
    base = past.index[-1]
    nwp = {d.strftime("%Y-%m-%d"): _num(v) for d, v in frame.loc[frame.index > base, "e_rain_mm"].items()}
    return LiveData(base_day=base.strftime("%Y-%m-%d"), daily=past, nwp=nwp, source=source,
                    fetched_at=_to_local(fetched_at).isoformat())


class LiveClient:
    """Lấy số liệu gần đây của trạm, theo thứ tự: bộ nhớ đệm mới, API, bộ nhớ đệm cũ, dữ liệu mẫu.

    cache_dir: thư mục bộ nhớ đệm (mỗi trạm một file <khóa>.json). ttl_s: tuổi tối đa của bộ nhớ đệm "mới".
    sample_path: file dữ liệu mẫu (mặc định data/sample_live.json; có thể chưa tồn tại). fetch: hàm
    fetch(url, timeout_s) trả bytes, str hoặc dict (mặc định default_fetch qua urllib). now: hàm trả thời điểm
    hiện tại (datetime, mặc định giờ Việt Nam), để kiểm thử. offline=True: không bao giờ gọi mạng.
    """

    def __init__(self, cache_dir, ttl_s: float = 10800, sample_path=None, fetch: Optional[FetchFn] = None,
                 now: Optional[Callable[[], datetime]] = None, timeout_s: float = 8, offline: bool = False):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.ttl_s = float(ttl_s)
        self.sample_path = Path(sample_path) if sample_path is not None else SAMPLE_PATH
        self.fetch = fetch if fetch is not None else default_fetch
        self._now = now if now is not None else (lambda: datetime.now(LOCAL_TZ))
        self.timeout_s = float(timeout_s)
        self.offline = bool(offline)
        self._sample_cache: Optional[dict] = None
        self._sample_mtime: Optional[float] = None

    # ------------------------------------------------------------------ thời gian
    def now(self) -> datetime:
        return _to_local(self._now())

    def yesterday(self) -> date:
        return self.now().date() - timedelta(days=1)

    # ------------------------------------------------------------------ bộ nhớ đệm
    def _cache_path(self, station: Station) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / ("%s.json" % station.key)

    def _read_cache(self, station: Station) -> Optional[dict]:
        path = self._cache_path(station)
        if path is None:
            return None
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return obj if isinstance(obj, dict) else None

    def _write_cache(self, station: Station, resp: dict) -> None:
        path = self._cache_path(station)
        if path is None:
            return
        tmp = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".%s." % station.key, suffix=".tmp", dir=str(path.parent))
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(resp, f, ensure_ascii=False)
            os.replace(tmp, path)
            tmp = None
        except OSError:
            pass
        finally:
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def _from_stored(self, resp: Optional[dict], source: str) -> Optional[LiveData]:
        if not isinstance(resp, dict):
            return None
        fetched = _parse_time(resp.get(FETCHED_AT_KEY))
        if fetched is None:
            return None
        try:
            return parse_response(resp, fetched, source)
        except (ValueError, TypeError, KeyError):
            return None

    # ------------------------------------------------------------------ dữ liệu mẫu
    def _sample(self) -> Optional[dict]:
        try:
            mtime = self.sample_path.stat().st_mtime
        except OSError:
            return None
        if self._sample_cache is None or self._sample_mtime != mtime:
            try:
                obj = json.loads(self.sample_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            self._sample_cache = obj if isinstance(obj, dict) else None
            self._sample_mtime = mtime
        return self._sample_cache

    # ------------------------------------------------------------------ gọi API
    def _fetch_live(self, station: Station) -> Optional[dict]:
        if self.offline:
            return None
        try:
            raw = self.fetch(forecast_url(station), self.timeout_s)
            if isinstance(raw, (bytes, bytearray)):
                raw = bytes(raw).decode("utf-8")
            resp = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:  # lỗi mạng, hết thời gian, JSON hỏng: chuyển nguồn, không ghi nhật ký
            return None
        if not isinstance(resp, dict) or resp.get("error"):
            return None
        resp = dict(resp)
        resp[FETCHED_AT_KEY] = self.now().isoformat()
        return resp

    # ------------------------------------------------------------------ lối vào
    def get_recent(self, station: Station) -> LiveData:
        """Số liệu gần đây của trạm theo thứ tự nguồn ở đầu mô-đun; ném LiveUnavailable nếu không còn nguồn nào."""
        now = self.now()
        cached = self._read_cache(station)
        cached_data = self._from_stored(cached, "cache")
        if cached_data is not None:
            fetched = _parse_time(cached.get(FETCHED_AT_KEY))
            age = (now - fetched).total_seconds() if fetched is not None else None
            if age is not None and 0 <= age < self.ttl_s:
                return cached_data

        resp = self._fetch_live(station)
        if resp is not None:
            fetched = _parse_time(resp[FETCHED_AT_KEY])
            try:
                data = parse_response(resp, fetched, "live")
            except (ValueError, TypeError, KeyError):
                data = None
            if data is not None:
                self._write_cache(station, resp)
                return data

        if cached_data is not None:
            if not self.offline:
                cached_data.notes.append("Không lấy được dữ liệu mới từ Open-Meteo nên dùng bộ nhớ đệm.")
            return cached_data

        sample = self._sample()
        if sample is not None:
            data = self._from_stored(sample.get(station.key), "sample")
            if data is not None:
                return data

        raise LiveUnavailable("Không có dữ liệu thời tiết cho trạm %s: không gọi được Open-Meteo, không có bộ nhớ "
                              "đệm và không có dữ liệu mẫu (data/sample_live.json)." % station.name)
