"""Máy chủ FastAPI của bản demo dự báo mưa: trang web một file và các API theo hợp đồng HTTP trong contract.py.

Chỉ dùng CPU, một tiến trình. Máy chủ không nhận vị trí người dùng (chỉ khóa trạm), không ghi nhật ký nội dung
yêu cầu hay chuỗi truy vấn, giới hạn kích thước thân yêu cầu và tốc độ theo địa chỉ, không bật CORS, chỉ phục vụ
index.html và vn_outline.json. Gói mô hình chỉ được nạp bằng joblib trong main().

Chạy: python -m raincast.server --bundle models/bundle.joblib [--lan] [--offline]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import contract
from .contract import CORE_FEATURES, FEATURE_LABELS, HORIZONS, SOURCE_PREFIX, VERDICT_HIGH, VERDICT_LOW, key_of
from .data import load_daily
from .features import build_features
from .live import LOCAL_TZ, LiveClient, LiveData, LiveUnavailable

APP_VERSION = "0.1.0"
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_WHITELIST = ("index.html", "vn_outline.json")
TARGET_NAMES = ("p_rain", "p_moderate", "p_heavy")
EXPLAIN_TOP = 6
HISTORY_MAX_DAYS = 400
HISTORY_DEFAULT_DAYS = 90
PREFIX = SOURCE_PREFIX["era5"]
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_KEY_MAX = 64
# Khoảng giá trị hợp lý cho "thử đổi số liệu" (đơn vị như contract.py).
OVERRIDE_RANGES = {
    "t_mean": (-30.0, 50.0), "rh": (0.0, 100.0), "p": (800.0, 1100.0), "cloud": (0.0, 100.0),
    "w_mean": (0.0, 300.0), "w_max": (0.0, 400.0), "rain_mm": (0.0, 1000.0),
}
ATTRIBUTION = ["Dữ liệu thời tiết: Open-Meteo.com (CC BY 4.0).", "Số đo mưa: NOAA GHCN-Daily."]
LIMITS = [
    "Chỉ dự báo cho 14 trạm đo; không suy ra cho vị trí không có trạm.",
    "Nhãn là số đo mưa tại trạm; số đo có ngày thiếu, từ 3% đến 41% số ngày tùy trạm.",
    "Mốc so sánh với dự báo số trị chỉ có trên khoảng ngắn từ 2024-03 đến 2024-12.",
    "Ngưỡng 10 mm và 25 mm là quy ước của dự án, không phải phân cấp chính thức.",
    "Không phải cảnh báo thiên tai và không thay thế dự báo chính thức.",
    "Xác suất là ước lượng thống kê từ số liệu ERA5 và Open-Meteo, không phải dự báo chính thức.",
]
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' "
                                "'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; "
                                "base-uri 'none'; form-action 'self'"),
}
_DEFAULT_DETAILS = {
    404: "Không tìm thấy đường dẫn này.",
    405: "Phương thức không được hỗ trợ cho đường dẫn này.",
}


# ----------------------------------------------------------------------------------------------------------------
# Tiện ích JSON an toàn với NaN
# ----------------------------------------------------------------------------------------------------------------

def clean_json(obj):
    """Đổi đệ quy NaN và vô cực thành None, số numpy thành số Python, ngày thành chuỗi, để JSON luôn hợp lệ."""
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return clean_json(obj.tolist())
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def _json(obj, status: int = 200) -> JSONResponse:
    return JSONResponse(content=clean_json(obj), status_code=status)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(content={"detail": message}, status_code=status, headers=dict(SECURITY_HEADERS))


def _fin(x) -> Optional[float]:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _r(x, nd: int = 4) -> Optional[float]:
    f = _fin(x)
    return None if f is None else round(f, nd)


def verdict_of(p_rain) -> str:
    """Kết luận ba trạng thái theo hợp đồng: >= 0.65 nhiều khả năng, <= 0.35 ít khả năng, còn lại chưa rõ."""
    p = _fin(p_rain)
    if p is None:
        return "chua_ro"
    if p >= VERDICT_HIGH:
        return "nhieu_kha_nang"
    if p <= VERDICT_LOW:
        return "it_kha_nang"
    return "chua_ro"


def parse_day(text) -> Optional[pd.Timestamp]:
    """Đọc ngày dạng YYYY-MM-DD; trả None nếu sai dạng."""
    if not isinstance(text, str) or not _DATE_RE.match(text):
        return None
    try:
        return pd.Timestamp(date.fromisoformat(text))
    except ValueError:
        return None


# ----------------------------------------------------------------------------------------------------------------
# Lõi dự đoán (dùng chung cho máy chủ và bench_latency.py)
# ----------------------------------------------------------------------------------------------------------------

class Predictor:
    """Tính dự báo 3 ngày của một trạm từ gói mô hình (contract.Bundle) và số liệu ngày có cột tiền tố e_."""

    def __init__(self, bundle, data_dir=None):
        self.bundle = bundle
        self.stations = {s.key: s for s in bundle.stations}
        self.thresholds = sorted(float(t) for t in bundle.thresholds_mm)
        self.horizons = tuple(int(h) for h in bundle.horizons)
        self.data_dir = Path(data_dir) if data_dir is not None else contract.data_dir()
        self._daily: Dict[str, pd.DataFrame] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ dữ liệu
    def history_daily(self, key: str) -> Optional[pd.DataFrame]:
        """Số liệu lưu sẵn của trạm (data/daily_<khóa>.csv.gz), nạp một lần rồi giữ trong bộ nhớ."""
        with self._lock:
            if key in self._daily:
                return self._daily[key]
        try:
            d = load_daily(key, self.data_dir)
        except (OSError, ValueError):
            d = None
        with self._lock:
            self._daily[key] = d
        return d

    def feature_row(self, station, daily: pd.DataFrame, base_day: pd.Timestamp) -> pd.DataFrame:
        """Một dòng đặc trưng (FEATURES + lat, lon) của ngày base_day; ném KeyError nếu ngày không có."""
        F = build_features(daily, "era5")
        if base_day not in F.index:
            raise KeyError(str(base_day.date()))
        row = F.loc[[base_day]].copy()
        row["lat"] = float(station.lat)
        row["lon"] = float(station.lon)
        return row

    # ------------------------------------------------------------------ mô hình
    def probabilities(self, X1: pd.DataFrame, horizon: int) -> Dict[str, Optional[float]]:
        """Xác suất đã hiệu chỉnh cho các ngưỡng, ép không tăng theo ngưỡng bằng cực tiểu chạy."""
        raw: List[float] = []
        for thr in self.thresholds:
            key = key_of(horizon, thr)
            model = self.bundle.models.get(key)
            if model is None:
                raw.append(float("nan"))
                continue
            p = _fin(np.asarray(model.predict_proba(X1), dtype=float).ravel()[0])
            cal = (self.bundle.calibrators or {}).get(key)
            if p is not None and cal is not None:
                p = _fin(np.asarray(cal.predict(np.array([p])), dtype=float).ravel()[0])
            raw.append(float("nan") if p is None else min(max(p, 0.0), 1.0))
        out: Dict[str, Optional[float]] = {name: None for name in TARGET_NAMES}
        running = math.inf
        for name, p in zip(TARGET_NAMES, raw):
            if math.isfinite(p):
                running = min(running, p)
                out[name] = running
        return out

    def explain(self, X1: pd.DataFrame, horizon: int) -> List[dict]:
        """Giải thích p_rain từ mô hình cộng tính của ngưỡng nhỏ nhất (thường 1 mm); [] nếu mô hình không cộng tính.

        Đóng góp tính trên logit của xác suất thô (trước hiệu chỉnh)."""
        key = key_of(horizon, self.thresholds[0])
        E = None
        for model in (self.bundle.models.get(key), (getattr(self.bundle, "explainers", None) or {}).get(key)):
            if model is None or not hasattr(model, "explain"):
                continue
            try:
                E = model.explain(X1)
            except Exception:
                E = None
            if isinstance(E, pd.DataFrame) and len(E) > 0:
                break
        if not isinstance(E, pd.DataFrame) or len(E) == 0:
            return []
        row = E.iloc[0]
        items = []
        for c in E.columns:
            if c == "bias":
                continue
            v = _fin(row[c])
            items.append((c, v))
        items.sort(key=lambda t: -abs(t[1]) if t[1] is not None else 0.0)
        out = []
        for c, v in items[:EXPLAIN_TOP]:
            value = X1[c].iloc[0] if c in X1.columns else None
            out.append({"feature": c, "label": FEATURE_LABELS.get(c, c), "value": _r(value, 3),
                        "contribution": _r(v)})
        out.append({"feature": "bias", "label": FEATURE_LABELS["bias"], "value": 1.0,
                    "contribution": _r(row["bias"]) if "bias" in E.columns else None})
        return out

    def explain_note(self) -> Optional[str]:
        """Cảnh báo khi phần giải thích đến từ mô hình cộng tính khác với mô hình tạo ra xác suất (hoặc None)."""
        explainers = getattr(self.bundle, "explainers", None) or {}
        kinds = set()
        for h in self.horizons:
            key = key_of(h, self.thresholds[0])
            main = self.bundle.models.get(key)
            if key in explainers and str(getattr(main, "name", "")) != "lr":
                kinds.add(str(getattr(main, "name", "khác")))
        if not kinds:
            return None
        return ("Phần \"Vì sao?\" giải thích mô hình hồi quy logistic (cộng tính), không phải mô hình %s đã tạo ra xác suất; "
                "hai mô hình thường cùng chiều nhưng không giống hệt." % ", ".join(sorted(kinds)))

    def climatology(self, key: str, target: pd.Timestamp) -> Optional[float]:
        thr = self.thresholds[0]
        clim = self.bundle.climatology or {}
        table = None
        for k in ("%s|%.1f" % (key, thr), "%s|%s" % (key, thr), "%s|%g" % (key, thr)):
            if k in clim:
                table = clim[k]
                break
        if table is None:
            return None
        try:
            return _r(np.asarray(table, dtype=float)[int(target.day_of_year)])
        except (IndexError, TypeError, ValueError):
            return None

    # ------------------------------------------------------------------ dự báo
    def outlook(self, station, X1: pd.DataFrame, base_day: pd.Timestamp, nwp: Dict[str, Optional[float]]) -> List[dict]:
        out = []
        for h in self.horizons:
            target = base_day + pd.Timedelta(days=h)
            ds = target.strftime("%Y-%m-%d")
            probs = self.probabilities(X1, h)
            item = {"horizon": int(h), "date": ds}
            for name in TARGET_NAMES:
                item[name] = _r(probs[name])
            item["climatology"] = self.climatology(station.key, target)
            item["verdict"] = verdict_of(item["p_rain"])
            item["nwp_mm"] = _r(nwp.get(ds), 3)
            item["explain"] = self.explain(X1, h)
            out.append(item)
        return out

    def payload(self, station, daily: pd.DataFrame, base_day: pd.Timestamp, nwp, source: str,
                fetched_at: Optional[str], warnings: List[str], observed=None, in_sample: bool = False) -> Tuple[dict, pd.DataFrame]:
        """Phản hồi /api/predict (chưa có latency_ms) và dòng đặc trưng đã dùng."""
        X1 = self.feature_row(station, daily, base_day)
        warnings = list(warnings)
        note = self.explain_note()
        if note:
            warnings.append(note)
        missing = [FEATURE_LABELS.get(c, c) for c in contract.FEATURES if not np.isfinite(X1[c].iloc[0])]
        if missing:
            warnings.append("Thiếu số liệu (%s) của ngày %s hoặc các ngày trước; mô hình dùng giá trị thay thế."
                            % (", ".join(missing), base_day.strftime("%Y-%m-%d")))
        body = {
            "station": station.key, "station_name": station.name,
            "base_day": base_day.strftime("%Y-%m-%d"), "source": source, "fetched_at": fetched_at,
            "features": {c: _r(X1[c].iloc[0], 3) for c in CORE_FEATURES},
            "outlook": self.outlook(station, X1, base_day, nwp),
            "observed": observed, "in_sample": bool(in_sample), "warnings": warnings,
        }
        return body, X1

    def predict_history(self, key: str, day: pd.Timestamp) -> dict:
        """Dự báo từ số liệu lưu sẵn của ngày day (nguồn "history"), kèm số đo thật của ba ngày đích.

        Ném KeyError nếu trạm hoặc ngày không có trong dữ liệu."""
        station = self.stations.get(key)
        if station is None:
            raise KeyError(key)
        d = self.history_daily(key)
        if d is None or day not in d.index:
            raise KeyError(str(day.date()))
        window = d.loc[day - pd.Timedelta(days=4): day]
        observed, nwp = [], {}
        for h in self.horizons:
            t = day + pd.Timedelta(days=h)
            ds = t.strftime("%Y-%m-%d")
            g = d["gauge_mm"].get(t, np.nan) if t in d.index else np.nan
            observed.append({"date": ds, "gauge_mm": _fin(g)})
            nwp[ds] = _fin(d["nwp_d1_mm"].get(t, np.nan)) if t in d.index else None
        warnings = ["Diễn tập bằng số liệu lưu sẵn (ERA5) của ngày %s, không phải dữ liệu thời gian thực."
                    % day.strftime("%Y-%m-%d")]
        period = in_sample_note(day)
        if period:
            warnings.append(period)
        body, _ = self.payload(station, window, day, nwp, "history", None, warnings, observed, in_sample=period is not None)
        return body

    def predict_live(self, key: str, live: LiveData, yesterday: Optional[date] = None) -> Tuple[dict, pd.DataFrame]:
        station = self.stations[key]
        base = pd.Timestamp(live.base_day)
        warnings = list(live.notes)
        if live.source == "sample":
            warnings.append("Đang dùng dữ liệu mẫu chụp lúc %s, không phải dữ liệu thời gian thực."
                            % fmt_time(live.fetched_at))
        elif live.source == "cache":
            warnings.append("Đang dùng bộ nhớ đệm lấy lúc %s." % fmt_time(live.fetched_at))
        if yesterday is not None and base.date() < yesterday:
            warnings.append("Ngày gốc %s cũ hơn hôm qua (%s): dự báo dựa trên số liệu của ngày %s."
                            % (live.base_day, yesterday.isoformat(), live.base_day))
        daily = live.daily.loc[:base]
        return self.payload(station, daily, base, live.nwp, live.source, live.fetched_at, warnings, None)


# ----------------------------------------------------------------------------------------------------------------
# Giới hạn tốc độ
# ----------------------------------------------------------------------------------------------------------------

class TokenBucket:
    """Giới hạn tốc độ theo địa chỉ: mỗi địa chỉ có rate_per_minute thẻ, hồi rate_per_minute/60 thẻ mỗi giây."""

    MAX_CLIENTS = 10000

    def __init__(self, rate_per_minute: float, clock=time.monotonic):
        self.capacity = float(rate_per_minute)
        self.refill = float(rate_per_minute) / 60.0
        self.clock = clock
        self._state: Dict[str, Tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        if self.capacity <= 0:
            return True
        now = self.clock()
        with self._lock:
            tokens, last = self._state.get(client, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.refill)
            ok = tokens >= 1.0
            if ok:
                tokens -= 1.0
            if len(self._state) >= self.MAX_CLIENTS and client not in self._state:
                full_since = self.capacity / self.refill if self.refill > 0 else 0.0
                for k in [k for k, (_, t) in self._state.items() if now - t > full_since]:
                    del self._state[k]
                if len(self._state) >= self.MAX_CLIENTS:
                    self._state.clear()
            self._state[client] = (tokens, now)
            return ok


def client_key(request: Request) -> str:
    """Địa chỉ dùng để giới hạn tốc độ. Nếu kết nối đến từ chính máy (đường hầm như cloudflared), dùng địa chỉ
    người dùng mà đường hầm gửi kèm; kết nối từ máy khác thì không tin các tiêu đề đó."""
    host = request.client.host if request.client else "unknown"
    if host in ("127.0.0.1", "::1", "localhost"):
        fwd = request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for", "")
        fwd = fwd.split(",")[0].strip()[:64]
        if fwd:
            return fwd
    return host


# ----------------------------------------------------------------------------------------------------------------
# Ứng dụng
# ----------------------------------------------------------------------------------------------------------------

def create_app(bundle, live: Optional[LiveClient] = None, results_dir=None, data_dir=None, static_dir=None,
               max_body: int = 10240, rate_per_minute: int = 300, now=None) -> FastAPI:
    """Tạo ứng dụng FastAPI theo hợp đồng HTTP.

    bundle: contract.Bundle đã nạp. live: LiveClient hoặc None (không có nguồn thời gian thực: /api/predict không
    có date trả 503). results_dir, data_dir, static_dir: thư mục kết quả, dữ liệu ngày, trang tĩnh (mặc định theo
    contract.py). now: hàm trả thời điểm hiện tại (mặc định lấy từ live hoặc đồng hồ máy), để kiểm thử.
    """
    predictor = Predictor(bundle, data_dir=data_dir)
    results = Path(results_dir) if results_dir is not None else contract.results_dir()
    static = Path(static_dir) if static_dir is not None else STATIC_DIR
    bucket = TokenBucket(rate_per_minute)
    contexts: Dict[str, Tuple[pd.DataFrame, pd.Timestamp]] = {}
    ctx_lock = threading.Lock()
    max_body = int(max_body)

    def _now() -> datetime:
        if now is not None:
            dt = now()
        elif live is not None and hasattr(live, "now"):
            dt = live.now()
        else:
            dt = datetime.now(LOCAL_TZ)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=LOCAL_TZ)
        return dt.astimezone(LOCAL_TZ)

    app = FastAPI(title="Dự báo mưa tại trạm", version=APP_VERSION, docs_url=None, redoc_url=None,
                  openapi_url=None)
    app.state.predictor = predictor

    # -------------------------------------------------------------- lớp bảo vệ
    @app.middleware("http")
    async def guard(request: Request, call_next):
        if not bucket.allow(client_key(request)):
            resp = _error(429, "Quá nhiều yêu cầu từ địa chỉ này; đợi vài giây rồi thử lại.")
            resp.headers["Retry-After"] = "5"
            return resp
        cl = request.headers.get("content-length")
        if cl is not None:
            try:
                n = int(cl)
            except ValueError:
                return _error(400, "Tiêu đề Content-Length không hợp lệ.")
            if n > max_body:
                return _error(413, "Thân yêu cầu quá lớn (tối đa %d byte)." % max_body)
        response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def _bad_request(request: Request, exc: RequestValidationError):
        return _error(400, "Tham số không hợp lệ.")

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):
        detail = exc.detail if isinstance(exc.detail, str) else ""
        if not detail or detail in ("Not Found", "Method Not Allowed"):
            detail = _DEFAULT_DETAILS.get(exc.status_code, "Yêu cầu bị từ chối.")
        return _error(exc.status_code, detail)

    @app.exception_handler(Exception)
    async def _internal(request: Request, exc: Exception):
        return _error(500, "Máy chủ gặp lỗi nội bộ khi xử lý yêu cầu.")

    def _station_or_404(key) -> object:
        if not isinstance(key, str) or not key:
            raise HTTPException(400, "Thiếu tham số station (khóa trạm).")
        if len(key) > _KEY_MAX or key not in predictor.stations:
            raise HTTPException(404, "Không có trạm với khóa này.")
        return predictor.stations[key]

    def _get_live(station) -> LiveData:
        if live is None:
            raise HTTPException(503, "Máy chủ không có nguồn dữ liệu thời tiết nào (thời gian thực, bộ nhớ đệm "
                                     "hay dữ liệu mẫu). Có thể dùng tham số date để diễn tập bằng số liệu lưu sẵn.")
        try:
            return live.get_recent(station)
        except LiveUnavailable as exc:
            raise HTTPException(503, str(exc))

    # -------------------------------------------------------------- trang tĩnh
    @app.get("/", include_in_schema=False)
    def index():
        path = static / "index.html"
        if not path.is_file():
            raise HTTPException(404, "Chưa có trang index.html.")
        return FileResponse(path, media_type="text/html; charset=utf-8")

    @app.get("/static/{name:path}", include_in_schema=False)
    def static_file(name: str):
        if name not in STATIC_WHITELIST:
            raise HTTPException(404, "Không có tệp tĩnh này.")
        path = static / name
        if not path.is_file():
            raise HTTPException(404, "Không có tệp tĩnh này.")
        media = "text/html; charset=utf-8" if name.endswith(".html") else "application/json"
        return FileResponse(path, media_type=media)

    # -------------------------------------------------------------- API thông tin
    @app.get("/api/health")
    def health():
        return _json({"status": "ok", "version": APP_VERSION, "stations": len(predictor.stations),
                      "feature_source": getattr(bundle, "feature_source", "era5")})

    @app.get("/api/stations")
    def stations():
        out = [{"key": s.key, "name": s.name, "region": s.region, "lat": s.lat, "lon": s.lon,
                "noaa_name": s.noaa_name, "gauge_first": s.gauge_first, "gauge_last": s.gauge_last}
               for s in bundle.stations]
        return _json({"stations": out})

    @app.get("/api/model")
    def model_info():
        models = {}
        for h in predictor.horizons:
            for thr in predictor.thresholds:
                k = key_of(h, thr)
                m = bundle.models.get(k)
                if m is not None:
                    models[k] = str(getattr(m, "name", getattr(bundle, "primary_kind", "")))
        measured = _read_json(results / "headline.json")
        if not isinstance(measured, dict):
            measured = dict(getattr(bundle, "measured", None) or {})
        return _json({"feature_source": getattr(bundle, "feature_source", "era5"),
                      "train_period": getattr(bundle, "train_period", "2010-01-01..2020-12-31"),
                      "horizons": list(predictor.horizons), "thresholds_mm": list(predictor.thresholds),
                      "models": models, "measured": measured, "attribution": ATTRIBUTION, "limits": LIMITS})

    # -------------------------------------------------------------- dự báo
    @app.get("/api/predict")
    def predict(station: Optional[str] = None, date: Optional[str] = None):
        st = _station_or_404(station)
        t0 = time.perf_counter()
        if date is not None:
            day = parse_day(date)
            if day is None:
                raise HTTPException(400, "Tham số date phải có dạng YYYY-MM-DD.")
            try:
                body = predictor.predict_history(st.key, day)
            except KeyError:
                raise HTTPException(404, "Không có số liệu lưu sẵn của trạm này cho ngày %s." % date)
        else:
            data = _get_live(st)
            t0 = time.perf_counter()
            yesterday = _now().date() - timedelta(days=1)
            try:
                body, _ = predictor.predict_live(st.key, data, yesterday)
            except KeyError:
                raise HTTPException(503, "Dữ liệu thời tiết nhận được không có ngày gốc hợp lệ.")
            with ctx_lock:
                contexts[st.key] = (data.daily.loc[:pd.Timestamp(data.base_day)].copy(), pd.Timestamp(data.base_day))
        body["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return _json(body)

    @app.post("/api/whatif")
    async def whatif(request: Request):
        raw = await request.body()
        if len(raw) > max_body:
            return _error(413, "Thân yêu cầu quá lớn (tối đa %d byte)." % max_body)
        try:
            req = json.loads(raw.decode("utf-8")) if raw else None
        except (UnicodeDecodeError, ValueError):
            return _error(400, "Thân yêu cầu phải là JSON hợp lệ.")
        if not isinstance(req, dict):
            return _error(400, "Thân yêu cầu phải là một đối tượng JSON.")
        try:
            st = _station_or_404(req.get("station"))
        except HTTPException as exc:
            return _error(exc.status_code, exc.detail)
        h = req.get("horizon", 1)
        if isinstance(h, bool) or not isinstance(h, int) or h not in predictor.horizons:
            return _error(400, "horizon phải là 1, 2 hoặc 3.")
        ov = req.get("overrides", {})
        if not isinstance(ov, dict) or len(ov) > len(CORE_FEATURES):
            return _error(400, "overrides phải là đối tượng {tên đặc trưng lõi: số}.")
        clean: Dict[str, float] = {}
        for k, v in ov.items():
            if k not in OVERRIDE_RANGES:
                return _error(400, "Không đổi được đặc trưng này; chỉ nhận: %s." % ", ".join(CORE_FEATURES))
            f = _fin(v) if not isinstance(v, (bool, str)) else None
            lo, hi = OVERRIDE_RANGES[k]
            if f is None or not (lo <= f <= hi):
                return _error(400, "Giá trị của %s phải là số trong khoảng %g đến %g." % (k, lo, hi))
            clean[k] = f
        with ctx_lock:
            ctx = contexts.get(st.key)
        if ctx is None:
            try:
                data = _get_live(st)
            except HTTPException as exc:
                return _error(exc.status_code, exc.detail)
            ctx = (data.daily.loc[:pd.Timestamp(data.base_day)].copy(), pd.Timestamp(data.base_day))
            with ctx_lock:
                contexts.setdefault(st.key, ctx)
        daily, base = ctx
        daily = daily.copy()
        for k, f in clean.items():
            daily.loc[base, PREFIX + k] = f
        try:
            X1 = predictor.feature_row(st, daily, base)
        except KeyError:
            return _error(503, "Ngữ cảnh dữ liệu của trạm không có ngày gốc hợp lệ.")
        probs = predictor.probabilities(X1, h)
        return _json({"p_rain": _r(probs["p_rain"]), "p_moderate": _r(probs["p_moderate"]),
                      "p_heavy": _r(probs["p_heavy"]), "explain": predictor.explain(X1, h)})

    # -------------------------------------------------------------- kết quả đánh giá
    @app.get("/api/history")
    def history(station: Optional[str] = None, start: Optional[str] = None, end: Optional[str] = None):
        st = _station_or_404(station)
        s = parse_day(start) if start is not None else None
        e = parse_day(end) if end is not None else None
        if (start is not None and s is None) or (end is not None and e is None):
            raise HTTPException(400, "start và end phải có dạng YYYY-MM-DD.")
        path = results / ("backtest_%s.json" % st.key)
        rows = _read_json(path)
        if not isinstance(rows, list):
            raise HTTPException(404, "Chưa có kết quả dự báo quá khứ của trạm này (results/backtest_%s.json); "
                                     "hãy chạy evaluate.py." % st.key)
        parsed = []
        for r in rows:
            if isinstance(r, dict):
                d = parse_day(r.get("date"))
                if d is not None:
                    parsed.append((d, r))
        parsed.sort(key=lambda t: t[0])
        if e is None:
            e = parsed[-1][0] if parsed else pd.Timestamp(datetime.now(LOCAL_TZ).date())
        if s is None:
            s = e - pd.Timedelta(days=HISTORY_DEFAULT_DAYS - 1)
        if e < s:
            raise HTTPException(400, "end phải không sớm hơn start.")
        if (e - s).days + 1 > HISTORY_MAX_DAYS:
            raise HTTPException(400, "Khoảng ngày quá dài: tối đa %d ngày." % HISTORY_MAX_DAYS)
        out = [{"date": d.strftime("%Y-%m-%d"), "gauge_mm": _fin(r.get("gauge_mm")), "p_rain": _fin(r.get("p_rain")),
                "nwp_d1_mm": _fin(r.get("nwp_d1_mm"))} for d, r in parsed if s <= d <= e]
        return _json({"rows": out, "summary": history_summary(out)})

    @app.get("/api/reliability")
    def reliability(station: Optional[str] = None, horizon: Optional[str] = "1"):
        if not isinstance(station, str) or not station:
            raise HTTPException(400, "Thiếu tham số station (khóa trạm hoặc all).")
        if station != "all":
            _station_or_404(station)
        try:
            h = int(horizon)
        except (TypeError, ValueError):
            raise HTTPException(400, "horizon phải là 1, 2 hoặc 3.")
        if h not in predictor.horizons:
            raise HTTPException(400, "horizon phải là 1, 2 hoặc 3.")
        rel = _read_json(results / "reliability.json")
        if not isinstance(rel, dict):
            raise HTTPException(404, "Chưa có results/reliability.json; hãy chạy evaluate.py.")
        bins = rel.get("%s|%d" % (station, h))
        if not isinstance(bins, list):
            raise HTTPException(404, "Không có bảng độ tin cậy cho %s, horizon %d." % (station, h))
        out = [{"p_mean": _fin(b.get("p_mean")), "obs_rate": _fin(b.get("obs_rate")), "n": b.get("n")}
               for b in bins if isinstance(b, dict)]
        return _json({"bins": out})

    return app


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def fmt_time(iso: Optional[str]) -> str:
    """Giờ dễ đọc từ chuỗi ISO 8601: '19:54 ngày 2026-10-14' (giữ nguyên chuỗi nếu không đọc được)."""
    if not iso:
        return "không rõ"
    try:
        t = datetime.fromisoformat(str(iso))
        return "%s ngày %s" % (t.strftime("%H:%M"), t.strftime("%Y-%m-%d"))
    except ValueError:
        return str(iso)


def in_sample_note(day: pd.Timestamp) -> Optional[str]:
    """Cảnh báo khi ngày dự báo nằm trong giai đoạn mô hình đã học hoặc đã dùng để chọn tham số."""
    if day <= pd.Timestamp(contract.TRAIN_END):
        return ("Ngày %s nằm trong giai đoạn huấn luyện (đến %s): mô hình đã thấy ngày này khi học, nên dự báo ở đây "
                "đẹp hơn thực tế. Chỉ từ %s trở đi là kiểm tra độc lập." % (day.strftime("%Y-%m-%d"), contract.TRAIN_END, contract.TEST_START))
    if day <= pd.Timestamp(contract.VALID_END):
        return ("Ngày %s thuộc năm kiểm định 2021, đã dùng để chọn siêu tham số và bộ hiệu chỉnh, nên dự báo ở đây "
                "đẹp hơn thực tế. Chỉ từ %s trở đi là kiểm tra độc lập." % (day.strftime("%Y-%m-%d"), contract.TEST_START))
    return None


def history_summary(rows: List[dict]) -> dict:
    """Tóm tắt các dòng lịch sử: số ngày, số ngày có số đo, số ngày mưa từ 1 mm, xác suất trung bình, điểm Brier."""
    n = len(rows)
    obs = [r for r in rows if r.get("gauge_mm") is not None]
    rainy = sum(1 for r in obs if r["gauge_mm"] >= 1.0)
    ps = [r["p_rain"] for r in rows if r.get("p_rain") is not None]
    both = [(r["p_rain"], 1.0 if r["gauge_mm"] >= 1.0 else 0.0) for r in obs if r.get("p_rain") is not None]
    mean_p = round(sum(ps) / len(ps), 4) if ps else None
    brier = round(sum((p - y) ** 2 for p, y in both) / len(both), 4) if both else None
    text = "%d ngày, %d ngày có số đo, %d ngày đo được mưa từ 1 mm" % (n, len(obs), rainy)
    text += ("; điểm Brier %.4f trên %d ngày có cả số đo và xác suất." % (brier, len(both))) if brier is not None \
        else "; chưa tính được điểm Brier (không có ngày nào có số đo)."
    if any(str(r.get("date", "9999")) <= contract.VALID_END for r in rows):
        text += (" Các ngày đến hết %s đã được dùng để chọn tham số hoặc hiệu chỉnh, nên chỉ từ %s mới là kiểm tra độc lập."
                 % (contract.VALID_END, contract.TEST_START))
    in_sample_days = sum(1 for r in rows if str(r.get("date", "9999")) <= contract.VALID_END)
    return {"n_rows": n, "n_observed": len(obs), "rain_days_observed": rainy, "mean_p_rain": mean_p,
            "brier": brier, "in_sample_days": in_sample_days, "text": text}


# ----------------------------------------------------------------------------------------------------------------
# Dòng lệnh
# ----------------------------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m raincast.server", description="Máy chủ demo dự báo mưa tại trạm.")
    p.add_argument("--bundle", default=str(contract.models_dir() / "bundle.joblib"), help="gói mô hình (joblib)")
    p.add_argument("--host", default="127.0.0.1", help="địa chỉ lắng nghe (mặc định chỉ máy này)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--lan", action="store_true", help="mở cho mọi máy trong mạng (host 0.0.0.0)")
    p.add_argument("--results", default=None, help="thư mục results/ (mặc định theo contract.py)")
    p.add_argument("--data", default=None, help="thư mục data/ (mặc định theo contract.py)")
    p.add_argument("--cache", default=str(contract.DU_AN / "cache"), help="thư mục bộ nhớ đệm dữ liệu thời gian thực")
    p.add_argument("--offline", action="store_true", help="không bao giờ gọi mạng (dùng bộ nhớ đệm và dữ liệu mẫu)")
    return p


def resolve_host(args) -> str:
    return "0.0.0.0" if args.lan else args.host


def _say(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode("ascii", "replace").decode("ascii"), flush=True)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    path = Path(args.bundle)
    if not path.is_file():
        _say("Lỗi: không tìm thấy gói mô hình %s. Hãy chạy: python train_bundle.py --data data --out "
             "models/bundle.joblib" % path)
        return 2
    import joblib
    try:
        bundle = joblib.load(path)
    except Exception as exc:
        _say("Lỗi: không nạp được gói mô hình %s (%s). Hãy huấn luyện lại trên máy này." % (path, type(exc).__name__))
        return 2
    live = LiveClient(cache_dir=args.cache, offline=args.offline)
    app = create_app(bundle, live=live, results_dir=args.results, data_dir=args.data)
    host = resolve_host(args)
    if args.lan:
        _say("CẢNH BÁO: máy chủ mở cho mọi thiết bị trong cùng mạng (host 0.0.0.0); ai trong mạng cũng truy cập được.")
    if args.offline:
        _say("Chế độ ngoại tuyến: không gọi mạng, chỉ dùng bộ nhớ đệm và dữ liệu mẫu.")
    _say("Mở trình duyệt tại: http://127.0.0.1:%d/" % args.port)
    import uvicorn
    uvicorn.run(app, host=host, port=args.port, access_log=False, log_level="warning", server_header=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
