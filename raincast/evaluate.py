"""Chạy giao thức đánh giá của dự án dự báo mưa và ghi các tệp kết quả.

Cách chạy:
    python -m raincast.evaluate --data DIR --out DIR [--stations a,b] [--quick] [--seed 0]

Giao thức (chốt trước khi chạy)
-------------------------------
1. Với mỗi horizon h và ngưỡng thr: dựng tập gộp mọi trạm bằng splits.pooled_dataset (đặc trưng FEATURES cộng
   lat, lon; nhãn là mưa đo tại trạm ở ngày D+h, gauge_mm >= thr). Chia theo ngày D: train đến hết 2020,
   valid năm 2021, test từ 2022. Không xáo trộn theo thời gian.
2. Với mỗi loại mô hình (climatology, persistence, markov, lr, gbm, mlp): học trên train với từng bộ siêu
   tham số của lưới (lr: C thuộc 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3; gbm: max_depth thuộc 2 đến 6 và learning_rate
   thuộc 0.03, 0.06, 0.1; mlp: alpha thuộc 1e-4, 1e-3, 1e-2, 1e-1; ba đường cơ sở không có siêu tham số), chọn bộ có điểm
   Brier nhỏ nhất trên valid.
3. Chọn bộ hiệu chỉnh (none, platt, isotonic) theo điểm Brier trên valid. Để không chấm bộ hiệu chỉnh trên
   chính dữ liệu nó vừa học, điểm của platt và isotonic là điểm "học chéo" trong valid: valid được chia thành
   các khối 14 ngày, khối chẵn và khối lẻ làm hai phần; học trên một phần, chấm trên phần kia, rồi đổi vai.
   Bộ hiệu chỉnh được chọn sau đó học lại trên toàn bộ valid. Hòa điểm thì ưu tiên theo thứ tự none, platt,
   isotonic (đơn giản trước).
4. Mô hình chọn cho khóa "h|thr" (results/chosen.json) là loại có điểm Brier học chéo nhỏ nhất trên valid
   trong số lr, gbm, mlp (các loại hợp đồng cho phép). Mọi phép chọn đi qua hàm selection_score, hàm này
   từ chối (ValueError) mọi dòng nằm ngoài năm 2021, nên không phép chọn nào nhìn thấy test.
5. Báo cáo trên test (đọc một lần): n, base_rate, auroc, brier, brier_skill, ece, log_loss, khoảng tin cậy 95%
   của auroc, brier, brier_skill bằng bootstrap theo khối 14 ngày (mọi trạm của cùng một ngày đi chung,
   metrics.summarize). Tham chiếu của brier_skill là khí hậu theo ngày trong năm CỦA TỪNG TRẠM (models.Climatology
   học trên train của trạm đó); mô hình "climatology" trong bảng là khí hậu chung của các trạm gộp, không nhìn
   lat, lon, nên nó có thể kém tham chiếu. Trạm không có dòng train nào dùng khí hậu gộp và được ghi tên.
6. Phần bổ sung: (a) số đo theo từng trạm của mô hình được chọn; (b) mô hình gộp so với mỗi trạm một mô hình
   (lr, h=1, thr=1.0, mỗi trạm chọn C và bộ hiệu chỉnh trên valid của trạm đó); (c) bỏ một trạm (lr và gbm,
   h=1, thr=1.0): học trên train của các trạm còn lại, chọn trên valid của các trạm còn lại, thử trên test
   của trạm giữ lại, Brier skill so với khí hậu của trạm đó học trên train của chính nó; (d) chép số liệu
   từng trạm của data/live_consistency.json (không tính lại, không dùng mạng); (e) mốc dự báo số trị: trên các
   dòng test có nwp_d1_mm của ngày đích, so AUROC và Brier của mô hình h=1 với AUROC của nwp_d1_mm dùng làm
   điểm cho mưa trạm >= 1 mm (mốc không được học, khoảng thời gian ngắn); (f) kỹ năng theo horizon.

Tệp ghi vào out_dir (theo contract.py): summary.json, chosen.json, backtest_<trạm>.json (h=1, thr=1.0, các
ngày valid và test có nhãn; date là NGÀY ĐÍCH D+1; p_rain của mô hình chọn học trên train, đã hiệu chỉnh;
lưu ý ở các ngày valid, bộ hiệu chỉnh đã học trên chính các ngày đó), reliability.json (mô hình chọn,
thr=1.0, trên test) và tables.md (bảng tiếng Việt, mọi số do mã sinh ra từ summary). Không ghi gì ngoài out_dir.
--quick: tối đa 3 trạm, 100 lần bootstrap và lưới tìm kiếm nhỏ, chỉ để kiểm thử nhanh.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import metrics
from .calibration import make_calibrator, reliability_bins
from .contract import (FEATURES, HORIZONS, MODEL_KINDS, TEST_START, THRESHOLDS_MM, TRAIN_END, VALID_END,
                       VALID_START, data_dir as default_data_dir, key_of, results_dir as default_results_dir)
from .data import load_daily, load_stations
from .models import make_model
from .splits import pooled_dataset

SOURCE = "era5"
BLOCK_DAYS = 14
CHOOSABLE_KINDS = ("lr", "gbm", "mlp")
CALIBRATOR_ORDER = ("none", "platt", "isotonic")
MAIN_HORIZON, MAIN_THRESHOLD = 1, 1.0
LOSO_KINDS = ("lr", "gbm")
QUICK_MAX_STATIONS = 3
QUICK_N_BOOT = 100
FULL_N_BOOT = 1000

KIND_LABELS = {
    "climatology": "Khí hậu chung (gộp các trạm)",
    "persistence": "Persistence",
    "markov": "Chuỗi Markov theo tháng",
    "lr": "Hồi quy logistic",
    "gbm": "Gradient boosting",
    "mlp": "Mạng nơ-ron nhỏ",
}


# --------------------------------------------------------------------------------------------------------------
# Lưới siêu tham số
# --------------------------------------------------------------------------------------------------------------

def param_grid(kind: str, quick: bool, seed: int) -> List[Dict[str, object]]:
    """Danh sách bộ siêu tham số thử trên valid cho một loại mô hình (thứ tự cố định để hòa điểm xác định)."""
    if kind == "lr":
        cs = (0.1, 1.0) if quick else (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
        return [{"C": float(c)} for c in cs]
    if kind == "gbm":
        if quick:
            return [{"max_depth": d, "learning_rate": 0.06, "max_iter": 100, "random_state": int(seed)}
                    for d in (2, 3)]
        return [{"max_depth": d, "learning_rate": lr, "random_state": int(seed)}
                for d in (2, 3, 4, 5, 6) for lr in (0.03, 0.06, 0.1)]
    if kind == "mlp":
        if quick:
            return [{"alpha": 1e-3, "max_iter": 100, "random_state": int(seed)}]
        return [{"alpha": a, "random_state": int(seed)} for a in (1e-4, 1e-3, 1e-2, 1e-1)]
    if kind in MODEL_KINDS:
        return [{}]
    raise ValueError("loại mô hình không hợp lệ: %r" % (kind,))


# --------------------------------------------------------------------------------------------------------------
# Chọn trên valid (không bao giờ nhìn test)
# --------------------------------------------------------------------------------------------------------------

def selection_score(y, p, dates) -> float:
    """Điểm Brier dùng cho MỌI phép chọn (siêu tham số, bộ hiệu chỉnh, loại mô hình).

    Từ chối (ValueError) nếu có dòng nào có ngày D nằm ngoài tập valid (năm 2021): phép chọn không được đọc
    dòng train hay test."""
    d = pd.DatetimeIndex(dates)
    if len(d) == 0:
        raise ValueError("không có dòng valid nào để chọn")
    if len(d) != len(np.asarray(y)):
        raise ValueError("số ngày khác số nhãn khi chấm điểm chọn")
    if (d < pd.Timestamp(VALID_START)).any() or (d > pd.Timestamp(VALID_END)).any():
        raise ValueError("từ chối: phép chọn chỉ được dùng dòng valid (%s đến %s), nhận dòng từ %s đến %s"
                         % (VALID_START, VALID_END, d.min().date(), d.max().date()))
    return metrics.brier(y, p)


def _day_numbers(dates) -> np.ndarray:
    return pd.DatetimeIndex(dates).values.astype("datetime64[D]").astype(np.int64)


def _calibrator_scores(p, y, dates) -> Dict[str, float]:
    """Điểm Brier trên valid của từng bộ hiệu chỉnh; platt và isotonic chấm học chéo theo khối 14 ngày."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    scores = {"none": selection_score(y, p, dates)}
    day = _day_numbers(dates)
    fold = ((day - day.min()) // BLOCK_DAYS) % 2
    if (fold == 0).any() and (fold == 1).any():
        for cal in ("platt", "isotonic"):
            out = np.empty(len(p))
            for f in (0, 1):
                fit_rows, score_rows = fold != f, fold == f
                c = make_calibrator(cal).fit(p[fit_rows], y[fit_rows])
                out[score_rows] = c.predict(p[score_rows])
            scores[cal] = selection_score(y, np.clip(out, 0.0, 1.0), dates)
    return scores


def _argmin_ordered(scores: Dict[str, float], order: Sequence[str]) -> str:
    best = None
    for k in order:
        if k in scores and (best is None or scores[k] < scores[best]):
            best = k
    return best


class Selected:
    """Một mô hình đã chọn: loại, siêu tham số, mô hình học trên train, bộ hiệu chỉnh học trên valid."""

    def __init__(self, kind, params, model, calibrator_name, calibrator, grid, cal_scores, note=None):
        self.kind = kind
        self.params = params
        self.model = model
        self.calibrator_name = calibrator_name
        self.calibrator = calibrator
        self.grid = grid
        self.cal_scores = cal_scores
        self.note = note

    @property
    def valid_brier(self) -> Optional[float]:
        return self.cal_scores.get(self.calibrator_name) if self.cal_scores else None

    def predict(self, X) -> np.ndarray:
        p = np.asarray(self.model.predict_proba(X), dtype=float)
        if self.calibrator is not None:
            p = self.calibrator.predict(p)
        return np.clip(p, 0.0, 1.0)

    def describe(self) -> Dict[str, object]:
        out = {"kind": self.kind, "params": self.params, "calibrator": self.calibrator_name,
               "grid_valid_brier": self.grid, "calibrator_valid_brier": self.cal_scores,
               "valid_brier": self.valid_brier}
        if self.note:
            out["note"] = self.note
        return out


def select_model(kind: str, X_tr, y_tr, X_va, y_va, d_va, quick: bool, seed: int) -> Selected:
    """Học trên train từng bộ siêu tham số, chọn theo Brier trên valid, rồi chọn và học bộ hiệu chỉnh trên valid."""
    grid = param_grid(kind, quick, seed)
    if len(y_tr) == 0:
        raise ValueError("không có dòng train cho mô hình %s" % kind)
    if len(y_va) == 0:
        params = grid[0]
        model = make_model(kind, **params).fit(X_tr, y_tr)
        return Selected(kind, params, model, "none", None, [], {},
                        note="không có dòng valid: dùng bộ siêu tham số đầu tiên của lưới, không hiệu chỉnh")
    best = None
    rows = []
    for params in grid:
        model = make_model(kind, **params).fit(X_tr, y_tr)
        p_va = np.asarray(model.predict_proba(X_va), dtype=float)
        s = selection_score(y_va, p_va, d_va)
        rows.append({"params": params, "valid_brier": s})
        if best is None or s < best[0]:
            best = (s, params, model, p_va)
    _, params, model, p_va = best
    cal_scores = _calibrator_scores(p_va, y_va, d_va)
    cal_name = _argmin_ordered(cal_scores, CALIBRATOR_ORDER)
    cal = make_calibrator(cal_name)
    if cal is not None:
        cal.fit(p_va, y_va)
    return Selected(kind, params, model, cal_name, cal, rows, cal_scores)


# --------------------------------------------------------------------------------------------------------------
# Tham chiếu khí hậu từng trạm
# --------------------------------------------------------------------------------------------------------------

def station_climatology(X, y, station, train_mask) -> Tuple[Dict[str, object], object, List[str]]:
    """Khí hậu theo ngày trong năm của từng trạm, học trên dòng train của chính trạm đó.

    Trả (dict trạm -> mô hình, mô hình khí hậu gộp mọi trạm, danh sách trạm không có dòng train dùng khí hậu gộp)."""
    XF = X[FEATURES]
    tr = np.asarray(train_mask, dtype=bool)
    pooled = make_model("climatology").fit(XF[tr], y[tr])
    out, fallback = {}, []
    for k in pd.unique(station):
        rows = tr & (station == k)
        if rows.any():
            out[k] = make_model("climatology").fit(XF[rows], y[rows])
        else:
            out[k] = pooled
            fallback.append(str(k))
    return out, pooled, fallback


def reference_predict(clims: Dict[str, object], pooled, X, station) -> np.ndarray:
    XF = X[FEATURES]
    out = np.empty(len(XF))
    for k in pd.unique(station):
        rows = station == k
        out[rows] = clims.get(k, pooled).predict_proba(XF[rows])
    return out


# --------------------------------------------------------------------------------------------------------------
# Chỉ số
# --------------------------------------------------------------------------------------------------------------

def safe_summarize(y, p, p_ref, dates, n_boot: int, seed: int) -> Dict[str, object]:
    """metrics.summarize có khoảng tin cậy; nếu bootstrap không tính được thì trả số điểm và ghi lý do."""
    y = np.asarray(y)
    if len(y) == 0:
        return {"n": 0, "note": "không có dòng nào"}
    try:
        return metrics.summarize(y, p, p_ref=p_ref, dates=dates, n_boot=int(n_boot), block_days=BLOCK_DAYS,
                                 seed=int(seed))
    except ValueError as exc:
        res = metrics.summarize(y, p, p_ref=p_ref, n_boot=0)
        res["auroc_ci"] = None
        res["brier_ci"] = None
        if p_ref is not None:
            res["brier_skill_ci"] = None
        res["ci_note"] = "không tính được khoảng tin cậy: %s" % exc
        return res


def _diff_brier(y, p, q):
    return metrics.brier(y, p) - metrics.brier(y, q)


def _diff_auroc(y, p, s):
    return metrics.auroc(y, p) - metrics.auroc(y, s)


def _paired_ci(fn, y, p, dates, n_boot, seed, **kw):
    try:
        lo, hi = metrics.block_bootstrap_ci(fn, y, p, dates, block_days=BLOCK_DAYS, n=int(n_boot), seed=int(seed),
                                            **kw)
        return [lo, hi], None
    except ValueError as exc:
        return None, str(exc)


# --------------------------------------------------------------------------------------------------------------
# Tiện ích
# --------------------------------------------------------------------------------------------------------------

def _jsonable(obj):
    """Đổi kiểu numpy sang kiểu Python, NaN và vô hạn thành None."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=1), encoding="utf-8")


def _num_or_none(v, nd: int):
    if v is None:
        return None
    v = float(v)
    return round(v, nd) if math.isfinite(v) else None


def _normalize_config(config: Dict[str, object]) -> Dict[str, object]:
    cfg = dict(config or {})
    quick = bool(cfg.get("quick", False))
    horizons = [int(h) for h in (cfg.get("horizons") or HORIZONS)]
    thresholds = [float(t) for t in (cfg.get("thresholds") or THRESHOLDS_MM)]
    kinds = list(cfg.get("kinds") or MODEL_KINDS)
    bad = [k for k in kinds if k not in MODEL_KINDS]
    if bad:
        raise ValueError("loại mô hình không hợp lệ: %s" % ", ".join(bad))
    if any(h not in HORIZONS for h in horizons):
        raise ValueError("horizon phải thuộc %s" % (HORIZONS,))
    n_boot = cfg.get("n_boot")
    if n_boot is None:
        n_boot = QUICK_N_BOOT if quick else FULL_N_BOOT
    return {
        "data_dir": Path(cfg.get("data_dir") or default_data_dir()),
        "out_dir": Path(cfg.get("out_dir") or default_results_dir()),
        "stations": list(cfg["stations"]) if cfg.get("stations") else None,
        "horizons": horizons,
        "thresholds": thresholds,
        "kinds": kinds,
        "quick": quick,
        "seed": int(cfg.get("seed", 0) or 0),
        "n_boot": int(n_boot),
    }


# --------------------------------------------------------------------------------------------------------------
# Các khối của giao thức
# --------------------------------------------------------------------------------------------------------------

def _evaluate_key(ds, kinds, quick, seed, n_boot):
    """Chọn mọi loại mô hình trên valid, báo cáo trên test cho một (h, thr). Trả (khối summary, trạng thái)."""
    X, y, dates, st = ds.X, np.asarray(ds.y, dtype=int), pd.DatetimeIndex(ds.dates), np.asarray(ds.station)
    tr, va, te = ds.masks["train"], ds.masks["valid"], ds.masks["test"]
    if not tr.any() or not te.any():
        raise ValueError("tập gộp thiếu dòng train hoặc test (train %d, test %d)" % (tr.sum(), te.sum()))
    clims, clim_pooled, fallback = station_climatology(X, y, st, tr)
    ref_te = reference_predict(clims, clim_pooled, X[te], st[te])
    sels, p_test, test_metrics = {}, {}, {}
    for kind in kinds:
        sel = select_model(kind, X[tr], y[tr], X[va], y[va], dates[va], quick, seed)
        sels[kind] = sel
        p_test[kind] = sel.predict(X[te])           # đọc test chỉ sau khi đã chọn xong
        test_metrics[kind] = safe_summarize(y[te], p_test[kind], ref_te, dates[te], n_boot, seed)
    choosable = [k for k in kinds if k in CHOOSABLE_KINDS]
    pool = choosable or list(kinds)
    chosen = None
    for k in pool:
        vb = sels[k].valid_brier
        if vb is None:
            continue
        if chosen is None or vb < sels[chosen].valid_brier:
            chosen = k
    if chosen is None:
        chosen = pool[0]
    chosen_note = None if choosable else "không có lr, gbm, mlp trong danh sách mô hình: chọn trong các đường cơ sở"
    per_station = {}
    for k in pd.unique(st[te]):
        rows = st[te] == k
        per_station[str(k)] = safe_summarize(y[te][rows], p_test[chosen][rows], ref_te[rows], dates[te][rows],
                                             n_boot, seed)
    block = {
        "n_train": int(tr.sum()), "n_valid": int(va.sum()), "n_test": int(te.sum()),
        "base_rate_train": float(y[tr].mean()),
        "reference": safe_summarize(y[te], ref_te, None, dates[te], n_boot, seed),
        "reference_fallback_stations": fallback,
        "selection": {k: s.describe() for k, s in sels.items()},
        "test": test_metrics,
        "chosen": chosen,
        "per_station": per_station,
    }
    if chosen_note:
        block["chosen_note"] = chosen_note
    state = {"ds": ds, "sels": sels, "p_test": p_test, "ref_te": ref_te, "clims": clims,
             "clim_pooled": clim_pooled, "fallback": fallback, "chosen": chosen}
    return block, state


def _pooled_vs_station(state, quick, seed, n_boot):
    """Khối (b): lr gộp so với lr riêng từng trạm, h=1, thr=1.0."""
    ds = state["ds"]
    X, y, dates, st = ds.X, np.asarray(ds.y, dtype=int), pd.DatetimeIndex(ds.dates), np.asarray(ds.station)
    tr, va, te = ds.masks["train"], ds.masks["valid"], ds.masks["test"]
    pooled_sel = state["sels"]["lr"]
    p_pooled_te = state["p_test"]["lr"]
    ref_te = state["ref_te"]
    st_te, y_te, d_te = st[te], y[te], dates[te]
    p_station_te = np.full(len(y_te), np.nan)
    stations = {}
    XF = X[FEATURES]
    for k in pd.unique(st):
        rows_tr, rows_va = tr & (st == k), va & (st == k)
        rows_te_local = st_te == k
        if not rows_tr.any():
            stations[str(k)] = {"note": "trạm không có dòng train, không học được mô hình riêng"}
            continue
        if not rows_te_local.any():
            stations[str(k)] = {"note": "trạm không có dòng test"}
            continue
        sel = select_model("lr", XF[rows_tr], y[rows_tr], XF[rows_va], y[rows_va], dates[rows_va], quick, seed)
        p_s = sel.predict(XF[te][rows_te_local])
        p_station_te[rows_te_local] = p_s
        yy, dd, rr = y_te[rows_te_local], d_te[rows_te_local], ref_te[rows_te_local]
        stations[str(k)] = {
            "per_station_model": {"params": sel.params, "calibrator": sel.calibrator_name,
                                  "valid_brier": sel.valid_brier, "note": sel.note},
            "pooled": metrics.summarize(yy, p_pooled_te[rows_te_local], p_ref=rr),
            "per_station": metrics.summarize(yy, p_s, p_ref=rr),
        }
    ok = np.isfinite(p_station_te)
    overall = None
    if ok.any():
        ci, note = _paired_ci(_diff_brier, y_te[ok], p_pooled_te[ok], d_te[ok], n_boot, seed, q=p_station_te[ok])
        overall = {
            "pooled": safe_summarize(y_te[ok], p_pooled_te[ok], ref_te[ok], d_te[ok], n_boot, seed),
            "per_station": safe_summarize(y_te[ok], p_station_te[ok], ref_te[ok], d_te[ok], n_boot, seed),
            "brier_pooled_minus_per_station": metrics.brier(y_te[ok], p_pooled_te[ok])
            - metrics.brier(y_te[ok], p_station_te[ok]),
            "brier_pooled_minus_per_station_ci": ci,
        }
        if note:
            overall["ci_note"] = note
    return {"horizon": MAIN_HORIZON, "threshold": MAIN_THRESHOLD, "kind": "lr",
            "pooled_model": {"params": pooled_sel.params, "calibrator": pooled_sel.calibrator_name},
            "note": "mỗi trạm một mô hình lr (không có lat, lon), chọn C và bộ hiệu chỉnh trên valid của trạm đó; "
                    "hiệu Brier âm nghĩa là mô hình gộp tốt hơn",
            "overall": overall, "stations": stations}


def _loso(state, kinds, quick, seed, n_boot):
    """Khối (c): bỏ một trạm khi huấn luyện, thử trên test của trạm đó."""
    ds = state["ds"]
    X, y, dates, st = ds.X, np.asarray(ds.y, dtype=int), pd.DatetimeIndex(ds.dates), np.asarray(ds.station)
    tr, va, te = ds.masks["train"], ds.masks["valid"], ds.masks["test"]
    clims, clim_pooled, fallback = state["clims"], state["clim_pooled"], state["fallback"]
    keys = [str(k) for k in pd.unique(st)]
    out = {"horizon": MAIN_HORIZON, "threshold": MAIN_THRESHOLD, "kinds": list(kinds),
           "note": "học trên train của các trạm còn lại, chọn siêu tham số và bộ hiệu chỉnh trên valid của các trạm "
                   "còn lại; Brier skill so với khí hậu của trạm giữ lại học trên train của chính trạm đó",
           "reference_fallback_stations": fallback, "results": {}}
    for kind in kinds:
        res = {}
        for held in keys:
            other = st != held
            rows_te = te & (st == held)
            if not rows_te.any():
                res[held] = {"note": "trạm không có dòng test"}
                continue
            if not (tr & other).any():
                res[held] = {"note": "các trạm còn lại không có dòng train"}
                continue
            sel = select_model(kind, X[tr & other], y[tr & other], X[va & other], y[va & other],
                               dates[va & other], quick, seed)
            p = sel.predict(X[rows_te])
            ref = clims.get(held, clim_pooled).predict_proba(X[rows_te][FEATURES])
            m = safe_summarize(y[rows_te], p, ref, dates[rows_te], n_boot, seed)
            m["params"] = sel.params
            m["calibrator"] = sel.calibrator_name
            m["reference"] = "khí hậu gộp (trạm không có dòng train)" if held in fallback else "khí hậu của trạm"
            if kind in state["p_test"]:
                seen = st[te] == held
                m["brier_skill_seen_pooled"] = metrics.summarize(
                    y[te][seen], state["p_test"][kind][seen], p_ref=state["ref_te"][seen]).get("brier_skill")
            res[held] = m
        out["results"][kind] = res
    return out


def _read_live_consistency(data_dir: Path) -> Dict[str, object]:
    """Khối (d): chép nguyên số liệu từng trạm của live_consistency.json, không tính lại."""
    path = data_dir / "live_consistency.json"
    if not path.exists():
        return {"present": False, "note": "không có tệp live_consistency.json trong thư mục dữ liệu"}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"present": False, "note": "không đọc được live_consistency.json: %s" % exc}
    out = {"present": True, "file": "live_consistency.json",
           "note": "chép nguyên từ tệp do fetch_data.py --consistency tạo, không tính lại"}
    if isinstance(raw, dict):
        out["generated"] = raw.get("generated")
        out["stations"] = raw.get("stations", {})
    else:
        out["stations"] = raw
    return out


def _target_values(daily_cache, data_dir, station, dates, horizon, column) -> np.ndarray:
    """Giá trị cột của ngày đích D+horizon (theo lịch) cho từng dòng."""
    out = np.full(len(dates), np.nan)
    target = pd.DatetimeIndex(dates) + pd.Timedelta(days=int(horizon))
    for k in pd.unique(station):
        if k not in daily_cache:
            daily_cache[k] = load_daily(str(k), data_dir)
        rows = station == k
        s = daily_cache[k][column]
        out[rows] = s.reindex(target[rows]).to_numpy(dtype=float)
    return out


def _nwp_baseline(state, daily_cache, data_dir, n_boot, seed):
    """Khối (e): mốc dự báo số trị trước một ngày, chỉ trên các dòng test có nwp_d1_mm của ngày đích."""
    ds = state["ds"]
    te = ds.masks["test"]
    y, dates, st = np.asarray(ds.y, dtype=int)[te], pd.DatetimeIndex(ds.dates)[te], np.asarray(ds.station)[te]
    chosen = state["chosen"]
    p = state["p_test"][chosen]
    ref = state["ref_te"]
    nwp = _target_values(daily_cache, data_dir, st, dates, MAIN_HORIZON, "nwp_d1_mm")
    ok = np.isfinite(nwp)
    base = {"horizon": MAIN_HORIZON, "threshold": MAIN_THRESHOLD, "kind": chosen,
            "note": "chỉ các ngày test có dự báo số trị phát hành trước một ngày (khoảng ngắn); nwp_d1_mm dùng "
                    "trực tiếp làm điểm xếp hạng, không được học hay hiệu chỉnh, nên chỉ so AUROC; "
                    "mô hình dùng đặc trưng của ngày trước ngày đích"}
    if ok.sum() == 0:
        base["n"] = 0
        base["note"] += "; không có dòng nào có nwp_d1_mm"
        return base
    yy, pp, dd, ss, rr = y[ok], p[ok], dates[ok], st[ok], ref[ok]
    score = rankdata(nwp[ok]) / float(ok.sum())      # biến đổi đơn điệu về [0, 1], AUROC không đổi
    target_days = dd + pd.Timedelta(days=MAIN_HORIZON)
    base.update({
        "n": int(ok.sum()), "n_stations": int(len(pd.unique(ss))),
        "first_target_day": str(target_days.min().date()), "last_target_day": str(target_days.max().date()),
        "model": safe_summarize(yy, pp, rr, dd, n_boot, seed),
    })
    nwp_m = {"auroc": None, "auroc_ci": None}
    if 0 < yy.sum() < len(yy):
        nwp_m["auroc"] = metrics.auroc(yy, score)
        ci, note = _paired_ci(metrics.auroc, yy, score, dd, n_boot, seed)
        nwp_m["auroc_ci"] = ci
        if note:
            nwp_m["ci_note"] = note
        diff_ci, note2 = _paired_ci(_diff_auroc, yy, pp, dd, n_boot, seed, s=score)
        base["auroc_model_minus_nwp"] = metrics.auroc(yy, pp) - nwp_m["auroc"]
        base["auroc_model_minus_nwp_ci"] = diff_ci
        if note2:
            base["diff_ci_note"] = note2
    base["nwp"] = nwp_m
    return base


def _backtest_rows(state, daily_cache, data_dir) -> Dict[str, List[Dict[str, object]]]:
    """backtest_<trạm>.json: ngày valid và test (theo D) có nhãn, date là ngày đích D+1."""
    ds = state["ds"]
    sel = state["sels"][state["chosen"]]
    rows = ds.masks["valid"] | ds.masks["test"]
    X = ds.X[rows]
    dates = pd.DatetimeIndex(ds.dates)[rows]
    st = np.asarray(ds.station)[rows]
    p = sel.predict(X)
    gauge = _target_values(daily_cache, data_dir, st, dates, MAIN_HORIZON, "gauge_mm")
    nwp = _target_values(daily_cache, data_dir, st, dates, MAIN_HORIZON, "nwp_d1_mm")
    target = dates + pd.Timedelta(days=MAIN_HORIZON)
    out: Dict[str, List[Dict[str, object]]] = {}
    for k in pd.unique(st):
        idx = np.flatnonzero(st == k)
        idx = idx[np.argsort(target[idx].values, kind="stable")]
        out[str(k)] = [{"date": str(target[i].date()), "gauge_mm": _num_or_none(gauge[i], 3),
                        "p_rain": round(float(p[i]), 4), "nwp_d1_mm": _num_or_none(nwp[i], 3)} for i in idx]
    return out


# --------------------------------------------------------------------------------------------------------------
# Bảng tiếng Việt
# --------------------------------------------------------------------------------------------------------------

def _f(v, nd=3):
    if v is None:
        return "-"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(x):
        return "-"
    return "%.*f" % (nd, x)


def _ci(v, nd=3):
    if not v:
        return "-"
    return "[%s; %s]" % (_f(v[0], nd), _f(v[1], nd))


def _md(text) -> str:
    """Thoát ký tự | để không vỡ bảng Markdown."""
    return str(text).replace("|", "\\|")


def _params_text(params) -> str:
    if not params:
        return "-"
    return ", ".join("%s=%s" % (k, v) for k, v in params.items() if k != "random_state")


def make_tables(summary: Dict[str, object], chosen: Dict[str, object]) -> str:
    """Sinh tables.md từ summary và chosen (mọi số lấy từ dict, không gõ tay)."""
    L: List[str] = []
    meta = summary.get("meta", {})
    L.append("# Bảng kết quả dự báo mưa tại trạm")
    L.append("")
    L.append("Sinh tự động bởi raincast/evaluate.py từ summary.json. Trạm: %s. Horizon: %s. Ngưỡng (mm): %s. "
             "Bootstrap theo khối %s ngày, %s lần. Chế độ nhanh: %s. Seed: %s." % (
                 ", ".join(meta.get("stations", [])), ", ".join(str(h) for h in meta.get("horizons", [])),
                 ", ".join(_f(t, 1) for t in meta.get("thresholds", [])), meta.get("block_days"),
                 meta.get("n_boot"), "có" if meta.get("quick") else "không", meta.get("seed")))
    L.append("")
    L.append("Brier skill so với khí hậu theo ngày trong năm của từng trạm (học trên train). Khoảng trong ngoặc "
             "vuông là khoảng tin cậy 95%.")
    L.append("")
    for key, block in summary.get("results", {}).items():
        h, thr = key.split("|")
        L.append("## Horizon %s ngày, ngưỡng %s mm (khóa %s)" % (h, thr, _md(key)))
        L.append("")
        L.append("Dòng: train %s, valid %s, test %s. Tỷ lệ mưa trên test: %s." % (
            block.get("n_train"), block.get("n_valid"), block.get("n_test"),
            _f(block.get("reference", {}).get("base_rate"))))
        L.append("")
        L.append("| Mô hình | Siêu tham số | Hiệu chỉnh | Brier valid | AUROC | Brier | Brier skill | ECE | Log loss |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        ref = block.get("reference", {})
        L.append("| Khí hậu từng trạm (tham chiếu) | - | - | - | %s %s | %s %s | 0 | %s | %s |" % (
            _f(ref.get("auroc")), _ci(ref.get("auroc_ci")), _f(ref.get("brier"), 4), _ci(ref.get("brier_ci"), 4),
            _f(ref.get("ece")), _f(ref.get("log_loss"))))
        for kind, m in block.get("test", {}).items():
            sel = block.get("selection", {}).get(kind, {})
            name = KIND_LABELS.get(kind, kind) + (" (chọn)" if kind == block.get("chosen") else "")
            L.append("| %s | %s | %s | %s | %s %s | %s %s | %s %s | %s | %s |" % (
                name, _params_text(sel.get("params")), sel.get("calibrator", "-"), _f(sel.get("valid_brier"), 4),
                _f(m.get("auroc")), _ci(m.get("auroc_ci")), _f(m.get("brier"), 4), _ci(m.get("brier_ci"), 4),
                _f(m.get("brier_skill")), _ci(m.get("brier_skill_ci")), _f(m.get("ece")), _f(m.get("log_loss"))))
        L.append("")
    bh = summary.get("by_horizon", {})
    if bh:
        L.append("## Kỹ năng theo horizon (mô hình chọn)")
        L.append("")
        L.append("| Ngưỡng (mm) | Horizon | Mô hình | n | AUROC | Brier | Brier skill |")
        L.append("|---|---|---|---|---|---|---|")
        for thr, rows in bh.items():
            for r in rows:
                L.append("| %s | %s | %s | %s | %s %s | %s | %s %s |" % (
                    thr, r.get("horizon"), KIND_LABELS.get(r.get("kind"), r.get("kind")), r.get("n"),
                    _f(r.get("auroc")), _ci(r.get("auroc_ci")), _f(r.get("brier"), 4),
                    _f(r.get("brier_skill")), _ci(r.get("brier_skill_ci"))))
        L.append("")
    main_key = key_of(MAIN_HORIZON, MAIN_THRESHOLD)
    mb = summary.get("results", {}).get(main_key)
    if mb:
        L.append("## Theo trạm, mô hình chọn (khóa %s)" % main_key)
        L.append("")
        L.append("| Trạm | n | Tỷ lệ mưa | AUROC | Brier | Brier skill |")
        L.append("|---|---|---|---|---|---|")
        for k, m in mb.get("per_station", {}).items():
            L.append("| %s | %s | %s | %s %s | %s %s | %s %s |" % (
                k, m.get("n"), _f(m.get("base_rate")), _f(m.get("auroc")), _ci(m.get("auroc_ci")),
                _f(m.get("brier"), 4), _ci(m.get("brier_ci"), 4), _f(m.get("brier_skill")),
                _ci(m.get("brier_skill_ci"))))
        L.append("")
    pv = summary.get("pooled_vs_station", {})
    if pv and pv.get("stations"):
        L.append("## Mô hình gộp so với mỗi trạm một mô hình (hồi quy logistic, khóa %s)" % main_key)
        L.append("")
        ov = pv.get("overall") or {}
        if ov:
            L.append("Toàn bộ test: Brier gộp %s, Brier riêng từng trạm %s, hiệu (gộp trừ riêng) %s %s." % (
                _f(ov.get("pooled", {}).get("brier"), 4), _f(ov.get("per_station", {}).get("brier"), 4),
                _f(ov.get("brier_pooled_minus_per_station"), 4), _ci(ov.get("brier_pooled_minus_per_station_ci"), 4)))
            L.append("")
        L.append("| Trạm | n | Brier gộp | Brier riêng | Brier skill gộp | Brier skill riêng |")
        L.append("|---|---|---|---|---|---|")
        for k, r in pv["stations"].items():
            if "pooled" not in r:
                L.append("| %s | - | - | - | - | - |" % k)
                continue
            L.append("| %s | %s | %s | %s | %s | %s |" % (
                k, r["pooled"].get("n"), _f(r["pooled"].get("brier"), 4), _f(r["per_station"].get("brier"), 4),
                _f(r["pooled"].get("brier_skill")), _f(r["per_station"].get("brier_skill"))))
        L.append("")
    lo = summary.get("loso", {})
    if lo and lo.get("results"):
        L.append("## Bỏ một trạm khi huấn luyện (khóa %s)" % main_key)
        L.append("")
        L.append("| Mô hình | Trạm giữ lại | n | AUROC | Brier | Brier skill (trạm chưa thấy) | Brier skill (trạm đã thấy) |")
        L.append("|---|---|---|---|---|---|---|")
        for kind, res in lo["results"].items():
            for k, m in res.items():
                L.append("| %s | %s | %s | %s | %s | %s %s | %s |" % (
                    KIND_LABELS.get(kind, kind), k, m.get("n", "-"), _f(m.get("auroc")), _f(m.get("brier"), 4),
                    _f(m.get("brier_skill")), _ci(m.get("brier_skill_ci")), _f(m.get("brier_skill_seen_pooled"))))
        L.append("")
    nb = summary.get("nwp_baseline", {})
    if nb:
        L.append("## Mốc dự báo số trị trước một ngày (khóa %s)" % main_key)
        L.append("")
        if nb.get("n"):
            L.append("n = %s dòng ở %s trạm, ngày đích từ %s đến %s. Ghi chú: %s." % (
                nb.get("n"), nb.get("n_stations"), nb.get("first_target_day"), nb.get("last_target_day"),
                nb.get("note", "")))
            L.append("")
            L.append("| Nguồn | AUROC | Brier |")
            L.append("|---|---|---|")
            mm = nb.get("model", {})
            L.append("| %s | %s %s | %s %s |" % (KIND_LABELS.get(nb.get("kind"), nb.get("kind")), _f(mm.get("auroc")),
                                             _ci(mm.get("auroc_ci")), _f(mm.get("brier"), 4), _ci(mm.get("brier_ci"), 4)))
            nw = nb.get("nwp", {})
            L.append("| Dự báo số trị (nwp_d1_mm làm điểm) | %s %s | không áp dụng |" % (
                _f(nw.get("auroc")), _ci(nw.get("auroc_ci"))))
            L.append("")
            L.append("Hiệu AUROC (mô hình trừ dự báo số trị): %s %s." % (
                _f(nb.get("auroc_model_minus_nwp")), _ci(nb.get("auroc_model_minus_nwp_ci"))))
        else:
            L.append(str(nb.get("note", nb.get("skipped", ""))))
        L.append("")
    lc = summary.get("live_consistency", {})
    L.append("## Nhất quán dữ liệu thời gian thực")
    L.append("")
    if lc.get("present") and isinstance(lc.get("stations"), dict):
        L.append("Chép từ live_consistency.json (tạo lúc %s). Sai lệch tuyệt đối lớn nhất của từng biến lõi." %
                 lc.get("generated"))
        L.append("")
        cols = ["t_mean", "rh", "p", "cloud", "w_mean", "w_max", "rain_mm"]
        L.append("| Trạm | Số ngày so | Từ | Đến | " + " | ".join(cols) + " |")
        L.append("|---|---|---|---|" + "---|" * len(cols))
        for k, r in lc["stations"].items():
            if not isinstance(r, dict):
                continue
            vals = [_f((r.get(c) or {}).get("max_abs_diff"), 4) if isinstance(r.get(c), dict) else "-" for c in cols]
            L.append("| %s | %s | %s | %s | %s |" % (k, r.get("days_compared", "-"), r.get("first", "-"),
                                                    r.get("last", "-"), " | ".join(vals)))
    else:
        L.append(str(lc.get("note", "không có số liệu")))
    L.append("")
    L.append("## Lựa chọn trên valid (chosen.json)")
    L.append("")
    L.append("| Khóa | Mô hình | Siêu tham số | Hiệu chỉnh |")
    L.append("|---|---|---|---|")
    for k, c in chosen.items():
        L.append("| %s | %s | %s | %s |" % (_md(k), KIND_LABELS.get(c["kind"], c["kind"]), _params_text(c["params"]),
                                          c["calibrator"]))
    L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------------------------------------------
# Điểm vào
# --------------------------------------------------------------------------------------------------------------

def make_headline(summary: Dict[str, object], chosen: Dict[str, object]) -> Dict[str, object]:
    """Bản tóm tắt gọn của summary.json cho trang web (headline.json): số ở horizon 1 và ngưỡng 1 mm trên test,
    mô hình chọn cho từng khóa, kỹ năng theo horizon, mốc dự báo số trị, bỏ một trạm. Mọi số lấy từ summary."""
    def pick(m, *names):
        return {n: m.get(n) for n in names if isinstance(m, dict) and m.get(n) is not None}
    main_key = key_of(MAIN_HORIZON, MAIN_THRESHOLD)
    res = (summary.get("results") or {}).get(main_key) or {}
    test = res.get("test") or {}
    out: Dict[str, object] = {
        "nguon": "results/summary.json do raincast/evaluate.py sinh; đo trên các ngày từ %s, số đo mưa tại trạm làm nhãn" % TEST_START,
        "khoa_chinh": main_key, "test_rows": res.get("n_test"), "ty_le_mua_test": (res.get("reference") or {}).get("base_rate"),
        "khi_hau": pick(res.get("reference") or {}, "auroc", "brier", "ece"),
        "mo_hinh": {k: pick(v, "auroc", "brier", "brier_skill", "ece") for k, v in test.items()},
        "mo_hinh_chon": {k: v.get("kind") for k, v in chosen.items() if isinstance(v, dict)},
    }
    bh = (summary.get("by_horizon") or {}).get("%.1f" % MAIN_THRESHOLD) or []
    out["theo_horizon"] = [dict(pick(r, "horizon", "kind", "auroc", "brier_skill"), brier_skill_ci=r.get("brier_skill_ci"))
                           for r in bh if isinstance(r, dict)]
    nb = summary.get("nwp_baseline") or {}
    if isinstance(nb, dict) and nb.get("n"):
        out["so_voi_du_bao_so_tri"] = {
            "so_dong": nb.get("n"), "tu_ngay": nb.get("first_target_day"), "den_ngay": nb.get("last_target_day"),
            "auroc_mo_hinh": (nb.get("model") or {}).get("auroc"), "auroc_du_bao_so_tri": (nb.get("nwp") or {}).get("auroc"),
            "hieu_auroc": nb.get("auroc_model_minus_nwp"), "hieu_auroc_ci": nb.get("auroc_model_minus_nwp_ci"),
            "luu_y": "cửa sổ ngắn, dự báo số trị không được học hay hiệu chỉnh; khoảng tin cậy chứa 0 nghĩa là chưa kết luận hơn kém"}
    pvs = ((summary.get("pooled_vs_station") or {}).get("overall") or {})
    if pvs:
        out["gop_hay_tung_tram"] = {"gop": pick(pvs.get("pooled") or {}, "auroc", "brier", "brier_skill"),
                                    "tung_tram": pick(pvs.get("per_station") or {}, "auroc", "brier", "brier_skill"),
                                    "hieu_brier_gop_tru_tung_tram": pvs.get("brier_pooled_minus_per_station"),
                                    "hieu_ci": pvs.get("brier_pooled_minus_per_station_ci")}
    lo = (summary.get("loso") or {}).get("results") or {}
    loso_out = {}
    for kind, per in lo.items():
        skills = [v.get("brier_skill") for v in per.values() if isinstance(v, dict) and v.get("brier_skill") is not None]
        if skills:
            loso_out[kind] = {"so_tram": len(skills), "brier_skill_trung_binh": round(sum(skills) / len(skills), 4),
                              "so_tram_hon_khi_hau": sum(1 for x in skills if x > 0),
                              "thap_nhat": round(min(skills), 4), "cao_nhat": round(max(skills), 4)}
    if loso_out:
        out["bo_mot_tram"] = loso_out
    return out


def run(config: Dict[str, object]) -> Dict[str, object]:
    """Chạy toàn bộ giao thức, ghi tệp vào out_dir, trả summary (dict đã ghi vào summary.json)."""
    t0 = time.perf_counter()
    cfg = _normalize_config(config)
    data_dir, out_dir = cfg["data_dir"], cfg["out_dir"]
    quick, seed, n_boot, kinds = cfg["quick"], cfg["seed"], cfg["n_boot"], cfg["kinds"]
    all_stations = load_stations(data_dir)
    if cfg["stations"]:
        known = {s.key: s for s in all_stations}
        missing = [k for k in cfg["stations"] if k not in known]
        if missing:
            raise ValueError("không có trạm: %s" % ", ".join(missing))
        stations = [known[k] for k in cfg["stations"]]
    else:
        stations = list(all_stations)
    notes = []
    if quick and len(stations) > QUICK_MAX_STATIONS:
        stations = stations[:QUICK_MAX_STATIONS]
        notes.append("chế độ nhanh: chỉ dùng %d trạm đầu" % QUICK_MAX_STATIONS)
    station_keys = [s.key for s in stations]
    out_dir.mkdir(parents=True, exist_ok=True)

    results, chosen, states = {}, {}, {}
    main_key = key_of(MAIN_HORIZON, MAIN_THRESHOLD)
    for h in cfg["horizons"]:
        for thr in cfg["thresholds"]:
            key = key_of(h, thr)
            ds = pooled_dataset(stations, SOURCE, h, thr, data_dir)
            block, state = _evaluate_key(ds, kinds, quick, seed, n_boot)
            results[key] = block
            sel = state["sels"][state["chosen"]]
            chosen[key] = {"kind": sel.kind, "params": sel.params, "calibrator": sel.calibrator_name}
            if key == main_key or thr == MAIN_THRESHOLD:
                states[key] = state

    daily_cache: Dict[str, pd.DataFrame] = {}
    summary: Dict[str, object] = {"results": results}
    main_state = states.get(main_key)
    skip_main = "không chạy horizon %d với ngưỡng %.1f mm" % (MAIN_HORIZON, MAIN_THRESHOLD)
    if main_state is not None and "lr" in kinds:
        summary["pooled_vs_station"] = _pooled_vs_station(main_state, quick, seed, n_boot)
    else:
        summary["pooled_vs_station"] = {"skipped": skip_main if main_state is None else "không có lr trong danh sách mô hình"}
    loso_kinds = [k for k in LOSO_KINDS if k in kinds]
    if main_state is not None and loso_kinds:
        summary["loso"] = _loso(main_state, loso_kinds, quick, seed, n_boot)
    else:
        summary["loso"] = {"skipped": skip_main if main_state is None else "không có lr hay gbm trong danh sách mô hình"}
    summary["live_consistency"] = _read_live_consistency(data_dir)
    if main_state is not None:
        summary["nwp_baseline"] = _nwp_baseline(main_state, daily_cache, data_dir, n_boot, seed)
    else:
        summary["nwp_baseline"] = {"skipped": skip_main}

    by_h: Dict[str, List[Dict[str, object]]] = {}
    for thr in cfg["thresholds"]:
        rows = []
        for h in cfg["horizons"]:
            b = results[key_of(h, thr)]
            m = b["test"][b["chosen"]]
            rows.append({"horizon": h, "kind": b["chosen"], "n": m.get("n"), "auroc": m.get("auroc"),
                         "auroc_ci": m.get("auroc_ci"), "brier": m.get("brier"), "brier_ci": m.get("brier_ci"),
                         "brier_skill": m.get("brier_skill"), "brier_skill_ci": m.get("brier_skill_ci")})
        by_h["%.1f" % thr] = rows
    summary["by_horizon"] = by_h

    reliability: Dict[str, object] = {}
    for key, state in states.items():
        h, thr = key.split("|")
        if float(thr) != MAIN_THRESHOLD:
            continue
        ds = state["ds"]
        te = ds.masks["test"]
        y_te, st_te, p_te = np.asarray(ds.y, dtype=int)[te], np.asarray(ds.station)[te], state["p_test"][state["chosen"]]
        reliability["all|%s" % h] = reliability_bins(y_te, p_te)
        for k in station_keys:
            rows = st_te == k
            if rows.any():
                reliability["%s|%s" % (k, h)] = reliability_bins(y_te[rows], p_te[rows])

    backtest_written = []
    if main_state is not None:
        for k, rows in _backtest_rows(main_state, daily_cache, data_dir).items():
            _write_json(out_dir / ("backtest_%s.json" % k), rows)
            backtest_written.append(k)

    summary["meta"] = {
        "generated_by": "raincast/evaluate.py",
        "feature_source": SOURCE,
        "stations": station_keys,
        "horizons": cfg["horizons"], "thresholds": cfg["thresholds"], "kinds": kinds,
        "quick": quick, "seed": seed, "n_boot": n_boot, "block_days": BLOCK_DAYS,
        "split": {"train_end": TRAIN_END, "valid": [VALID_START, VALID_END], "test_start": TEST_START},
        "reference": "khí hậu theo ngày trong năm của từng trạm, học trên train của trạm đó",
        "selection": "siêu tham số, bộ hiệu chỉnh và loại mô hình chọn theo Brier trên valid (2021); "
                     "bộ hiệu chỉnh chấm học chéo theo khối 14 ngày trong valid",
        "backtest": {"stations": backtest_written, "horizon": MAIN_HORIZON, "threshold": MAIN_THRESHOLD,
                     "note": "date là ngày đích; ở các ngày valid, bộ hiệu chỉnh đã học trên chính các ngày đó"},
        "reliability": "mô hình chọn, ngưỡng 1.0 mm, trên test",
        "notes": notes,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    _write_json(out_dir / "chosen.json", chosen)
    _write_json(out_dir / "reliability.json", reliability)
    summary = _jsonable(summary)
    _write_json(out_dir / "summary.json", summary)
    (out_dir / "tables.md").write_text(make_tables(summary, _jsonable(chosen)), encoding="utf-8")
    _write_json(out_dir / "headline.json", _jsonable(make_headline(summary, _jsonable(chosen))))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Chạy giao thức đánh giá dự báo mưa và ghi results/.")
    ap.add_argument("--data", default=str(default_data_dir()), help="thư mục dữ liệu (stations.json, daily_*.csv.gz)")
    ap.add_argument("--out", default=str(default_results_dir()), help="thư mục ghi kết quả")
    ap.add_argument("--stations", default=None, help="danh sách khóa trạm, cách nhau bởi dấu phẩy")
    ap.add_argument("--quick", action="store_true", help="tối đa 3 trạm, 100 lần bootstrap, lưới nhỏ")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizons", default=None, help="ví dụ 1,2,3")
    ap.add_argument("--thresholds", default=None, help="ví dụ 1,10,25")
    ap.add_argument("--kinds", default=None, help="ví dụ lr,gbm")
    ap.add_argument("--n-boot", type=int, default=None, dest="n_boot")
    args = ap.parse_args(argv)

    def _split(s, conv):
        return [conv(x) for x in s.split(",") if x.strip()] if s else None

    config = {"data_dir": args.data, "out_dir": args.out, "stations": _split(args.stations, str.strip),
              "horizons": _split(args.horizons, int), "thresholds": _split(args.thresholds, float),
              "kinds": _split(args.kinds, str.strip), "quick": args.quick, "seed": args.seed, "n_boot": args.n_boot}
    try:
        summary = run(config)
    except (ValueError, FileNotFoundError) as exc:
        print("Lỗi: %s" % exc, file=sys.stderr)
        return 2
    print("Đã ghi kết quả vào %s (%.1f giây)" % (args.out, summary["meta"]["runtime_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
