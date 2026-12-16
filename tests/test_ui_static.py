"""Kiểm thử tĩnh cho trang demo raincast/static/index.html và các phản hồi API mẫu trong tests/fixtures/.

Trang được đọc như văn bản (không cần trình duyệt): không có địa chỉ ngoài, không dùng innerHTML, mọi id mà script
đọc đều có trong markup, chỉ gọi các đường dẫn /api có trong hợp đồng. Các fixture được đối chiếu với giao diện HTTP
mô tả trong raincast/contract.py.
"""
import json
import math
import re
import shutil
import subprocess
from datetime import date, timedelta
from pathlib import Path

import pytest

from raincast import contract
from raincast.contract import (CORE_FEATURES, FEATURE_LABELS, FEATURES, GEO_FEATURES, HORIZONS, MODEL_KINDS,
                               THRESHOLDS_MM, VERDICT_HIGH, VERDICT_LOW, key_of)

DU_AN = Path(__file__).resolve().parents[1]
INDEX = DU_AN / "raincast" / "static" / "index.html"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
ATTRIBUTION = "Dữ liệu thời tiết: Open-Meteo.com (CC BY 4.0). Số đo mưa: NOAA GHCN-Daily."
VERDICTS = {"nhieu_kha_nang": "Nhiều khả năng mưa", "it_kha_nang": "Ít khả năng mưa", "chua_ro": "Chưa rõ"}
SOURCES = {"live", "cache", "sample", "history"}
STATION_KEYS = {"key", "name", "region", "lat", "lon", "noaa_name", "gauge_first", "gauge_last"}
PREDICT_KEYS = {"station", "station_name", "base_day", "source", "fetched_at", "features", "outlook", "observed",
                "in_sample", "warnings", "latency_ms"}
OUTLOOK_KEYS = {"horizon", "date", "p_rain", "p_moderate", "p_heavy", "climatology", "verdict", "nwp_mm", "explain"}
EXPLAIN_KEYS = {"feature", "label", "value", "contribution"}
MODEL_KEYS = {"feature_source", "train_period", "horizons", "thresholds_mm", "models", "measured", "attribution",
              "limits"}
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---------------------------------------------------------------- tiện ích

def _html():
    return INDEX.read_text(encoding="utf-8")


def _script(html):
    blocks = re.findall(r"<script\b[^>]*>(.*?)</script>", html, flags=re.S)
    assert len(blocks) == 1, "trang phải có đúng một khối script nội tuyến"
    return blocks[0]


def _markup(html):
    """Phần HTML đã bỏ script và style."""
    s = re.sub(r"<script\b.*?</script>", "", html, flags=re.S)
    return re.sub(r"<style\b.*?</style>", "", s, flags=re.S)


def _load(name):
    def bad_constant(x):
        raise ValueError("fixture %s có hằng số không hợp lệ trong JSON: %s" % (name, x))
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"), parse_constant=bad_constant)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_prob(v):
    return _is_num(v) and 0.0 <= v <= 1.0


def _is_day(s):
    if not isinstance(s, str) or not DATE_RE.match(s):
        return False
    date.fromisoformat(s)
    return True


def _contract_endpoints():
    doc = contract.__doc__ or ""
    found = set(re.findall(r"^(GET|POST)\s+(/api/[a-z_]+)", doc, flags=re.M))
    assert found, "không đọc được danh sách đường dẫn API từ docstring của contract.py"
    return found


def _check_explain(items):
    assert isinstance(items, list) and items, "explain phải là danh sách khác rỗng"
    for it in items:
        assert set(it) == EXPLAIN_KEYS, it
        assert isinstance(it["feature"], str) and isinstance(it["label"], str) and it["label"]
        assert _is_num(it["value"]) and _is_num(it["contribution"])
    assert items[-1]["feature"] == "bias", "phần tử cuối của explain phải là bias"
    feats = items[:-1]
    assert len(feats) <= 6
    allowed = set(FEATURES) | set(GEO_FEATURES)
    for it in feats:
        assert it["feature"] in allowed, it["feature"]
        assert it["label"] == FEATURE_LABELS[it["feature"]]
    mags = [abs(it["contribution"]) for it in feats]
    assert mags == sorted(mags, reverse=True), "explain phải sắp theo |contribution| giảm dần"
    assert len({it["feature"] for it in feats}) == len(feats)


def _check_three_probs(d):
    for k in ("p_rain", "p_moderate", "p_heavy"):
        assert _is_prob(d[k]), (k, d[k])
    assert d["p_rain"] >= d["p_moderate"] >= d["p_heavy"]


# ---------------------------------------------------------------- trang HTML

def test_no_external_urls():
    html = _html()
    assert "http://" not in html and "https://" not in html
    assert not re.search(r"""(?:src|href|action)\s*=\s*["']?\s*//""", html), "có địa chỉ không giao thức (//...)"
    assert not re.search(r"<script\b[^>]*\bsrc\s*=", html), "không được nạp script ngoài"
    assert "@import" not in html and "url(" not in html, "CSS không được nạp tài nguyên ngoài"
    for m in re.finditer(r"<link\b[^>]*>", html):
        assert 'href="data:' in m.group(0), "thẻ link chỉ được trỏ tới data:, gặp %s" % m.group(0)
    assert not re.search(r"\bwww\.", html)


def test_no_html_injection_apis():
    html = _html()
    for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function",
                "setAttribute('on", 'setAttribute("on', "srcdoc"):
        assert bad not in html, bad
    script = _script(html)
    assert "createElementNS" in script and "textContent" in script


def test_every_script_id_exists_in_markup():
    html = _html()
    script = _script(html)
    markup_ids = re.findall(r"""\bid\s*=\s*["']([^"']+)["']""", _markup(html))
    assert len(markup_ids) == len(set(markup_ids)), "id bị trùng trong markup"
    used = set(re.findall(r"""(?:getElementById|byId)\(\s*['"]([^'"]+)['"]\s*\)""", script))
    used |= set(re.findall(r"""querySelector(?:All)?\(\s*['"]#([A-Za-z][\w-]*)""", script))
    assert used, "không tìm thấy id nào trong script"
    missing = sorted(used - set(markup_ids))
    assert not missing, "script đọc id không có trong markup: %s" % missing
    # Chỉ hàm byId được gọi getElementById với biến; mọi lời gọi byId khác dùng chuỗi cố định.
    dyn_get = re.findall(r"getElementById\(\s*(?!['\"])", script)
    assert len(dyn_get) == 1
    dyn_byid = [m for m in re.findall(r"\bbyId\(\s*([^'\")\s][^)]*)\)", script) if m.strip() != "id"]
    assert not dyn_byid, "byId gọi với id động: %s" % dyn_byid


def test_api_paths_follow_contract():
    script = _script(_html())
    endpoints = _contract_endpoints()
    contract_paths = {p for _, p in endpoints}
    used = set(re.findall(r"""['"](/api/[a-z_]+)""", script))
    assert used, "trang không gọi API nào"
    assert used <= contract_paths, "đường dẫn không có trong hợp đồng: %s" % sorted(used - contract_paths)
    for p in ("/api/stations", "/api/predict", "/api/whatif", "/api/history", "/api/reliability", "/api/model"):
        assert p in used, p
    assert ("POST", "/api/whatif") in endpoints
    statics = set(re.findall(r"""['"](/static/[^'"?#]+)""", script))
    assert statics <= {"/static/vn_outline.json", "/static/index.html"}, statics
    # Mọi chuỗi bắt đầu bằng "/" mà script dùng như đường dẫn đều là /api/ hoặc /static/.
    for s in re.findall(r"""['"](/[a-z][^'"\s]*)['"]""", script):
        assert s.startswith("/api/") or s.startswith("/static/"), s


def test_required_texts_present():
    html = _html()
    assert ATTRIBUTION in html
    assert "<title>Dự báo mưa</title>" in html
    assert "<h1>Dự báo mưa</h1>" in html
    assert "Chạy cục bộ trên CPU" not in html, "trang demo không giải thích cơ chế"
    for code, label in VERDICTS.items():
        assert label in html, label
        assert re.search(r"\b%s\s*:\s*'%s'" % (code, re.escape(label)), html), code
    for text in ("Vì sao", "Thử đổi số liệu", "Ngại ướt", "Mang ô", "Không cần ô", "Trung bình nhiều năm", "Phụ lục",
                 "Về mô hình", "Làm mới", "Thử lại", "Dự báo", "Lịch sử", "Ước lượng thống kê, không thay thế dự báo chính thức"):
        assert text in html, text
    for gone in ("log-odds", "Làm mới dự báo của trạm này", "Chọn trạm đo", "máy chủ tính trong"):
        assert gone not in html, "chữ giải thích đã bỏ ở bản 2: " + gone
    assert '<html lang="vi">' in html
    assert 'name="viewport"' in html
    assert "prefers-color-scheme: dark" in html


def test_copy_stays_short():
    """Trang demo chỉ có nhãn ngắn: không đoạn văn cố định nào dài hơn 60 ký tự (giải thích nằm ở slide và báo cáo)."""
    markup = _markup(_html())
    for m in re.finditer(r"<p\b[^>]*>(.*?)</p>", markup, flags=re.S):
        text = re.sub(r"<[^>]+>", "", m.group(1)).strip()
        if text == ATTRIBUTION:  # dòng ghi nguồn bắt buộc theo giấy phép CC BY 4.0
            continue
        assert len(text) <= 60, "đoạn văn cố định quá dài (%d ký tự): %s" % (len(text), text[:80])


def test_two_column_stage_and_appendix_below():
    """Cột trái (bản đồ, thử đổi số liệu) và cột phải nằm trong cùng một khung chính; phụ lục nằm sau khung chính."""
    html = _html()
    m = _markup(html)
    main_open, main_close = m.index('<main id="main"'), m.index("</main>")
    assert main_open < m.index('class="left"') < m.index('class="right"') < main_close
    left, right = m.index('class="left"'), m.index('class="right"')
    for needle in ('id="map"', 'id="whatif-reset"'):
        assert left < m.index(needle) < right, needle + " phải nằm ở cột trái"
    for needle in ('id="station-select"', 'id="outlook-cards"', 'id="why-chart"', 'id="tab-history"', 'id="history-load"'):
        assert right < m.index(needle) < main_close, needle + " phải nằm ở cột phải"
    app = m.index('id="phu-luc"')
    assert app > main_close
    for needle in ('id="rel-chart"', 'id="model-body"', 'id="outlook-warnings"', 'id="station-meta"'):
        assert m.index(needle) > app, needle + " thuộc phụ lục"
    # Làm mới và trạng thái máy chủ nằm ở đầu trang, trước khung chính.
    assert m.index('id="refresh-btn"') < main_open and m.index('id="source-chip"') < main_open
    assert "position: sticky" in html, "cột trái phải ghim để bản đồ luôn thấy"


def test_error_states_and_limits_in_script():
    script = _script(_html())
    for code in (400, 404, 413, 429, 503):
        assert "err.status === %d" % code in script, code
    assert "'network'" in script and "'timeout'" in script
    assert "Thử lại" in script
    assert "navigator.onLine" in script and "'offline'" in script
    assert re.search(r"MAX_PARALLEL\s*=\s*3\b", script)
    assert re.search(r"HISTORY_MAX_DAYS\s*=\s*400\b", script)
    assert "setTimeout(runWhatif, 250)" in script
    assert "1 / (1 + k)" in script, "ngưỡng mang ô là chi phí mang ô thừa chia tổng hai chi phí"
    assert "VERDICT_HIGH" not in script, "trang không tự tính kết luận, chỉ hiển thị verdict của máy chủ"


def test_whatif_slider_ranges():
    html = _markup(_html())
    def attrs(id_):
        m = re.search(r"<input\b[^>]*\bid=\"%s\"[^>]*>" % id_, html)
        assert m, id_
        return dict(re.findall(r"(\w+)=\"([^\"]*)\"", m.group(0)))
    assert (attrs("whatif-rh")["min"], attrs("whatif-rh")["max"]) == ("0", "100")
    assert (attrs("whatif-cloud")["min"], attrs("whatif-cloud")["max"]) == ("0", "100")
    assert (attrs("whatif-rain")["min"], attrs("whatif-rain")["max"]) == ("0", "50")
    assert (attrs("umbrella-k")["min"], attrs("umbrella-k")["max"]) == ("1", "10")
    script = _script(_html())
    assert "(v - 20)" in script and "(v + 20)" in script, "khí áp phải là giá trị hiện tại cộng trừ 20 hPa"


def test_no_long_dashes_in_static_files():
    files = [INDEX, Path(__file__)] + sorted(FIXTURES.glob("*.json"))
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, f.name


def test_inline_script_syntax_with_node(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("không có node trên máy, bỏ qua kiểm tra cú pháp script")
    js = tmp_path / "trang.js"
    js.write_text(_script(_html()), encoding="utf-8")
    r = subprocess.run([node, "--check", str(js)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------- fixture theo hợp đồng

def test_fixture_stations():
    d = _load("stations_sample.json")
    assert set(d) == {"stations"}
    st = d["stations"]
    assert len(st) == 14
    keys = [s["key"] for s in st]
    assert len(set(keys)) == 14
    for s in st:
        assert set(s) == STATION_KEYS, s
        assert isinstance(s["key"], str) and re.match(r"^[a-z0-9-]+$", s["key"])
        assert isinstance(s["name"], str) and s["name"]
        assert s["region"] in ("Bắc", "Trung", "Nam")
        assert _is_num(s["lat"]) and 8 <= s["lat"] <= 24
        assert _is_num(s["lon"]) and 102 <= s["lon"] <= 110
        assert _is_day(s["gauge_first"]) and _is_day(s["gauge_last"]) and s["gauge_first"] <= s["gauge_last"]
    assert "ha-noi" in keys


def test_fixture_stations_match_real_list(real_data_dir):
    real = json.loads((real_data_dir / "stations.json").read_text(encoding="utf-8"))
    sample = _load("stations_sample.json")["stations"]
    assert [s["key"] for s in sample] == [s["key"] for s in real]
    for a, b in zip(sample, real):
        for k in STATION_KEYS:
            assert a[k] == b[k], (a["key"], k)


def test_fixture_predict():
    d = _load("predict_sample.json")
    assert set(d) == PREDICT_KEYS
    assert d["station"] == "ha-noi" and isinstance(d["station_name"], str)
    assert _is_day(d["base_day"])
    assert d["source"] == "live" and d["source"] in SOURCES
    assert d["fetched_at"] is None or isinstance(d["fetched_at"], str)
    assert set(d["features"]) == set(CORE_FEATURES)
    assert all(_is_num(v) for v in d["features"].values())
    assert d["observed"] is None
    assert isinstance(d["warnings"], list) and all(isinstance(w, str) for w in d["warnings"])
    assert _is_num(d["latency_ms"]) and d["latency_ms"] >= 0
    out = d["outlook"]
    assert [o["horizon"] for o in out] == list(HORIZONS)
    base = date.fromisoformat(d["base_day"])
    for o in out:
        assert set(o) == OUTLOOK_KEYS
        assert o["date"] == (base + timedelta(days=o["horizon"])).isoformat()
        _check_three_probs(o)
        assert _is_prob(o["climatology"])
        assert o["verdict"] in VERDICTS
        expect = ("nhieu_kha_nang" if o["p_rain"] >= VERDICT_HIGH else
                  "it_kha_nang" if o["p_rain"] <= VERDICT_LOW else "chua_ro")
        assert o["verdict"] == expect
        assert o["nwp_mm"] is None or (_is_num(o["nwp_mm"]) and o["nwp_mm"] >= 0)
        _check_explain(o["explain"])
        assert len(o["explain"]) == 7, "fixture mẫu: 6 đặc trưng cộng bias"


def test_fixture_whatif():
    d = _load("whatif_sample.json")
    assert set(d) == {"p_rain", "p_moderate", "p_heavy", "explain"}
    _check_three_probs(d)
    _check_explain(d["explain"])


def test_fixture_history():
    d = _load("history_sample.json")
    assert set(d) == {"rows", "summary"}
    rows = d["rows"]
    assert 0 < len(rows) <= 400
    assert isinstance(d["summary"], dict)
    prev = None
    for r in rows:
        assert set(r) == {"date", "gauge_mm", "p_rain", "nwp_d1_mm"}
        assert _is_day(r["date"])
        if prev:
            assert r["date"] > prev
        prev = r["date"]
        assert r["gauge_mm"] is None or (_is_num(r["gauge_mm"]) and r["gauge_mm"] >= 0)
        assert _is_prob(r["p_rain"])
        assert r["nwp_d1_mm"] is None or (_is_num(r["nwp_d1_mm"]) and r["nwp_d1_mm"] >= 0)
    assert any(r["gauge_mm"] is None for r in rows), "mẫu nên có ngày thiếu số đo để thử biểu đồ"
    assert any(r["nwp_d1_mm"] is not None for r in rows)


def test_fixture_reliability():
    d = _load("reliability_sample.json")
    assert set(d) == {"bins"}
    bins = d["bins"]
    assert bins
    for b in bins:
        assert set(b) == {"p_mean", "obs_rate", "n"}
        assert _is_prob(b["p_mean"]) and _is_prob(b["obs_rate"])
        assert isinstance(b["n"], int) and b["n"] > 0
    pm = [b["p_mean"] for b in bins]
    assert pm == sorted(pm)


def test_fixture_model():
    d = _load("model_sample.json")
    assert set(d) == MODEL_KEYS
    assert d["feature_source"] in contract.SOURCES
    assert d["train_period"] == contract.Bundle.__dataclass_fields__["train_period"].default
    assert d["horizons"] == list(HORIZONS)
    assert d["thresholds_mm"] == list(THRESHOLDS_MM)
    expected_keys = {key_of(h, t) for h in HORIZONS for t in THRESHOLDS_MM}
    assert set(d["models"]) == expected_keys
    assert all(v in MODEL_KINDS for v in d["models"].values())
    assert isinstance(d["measured"], dict)
    assert isinstance(d["attribution"], list) and all(isinstance(a, str) for a in d["attribution"])
    assert " ".join(d["attribution"]) == ATTRIBUTION
    assert isinstance(d["limits"], list) and d["limits"] and all(isinstance(t, str) and t for t in d["limits"])
