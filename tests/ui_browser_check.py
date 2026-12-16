#!/usr/bin/env python3
"""Kiểm tra trang web dự báo mưa (bản 2) trong Chrome thật, chế độ không giao diện, không thuộc bộ pytest.

Cần: một máy chủ đang chạy (python -m raincast.server --bundle models/bundle.joblib) và Chrome hoặc Chromium trên
máy. Client DevTools nằm ở tests/devtools.py, chỉ dùng thư viện chuẩn. Cách chạy:

    python3 -I tests/ui_browser_check.py http://127.0.0.1:8000 [thư_mục_ảnh]

In một dòng PASS hoặc FAIL cho mỗi kiểm tra, lưu ảnh chụp từng bước, thoát với mã 1 nếu có kiểm tra hỏng.
Kiểm tra bằng sự kiện chuột thật cho các thao tác chính; không kiểm tra độ đúng của xác suất (việc của evaluate).
Điểm chính của bản 2: khung chính (bản đồ, thử đổi số liệu, ba ngày, vì sao) nằm gọn trong một màn hình, không cuộn.
"""
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

BASE = sys.argv[1].rstrip("/")
UIC = str(Path(__file__).resolve().parent / "devtools.py")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp(prefix="raincast-ui-shots-"))
spec = importlib.util.spec_from_file_location("uic", UIC)
uic = importlib.util.module_from_spec(spec)
sys.argv = [sys.argv[0]]
spec.loader.exec_module(uic)

profile = tempfile.mkdtemp(prefix="raincast-ui-")
proc, ws = uic.launch(uic.find_chrome(), profile)
results = []
VERDICTS = ("Nhiều khả năng mưa", "Ít khả năng mưa", "Chưa rõ")
FOOT = "Dữ liệu thời tiết: Open-Meteo.com (CC BY 4.0). Số đo mưa: NOAA GHCN-Daily."


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  (%s)" % detail) if detail else ""), flush=True)


def exceptions(page):
    page.c.pump(0.6)
    return [e["params"]["exceptionDetails"].get("text", "") + " " + str(e["params"]["exceptionDetails"].get("exception", {}).get("description", ""))[:140]
            for e in page.c.events if e.get("method") == "Runtime.exceptionThrown"]


def viewport(page, w, h, mobile=False):
    page.c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=mobile)
    page.c.pump(0.9)


def fits(page):
    """Khung chính (cả hai cột) có nằm gọn trong màn hình không: trả về (đáy của khung, chiều cao cửa sổ)."""
    return page.js("""(() => {
      const main = document.getElementById('main').getBoundingClientRect();
      const left = document.querySelector('.left').getBoundingClientRect();
      const right = document.querySelector('.right').getBoundingClientRect();
      return [Math.max(main.bottom, left.bottom, right.bottom), window.innerHeight, Math.round(window.scrollY)];
    })()""")


try:
    cdp = uic.CDP(ws)
    page = uic.Page(cdp, OUT)
    viewport(page, 1920, 1080)
    page.c.events.clear()
    page.c.call("Page.navigate", url=BASE + "/#tram=ha-noi")
    ok = page.wait("document.querySelectorAll('#outlook-cards .day').length === 3 && document.querySelectorAll('#why-chart .div-row').length > 0", 40)
    check("trang tải xong: ba thẻ ngày và biểu đồ vì sao", ok)
    page.c.pump(1.5)
    page.shot("1920_tai_xong")

    # --- không cuộn: khung chính vừa một màn hình ---
    bottom, inner, sy = fits(page)
    check("1920x1080: khung chính nằm gọn trong màn hình, không cần cuộn", bottom <= inner + 2 and sy == 0, "đáy %.0f, cao %d" % (bottom, inner))
    viewport(page, 1366, 768)
    bottom, inner, sy = fits(page)
    check("1366x768: khung chính nằm gọn trong màn hình, không cần cuộn", bottom <= inner + 2, "đáy %.0f, cao %d" % (bottom, inner))
    page.shot("1366_tai_xong")
    viewport(page, 1920, 1080)

    # --- đầu trang: trạng thái và làm mới luôn ở chỗ chính ---
    chip = page.text("#source-chip")
    check("chip trạng thái ngắn, không câu giải thích", 0 < len(chip) <= 24, chip.replace("\n", " "))
    in_header = page.js("(() => { const h = document.querySelector('header.top'); return h.contains(document.getElementById('refresh-btn')) && h.contains(document.getElementById('source-chip')); })()")
    check("nút Làm mới và chip trạng thái nằm ở đầu trang", in_header)
    check("không còn dòng giải thích dưới tiêu đề", "Chạy cục bộ" not in page.text("body") and "Chọn trạm đo" not in page.text("body"))
    # bản đồ nằm cạnh phần còn lại, thấy cùng lúc
    rects = page.js("""(() => {
      const r = id => document.getElementById(id).getBoundingClientRect();
      return {map: [r('map').left, r('map').right, r('map').top, r('map').bottom], sl: [r('whatif-rh').top, r('whatif-rh').bottom],
              cards: [r('outlook-cards').left, r('outlook-cards').top], why: [r('why-chart').top, r('why-chart').bottom], H: window.innerHeight};
    })()""")
    check("bản đồ và các thanh thử đổi cùng nằm trong màn hình", rects["map"][3] <= rects["H"] and rects["sl"][1] <= rects["H"], json.dumps(rects))
    check("bản đồ ở bên trái, ba ngày ở bên phải", rects["map"][1] <= rects["cards"][0], "bản đồ đến x=%.0f, thẻ từ x=%.0f" % (rects["map"][1], rects["cards"][0]))

    n_opt = page.js("document.querySelectorAll('#station-select option').length")
    check("hộp chọn trạm có 14 trạm, tên ngắn", n_opt == 14 and "(" not in page.js("document.querySelector('#station-select option').textContent"), "%s lựa chọn" % n_opt)
    check("bản đồ có 14 chấm và đường biên", page.js("document.querySelectorAll('#map-dots .dot').length") == 14 and page.js("document.querySelectorAll('#map-land path').length") >= 1)
    legend = page.text("#map-legend")
    check("chú giải bản đồ ngắn, không câu giải thích", "Xác suất mưa" in legend and "nạp dần" not in page.text("body"), legend.replace("\n", " | ")[:80])

    cards = page.js("[...document.querySelectorAll('#outlook-cards .day')].map(c => ({big: c.querySelector('.big').innerText, badge: c.querySelector('.badge') ? c.querySelector('.badge').innerText : '', umb: c.querySelector('[data-umb]').innerText, role: c.getAttribute('role')}))")
    check("mỗi thẻ có phần trăm lớn, kết luận ba trạng thái và gợi ý ô",
          all(c["big"].strip().endswith("%") and c["badge"] in VERDICTS and c["umb"] in ("Mang ô", "Không cần ô") and c["role"] == "button" for c in cards), json.dumps(cards, ensure_ascii=False))
    rows = page.js("document.querySelectorAll('#why-chart .div-row').length")
    check("biểu đồ vì sao có từ 3 đến 6 dòng, không dòng mức nền", 3 <= rows <= 6 and "Mức nền" not in page.text("#why-chart"), "%s dòng" % rows)
    check("tiêu đề vì sao nêu ngày và phần trăm", page.text("#why-head").startswith("Vì sao") and page.text("#why-head").endswith("?"), page.text("#why-head"))
    check("chân trang có dòng ghi nguồn đúng nguyên văn", FOOT in page.text("footer"))

    # --- đổi trạm bằng hộp chọn, rồi bằng bản đồ ---
    page.js("(() => { const s = document.getElementById('station-select'); s.value = 'da-nang'; s.dispatchEvent(new Event('change')); })()")
    ok = page.wait("document.getElementById('station-meta').innerText.indexOf('Đà Nẵng') >= 0 && document.querySelectorAll('#outlook-cards .day').length === 3", 30)
    check("đổi sang Đà Nẵng cập nhật thẻ dự báo", ok, page.text("#station-meta").replace("\n", " | ")[:80])
    page.click("#map-dots .dot[data-key='ha-noi'] .hit")
    ok = page.wait("document.getElementById('station-meta').innerText.indexOf('Hà Nội') >= 0", 30)
    check("nhấp chấm Hà Nội trên bản đồ chọn trạm đó", ok)
    colored = page.js("[...document.querySelectorAll('#map-dots .dot')].filter(d => !d.classList.contains('pending')).length")
    check("các chấm đã tải xong được tô màu theo xác suất", colored >= 1, "%s chấm đã có dự báo" % colored)
    page.shot("1920_da_nang_roi_ha_noi")

    # --- chọn ngày bằng cách nhấp thẻ ---
    head1 = page.text("#why-head")
    page.click("#outlook-cards .day[data-h='3']")
    page.c.pump(0.5)
    head3 = page.text("#why-head")
    check("nhấp thẻ ngày thứ 3 chọn thẻ đó và đổi tiêu đề vì sao",
          page.js("document.querySelector('#outlook-cards .day[data-h=\"3\"]').getAttribute('aria-pressed')") == "true" and head3 != head1, "%s -> %s" % (head1, head3))
    page.click("#outlook-cards .day[data-h='1']")
    page.c.pump(0.4)

    # --- thử đổi số liệu ---
    page.js("(() => { const r = document.getElementById('whatif-rh'); r.value = 98; r.dispatchEvent(new Event('input')); const c = document.getElementById('whatif-cloud'); c.value = 98; c.dispatchEvent(new Event('input')); })()")
    ok = page.wait("document.getElementById('whatif-result').innerText.indexOf('Sau khi đổi') >= 0 && document.getElementById('whatif-result').innerText.indexOf('...') < 0", 20)
    txt = page.text("#whatif-result")
    check("kéo độ ẩm và mây lên 98 thì hiện 'Sau khi đổi' và mức tăng", ok and "Tăng" in txt, txt.replace("\n", " | ")[:140])
    page.shot("1920_thu_doi")
    page.click("#whatif-reset")
    page.c.pump(0.6)
    after = page.text("#whatif-result")
    check("nút Đặt lại bỏ kết quả 'Sau khi đổi'", "Sau khi đổi" not in after and "Ban đầu" in after, after.replace("\n", " | ")[:100])

    # --- ngại ướt: ngưỡng và gợi ý trên thẻ ---
    page.js("(() => { const k = document.getElementById('umbrella-k'); k.value = 8; k.dispatchEvent(new Event('input')); })()")
    page.c.pump(0.4)
    out = page.text("#umbrella-k-out")
    check("kéo Ngại ướt đổi ngưỡng 'Mang ô từ ...%' và gợi ý trên thẻ", out.startswith("Mang ô từ") and out.endswith("%") and page.js("document.querySelectorAll('[data-umb]').length") == 3, out)

    # --- lịch sử: đổi chế độ xem, bản đồ vẫn ở đó ---
    page.click("#tab-history")
    ok = page.wait("document.querySelectorAll('#history-chart svg').length > 0 && document.getElementById('history-summary').innerText.length > 5", 25)
    check("tab Lịch sử vẽ biểu đồ và ba con số tóm tắt", ok, page.text("#history-summary").replace("\n", " | ")[:100])
    check("đổi sang Lịch sử không làm mất bản đồ", page.js("document.getElementById('map').getBoundingClientRect().height > 200 && !document.getElementById('view-history').hidden && document.getElementById('view-forecast').hidden"))
    # Dữ liệu lịch sử dự báo chỉ có từ năm kiểm định 2021: một khoảng trong 2021 phải mang nhãn "đã dùng khi huấn luyện".
    page.js("(() => { const a = document.getElementById('history-start'); a.value = '2021-05-01'; a.dispatchEvent(new Event('change')); const b = document.getElementById('history-end'); b.value = '2021-06-15'; b.dispatchEvent(new Event('change')); })()")
    page.click("#history-load")
    ok = page.wait("document.getElementById('history-summary').innerText.indexOf('huấn luyện') >= 0", 20)
    check("khoảng ngày năm 2021 hiện nhãn ngắn 'đã dùng khi huấn luyện'", ok, page.text("#history-summary").replace("\n", " | ")[:120])
    page.shot("1920_lich_su")
    page.js("(() => { const d = document.getElementById('replay-date'); d.value = '2023-10-14'; d.dispatchEvent(new Event('change')); })()")
    page.click("#replay-btn")
    ok = page.wait("document.querySelectorAll('#replay-result .day').length === 3", 20)
    flag = page.js("document.getElementById('replay-flag').hidden")
    check("phát lại ngày 2023 hiện ba thẻ cạnh số đo, không có nhãn huấn luyện", ok and flag is True, page.text("#replay-result").replace("\n", " | ")[:140])
    page.js("(() => { const d = document.getElementById('replay-date'); d.value = '2019-07-14'; d.dispatchEvent(new Event('change')); })()")
    page.click("#replay-btn")
    ok = page.wait("document.querySelectorAll('#replay-result .day').length === 3 && document.getElementById('replay-flag').hidden === false", 20)
    check("phát lại ngày 2019 hiện nhãn 'đã dùng khi huấn luyện'", ok)
    page.shot("1920_phat_lai")
    page.click("#tab-forecast")
    page.c.pump(0.4)

    # --- phụ lục: ở dưới màn hình đầu, cuộn tới thì có ---
    below = page.js("document.getElementById('phu-luc').getBoundingClientRect().top > window.innerHeight - 5")
    check("phụ lục nằm dưới màn hình đầu", below)
    page.js("document.getElementById('phu-luc').scrollIntoView()")
    ok = page.wait("document.querySelectorAll('#rel-chart svg').length > 0 && document.getElementById('model-body').innerText.length > 100", 25)
    check("phụ lục có biểu đồ độ tin cậy và phần về mô hình", ok, "%s ký tự" % page.js("document.getElementById('model-body').innerText.length"))
    check("phụ lục có ghi chú, thông tin trạm và máy chủ", page.js("document.querySelectorAll('#outlook-warnings li').length") >= 1 and page.js("document.querySelectorAll('#station-meta dt').length") >= 2 and page.js("document.querySelectorAll('#health-line dt').length") >= 2)
    page.shot("1920_phu_luc")
    page.js("window.scrollTo(0, 0)")
    # Màn hình thấp hơn nội dung bên phải (Lịch sử): cột trái ghim, bản đồ vẫn thấy khi cuộn.
    viewport(page, 1366, 768)
    page.click("#tab-history")
    page.c.pump(0.6)
    page.js("window.scrollTo(0, 220)")
    page.c.pump(0.4)
    top_map = page.js("document.getElementById('map').getBoundingClientRect().top")
    check("1366x768, tab Lịch sử: cuộn xuống 220 px thì bản đồ vẫn ghim trong màn hình", 0 <= top_map < 100, "đỉnh bản đồ y=%.0f" % top_map)
    page.shot("1366_lich_su_cuon")
    page.js("window.scrollTo(0, 0)")
    page.click("#tab-forecast")
    viewport(page, 1920, 1080)

    # --- máy chủ không có / lỗi mạng: chip báo mất kết nối, nút thành Thử lại ---
    page.js("(() => { window.__realFetch = window.fetch; window.fetch = () => Promise.reject(new TypeError('x')); })()")
    page.click("#refresh-btn")
    ok = page.wait("document.getElementById('source-chip').innerText.indexOf('Mất kết nối') >= 0 && document.getElementById('refresh-btn').innerText === 'Thử lại'", 15)
    check("khi gọi API hỏng: chip 'Mất kết nối' và nút 'Thử lại'", ok, page.text("#source-chip") + " / " + page.text("#refresh-btn"))
    page.shot("1920_mat_ket_noi")
    page.js("window.fetch = window.__realFetch")
    page.click("#refresh-btn")
    ok = page.wait("document.getElementById('source-chip').innerText.indexOf('Mất kết nối') < 0 && document.querySelectorAll('#outlook-cards .day').length === 3", 25)
    check("bấm 'Thử lại' khôi phục dự báo và chip", ok, page.text("#source-chip"))

    # --- không gọi ra ngoài ---
    external = page.js("performance.getEntriesByType('resource').map(e => e.name).filter(n => n.indexOf(location.origin) !== 0)")
    check("trang không tải gì từ nguồn ngoài", not external, str(external[:3]))

    # --- điện thoại ---
    viewport(page, 390, 844, mobile=True)
    page.js("window.scrollTo(0, 0)")
    over = page.js("document.documentElement.scrollWidth - document.documentElement.clientWidth")
    check("ở khổ 390 px không cuộn ngang", over <= 1, "dư %s px" % over)
    mp = page.js("(() => { const r = document.getElementById('map').getBoundingClientRect(); return [r.width, r.height, r.top]; })()")
    check("ở điện thoại bản đồ nằm đầu trang và đủ lớn", mp[0] > 150 and mp[1] > 250 and mp[2] < 200, json.dumps(mp))
    btn = page.js("(() => { const r = document.getElementById('refresh-btn').getBoundingClientRect(); return [r.left, r.right, window.innerWidth]; })()")
    check("ở điện thoại nút Làm mới nằm trọn trong màn hình", btn[1] <= btn[2] + 1, json.dumps(btn))
    page.shot("390_dien_thoai")
    viewport(page, 1920, 1080)

    errs = exceptions(page)
    check("không có lỗi script", not errs, "; ".join(errs[:2]))
finally:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:  # noqa: BLE001
        proc.kill()
    shutil.rmtree(profile, ignore_errors=True)
failed = len(results) - sum(results)
print("\n%d trên %d kiểm tra đạt. Ảnh chụp ở %s" % (sum(results), len(results), OUT))
sys.exit(1 if failed else 0)
