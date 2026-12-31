#!/usr/bin/env python3
"""Đọc cờ của từng số đo mưa trong GHCN-Daily (cờ đo, cờ chất lượng, cờ nguồn) cho 14 trạm, đối chiếu với nhãn.

Cùng nguồn và cùng dịch vụ với nhãn (NCEI daily-summaries), thêm includeAttributes=true. Phản hồi thô lưu ở
data/raw_ghcn_co/ nên chạy lại không tải lại.

Cách chạy, trong thư mục gốc của repo:
    python thi_nghiem/co_chat_luong.py
Ghi results/thi_nghiem/co_chat_luong.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fetch_data import END, ERA5_START, STATIONS, Fetcher  # noqa: E402
from raincast.data import load_daily  # noqa: E402

# Bảng nguồn theo tài liệu readme của GHCN-Daily (chỉ các mã gặp ở đây).
SOURCE_NAME = {"S": "Global Summary of the Day (từ bản tin synop trao đổi qua GTS)", "Q": "Bản tin CLIMAT",
               "I": "Bản tin quốc tế (Climate Data Unit)", "0": "Bản ghi NCDC", "K": "Dữ liệu số hóa",
               "a": "Bản tin quốc gia"}


def main():
    fetch = Fetcher(ROOT / "data" / "raw_ghcn_co", pause=1.0)
    out = {"per_station": [], "source_names": SOURCE_NAME}
    tot_src, tot_q, tot_m, tot_n, tot_match = Counter(), Counter(), Counter(), 0, 0
    for key, name, gid, *_ in STATIONS:
        url = ("https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries&stations=%s&startDate=%s"
               "&endDate=%s&dataTypes=PRCP&format=json&units=metric&includeAttributes=true" % (gid, ERA5_START, END))
        rows = [r for r in json.loads(fetch.get(url)) if "PRCP" in r]
        g = pd.DataFrame(rows)
        g["DATE"] = pd.to_datetime(g["DATE"])
        att = g["PRCP_ATTRIBUTES"].fillna(",,,").str.split(",", expand=True).reindex(columns=range(4))
        m, q, s = att[0].fillna(""), att[1].fillna(""), att[2].fillna("")
        val = pd.to_numeric(g["PRCP"], errors="coerce")
        lab = load_daily(key, ROOT / "data")["gauge_mm"]
        same = val.values == lab.reindex(g["DATE"]).values
        src, qf, mf = Counter(s), Counter(q[q != ""]), Counter(m[m != ""])
        out["per_station"].append({"station": key, "name": name, "n": int(len(g)), "source": dict(src),
                                   "quality_flagged": int((q != "").sum()), "quality_flags": dict(qf),
                                   "measurement_flags": dict(mf), "match_label": int(same.sum())})
        tot_src.update(src)
        tot_q.update(qf)
        tot_m.update(mf)
        tot_n += len(g)
        tot_match += int(same.sum())
        print("%s: %d số đo, nguồn %s, cờ chất lượng %d" % (key, len(g), dict(src), int((q != "").sum())), flush=True)
    out["total"] = {"n": tot_n, "source": dict(tot_src), "quality_flags": dict(tot_q),
                    "measurement_flags": dict(tot_m), "match_label": tot_match}
    dest = ROOT / "results" / "thi_nghiem"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "co_chat_luong.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["total"], ensure_ascii=False))


if __name__ == "__main__":
    main()
