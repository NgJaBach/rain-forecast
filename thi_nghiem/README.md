# Follow-up experiments

Four questions raised at the course defences, answered without changing the model the web page serves:

1. **How far can the labels be trusted?** The GHCN-Daily flags of every gauge value, and agreement between the gauge and the gridded rain of the same day.
2. **Does spatial information help?** The 23 original features plus data from neighbouring stations, the whole 14-station network, extra variables at each station's grid cell, and upwind stations.
3. **Is the gain real weather, or only more columns?** The added columns are replaced by the same calendar day of another year, the nearest stations by the farthest ones, and the number of neighbours and the upwind radius are varied.
4. **Why does the pressure change at Cao Bằng matter?** A check of the cold-air explanation on the gauge data itself.

The protocol is the one in `raincast.evaluate`. Training covers 2010 to 2020. The hyperparameters and the calibrator are chosen by Brier score on 2021, out of the same 15 Gradient Boosting settings. The test set, from 2022, was read after each of the two batches of new features (first the neighbour and network groups, then the at-station and upwind groups), so its scores may be slightly high. For that reason `kiem_chung.py` never reads it: it trains on earlier years and predicts each year from 2017 to 2021. `khong_khi_lanh.py` uses no model for its main table and repeats it on the 2022 to 2024 gauge data.

| Script | Does | Writes |
|---|---|---|
| `tai_them.py` | Downloads six extra daily ERA5 variables at the 14 grid cells from Open-Meteo, paced under the hourly limit (about 75 minutes) | `data/them_<station>.csv.gz`, `data/do_cao.json`, raw responses in `data/raw_them/` |
| `co_chat_luong.py` | Reads the measurement, quality and source flag of every gauge value from NCEI | `results/thi_nghiem/co_chat_luong.json`, raw responses in `data/raw_ghcn_co/` |
| `chay.py` | Runs all experiments, about one minute on a CPU | `results/thi_nghiem/ket_qua.json`, `du_doan_test.csv.gz` |
| `kiem_chung.py` | Wrong-year control, near and far stations, number of neighbours, upwind radius, about one minute on a CPU | `results/thi_nghiem/kiem_chung.json`, `kiem_chung.md` |
| `khong_khi_lanh.py` | Next-day rain after a pressure rise at Cao Bằng, and the gain from that one column, about 20 seconds | `results/thi_nghiem/khong_khi_lanh.json`, `khong_khi_lanh.md` |
| `bang.py` | Formats the tables and the real test-set samples | `results/thi_nghiem/ket_qua.md`, `mau.json` |

Run from the repository root, in this order. The two download scripts reuse the raw responses already in `data/`, so a rerun makes no network calls.

```sh
.venv/bin/python thi_nghiem/tai_them.py
.venv/bin/python thi_nghiem/co_chat_luong.py
.venv/bin/python thi_nghiem/chay.py
.venv/bin/python thi_nghiem/bang.py
.venv/bin/python thi_nghiem/kiem_chung.py
.venv/bin/python thi_nghiem/khong_khi_lanh.py
```

The results are in `results/thi_nghiem/ket_qua.md`, `kiem_chung.md` and `khong_khi_lanh.md`.
