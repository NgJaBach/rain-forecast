# Rain forecast at weather stations

Forecasts the probability of rain tomorrow, 1 mm or more, at 14 weather stations across Vietnam, and serves it on a small web page. The model learns from rain gauge records at each station and from gridded daily weather data. Everything runs on a CPU.

The project was built as a capstone project for Samsung Innovation Campus and was later used as the course project for Introduction to Machine Learning and Data Mining (IT3190) at Hanoi University of Science and Technology. Code comments and the web page are in Vietnamese.

## Running the demo

On Ubuntu or another Linux with Python 3.10 or newer:

```sh
sudo apt install python3-venv   # only if Python cannot create virtual environments
./chay.sh
```

Then open http://127.0.0.1:8000/. The first run creates `.venv`, installs the packages and trains the model bundle from the data in `data/`, which takes a few minutes. Later runs start in seconds.

| Option | Effect |
|---|---|
| `--offline` | Never call the network: use the last cached weather or `data/sample_live.json` |
| `--lan` | Serve to other devices on the local network |
| `--port N` | Use another port |

On Windows, `chay.ps1` does the same in PowerShell.

## How it works

- **Label.** Daily rainfall measured at the station (NOAA GHCN-Daily), 1 mm or more on day D+1.
- **Features.** 23 columns known by the end of day D: seven daily weather variables from Open-Meteo, their values on the two previous days, two derived columns, the season and the station's position.
- **Split by time.** Training up to 2020, validation in 2021, test from 2022. Every choice of model and setting uses 2021 only.
- **Models.** Four baselines (seasonal climatology per station and pooled, persistence, a monthly Markov chain), Logistic Regression, a small MLP and Gradient Boosting, chosen by Brier score.

Gradient Boosting performs best. On the test set it reaches an AUROC of 0.810, against 0.723 for the station's seasonal climatology, and an accuracy of 75.2%, against 66.4% for always forecasting no rain. The web page also shows forecasts for the following two days and for heavier rain. Their skill drops quickly beyond the next day.

## Layout

| Path | Contents |
|---|---|
| `raincast/` | The package: data loading, features, time split, models, calibration, evaluation, live data and the FastAPI server |
| `raincast/static/` | The web page, a single HTML file with no external libraries |
| `data/` | Station list, daily records for the 14 stations from 2010, raw API responses in `data/raw/`, and the sources and terms in `NGUON-DU-LIEU.md`. The `them_*`, `do_cao.json`, `raw_them/` and `raw_ghcn_co/` files belong to `thi_nghiem/` |
| `results/` | Evaluation outputs: metrics per model, the chosen models, per-station backtests |
| `tests/` | The pytest suite and a browser check of the web page |
| `fetch_data.py`, `train_bundle.py` | Download or rebuild the data, and train the model bundle served by the web page |
| `kiem_tra_bo_sung.py`, `kiem_tra_lech_gio.py`, `pilot_so_bo.py` | Supplementary checks and the first quick exploration |
| `thi_nghiem/` | Follow-up experiments on label reliability and spatial features, results in `results/thi_nghiem/` (see its README) |

## Reproducing the results

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt -r requirements-dev.txt
.venv/bin/python -m pytest
.venv/bin/python -m raincast.evaluate --data data --out /tmp/results   # about 11 minutes on one CPU
```

`requirements-lock.txt` pins the versions the project was last run with on Python 3.12. Compare `/tmp/results/summary.json` with `results/summary.json`. `kiem_tra_bo_sung.py` recomputes the supplementary checks in `results/bo_sung.md`. With a running server, `python3 tests/ui_browser_check.py http://127.0.0.1:8000` walks through the web page in a headless Chrome.

The data is already in `data/`. `python fetch_data.py --with-nwp` rebuilds it from the raw API responses in `data/raw/` without touching the network, and downloads only what is missing.

## Data

Weather data from [Open-Meteo.com](https://open-meteo.com/) under CC BY 4.0. Rain gauge records from NOAA GHCN-Daily. The map outline of Vietnam is simplified from Natural Earth, which is in the public domain. Details and API terms are in `data/NGUON-DU-LIEU.md`.

This is a statistical estimate for 14 stations, not an official weather forecast.
