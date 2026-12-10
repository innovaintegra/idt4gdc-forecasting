# Solar Energy Forecasting with Temporal Fusion Transformer (TFT)

This project uses the [Darts](https://github.com/unit8co/darts) library to forecast the half-hourly generation of
solar PV installations a day ahead with a global **Temporal Fusion Transformer (TFT)**, using weather and calendar
covariates and each installation's location and capacity. It includes the data pipeline, training notebooks, a
comparison of the TFT with LSTM, TCN and N-BEATS models by sliding-window cross-validation, a demonstration
notebook and a REST forecast service.

---
## Project Structure

```
Forecasting/
|-- notebooks/
|   |-- data/                               # Per-panel data (git-ignored; see "Data")
|   |   `-- {ss_id}/all.parquet             # Half-hourly generation merged with weather
|   |-- models/                             # Trained models (git-ignored): global and per-fold
|   |-- results/                            # Model comparison metrics and plots (git-ignored)
|   |-- scalers/covariates/                 # Weather covariate scalers fitted in training
|   |-- eval/                               # Regional 2025 PV profiles (git-ignored)
|   |-- data_extractor.ipynb                # Downloads the PV data and merges it with weather
|   |-- exploration.ipynb                   # Demonstration of a day-ahead forecast
|   |-- model_comparison_demo.ipynb         # Compares the four trained global models on one installation
|   |-- score_models_by_month.py            # Scores the four models for every month of a year (README tables)
|   |-- train_tft.ipynb                     # Trains the global TFT (models/forecast_global.pt)
|   |-- train_rnn.ipynb, train_tcn.ipynb, train_nbeats.ipynb  # Train the global LSTM, TCN and N-BEATS
|   |-- cross-validation_model_comparison.ipynb  # Compares TFT, LSTM, TCN and N-BEATS
|   |-- pv_training.py                      # Data preparation shared by training and comparison
|   |-- regional_pv_profiles.py             # 2025 PV profiles for 14 UK regions (work in progress, not in git)
|   `-- metadata.csv                        # Panel metadata (location, orientation, kWp, ...)
|-- service/                                # FastAPI forecast service (own Dockerfile and requirements)
|-- requirements.txt                        # Python packages for the notebooks
|-- Dockerfile, docker-compose.yml          # Jupyter environment with GPU support
|-- .env.example                            # Template for HF_TOKEN (copy to .env)
|-- LICENSE                                 # GNU Affero General Public License v3.0
`-- README.md
```

---

## Data

### Available and used (as of 26 Nov 2026)

The PV generation data is the Open Climate Fix UK PV dataset (`openclimatefix/uk_pv` on HuggingFace,
30-minute readings from Nov 2010 to 2 Apr 2025). `metadata.csv` lists all **30,757** panels in it.

| | Panels | Panel-years | Size on disk | Kept locally |
|---|---|---|---|---|
| Whole dataset (raw generation only) | 30,757 | ~247,000 | ~82 GB | no |
| Merged with weather covariates (`data/{ss_id}/all.parquet`) | 1,422 | ~14,200 (median 10.7 years each) | 7.2 GB | yes |
| Raw only, regional panels for `regional_pv_profiles.py` | 14 | | ~0.2 GB | yes |
| Raw only, never merged | 29,321 | ~232,000 | ~75 GB | deleted 26 Nov 2026 |

The models were trained on a small part of what was merged (the panel lists are in
`notebooks/pv_training.py`): the global models on panels 10000-10009, and the model comparison on
10000-10010 without 10003, of which 10004 and 10005 are too short for its 8-year training windows. The
other merged panels, and the rest of the dataset once downloaded and merged (below), are
available should more training data be needed.

The deleted raw panels and the Open-Meteo request cache (`notebooks/.cache.sqlite`, 3.3 GB) can be
rebuilt with `notebooks/data_extractor.ipynb`. Its settings cell limits the run to chosen years
(`YEARS`) and panels (`PANEL_IDS`, or the `MAX_PANELS` longest records with at least `MIN_YEARS` of data;
by default the 20 longest with 5+ years). Then, in order:
1. Download the panel metadata and the monthly PV files from HuggingFace (needs `HF_TOKEN`, see below),
   split per panel into `data/{ss_id}/`.
2. Fetch each panel's weather from the Open-Meteo archive API and merge it with the generation into
   `data/{ss_id}/all.parquet`. The API is free but rate-limited (one request per panel, with a pause),
   so thousands of panels take days; the cache avoids repeating requests after an interruption.
3. Delete the monthly files once `all.parquet` exists, and fetch `daylight_hours.csv` (sunrise and
   sunset), which the evaluation uses to score daylight hours only.
4. Optionally, fetch the 2025 weather for the 14 regions used by `regional_pv_profiles.py`.

Every step skips work already done, so the notebook can be stopped and re-run.

### `metadata.csv`
One row per panel:

| ss_id | start_datetime_GMT | end_datetime_GMT | latitude_rounded | longitude_rounded | orientation | tilt | kWp |
|-------|--------------------|------------------|------------------|-------------------|-------------|------|-----|

### `data/{ss_id}/all.parquet`
Half-hourly UTC index, with the panel's `ss_id`, `generation_Wh` and nine weather covariates:
`temperature_2m`, `relative_humidity_2m`, `dew_point_2m`, `cloud_cover`, `wind_speed_10m`,
`shortwave_radiation`, `direct_radiation`, `diffuse_radiation`, `surface_pressure`. All nine are used by
the models, scaled with the fitted scalers in `scalers/covariates/`.

---

## Features

- **Global models** trained across installations, with each installation's location and capacity as
  static covariates.
- **Weather and calendar covariates**: nine weather variables and one-hot month and hour-of-day features.
- **Probabilistic forecasts** from the TFT: the median and a 10-90% range.
- **Model comparison** of TFT, LSTM, TCN and N-BEATS by sliding-window cross-validation, scored with MAE
  and sMAPE over daylight hours and a capacity-normalised MAE (cnMAE).

---

## How to Run

All notebooks run from `notebooks/`.

1. Set up the environment, either:
   - **Docker:** `docker compose up --build` starts JupyterLab on <http://localhost:8888> (the token is
     in the container log) with the packages installed, `notebooks/` mounted as `work/`, and access to
     an NVIDIA GPU; or
   - **Locally:**
     ```bash
     pip install -r requirements.txt
     ```
     This installs PyTorch's default build. For an NVIDIA GPU, install the CUDA build first, e.g.
     `pip install torch~=2.7.0 --index-url https://download.pytorch.org/whl/cu128`.
2. Get the data with `data_extractor.ipynb` (needs a HuggingFace access token, see below), or use the
   panels already merged in `data/`.
3. Train the global models: `train_tft.ipynb` (the model used by the service and
   `exploration.ipynb`), and optionally `train_rnn.ipynb`, `train_tcn.ipynb` and `train_nbeats.ipynb`.
   Each one also refits the covariate scalers in `scalers/covariates/`. A GPU is used when available.
4. Reproduce the model comparison with `cross-validation_model_comparison.ipynb`. It trains its own
   models for each of its 12 folds (several hours on a GPU) and writes the metrics to
   `results/comparison.csv`.
5. See a forecast with `exploration.ipynb`, or serve forecasts with the service (below).

Each notebook has a settings cell at the top; the defaults are the values used for the trained models.

## HuggingFace access token

`notebooks/data_extractor.ipynb` downloads the `openclimatefix/uk_pv` dataset from HuggingFace, which needs
an account that has accepted the dataset's terms and an access token
(<https://huggingface.co/settings/tokens>). The notebook reads the token from the `HF_TOKEN` environment
variable; never paste it into a notebook or commit it.

- **Local Jupyter:** set it before starting Jupyter, e.g. `export HF_TOKEN=...` (Linux/macOS) or
  `$env:HF_TOKEN = "..."` (PowerShell).
- **Docker (`docker-compose.yml`):** copy `.env.example` to `.env` and fill in `HF_TOKEN`; compose passes
  it into the Jupyter container. `.env` is git-ignored.

## Results: the four models over a year

The four trained global models were scored on installations that were not in the training set, for every
day of 2024. The tables first give one installation in detail, by month and season, and then compare four
installations over the year.

### One installation by month and season

Installation 10016 (2.55 kWp), every day of 2024: one day-ahead, half-hourly forecast per day, compared with the
generation measured. The method is that of `notebooks/model_comparison_demo.ipynb`, which shows one
month; the tables are produced by `notebooks/score_models_by_month.py` (about three minutes on a CPU).
The lowest error in each row is in bold.

**Error in a day's energy** (median over the days, as a percentage of the energy measured that day).
Days on which the installation measured under 0.64 kWh (0.25 kWh per kWp) are left out, because a
percentage of almost nothing is not meaningful; the Days column gives the days counted.

| Period | Days | TFT | LSTM | TCN | N-BEATS |
|---|---|---|---|---|---|
| January | 26 of 31 | **26.6** | 30.1 | 53.2 | 39.1 |
| February | 28 of 29 | **14.7** | 29.6 | 34.0 | 47.6 |
| March | 31 of 31 | **12.2** | 15.7 | 22.8 | 37.2 |
| April | 20 of 30 | 11.4 | 17.3 | **8.9** | 18.1 |
| May | 30 of 31 | **12.0** | 55.6 | 14.5 | 44.5 |
| June | 30 of 30 | **7.1** | 18.1 | 10.9 | 14.4 |
| July | 30 of 31 | **10.7** | 23.6 | 16.7 | 22.1 |
| August | 30 of 31 | 14.4 | 17.5 | **13.5** | 24.4 |
| September | 30 of 30 | **13.2** | 60.1 | 28.3 | 38.0 |
| October | 29 of 31 | **23.8** | 29.7 | 36.6 | 45.8 |
| November | 24 of 30 | **28.6** | 37.5 | 51.0 | 60.9 |
| December | 18 of 31 | 30.8 | **19.4** | 56.8 | 61.2 |
| **Winter (Dec, Jan, Feb)** | 72 of 91 | **25.2** | 29.0 | 49.4 | 49.4 |
| **Spring (Mar-May)** | 81 of 92 | **11.9** | 32.3 | 17.5 | 33.6 |
| **Summer (Jun-Aug)** | 90 of 92 | **9.4** | 19.9 | 15.1 | 21.3 |
| **Autumn (Sep-Nov)** | 83 of 91 | **20.5** | 43.4 | 39.3 | 46.4 |
| **Year 2024** | 326 of 366 | **14.9** | 28.1 | 25.7 | 36.8 |

**Half-hourly error** (mean absolute error per half-hour, as a percentage of the most the installation
can generate in a half-hour). Every day is counted, including the night half-hours.

| Period | Days | TFT | LSTM | TCN | N-BEATS |
|---|---|---|---|---|---|
| January | 31 | **2.0** | 2.8 | 3.7 | 4.4 |
| February | 29 | **2.4** | 3.3 | 3.9 | 5.6 |
| March | 31 | **3.2** | 4.7 | 4.6 | 6.6 |
| April | 30 | **2.9** | 3.7 | 4.5 | 5.9 |
| May | 31 | **4.3** | 8.2 | 5.6 | 9.0 |
| June | 30 | **5.1** | 6.5 | 5.4 | 6.8 |
| July | 31 | **4.4** | 5.8 | 5.4 | 6.3 |
| August | 31 | **4.3** | 5.1 | 5.2 | 7.8 |
| September | 30 | **4.0** | 6.5 | 4.8 | 6.9 |
| October | 31 | **3.1** | 5.3 | 4.7 | 6.4 |
| November | 30 | **1.9** | 3.1 | 3.6 | 4.3 |
| December | 31 | **1.4** | 2.1 | 3.2 | 3.9 |
| **Winter (Dec, Jan, Feb)** | 91 | **1.9** | 2.7 | 3.6 | 4.6 |
| **Spring (Mar-May)** | 92 | **3.5** | 5.6 | 4.9 | 7.2 |
| **Summer (Jun-Aug)** | 92 | **4.6** | 5.8 | 5.4 | 7.0 |
| **Autumn (Sep-Nov)** | 91 | **3.0** | 5.0 | 4.4 | 5.8 |
| **Year 2024** | 366 | **3.2** | 4.8 | 4.6 | 6.2 |

Over the whole year the installation measured 2,248 kWh. The models' forecasts add up to 2,138 kWh for
the TFT (5% under), 2,370 kWh for the TCN (5% over), 2,672 kWh for N-BEATS (19% over) and 2,801 kWh for
the LSTM (25% over).

Notes on reading the tables:

- On this installation the TFT has the lowest half-hourly error in every month, and the lowest daily
  energy error in nine of the twelve months, in every season and over the year. This does not hold on
  every installation: see the next section.
- Errors in a day's energy are largest in winter and autumn, when the days' totals are small. The
  half-hourly error is smallest then, because generation is low and the night is long.
- The installation recorded no generation from 21 to 30 April 2024, as did others near it, which
  suggests a gap in the data, not a fault at the site. Those days are left out of the daily measure but
  are counted in the half-hourly one.
- The weather given to the models is the weather observed on the day, so the figures show the models'
  own accuracy without the error of a weather forecast.
- The TFT's forecast is the middle of 200 sampled forecasts, so its figures vary slightly from run to
  run (June's daily energy error is 7.1% here and 7.7% in the notebook).

### Four installations over the year

The same scoring for 2024 on four installations, none of them in the training set
(`python score_models_by_month.py --ss_id <id>`). The lowest error in each row is in bold.

**Error in a day's energy** (median, % of the energy measured):

| Installation | Capacity | Days | TFT | LSTM | TCN | N-BEATS |
|---|---|---|---|---|---|---|
| 10016 | 2.55 kWp | 326 of 366 | **14.9** | 28.1 | 25.7 | 36.8 |
| 10018 | 1.175 kWp | 331 of 366 | **21.3** | 27.3 | 31.9 | 33.5 |
| 10019 (a different region) | 1.61 kWp | 311 of 366 | 35.2 | **19.9** | 31.6 | 33.4 |
| 10036 | 3.57 kWp | 321 of 366 | 40.3 | 29.5 | **24.9** | 34.1 |

**Half-hourly error** (mean absolute error, % of capacity):

| Installation | Capacity | TFT | LSTM | TCN | N-BEATS |
|---|---|---|---|---|---|
| 10016 | 2.55 kWp | **3.2** | 4.8 | 4.6 | 6.2 |
| 10018 | 1.175 kWp | **3.7** | 4.3 | 4.9 | 5.6 |
| 10019 (a different region) | 1.61 kWp | 4.0 | **3.4** | 4.4 | 5.0 |
| 10036 | 3.57 kWp | 5.7 | 4.6 | **4.3** | 5.8 |

**Energy over the year**, forecast against measured:

| Installation | Measured | TFT | LSTM | TCN | N-BEATS |
|---|---|---|---|---|---|
| 10016 | 2,248 kWh | 5% under | 25% over | 5% over | 19% over |
| 10018 | 1,020 kWh | 7% over | 14% under | 9% under | 10% over |
| 10019 (a different region) | 1,086 kWh | 29% over | 1% over | 9% over | 25% over |
| 10036 | 2,811 kWh | 45% over | 28% over | 9% over | 22% over |

The TFT has the lowest error on both measures on two of the four installations (10016 and 10018). On
10019 the LSTM is lowest on both, and on 10036, the largest, the TCN is. On those two the TFT forecasts
too much generation: 29% and 45% more than was measured over the year. On 10036 the TFT is the most
accurate model in winter and the least accurate in summer (a median daily energy error of 55%, against
15% for the TCN). The cause has not been established. The TFT is the only model given an installation's
location and capacity, and a site's orientation, shading and condition reach the models only through the
previous 24 or 48 hours of generation, so a capacity that overstates what a site produces is one
possible explanation.

## Trained models

The four trained global models are published as a release asset, `forecast_global_models.zip`
(330 MB), on the repository's Releases page; they are not stored in git. It holds the TFT
(`models/forecast_global.pt`), LSTM (`forecast_global_lstm.pt`), TCN (`forecast_global_tcn.pt`) and
N-BEATS (`forecast_global_nbeats.pt`) models, each with its checkpoint (`.pt.ckpt`), the matching
covariate scalers, a model card and checksums. Most of the size is the N-BEATS model's weights.
Unzip it into `notebooks/` to use the models with `exploration.ipynb`, `model_comparison_demo.ipynb`,
`score_models_by_month.py` and the service without retraining. They were saved with Darts 0.35; the
TFT also loads with Darts 0.38. The model files and scalers are Python pickles, so load them only from
a trusted source.

An earlier release has the TFT alone, as `forecast_global_tft.zip` (2.2 MB): the same model and
scalers, enough for `exploration.ipynb` and the service.

## Forecast service

`service/` serves the global TFT model (`notebooks/models/forecast_global.pt`) over a REST API, using the
covariate scalers (`notebooks/scalers/covariates/`), `metadata.csv` and per-panel data
(`notebooks/data/{ss_id}/all.parquet`), which `docker-compose.yml` mounts read-only.

```bash
cd service
docker compose up --build
```

- `GET /health`
- `GET /forecast/{ss_id}?use_last_year=true`: 48 half-hourly steps (24 h) of forecast generation in Wh.
  The TFT is probabilistic, so each step gives the median of `GEF_NUM_SAMPLES` (default 200) sampled
  forecasts as `forecast_Wh`, with the 10th and 90th percentiles as `forecast_p10_Wh` and
  `forecast_p90_Wh`. The same request always gives the same answer.
  With `use_last_year=true` (the default) the forecast is anchored a year before now; with `false` it is
  anchored on now. Either way the panel's parquet must cover the day before and after that point (and
  have weather for the day after): panel 10000's data ends on 2 Apr 2025, so both currently return 400.

Settings come from `GEF_`-prefixed environment variables (`GEF_MODEL_PATH`, `GEF_DATA_DIR`, ...; see
`service/main.py`). Swagger UI is at `http://localhost:8000/docs`.

## Notes

The TFT uses the weather and calendar features as future covariates, so forecasting needs them for the
forecast period (a weather forecast in operation). The TCN and N-BEATS models only accept past
covariates.

## Data and licences

- PV generation and installation metadata (`metadata.csv` and the per-panel data): Open Climate Fix,
  UK PV dataset (<https://huggingface.co/datasets/openclimatefix/uk_pv>), licensed CC BY 4.0.
- Weather covariates: Open-Meteo (<https://open-meteo.com/>) historical weather data.

## Licence

Copyright (C) 2025-2026 Innova Integra

This program is free software: you can redistribute it and/or modify it under the terms of the GNU Affero
General Public License as published by the Free Software Foundation, version 3 (AGPL-3.0).

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General
Public License for more details.

The full text is in [LICENSE](LICENSE). Under this licence, anyone who runs a modified version as a network
service must offer its users the modified source code. The data the code uses is covered by its providers'
own licences and terms (see "Data and licences" above).
