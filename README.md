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

## Trained model

The trained global TFT is published as a release asset, `forecast_global_tft.zip` (2.2 MB), on the
repository's Releases page; it is not stored in git. It holds `models/forecast_global.pt` and its
checkpoint (`forecast_global.pt.ckpt`), the matching covariate scalers, a model card and checksums.
Unzip it into `notebooks/` to use it with `exploration.ipynb` and the service without retraining. It was
saved with Darts 0.35 and also loads with Darts 0.38. The model files and scalers are Python pickles,
so load them only from a trusted source.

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
