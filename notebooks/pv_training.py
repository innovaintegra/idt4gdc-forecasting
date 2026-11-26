"""Data preparation shared by the training and model comparison notebooks.

Each installation (panel, identified by its ``ss_id``) contributes:

- a **target** series: half-hourly generation divided by the installed capacity (``generation_Wh`` /
  (kWp x 1000)), min-max scaled per panel, with the panel's latitude, longitude and capacity attached as
  static covariates;
- a **covariate** series: the nine weather variables, each min-max scaled with a scaler fitted across
  the training panels, followed by one-hot month and hour-of-day features.

Input files: ``metadata.csv`` and ``data/{ss_id}/all.parquet`` (see ``data_extractor.ipynb``).
"""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from darts import TimeSeries
from darts.dataprocessing.transformers import Scaler
from darts.utils.timeseries_generation import datetime_attribute_timeseries

FREQ = "30min"

# The nine weather covariates, in the order the models were trained with.
WEATHER_PARAMS = [
    "cloud_cover", "shortwave_radiation", "direct_radiation", "diffuse_radiation", "temperature_2m",
    "relative_humidity_2m", "dew_point_2m", "surface_pressure", "wind_speed_10m",
]

# Panels used to train the global models (train_*.ipynb) and to fit the covariate scalers.
TRAINING_PANELS = list(range(10000, 10010))

# Panels used in the model comparison. 10003 was excluded; 10004 and 10005 are included but their data
# ends in 2018 and 2020, too early for an 8-year training window, so they contribute no folds.
COMPARISON_PANELS = [p for p in range(10000, 10011) if p != 10003]


def load_metadata(path: str = "metadata.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def read_panel(ss_id: int, data_dir: str = "data") -> pd.DataFrame:
    """A panel's merged generation and weather, indexed by UTC time without the time zone."""
    data = pd.read_parquet(os.path.join(data_dir, str(ss_id), "all.parquet"))
    data.index = data.index.tz_localize(None)
    return data


def fit_covariate_scalers(panel_ids, scaler_dir: str = "scalers/covariates",
                          data_dir: str = "data") -> dict[str, Scaler]:
    """Fit one min-max scaler per weather variable across the given panels and save them."""
    os.makedirs(scaler_dir, exist_ok=True)
    combined = {param: None for param in WEATHER_PARAMS}
    for ss_id in panel_ids:
        data = read_panel(ss_id, data_dir)
        for param in WEATHER_PARAMS:
            ts = TimeSeries.from_series(data[param].astype(np.float32), freq=FREQ, fillna_value=0)
            combined[param] = ts if combined[param] is None else combined[param].concatenate(ts, ignore_time_axis=True)

    scalers = {}
    for param, series in combined.items():
        scalers[param] = Scaler().fit(series)
        joblib.dump(scalers[param], os.path.join(scaler_dir, f"global_{param}.pkl"))
    return scalers


def load_covariate_scalers(scaler_dir: str = "scalers/covariates") -> dict[str, Scaler]:
    return {param: joblib.load(os.path.join(scaler_dir, f"global_{param}.pkl")) for param in WEATHER_PARAMS}


def prepare_panel(ss_id: int, metadata: pd.DataFrame, covariate_scalers: dict[str, Scaler],
                  data_dir: str = "data"):
    """Return (target_scaled, target_scaler, kwp, covariates) for one panel.

    The target scaler is fitted on the panel's own data, so it can be refitted at any time (as the
    forecast service and ``exploration.ipynb`` do) to convert forecasts back to generation.
    """
    meta = metadata[metadata["ss_id"] == int(ss_id)].iloc[0]
    kwp = float(meta.kWp)
    static_cov = pd.DataFrame({
        "lat": [np.float32(meta.latitude_rounded)],
        "lon": [np.float32(meta.longitude_rounded)],
        "kwp": [np.float32(meta.kWp)],
    })

    data = read_panel(ss_id, data_dir)
    energy = TimeSeries.from_series(data["generation_Wh"].astype(np.float32) / (meta.kWp * 1000),
                                    freq=FREQ, fillna_value=0)
    target_scaler = Scaler()
    target_scaled = target_scaler.fit_transform(energy).with_static_covariates(static_cov)

    covariates = None
    for param in WEATHER_PARAMS:
        ts = TimeSeries.from_series(data[param].astype(np.float32), freq=FREQ, fillna_value=0)
        ts = covariate_scalers[param].transform(ts)
        covariates = ts if covariates is None else covariates.stack(ts)
    month = datetime_attribute_timeseries(energy, "month", one_hot=True).astype(np.float32)
    hour = datetime_attribute_timeseries(energy, "hour", one_hot=True).astype(np.float32)
    covariates = covariates.stack(month).stack(hour)

    assert not target_scaled.to_dataframe().isna().any().any(), f"NaN in target for {ss_id}"
    assert not covariates.to_dataframe().isna().any().any(), f"NaN in covariates for {ss_id}"
    return target_scaled, target_scaler, kwp, covariates


def trainer_kwargs(accelerator: str = "auto") -> dict:
    """PyTorch Lightning trainer settings: "auto" uses a GPU if one is available, else the CPU."""
    return {"accelerator": accelerator, "devices": 1}
