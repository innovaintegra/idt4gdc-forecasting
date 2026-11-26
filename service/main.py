from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from pydantic_settings import BaseSettings

from darts import TimeSeries
from darts.dataprocessing.transformers import Scaler
from darts.models import TFTModel
from darts.utils.timeseries_generation import datetime_attribute_timeseries
import joblib

# -----------------------------
# Settings
# -----------------------------
class Settings(BaseSettings):
    model_path: str = "models/forecast_global.pt"
    metadata_path: str = "metadata.csv"
    data_dir: str = "data"  # data/{ss_id}/all.parquet
    scaler_dir: str = "scalers/covariates"
    input_len: int = 24 * 2   # 24h of 30min
    forecast_len: int = 24 * 2
    # The TFT is probabilistic (quantile regression): predict() returns random samples, so the
    # forecast is the median of num_samples samples, with the 10th and 90th percentiles as its range.
    num_samples: int = 200

    class Config:
        env_prefix = "GEF_"


settings = Settings()

# -----------------------------
# Global state (loaded at startup)
# -----------------------------
app = FastAPI(title="Solar PV Forecast API (TFT)")

tft_model: Optional[TFTModel] = None
panel_meta: Optional[pd.DataFrame] = None


@app.on_event("startup")
def load_model_and_metadata():
    """Load TFT model and panel metadata once at startup."""
    global tft_model, panel_meta
    model_path = Path(settings.model_path)
    meta_path = Path(settings.metadata_path)

    if not model_path.exists():
        raise RuntimeError(f"Model file not found at {model_path}")
    if not meta_path.exists():
        raise RuntimeError(f"Metadata file not found at {meta_path}")

    tft_model = TFTModel.load(
        str(model_path),
        map_location="cpu",
        pl_trainer_kwargs={"accelerator": "cpu", "devices": 1},
    )
    tft_model.to_cpu()

    panel_meta = pd.read_csv(meta_path)
    # Ensure ss_id is treated as int
    if "ss_id" in panel_meta.columns:
        panel_meta["ss_id"] = panel_meta["ss_id"].astype(int)


# -----------------------------
# Pydantic models for responses
# -----------------------------
class ForecastPoint(BaseModel):
    timestamp: datetime
    forecast_Wh: float      # median of the sampled forecasts
    forecast_p10_Wh: float  # 10th percentile
    forecast_p90_Wh: float  # 90th percentile


class ForecastResponse(BaseModel):
    ss_id: int
    reference_date: datetime
    use_last_year: bool
    n_steps: int
    points: List[ForecastPoint]


# -----------------------------
# Core helper to build forecast
# -----------------------------
WEATHER_PARAMS = [
    "cloud_cover",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "surface_pressure",
    "wind_speed_10m",
]


def load_panel_row(ss_id: int) -> pd.Series:
    """Get panel metadata row for the given ss_id."""
    assert panel_meta is not None, "Metadata not loaded"
    row = panel_meta[panel_meta["ss_id"] == int(ss_id)]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"No metadata found for ss_id={ss_id}")
    return row.iloc[0]


def load_panel_timeseries(ss_id: int, panel_row: pd.Series) -> tuple[TimeSeries, Scaler]:
    """
    Load per-panel parquet, build normalized generation series, and attach static covariates.
    Returns (series_scaled, scaler).
    """
    data_path = Path(settings.data_dir) / str(ss_id) / "all.parquet"
    if not data_path.exists():
        raise HTTPException(status_code=404, detail=f"No data file found at {data_path}")

    df = pd.read_parquet(data_path)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise HTTPException(status_code=500, detail="Data index is not a DatetimeIndex")

    # Remove timezone (as in notebook)
    df.index = df.index.tz_localize(None)

    # Normalise by kWp
    kWp = float(panel_row["kWp"])
    df["normalised"] = df["generation_Wh"] / (kWp * 1000.0)

    series = TimeSeries.from_dataframe(
        df,
        value_cols="normalised",
        fillna_value=0,
        freq="30min",
    )

    # Static covariates: lat, lon, kWp
    static_cov = pd.DataFrame(
        {
            "lat": [float(panel_row["latitude_rounded"])],
            "lon": [float(panel_row["longitude_rounded"])],
            "kwp": [kWp],
        },
        dtype=np.float32,
    )

    scaler = Scaler()
    series_scaled = scaler.fit_transform(series)
    series_scaled = series_scaled.with_static_covariates(static_cov)

    return series_scaled, scaler


def build_future_covariates(series: TimeSeries, df: pd.DataFrame) -> TimeSeries:
    """
    Build stacked weather + time covariates TimeSeries, using the same logic
    as your notebook.
    """
    covariates: TimeSeries | None = None

    # Weather covariates with their pre-fitted scalers
    for param in WEATHER_PARAMS:
        if param not in df.columns:
            raise HTTPException(
                status_code=500,
                detail=f"Missing required weather column '{param}' in panel data",
            )

        covariate = TimeSeries.from_series(
            df[param].astype(np.float32),
            freq="30min",
            fillna_value=0,
        )
        scaler_path = Path(settings.scaler_dir) / f"global_{param}.pkl"
        if not scaler_path.exists():
            raise HTTPException(
                status_code=500,
                detail=f"Scaler file not found for {param}: {scaler_path}",
            )
        covariate_scaler: Scaler = joblib.load(scaler_path)
        covariate_scaled = covariate_scaler.transform(covariate)
        covariates = covariates.stack(covariate_scaled) if covariates else covariate_scaled

    # Time-based covariates: month + hour one-hot
    month_series = datetime_attribute_timeseries(series, "month", one_hot=True).astype(
        np.float32
    )
    hour_series = datetime_attribute_timeseries(series, "hour", one_hot=True).astype(
        np.float32
    )
    covariates = covariates.stack(month_series).stack(hour_series)

    return covariates


def generate_forecast_for_panel(
    ss_id: int,
    use_last_year: bool = True,
    now: Optional[datetime] = None,
) -> ForecastResponse:
    """
    Core pipeline:
    - load metadata + parquet for ss_id
    - build normalized series + covariates
    - choose reference date (now or now - 1 year)
    - slice input and future covariates
    - call TFT model.predict
    - inverse-transform and scale to Wh
    """
    global tft_model
    if tft_model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    if now is None:
        now = datetime.now()

    panel_row = load_panel_row(ss_id)
    series_scaled, scaler = load_panel_timeseries(ss_id, panel_row)

    # Underlying raw df is needed for covariates
    data_path = Path(settings.data_dir) / str(ss_id) / "all.parquet"
    df = pd.read_parquet(data_path)
    df.index = df.index.tz_localize(None)

    covariates = build_future_covariates(series_scaled, df)

    # Choose reference date: either now, or now-1year (notebook behaviour)
    ref_date = now - relativedelta(years=1) if use_last_year else now

    # Work with naive timestamps (no tz)
    ref_date = pd.Timestamp(ref_date).tz_localize(None)
    start = (ref_date - relativedelta(days=1)).to_pydatetime()
    end = (ref_date + relativedelta(days=1)).to_pydatetime()

    # Slice the input and covariates
    pred_series = series_scaled.slice(pd.Timestamp(start), pd.Timestamp(ref_date))
    future_covariates = covariates.slice(pd.Timestamp(start), pd.Timestamp(end))

    if pred_series.n_timesteps < settings.input_len:
        # Optionally, you can pad or loosen this constraint
        raise HTTPException(
            status_code=400,
            detail=(
                f"Not enough history for ss_id={ss_id} to build input window "
                f"(have {pred_series.n_timesteps}, need at least {settings.input_len})"
            ),
        )

    # Forecast: sample the probabilistic model. Darts draws the samples' seed from the model's own
    # random generator, which advances on every call; resetting it makes the same request give the
    # same answer.
    tft_model._random_instance = np.random.RandomState(0)
    prediction_scaled = tft_model.predict(
        n=settings.forecast_len,
        series=pred_series,
        future_covariates=future_covariates,
        num_samples=settings.num_samples,
        verbose=False,
    )

    kWp = float(panel_row["kWp"])

    def to_wh(q: float) -> list[float]:
        ts = scaler.inverse_transform(prediction_scaled.quantile(q)) * (kWp * 1000.0)
        return ts.values().flatten().tolist()

    median, p10, p90 = to_wh(0.5), to_wh(0.1), to_wh(0.9)

    # Build response
    points = [
        ForecastPoint(timestamp=ts, forecast_Wh=float(m), forecast_p10_Wh=float(lo), forecast_p90_Wh=float(hi))
        for ts, m, lo, hi in zip(prediction_scaled.time_index, median, p10, p90)
    ]

    return ForecastResponse(
        ss_id=ss_id,
        reference_date=ref_date,
        use_last_year=use_last_year,
        n_steps=len(points),
        points=points,
    )


# -----------------------------
# API endpoints
# -----------------------------


@app.get("/health", tags=["health"])
def health_check():
    return {"status": "ok"}


@app.get(
    "/forecast/{ss_id}",
    response_model=ForecastResponse,
    tags=["forecast"],
    summary="Generate 24h forecast for a given panel",
)
def forecast_panel(
    ss_id: int,
    use_last_year: bool = Query(
        True,
        description=(
            "If true, anchor the forecast on now-1year (notebook behaviour). "
            "If false, use the current date as reference."
        ),
    ),
):
    """
    Generate a 24h (48x30min) forecast for the given panel `ss_id`.

    - `use_last_year=true`: same as the notebook (ref_date = now - 1 year).
    - `use_last_year=false`: ref_date = now (use current year's data window).
    """
    return generate_forecast_for_panel(ss_id=ss_id, use_last_year=use_last_year)
