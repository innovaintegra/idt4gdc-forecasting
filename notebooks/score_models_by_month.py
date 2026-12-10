"""Score the four trained models on one installation for every month of a year, as
model_comparison_demo.ipynb does for one month: one day-ahead forecast per day, compared with the
generation measured. Prints the results by month, by season and for the year as Markdown tables
(the tables in the README), and optionally writes the per-day figures to a CSV file.

Run from notebooks/:  python score_models_by_month.py [--ss_id 10016] [--year 2024] [--csv out.csv]
"""
import argparse
import logging
import time
import warnings

import numpy as np
import pandas as pd
from darts.models import NBEATSModel, RNNModel, TCNModel, TFTModel

from pv_training import load_covariate_scalers, load_metadata, prepare_panel

warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

parser = argparse.ArgumentParser()
parser.add_argument("--ss_id", type=int, default=10016)
parser.add_argument("--year", type=int, default=2024)
parser.add_argument("--min_daily_energy", type=float, default=0.25,
                    help="days measuring less than this (kWh per kWp) are left out of the daily energy error")
parser.add_argument("--num_samples", type=int, default=200)
parser.add_argument("--csv", default=None)
args = parser.parse_args()

HALF_HOUR = pd.Timedelta(minutes=30)
SEASONS = {"Winter (Dec, Jan, Feb)": (12, 1, 2), "Spring (Mar-May)": (3, 4, 5),
           "Summer (Jun-Aug)": (6, 7, 8), "Autumn (Sep-Nov)": (9, 10, 11)}

models = {
    "TFT": TFTModel.load("models/forecast_global.pt", map_location="cpu"),
    "LSTM": RNNModel.load("models/forecast_global_lstm.pt", map_location="cpu"),
    "TCN": TCNModel.load("models/forecast_global_tcn.pt", map_location="cpu"),
    "N-BEATS": NBEATSModel.load("models/forecast_global_nbeats.pt", map_location="cpu"),
}
for model in models.values():
    model.to_cpu()
target, scaler, kwp, covariates = prepare_panel(args.ss_id, load_metadata(), load_covariate_scalers())


def to_wh(ts):
    return scaler.inverse_transform(ts) * (kwp * 1000)


def forecast_days(name, days):
    """One day-ahead forecast per day in `days`, in Wh per half-hour (as in the notebook)."""
    model = models[name]
    history = [target.slice(target.start_time(), day - HALF_HOUR) for day in days]
    if name in ("TFT", "LSTM"):
        preds = model.predict(n=48, series=history, future_covariates=[covariates] * len(days),
                              num_samples=args.num_samples if name == "TFT" else 1, verbose=False)
    else:
        preds = model.predict(n=48, series=history, past_covariates=[covariates] * len(days), verbose=False)
    if name == "TFT":
        preds = [p.quantile(0.5) for p in preds]
    return [to_wh(p).map(lambda x: np.clip(x, 0, None)) for p in preds]


# One row per day and model: measured and forecast energy (kWh) and the mean absolute error (Wh per half-hour)
rows = []
for month in range(1, 13):
    start = time.time()
    first = pd.Timestamp(year=args.year, month=month, day=1)
    days = list(pd.date_range(first, first + pd.offsets.MonthEnd(0), freq="D"))
    actuals = [to_wh(target.slice(d, d + 47 * HALF_HOUR)).values().ravel() for d in days]
    for name in models:
        for day, actual, forecast in zip(days, actuals, forecast_days(name, days)):
            forecast = forecast.values().ravel()
            rows.append({"day": day, "month": month, "model": name, "measured_kwh": actual.sum() / 1000,
                         "forecast_kwh": forecast.sum() / 1000, "mae_wh": np.abs(forecast - actual).mean()})
    print(f"# {first:%B %Y}: {len(days)} days scored in {time.time() - start:.0f} s", flush=True)
per_day = pd.DataFrame(rows)
if args.csv:
    per_day.to_csv(args.csv, index=False)

per_day["scored"] = per_day["measured_kwh"] >= args.min_daily_energy * kwp
per_day["daily_error"] = (per_day["forecast_kwh"] - per_day["measured_kwh"]).abs() / per_day["measured_kwh"] * 100
periods = [(f"{pd.Timestamp(year=args.year, month=m, day=1):%B}", (m,)) for m in range(1, 13)]
periods += list(SEASONS.items()) + [(f"Year {args.year}", tuple(range(1, 13)))]


def table(measure):
    lines = ["| Period | Days | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    for label, months in periods:
        part = per_day[per_day["month"].isin(months)]
        one = part[part["model"] == "TFT"]
        if measure == "daily":
            days = f"{int(one['scored'].sum())} of {len(one)}"
            values = [part[(part["model"] == m) & part["scored"]]["daily_error"].median() for m in models]
        else:
            days = f"{len(one)}"
            values = [part[part["model"] == m]["mae_wh"].mean() / (kwp * 1000 * 0.5) * 100 for m in models]
        best = int(np.nanargmin(values))
        cells = [f"**{v:.1f}**" if i == best else f"{v:.1f}" for i, v in enumerate(values)]
        bold = "**" if label.startswith(("Winter", "Spring", "Summer", "Autumn", "Year")) else ""
        lines.append(f"| {bold}{label}{bold} | {days} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


print(f"\nInstallation {args.ss_id} ({kwp} kWp), {args.year}; days measuring under "
      f"{args.min_daily_energy * kwp:.2f} kWh are left out of the daily energy error.\n")
print("Error in a day's energy (median, % of the energy measured):\n")
print(table("daily"))
print("\nHalf-hourly error (mean absolute error, % of capacity):\n")
print(table("half-hourly"))
