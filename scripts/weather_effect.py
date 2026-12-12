"""Does temperature help, and how much of that could a real forecast use?

    python scripts/weather_effect.py --csv datasets/aemo-nsw-daily.csv \
        --weather datasets/sydney-temperature-daily.csv --initial 731

Backtests each lag model with holiday features (the current best set-up) and then adds heating and
cooling degree days under the scenarios in `forecastlab.weather`: actual temperatures (an upper bound),
actual for the first week then the seasonal normal, and the seasonal normal throughout. Reports MAE over
all forecast days, over the first week and the rest of each 28-day window, and over the tenth of forecast
days whose temperature was furthest from 18 degrees C, plus the paired fold-by-fold change against
holidays alone.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from forecastlab.backtest import origins
from forecastlab.calendar import holiday_flags
from forecastlab.data import load_csv, load_dates
from forecastlab.models import make_model
from forecastlab.weather import (
    BASE_C,
    WEEK,
    degree_days,
    features_for_origin,
    load_temperatures,
    seasonal_normal,
)

MODELS = ("ridge-lags", "gbm-lags")
NORMALS_THROUGHOUT = "normals-throughout"
SETUPS = (
    ("holidays only", None),
    ("+ temperature, actual (upper bound)", "actual"),
    ("+ temperature, actual for 7 days then normal", "week-ahead"),
    ("+ temperature, seasonal normal", "normal"),
    # Diagnostic: seasonal normals in the training rows too, so the model never sees real weather.
    ("+ seasonal normal in training as well (diagnostic)", NORMALS_THROUGHOUT),
)


def weather_rows(temps, dates, origin, horizon, scenario):
    if scenario == NORMALS_THROUGHOUT:
        return seasonal_normal(degree_days(temps[:origin]), dates[:origin], dates[: origin + horizon])
    return features_for_origin(temps, dates, origin, horizon, scenario)


def run(name, y, holidays, temps, dates, scenario, horizon, initial, step):
    """Absolute errors, day index, fold and step-ahead of every forecast day."""
    errs, days, folds, steps = [], [], [], []
    for fold, origin in enumerate(origins(len(y), horizon, initial, step)):
        calendar = holidays[: origin + horizon]
        if scenario is not None:
            weather = weather_rows(temps, dates, origin, horizon, scenario)
            calendar = np.hstack([calendar, weather])
        pred = make_model(name, calendar=calendar).fit(y[:origin]).predict(horizon)
        errs.append(np.abs(y[origin : origin + horizon] - pred))
        days.append(np.arange(origin, origin + horizon))
        folds.append(np.full(horizon, fold))
        steps.append(np.arange(1, horizon + 1))
    return tuple(np.concatenate(a) for a in (errs, days, folds, steps))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--weather", type=Path, required=True)
    parser.add_argument("--region", default="NSW")
    parser.add_argument("--initial", type=int, default=730)
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument("--step", type=int, default=28)
    args = parser.parse_args()

    y = load_csv(args.csv)
    dates = load_dates(args.csv)
    holidays = holiday_flags(dates, region=args.region)
    temps = load_temperatures(args.weather, dates)

    distance = np.abs(temps - BASE_C)
    forecast_days = np.concatenate(
        [np.arange(o, o + args.horizon) for o in origins(len(y), args.horizon, args.initial, args.step)]
    )
    extreme_cut = np.quantile(distance[forecast_days], 0.9)
    extreme = distance >= extreme_cut

    print(
        "| Model | Features | MAE, all days | Days 1-7 | Days 8-28 "
        f"| {int(extreme[forecast_days].sum())} most extreme-temperature days |"
    )
    print("| --- | --- | --- | --- | --- | --- |")
    notes = []
    for name in MODELS:
        fold_mae = {}
        for label, scenario in SETUPS:
            err, day, fold, ahead = run(
                name, y, holidays, temps, dates, scenario, args.horizon, args.initial, args.step
            )
            first = ahead <= WEEK
            print(
                f"| {name} | {label} | {err.mean():.2f} | {err[first].mean():.2f} | {err[~first].mean():.2f} "
                f"| {err[extreme[day]].mean():.2f} |"
            )
            fold_mae[label] = np.array([err[fold == f].mean() for f in np.unique(fold)])
        for label, _ in SETUPS[1:]:
            diff = fold_mae[label] - fold_mae[SETUPS[0][0]]
            se = diff.std(ddof=1) / np.sqrt(len(diff))
            notes.append(
                f"{name} {label}: MAE change {diff.mean():+.2f} (paired standard error {se:.2f}), "
                f"better in {int((diff < 0).sum())} of {len(diff)} folds"
            )
    print()
    print(f"Extreme-temperature days: mean temperature at least {extreme_cut:.1f} degrees C from {BASE_C:g}.")
    print("\n".join(notes))


if __name__ == "__main__":
    main()
