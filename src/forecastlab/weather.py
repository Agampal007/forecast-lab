"""Temperature features for daily electricity demand.

Demand rises when it is hot (air conditioning) and when it is cold (heating), so temperature enters
the models as heating and cooling degree days: how far the day's mean temperature is below or above a
fixed base of 18 degrees C, a common convention for degree days (fixed before testing, not tuned).

Unlike holidays, the weather is not known in advance. A forecast made at an origin can use the
temperatures observed before it, but for the days it predicts it needs a stand-in. `features_for_origin`
builds the feature rows a forecast made at `origin` is allowed to see, under one of three scenarios:

- ``actual``: the observed temperatures, as if the weather forecast were perfect. An upper bound on what
  temperature can add, not a forecast anyone could make.
- ``week-ahead``: observed temperatures for the first 7 forecast days, the seasonal normal after. Still
  optimistic, since a real week-ahead forecast has errors, but closer to what is available.
- ``normal``: the seasonal normal for every forecast day: the average degree days of the same time of
  year in the data before the origin. Needs nothing beyond the history.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np

BASE_C = 18.0
FEATURE_NAMES = ("heating_degree_days", "cooling_degree_days")
SCENARIOS = ("actual", "week-ahead", "normal")
WEEK = 7


def load_temperatures(path: str | Path, dates: Sequence[date], column: str = "tmean_c") -> np.ndarray:
    """Daily mean temperatures from a CSV with `date` and `column`, aligned with `dates`."""
    by_day: dict[date, float] = {}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            by_day[date.fromisoformat(row["date"])] = float(row[column])
    missing = [d for d in dates if d not in by_day]
    if missing:
        raise ValueError(f"{path}: no temperature for {len(missing)} dates, first {missing[0]}")
    temps = np.array([by_day[d] for d in dates])
    if not np.all(np.isfinite(temps)):
        raise ValueError(f"{path}: temperatures must be finite")
    return temps


def degree_days(temps: np.ndarray, base: float = BASE_C) -> np.ndarray:
    """(n, 2) array: heating degree days max(0, base - t) and cooling degree days max(0, t - base)."""
    temps = np.asarray(temps, dtype=float)
    return np.column_stack([np.maximum(0.0, base - temps), np.maximum(0.0, temps - base)])


def _anniversaries(target: date, years: range) -> np.ndarray:
    """Day numbers of `target`'s date in each of `years` (29 February falls back to the 28th)."""
    out = []
    for year in years:
        try:
            out.append(target.replace(year=year).toordinal())
        except ValueError:
            out.append(date(year, 2, 28).toordinal())
    return np.asarray(out)


def seasonal_normal(
    history: np.ndarray, history_dates: Sequence[date], targets: Sequence[date], window: int = 7
) -> np.ndarray:
    """Mean degree days of the history days within `window` days of any anniversary of each target."""
    history = np.asarray(history, dtype=float)
    ordinals = np.array([d.toordinal() for d in history_dates])
    years = range(history_dates[0].year - 1, max(t.year for t in targets) + 2)
    out = []
    for target in targets:
        gaps = np.abs(ordinals[:, None] - _anniversaries(target, years)[None, :]).min(axis=1)
        near = gaps <= window
        if not near.any():
            raise ValueError(f"no history within {window} days of {target:%d %b}; need a year of data")
        out.append(history[near].mean(axis=0))
    return np.asarray(out)


def features_for_origin(
    temps: np.ndarray, dates: Sequence[date], origin: int, horizon: int, scenario: str
) -> np.ndarray:
    """Degree-day rows for indices 0 .. origin + horizon - 1, as a forecast made at `origin` sees them.

    Rows before `origin` are always the observed values. Rows from `origin` on follow `scenario`, and
    only `actual` and the first week of `week-ahead` read temperatures at or after `origin`.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {', '.join(SCENARIOS)}")
    end = origin + horizon
    if end > len(temps) or len(dates) < end:
        raise ValueError(f"need temperatures and dates up to index {end}")
    observed = degree_days(temps[:end])
    if scenario == "actual":
        return observed
    normal = seasonal_normal(observed[:origin], dates[:origin], dates[origin:end])
    rows = observed.copy()
    rows[origin:end] = normal
    if scenario == "week-ahead":
        known = min(end, origin + WEEK)
        rows[origin:known] = observed[origin:known]
    return rows
