from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from forecastlab.data import load_dates
from forecastlab.models import make_model
from forecastlab.weather import (
    degree_days,
    features_for_origin,
    load_temperatures,
    seasonal_normal,
)

ROOT = Path(__file__).resolve().parents[1]


def days(start: date, n: int) -> list[date]:
    return [start + timedelta(days=i) for i in range(n)]


def test_degree_days():
    dd = degree_days(np.array([10.0, 18.0, 25.5]))
    assert dd.tolist() == [[8.0, 0.0], [0.0, 0.0], [0.0, 7.5]]


def test_seasonal_normal_averages_the_same_time_of_year_and_wraps_the_new_year():
    history_dates = days(date(2022, 1, 1), 365)
    history = np.zeros((365, 2))
    history[:, 0] = np.arange(365)  # a distinct value per day of the year
    jan1 = seasonal_normal(history, history_dates, [date(2023, 1, 1)], window=1)
    # Neighbours of 1 January are 31 December (index 364), 1 January (0) and 2 January (1).
    assert jan1[0, 0] == pytest.approx((364 + 0 + 1) / 3)
    mid = seasonal_normal(history, history_dates, [date(2023, 7, 1)], window=0)
    assert mid[0, 0] == history_dates.index(date(2022, 7, 1))


def test_seasonal_normal_needs_history_near_the_target():
    with pytest.raises(ValueError):
        seasonal_normal(np.zeros((30, 2)), days(date(2022, 1, 1), 30), [date(2022, 7, 1)])


@pytest.fixture
def series():
    dates = days(date(2022, 1, 1), 800)
    t = np.arange(800)
    temps = 18 + 6 * np.sin(2 * np.pi * t / 365.25) + np.random.default_rng(0).normal(0, 2, 800)
    return temps, dates


def test_actual_scenario_is_the_observed_degree_days(series):
    temps, dates = series
    rows = features_for_origin(temps, dates, 760, 28, "actual")
    assert rows.shape == (788, 2)
    np.testing.assert_array_equal(rows, degree_days(temps[:788]))


@pytest.mark.parametrize("scenario", ["normal", "week-ahead"])
def test_history_is_observed_and_the_future_after_the_first_week_ignores_actual_weather(series, scenario):
    temps, dates = series
    origin, horizon = 760, 28
    rows = features_for_origin(temps, dates, origin, horizon, scenario)
    np.testing.assert_array_equal(rows[:origin], degree_days(temps[:origin]))
    # Change every temperature from the origin on: rows the scenario must not peek at stay the same.
    changed = temps.copy()
    changed[origin:] += 15
    again = features_for_origin(changed, dates, origin, horizon, scenario)
    blind_from = origin if scenario == "normal" else origin + 7
    np.testing.assert_array_equal(rows[blind_from:], again[blind_from:])
    if scenario == "week-ahead":
        np.testing.assert_array_equal(rows[origin : origin + 7], degree_days(temps[origin : origin + 7]))
        assert not np.array_equal(rows[origin : origin + 7], again[origin : origin + 7])


def test_unknown_scenario_and_short_data(series):
    temps, dates = series
    with pytest.raises(ValueError):
        features_for_origin(temps, dates, 760, 28, "tomorrow")
    with pytest.raises(ValueError):
        features_for_origin(temps, dates, 790, 28, "actual")


def test_weather_rows_work_as_a_model_calendar(series):
    temps, dates = series
    y = 150 + 2 * degree_days(temps).sum(axis=1)
    rows = features_for_origin(temps, dates, 760, 14, "normal")
    pred = make_model("ridge-lags", calendar=rows).fit(y[:760]).predict(14)
    assert pred.shape == (14,) and np.all(np.isfinite(pred))


def test_committed_temperatures_cover_the_demand_series():
    dates = load_dates(ROOT / "datasets" / "aemo-nsw-daily.csv")
    temps = load_temperatures(ROOT / "datasets" / "sydney-temperature-daily.csv", dates)
    assert len(temps) == len(dates) == 1461
    assert 0 < temps.min() < temps.max() < 40


def test_missing_dates_are_reported(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("date,tmean_c\n2022-01-01,20.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no temperature"):
        load_temperatures(path, [date(2022, 1, 1), date(2022, 1, 2)])
