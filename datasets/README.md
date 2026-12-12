# Datasets

## `aemo-nsw-daily.csv`

Daily operational electricity demand for New South Wales, 1 January 2022 to 31 December 2025
(1,461 days). Columns: `date` and `demand_gwh`, the total demand for that day in gigawatt-hours.

Built by `python scripts/fetch_aemo_nsw.py` from AEMO's monthly 5-minute price and demand files for
region `NSW1`. Each interval's demand in MW is multiplied by the interval length and summed by day.
`SETTLEMENTDATE` marks the end of an interval, so the interval ending at midnight counts towards the
previous day.

**Source and attribution:** Australian Energy Market Operator (AEMO), *Aggregated price and demand
data*,
<https://aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data>.
AEMO is the author of the underlying data. AEMO permits use of its published material for any
purpose with accurate attribution
([copyright permissions](https://www.aemo.com.au/privacy-and-legal-notices/copyright-permissions)).
This file is a daily aggregation of that data. The MIT licence of this repository does not apply
to it.

## `sydney-temperature-daily.csv`

Daily air temperature at 2 m over central Sydney (33.87 S, 151.21 E), 1 January 2022 to
31 December 2025 (1,461 days, the same days as the demand file). Columns: `date`, and the daily
mean, maximum and minimum in degrees Celsius (`tmean_c`, `tmax_c`, `tmin_c`), with days in Sydney
time. Only `tmean_c` is used. Sydney stands in for the whole state, since about two thirds of NSW
lives there.

Built by `python scripts/fetch_weather.py` from the Open-Meteo historical weather API, which serves
the ERA5-Land reanalysis on a 0.1 degree grid. Reanalysis blends weather observations with a
weather model, so these are modelled values for a grid cell, not readings from one station.

**Source and attribution:** weather data by [Open-Meteo.com](https://open-meteo.com/), licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Underlying data: J. Muñoz-Sabater
et al., *ERA5-Land: a state-of-the-art global reanalysis dataset for land applications*, Earth
System Science Data 13, 4349-4383 (2021), produced by ECMWF for the Copernicus Climate Change
Service. This file is a subset of that data. The MIT licence of this repository does not apply to
it.
