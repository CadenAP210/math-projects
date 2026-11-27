# Data sources

`hourly.csv` has one row per hour from 1 January 2022 to 25 November 2026 (42,960 hours), keyed by the UTC start
of the hour. `scripts/fetch_data.py` builds it; the raw downloads go to `data/raw/`, which git ignores.

- `demand_mwh` and `fpl_dayahead_mwh` are Florida Power & Light's hourly demand and its own day-ahead demand
  forecast, from the U.S. Energy Information Administration's Hourly Electric Grid Monitor (form EIA-930),
  using the half-year bulk files at eia.gov/electricity/gridmonitor. EIA data is in the public domain.
- `temp_c` is the observed 2 m air temperature in Miami from the Open-Meteo historical weather API (ERA5
  reanalysis). `temp_fc_c` is the temperature forecast for the same hour as issued the day before, from
  Open-Meteo's previous-runs API. Open-Meteo data is licensed CC BY 4.0: "Weather data by Open-Meteo.com".

The demand column is stored as published. The page and the models clean it in `fcast/data.py`, which fills
740 missing hours and replaces 29 obvious glitches. The `raw` field keeps the original values.
