# Data sources

`scripts/fetch_data.py` downloads everything here. The raw downloads go to `data/raw/`, which git ignores.

- `weather_miami.csv` (2001 to 2025) and `weather_davie.csv` (2017 to 2024) are hourly sunlight, temperature
  and wind from NASA's POWER project (power.larc.nasa.gov), hourly API, community "RE". Columns are
  `ALLSKY_SFC_SW_DWN`, `ALLSKY_SFC_SW_DNI`, `ALLSKY_SFC_SW_DIFF`, their clear-sky versions, `T2M` and `WS10M`,
  keyed by the UTC start of the hour. POWER data comes from the NASA Langley Research Center POWER Project,
  funded through the NASA Earth Science Directorate Applied Science Program. The Miami point (25.75, −80.33) is
  a neighbourhood in southwest Miami-Dade, not an address.
- `pvdaq_10723.csv` and `pvdaq_11242.csv` are daily energy from two residential systems in Broward County,
  from the U.S. Department of Energy's PV Data Acquisition (PVDAQ) public dataset, hosted by NREL in the Open
  Energy Data Initiative's S3 bucket (`oedi-data-lake/pvdaq`). Both originally came from PVOutput.org. Their
  `_metadata.json` files are copied unchanged.
- `load_miami.csv` is the hourly electricity use of a typical single-family detached home in Miami-Dade County
  from NREL's ResStock 2021 release 1 (End-Use Load Profiles for the U.S. Building Stock, actual 2018
  weather), aggregated by county and building type. `critical_kwh` adds the refrigerator, freezer, interior lighting, plug loads and fan end uses.
- Rates are typed in `sunplan/tariff.py` from FPL's residential rate sheet effective January 2026 and the on-peak
  hours in tariff sheet 8.203 (RTR-1), both from fpl.com/rates.
- `tests/noaa_reference.json` holds 2,400 sun positions and sunrise, noon and sunset times computed by NOAA's
  Global Monitoring Laboratory solar calculator (gml.noaa.gov/grad/solcalc), by running its JavaScript in its
  own page in a headless browser (`scripts/noaa_reference.mjs`).

NASA POWER, PVDAQ, ResStock and NOAA data are U.S. government works.
