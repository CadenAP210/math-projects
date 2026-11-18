# Tide predictor from harmonic analysis

Predicts the tide at Key West, Florida (NOAA station 8724580) from three years of hourly water levels, and checks the
result against NOAA's published harmonic constants, NOAA's official predictions and a year of gauge readings the model
never saw.

The tide is modelled as a sum of cosines whose frequencies come from astronomy:

```
h(t) = Z₀ + Σᵢ fᵢ(t) Hᵢ cos(Vᵢ(t) + uᵢ(t) − κᵢ)
```

- **V** is the constituent's equilibrium argument: an integer combination of the mean sun's hour angle and the mean
  longitudes of the moon, sun, lunar perigee and solar perigee (Schureman's convention, which NOAA uses).
- **f** and **u** are the node factor and phase correction for the 18.61-year precession of the moon's orbit.
- **H** (amplitude) and **κ** (Greenwich phase lag) are the unknowns.

Expanding the cosine makes the model linear in `Hᵢ cos κᵢ` and `Hᵢ sin κᵢ`, so fitting is a single linear
least-squares problem. It is solved with Householder QR written from scratch, which avoids the normal equations and the
squaring of the condition number that comes with them.

## Results

Trained on 2021–2023 (26,280 hours, no gaps), 37 constituents. 2024 was held out entirely.

| Check | Result |
|---|---|
| NOAA's own constants run through this code's astronomy, vs NOAA's official hourly predictions (Jan 2024) | **2.0 mm RMS, 3.3 mm max** |
| High and low tide times, same comparison (119 turning points) | **within 3 minutes** |
| Main constituents (M2, K1, O1, S2, N2) fitted from data vs NOAA's published constants | **within 2 mm and 0.6°** |
| This fit vs the gauge, all of 2024 | **7.5 cm RMS** |
| NOAA's official prediction vs the gauge, all of 2024 | 17.1 cm RMS |
| This fit vs NOAA's prediction, mean level removed | 2.3 cm RMS |

Why does the fit beat NOAA's official prediction? NOAA predicts around mean sea level for the 1983–2001 datum epoch.
The fit measures the mean level of 2021–2023, which is **15.9 cm higher**. Once that offset is removed, the two
predictions agree to 2.3 cm, and nearly all of that difference is in the weather-driven seasonal terms (SA, SSA), which
NOAA fits from 20 years of monthly means.

The full amplitude and phase table is in [`results/comparison.md`](results/comparison.md).

![Hindcast, first week of 2024](results/hindcast.png)

What the astronomy can't explain is weather. The two largest positive residuals in 2024 fall on the dates
Hurricane Helene (26 September, +34 cm) and Hurricane Milton (9 October, +23 cm) passed through the Gulf of Mexico:

![Residuals for 2024](results/residuals.png)

## Stretch goal: surge model and flood alert

The model includes the shallow-water constituents (M4, MS4, MN4, M6, M8, S4, S6, MK3, 2MK3, M3, 2SM2). On top of
the tide sits a surge model, `tides/weather.py`, fitted by least squares to the training residual (gauge minus tide).
It uses the gauge's own anemometer and barometer:

- **Pressure** relative to 1013.25 hPa, now and smoothed over 24 hours. The two coefficients sum to **−0.91 cm per
  hPa**. A sea in hydrostatic balance (the inverse barometer) would give −0.99, and nothing in the fit was told that.
- **Wind stress** ∝ |U|U, split east and north, through causal exponential filters with 6, 24 and 72-hour memory.
  The sea needs days to set up, so a constant wind keeps raising the water for about three days.

On held-out 2024 it explains 20% of the residual variance (7.5 → 6.7 cm RMS). It reproduces the timing and shape of
Hurricanes Helene and Milton, including the drop after Milton when the wind swung offshore, but it peaks lower
(22 cm vs 34 cm for Helene):

![Surge model through Helene and Milton](results/surge.png)

The flood alert (`tides/flood.py`) compares each high tide against NOAA/NWS flood stages, converted from the station
datum to MLLW (minor flooding at Key West is 88.6 cm above MLLW). Each scheme is scored day by day over 2024, and none
of them sees the day it is forecasting. The anomaly is the mean unexplained water level over the 24 hours before the
day starts. That window was chosen before scoring; the other windows are in [`results/flood.md`](results/flood.md).

| Forecast | Flood days caught (of 34) | Missed | False alarms |
|---|---:|---:|---:|
| Tide alone | 15 | 19 | 0 |
| Tide + wind and pressure | 22 | 12 | 11 |
| Tide + last day's anomaly | 27 | 7 | 5 |
| Tide + anomaly + wind and pressure | **28** | **6** | **3** |

Caveat: the hindcast uses the wind that was actually measured, which stands in for a perfect weather forecast. The
web page runs the same model live: it reads the gauge's last three days of water level, wind and pressure from NOAA,
holds the current weather steady, and checks the next three days of high tides. A what-if mode takes wind, pressure
and anomaly from sliders. It warns when the wind is stronger than anything in the training record, because a linear
model fitted to ordinary weather says nothing reliable about a hurricane's track.

### The Rayleigh criterion

Two frequencies can only be separated when the record lets one drift a full cycle past the other:
`|ω₁ − ω₂| · L ≥ 360°`. K2 and S2 differ by 0.082°/h and need 183 days of data; SA needs a full year to separate from
the mean level. `fit_auto` keeps every constituent the record can resolve, in priority order. On the web page you can
shorten the record and watch what this costs on the held-out year:

| Record | Constituents | Held-out RMS |
|---|---:|---:|
| 2 weeks | 16 | 13.4 cm |
| 1 month | 24 | 13.1 cm |
| 3 months | 25 | 17.4 cm |
| 6 months | 29 | 13.5 cm |
| 1 year | 37 | 7.9 cm |
| 3 years | 37 | 7.5 cm |

Three months does worse than one because neither can resolve the seasonal cycle. The window's mean level, which here is
autumn's, gets applied to the whole year, and in autumn the mean level happens to be far from its annual average.

## Two things that took debugging

1. **Matching NOAA to the millimetre.** The first version reproduced NOAA's predictions only to 7 mm. A spectrum of the
   error put it in the diurnal band and in a 13.7-day ripple. Two causes accounted for most of it:
   - The model left out M1, whose amplitude is 4 mm.
   - NOAA holds f and u fixed for each calendar year at their mid-year values, rather than letting them vary
     continuously.

   `equilibrium(..., nodal="yearly")` now follows NOAA's convention, and `"continuous"` is still available.
2. **Schureman's exact node factors.** The truncated cosine series for f and u is accurate, but swapping in the exact
   spherical-trigonometry formulas (with I, ν, ξ, ν′, 2ν″) first made things worse. Comparing u against the series
   showed ν and ξ coming out exactly twice their true size: the half-angle from Napier's analogies had been applied
   twice.

## Run it

```bash
pip install numpy pytest matplotlib certifi
python -m pytest -q                      # 36 tests; fixtures are saved NOAA responses, no network needed
python scripts/analyze.py                # downloads to data/ (cached), writes results/ and web/data/
python -m tides 2025-12-25 --days 2      # high and low tides from the saved fit
```

To get the web page, serve the repository root (`python3 -m http.server`) and open `19-tide-predictor/web/`. The page
runs this package in the browser with Pyodide. Key West's data ships with the page. Any other NOAA station is fetched
live: the page fits three years of data and tests on the following year.

## Layout

| File | What it does |
|---|---|
| `tides/astro.py` | 38 constituents, equilibrium arguments V, Schureman node factors f and u |
| `tides/linalg.py` | Householder QR and least squares |
| `tides/harmonic.py` | `fit`, `fit_auto` (Rayleigh selection), `TideModel.predict / components / derivative` |
| `tides/extrema.py` | High and low tides as roots of dh/dt, bracketed on a 6-minute grid and refined by bisection |
| `tides/surge.py` | Storm-surge events in the residual |
| `tides/weather.py` | Wind stress and pressure features, causal filters, the linear surge model |
| `tides/flood.py` | Flood stages, alert levels, persistence anomaly, hit/miss/false-alarm scoring |
| `tides/noaa.py` | NOAA CO-OPS client; every request pins UTC, MLLW and metric units |
| `tides/cli.py` | Command-line tide table |
| `web/` | The browser demo (`bridge.py` is the Python side) |

All times inside the code are hours since 1970-01-01 UTC. Local time appears only at display, which is the project
slide's main pitfall (mixed time zones and datums) designed out.

Reference: Schureman, *Manual of Harmonic Analysis and Prediction of Tides* (1958); Pugh, *Tides, Surges and Mean
Sea-Level*.
