# Tomorrow's load

Day-ahead forecasts of Florida Power & Light's hourly electricity demand, written from scratch in NumPy and
scored on a full year against what actually happened and against FPL's own published forecast. The package
`fcast` covers:

- autocorrelation and partial autocorrelation, the ADF and KPSS tests, and Ljung–Box;
- AR(p) fitted two ways, by Yule–Walker (the Durbin–Levinson recursion) and by least squares;
- additive and multiplicative Holt–Winters with a damped trend, written as a state-space model and fitted by
  Nelder–Mead, either to next-hour error or to the error 16 to 39 hours ahead;
- seasonal ARIMA with regressors, written in state-space form, with the exact likelihood from a Kalman
  filter, fitted by BFGS;
- walk-forward validation, MASE, interval coverage with day-level confidence intervals, interval scores, and
  ranges recalibrated from each model's own recent misses;
- the stretch goals: a harmonic regression with daily, weekly and yearly Fourier terms plus temperature and
  ARMA errors, and gradient-boosted trees with quantile loss.

Open the demo by serving the repository root (`python3 serve.py`) and going to
<http://127.0.0.1:8765/22-forecasting/web/>. The page runs this package in the browser with Pyodide. You can
scroll through any two weeks of demand and temperature, difference the series and watch the correlogram and
the stationarity tests change, refit Holt–Winters and seasonal ARIMA for any day of the test year, and click
any day on a calendar to see every model's forecast against what happened.

```
fcast/
  acf.py          autocovariance by FFT, Durbin–Levinson, PACF, Ljung–Box, ADF (MacKinnon 2010 values), KPSS
  ar.py           Yule–Walker and least-squares AR, AIC order choice, ψ weights
  optim.py        Nelder–Mead, BFGS with a backtracking line search
  holtwinters.py  ETS-form Holt–Winters, fitting, closed-form and simulated intervals
  arima.py        seasonal ARIMA in Harvey's state-space form, Kalman likelihood, forecasting
  gbm.py          histogram gradient boosting, squared and pinball loss
  calendar.py     Florida local time from the DST rule, US holidays, Fourier terms
  data.py         loading and cleaning the hourly series
  models.py       the forecasters used in the walk-forward test
  metrics.py      MASE, MAPE, RMSE, coverage, interval score
  evaluate.py     scoring walk-forward runs, rolling recalibration of the ranges
scripts/fetch_data.py    downloads EIA-930 demand and Open-Meteo temperatures
scripts/walkforward.py   the year of daily forecasts (about 10 minutes on 8 cores)
scripts/analyze.py       every number in this README; writes results/ and the page's data/web/
web/                     the page: index.html, app.css, main.js, and bridge.py (the Python entry points)
tests/                   32 tests
```

`python3 -m pytest tests` runs the tests (about 10 seconds). statsmodels, SciPy and LightGBM are used only as
references in the tests and in `analyze.py`.

## The data

FPL's hourly demand and its day-ahead demand forecast come from the EIA-930 Hourly Electric Grid Monitor,
1 January 2022 to 25 November 2026: 42,960 hours. Mean demand is 16,555 MWh, the low is 7,807 and the record is
29,959 MWh at 4 p.m. on 17 August 2026, when Miami was at 32.9 °C. Temperatures come from Open-Meteo: ERA5 for
what happened, and the GFS run from the day before for what a forecaster would have had. That forecast has an
RMSE of 2.0 °C. Hourly temperature and demand correlate at 0.71.

740 hours are missing and 29 are glitches (one-hour spikes and dropouts to near zero). Both are filled from
the same hour a week earlier. A run of up to 12 hours counts as a glitch only if it sits more than 40% away
from the usual level for that hour and starts or ends with a jump that the time of day doesn't explain. My
first rule looked only at distance from the usual level, and it flagged the February 2026 cold snap. That cold
snap was real demand, and this rule keeps it.

## 1. Making the series stationary

On log demand over the training years, KPSS is 3.90 against a 5% critical value of 0.46, so the level drifts.
The autocorrelation is 0.976 at one hour, 0.965 at a day and 0.890 at a week. Subtracting the same hour
yesterday brings KPSS to 0.012 and ADF to −26.2, so both tests now agree the series is stationary. The lag-24
autocorrelation falls to 0.024. Differencing once more at one hour adds nothing useful: it leaves a lag-24
autocorrelation of −0.28, which is a sign of over-differencing.

## 2. Yule–Walker against least squares

On the day-differenced log series, AIC picks an AR(70). Fitted both ways, the coefficients differ by at most
0.011 and typically by 0.0009. The innovation standard deviations are 0.01898 and 0.01886, and both fits are
stationary. The largest weights are at lags 1, 24 and 25 (+1.21, −0.56, +0.65), which is the multiplicative
seasonal pattern a seasonal ARIMA builds in directly.

## 3. Holt–Winters

Fitted the textbook way, to next-hour error, on the 8 weeks before the test year, every version puts nearly all
its weight on the newest reading (α between 0.97 and 1.00). That's the best choice for the next hour. For a
forecast made a day ahead it is the wrong one, because the uncertainty compounds over 39 steps: the additive
model's standard deviation at 39 hours is 5,552 MWh in closed form (5,555 by simulation). Fitting the same
models to their 16-to-39-hour error instead gives α around 0.14 (0.138 for 16 August 2026) and much narrower ranges.

## 4. Seasonal ARIMA through a Kalman filter

Over 24 orders fitted on 4 weeks of log demand (16.6 s in all), AIC picks ARIMA(3,0,2)(0,1,1)[24] with a
log-likelihood of 1353.56. Ljung–Box on its innovations still rejects at 48 lags (Q = 108.7). Four weeks of
hourly data have more structure than a short ARMA captures, the weekly cycle above all.

statsmodels computes the same likelihood at these estimates to 1e-12. Its own optimizer, from its default
start, stops at 1347.06. Started from these estimates, it stays at 1353.56. The walk-forward test uses the
smaller ARIMA(2,0,1)(0,1,1)[24] to keep the year of refits fast.

## 5. A year of forecasts

Every morning at 09:00 from 25 November 2025 to 24 November 2026 (365 days, 8,755 forecast hours), each model
forecast every hour of the next day, 16 to 39 hours ahead, using only data available at 09:00. MASE divides the
average miss by 794 MWh, the average change from one day to the next at the same hour over the training
years. "Same hour yesterday" scores 1.41 rather than about 1 because at 09:00 most of today hasn't happened,
so for most hours it has to copy the day before yesterday.

| Model | MASE | Average miss | 80% range caught | 95% caught | 80% width |
|---|---|---|---|---|---|
| Same hour, latest day seen | 1.409 | 6.53% | 78.8% (76.2–81.4) | 93.8% | 3,452 MWh |
| Same hour last week | 1.986 | 9.55% | 78.8% | 93.4% | 4,958 MWh |
| Holt–Winters additive, daily, next-hour fit | 1.998 | 9.72% | 98.1% | 99.4% | 13,326 MWh |
| Holt–Winters additive, weekly, next-hour fit | 2.025 | 9.89% | 99.3% | 100.0% | 12,232 MWh |
| Holt–Winters multiplicative, weekly, next-hour fit | 1.862 | 8.82% | 98.4% | 99.8% | 11,328 MWh |
| Holt–Winters additive, day-ahead fit | 1.595 | 7.51% | 73.1% | 91.1% | 3,406 MWh |
| Holt–Winters multiplicative, day-ahead fit | 1.623 | 7.64% | 71.1% | 89.8% | 3,288 MWh |
| Seasonal ARIMA(2,0,1)(0,1,1)[24] | 1.535 | 7.27% | 76.4% (73.5–79.3) | 90.5% | 3,546 MWh |
| Harmonic regression + temperature | 1.594 | 7.26% | 67.1% | 85.1% | 2,979 MWh |
| Gradient-boosted trees + temperature | 1.027 | 4.72% | 65.9% | 86.9% | 2,034 MWh |
| FPL's published day-ahead forecast | 0.671 | 3.10% | – | – | – |

The coverage intervals in brackets treat each forecast day as one observation, because misses within a day
move together.

What the table shows:

- Next-hour fitting ruins Holt–Winters for this job. Ranges more than three times too wide catch 98–99% when they
  promise 80%. Fitting to the day-ahead error cuts the average miss from 8.8% to 7.6% and is better on 57% of
  days.
- Without temperature, nothing beats "same hour, latest day seen" on accuracy. Holt–Winters and ARIMA have
  ARIMA matches its interval score (7.36 against 7.37) and beats it in July and December, but over the year
  the naive rule's 6.5% average miss beats every model that ignores the weather.
- The boosted trees are the best of mine and still lose to FPL. They miss by 4.7% against FPL's 3.1%,
  and are better on only 27% of days (difference 1.6 points, ±0.3). They see one temperature grid point in
  Miami and under four years of history.
- Most models' ranges are too narrow. Only the naive rules and ARIMA come within reach of 80%.

### Calibrated ranges

The fix is a rolling split-conformal step that needs no refitting. Each morning, take the model's own relative
misses (actual ÷ forecast − 1) from the previous 8 weeks of forecast days that are already over, and set the
80% range from their 10th and 90th percentiles around today's forecast. The first 14 days keep each model's
own ranges.

| Same forecasts, calibrated ranges | 80% caught | 95% caught | 80% width |
|---|---|---|---|
| Same hour, latest day seen | 79.0% (76.4–81.6) | 93.9% | 3,412 MWh |
| Holt–Winters multiplicative, day-ahead fit | 78.5% (75.8–81.2) | 94.6% | 4,039 MWh |
| Seasonal ARIMA | 78.5% (75.9–81.1) | 93.3% | 3,622 MWh |
| Harmonic regression | 75.9% (73.2–78.6) | 92.4% | 3,508 MWh |
| Gradient-boosted trees | 77.7% (75.2–80.2) | 93.2% | 2,336 MWh |
| FPL's forecast | 80.1% (78.7–81.6) | 94.5% | 1,652 MWh |

Every 80% range now catches between 76% and 80%, and FPL's forecast, which comes with no ranges at all, gets
honest ones too.

## Stretch goals: when the simple models win

The spec asks when the simple models win. On average accuracy, against these boosted trees, they mostly
don't. The trees were retrained on the last 3, 6, 12 and 24 months only and scored on every third test day.
They reach MASE 1.18 with 3 months of history and 1.00 with a year, against 1.55 to 1.59 for the harmonic
regression, Holt–Winters and ARIMA on the same days. More than a year of history doesn't help (1.05 with two
years, 1.06 with all 3.9). Demand grows each year, so older years describe a smaller system than the one being forecast.

The simple models win in two places. The first is extreme weather. In the cold snap the harmonic regression
misses by 17.2% and the trees by 20.6%, because a linear heating term extends past the training range and a
tree can't. The second is cost: a
Holt–Winters fit takes about a second, against nine minutes for a year of tree refits.

By month, the boosted trees beat "same hour yesterday" in every month. Their worst month is February (MASE
1.64), because of the cold snap. From 31 January to 4 February 2026, Miami dropped to 2.3 °C. The trees
missed by 20.6% on average, the other models by 17–28%, and FPL by 4.6%. The coldest hour in the trees'
training data was 4.5 °C, and trees can't extrapolate beyond the values they have seen. The harmonic regression's worst days are those cold days and the day after Thanksgiving (20.1%). It
uses a 26-week window, so it sees each holiday at most once and can't learn the holiday effect. On the year's
12 holidays it misses by 8.1%, the trees by 5.1% and FPL by 3.7%.

Every model, FPL's included, makes its largest errors between 3 and 5 p.m., when air conditioning load peaks.

## Sources

Rob Hyndman and George Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. Andrew Harvey,
*Forecasting, Structural Time Series Models and the Kalman Filter*. James MacKinnon, "Critical values for
cointegration tests" (2010). Data: see `data/ATTRIBUTION.md`.
