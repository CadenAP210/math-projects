# Flood alerts on the held-out year

A day counts as a flood day when the gauge reaches NWS minor flood stage (88.6 cm above MLLW) at any hour. Each scheme predicts every hour of the year; a predicted flood day is one where the prediction crosses the same line. The anomaly is the mean residual over the window before the day starts (UTC), so no scheme sees the day it is forecasting. The weather surge uses the wind and pressure that were actually measured, which stands in for a perfect weather forecast.

| Scheme | Flood days caught | Missed | False alarms | Detection rate | False-alarm ratio |
|---|---:|---:|---:|---:|---:|
| Tide only | 15 | 19 | 0 | 44% | 0% |
| Tide + weather surge | 22 | 12 | 11 | 65% | 33% |
| Tide + last 24 h anomaly | 27 | 7 | 5 | 79% | 16% |
| Tide + last 24 h anomaly + weather surge | 28 | 6 | 3 | 82% | 10% |
| Tide + last 72 h anomaly | 26 | 8 | 7 | 76% | 21% |
| Tide + last 72 h anomaly + weather surge | 30 | 4 | 7 | 88% | 19% |
| Tide + last 168 h anomaly | 27 | 7 | 5 | 79% | 16% |
| Tide + last 168 h anomaly + weather surge | 28 | 6 | 7 | 82% | 20% |
