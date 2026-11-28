# A roof in Miami

A home solar and battery planner for a single-family house in southwest Miami-Dade, written from scratch in
NumPy. The package `sunplan` covers:

- the sun's position (declination, hour angle, equation of time, refraction, sunrise and sunset), checked
  against 2,400 answers from NOAA's solar calculator;
- clear-sky sunlight from the Bird model, and sunlight on a tilted, turned panel from the Hay-Davies, Reindl
  and isotropic sky models, with glass reflection losses and the sun's angle averaged over each hour;
- a PV system model: cell temperature, temperature losses, an inverter efficiency curve with clipping;
- 24 years of NASA POWER hourly weather, and a comparison with two real rooftop systems nearby;
- Florida Power & Light's 2026 residential rates (tiers, base charge, minimum bill, the time-of-use rider,
  monthly net metering with year-end payout) and a net-billing case where exports earn 3¢;
- battery dispatch as a linear program for each month, solved by my own interior-point method whose normal
  equations are banded plus a dense border;
- yearly savings, NPV, payback and IRR, with a Monte Carlo over costs, price growth and weather years;
- both stretch goals: ray-cast shading from buildings and trees, and how long a battery keeps the
  essentials on in a hurricane outage.

Open the demo by serving the repository root (`python3 serve.py`) and going to
<http://127.0.0.1:8765/24-solar-planner/web/>. The page runs this package in the browser with Pyodide. You can
move the sun through any day of the year, pick a roof orientation on the map, schedule a battery for any month
of 24 years under each rate, drag trees and a neighbour's building around the lot, and replay the week after
Hurricane Irma with a battery of your choice.

```
sunplan/
  solarpos.py    Julian day, the NOAA/Meeus solar position, refraction, sunrise, noon and sunset
  irradiance.py  Bird clear sky, Erbs split, hour-averaged incidence, Hay-Davies/Reindl/isotropic, glass losses
  pv.py          cell temperature (SAPM), PVWatts DC model, inverter curve and clipping
  tariff.py      FPL RS-1 and RTR-1, on-peak hours and holidays, daylight time, monthly bills, net metering
  dispatch.py    the month's LP, banded-plus-border normal equations, Mehrotra interior-point method
  finance.py     cash flows, NPV, payback, IRR, Monte Carlo
  planner.py     a house: weather, load scaled to each year's heat, solar, annual bills
  shading.py     buildings and trees, ray casting, shade tables, sky view
  outage.py      the house running on panels and battery alone
  data.py        loading the CSVs
scripts/fetch_data.py        downloads NASA POWER, PVDAQ and ResStock
scripts/noaa_reference.mjs   collects reference answers from NOAA's calculator in a headless browser
scripts/analyze.py           every number in this README; writes results/ and the page's data/web/
web/                         the page: index.html, app.css, main.js, and bridge.py (the Python entry points)
tests/                       49 tests
```

`python3 -m pytest tests` runs the tests (about 10 seconds). SciPy's HiGHS solver and project 15's dense
interior-point method are used only as references in the tests.

## The sun

`solarpos.py` follows the low-precision theory that NOAA's calculator uses (Meeus, *Astronomical Algorithms*,
chapter 25): the sun's mean longitude and anomaly, the equation of centre, the obliquity of the ecliptic with
its nutation term, then declination, right ascension and the equation of time. I didn't trust my own reading of
the formulas, so `scripts/noaa_reference.mjs` opens NOAA's page in headless Chrome and calls its JavaScript
functions directly for 2,400 random times between 1990 and 2040 at six places, from Quito to Tromsø. The
largest disagreement in elevation is 1.5 × 10⁻¹⁰ degrees and in azimuth 1.2 × 10⁻⁹. Sunrise, solar noon and
sunset agree within 15 seconds, except for one sunset in Tromsø near the start of the midnight sun, 49 seconds
apart. There the sun skims the horizon, so a tiny change in where the iteration settles moves sunset by a lot.

The project's warning about confusing solar time with clock time shows up straight away in Miami. The city is
5.3° west of the 75° W meridian behind Eastern Standard Time, so the sun crosses due south 21 minutes after
noon EST before the equation of time is added. With it, solar noon wanders between 12:05 and 13:32 on the clock
through 2026, and for the eight months of daylight time it is past 1 p.m. Everything in `sunplan` works in UTC
seconds and converts to local time only for the tariff, using the U.S. daylight saving rule.

## Sunlight

The Bird clear-sky model, with typical humid subtropical inputs, gives 2,403 kWh/m² a year on flat ground.
NASA POWER's own clear-sky estimate for the same point is 2,289, so Bird runs 5% high (hourly bias +26 W/m²,
RMSE 37 W/m²). Real sky in 2018 delivered 1,843 kWh/m², and about 41% of it was diffuse. Across 2001 to 2024
the yearly total ranges from 1,791 to 1,886.

POWER's hourly values are averages over the hour, so the angle of the sun has to be averaged too. Taking the
sun at mid-hour overstates the beam on a tilted panel in the hours around sunrise and sunset, where the sun is
only up for part of the hour. `hourly_geometry` averages over 12 sub-steps of the sunlit part of each hour.

Hay-Davies is the default sky model. It splits diffuse light into a circumsolar part that behaves like the beam
and an even part from the rest of the dome. Reflection losses use the Martin-Ruiz angle modifier for the beam,
with the same curve integrated over the sky dome for diffuse and ground light.

### Which way to face

Sweeping tilt from 0° to 60° and direction from due east to due west through 24 years of weather:

| | tilt | facing | kWh per m² of panel a year |
|---|---|---|---|
| best for energy | 24° | 172.5° (slightly east of south) | 1,965 |
| due south at 20° | 20° | 180° | 1,959 |
| flat | 0° | | 1,833 |
| west at 20° | 20° | 270° | 1,738 |
| best under clear skies only | 24° | 180° | 2,609 |

The best direction turns east of south because Miami's summer afternoons bring thunderstorms. With the energy
weighted by its value on the time-of-use rate, the best turns the other way, to 195°, toward the on-peak
afternoon hours. The top of the map is flat: every orientation from 10° to 35° tilt and within 30° of south is
within 5% of the best.

### Two real roofs

NREL's PVDAQ dataset holds daily output from home systems that report to PVOutput.org. Two are in Broward County
close to the site, so I modelled each with its own size, tilt, direction and inverter and POWER weather for its
location (system 10197, also nearby, was dropped: its metadata disagrees with itself and its output jumps 60% in
2020).

| system | size | mounting | measured ÷ model | daily r | monthly r |
|---|---|---|---|---|---|
| 10723 | 8.64 kW, 7.6 kW inverter | 18° facing west | 1.016 | 0.78 | 0.70 |
| 11242 | 11.7 kW, 7.6 kW inverter | 1°, almost flat | 1.059 | 0.82 | 0.90 |

Totals agree within a few percent. Individual days scatter more, because a satellite pixel a few kilometres
across can't see the one cloud over one roof. Both systems lose about 1.7% a year against the model, three
times normal panel ageing. Soiling, a failing optimizer or a growing tree would all look like that, and daily
totals can't tell them apart. The validation uses a temperature coefficient of −0.41%/°C, typical of panels
installed around 2016 to 2019. The planner itself uses −0.37%/°C for current panels.

## The bill

`tariff.py` types in FPL's January 2026 rates. RS-1 charges 12.258¢ for the first 1,000 kWh in a month and
14.258¢ above, plus a $10.52 base charge and a $30 minimum bill. The time-of-use rider RTR-1 adds 14.636¢ to
each on-peak kWh and takes 6.255¢ off each off-peak one. On-peak is weekdays noon to 9 p.m. from April to
October, and 6 to 10 a.m. and 6 to 10 p.m. from November to March, with six holidays off. Taxes and fees are left
out, so every dollar figure is before tax. Under net metering, exports offset imports within the month,
leftover credit carries forward in kWh, and whatever is left in December is paid at about 3¢.

The house is NREL's ResStock profile for a single-family detached home in Miami-Dade, 2018 weather: about
18,200 kWh a year and a $2,486 bill on RS-1. To use other weather years, its cooling load is rescaled day by day
with a hinge fit to daily mean temperature (balance point 18.25 °C, 3.22 kWh per degree-day).

## The battery as a linear program

Each hour t has five variables: grid import g, export e, charge c, discharge d, and the stored energy s. The
constraints are the energy balance pv + d + g = load + c + e and the storage equation s_t = s_{t−1} + 0.95 c −
d / 0.95, with bounds on power and on 10% to 100% state of charge. A month adds a few variables that turn the
bill into linear pieces: the kWh in each tier, credit carried out, and the on-peak total. Discharge pays a 2¢/kWh
wear cost. For July that's 3,725 variables and 1,491 constraints.

The tiered bill is convex (the second tier costs more), so it fits an LP. The time-of-use off-peak credit is
applied to max(net off-peak kWh, 0), which is concave, and an LP can't represent that. The LP uses the plain
linear term, which equals the real charge whenever net off-peak use is positive and overstates it otherwise.
So the LP minimizes an upper bound on the bill that is exact in the normal case, and the real bill is always
recomputed afterwards from the flows. My first version added a constraint forcing net off-peak use to stay
positive instead. That made the LP infeasible for a 12 kW array in February 2009, which is how I found it.

The solver is Mehrotra's predictor-corrector, the same method as project 15. What's new is the linear algebra.
Each hour's two constraint rows touch only that hour's variables and the previous hour's stored energy, so A D
Aᵀ is banded with half-bandwidth 2, apart from three dense rows for the monthly totals. `BandedNormal`
factors the band with a banded Cholesky and handles the dense rows by a Schur complement, which takes the cost of
a step from cubic to linear in the number of hours. A month solves in about 12 iterations (19 at most over 432
test months), 0.3 s natively and about 0.6 s in the browser. The objective matches HiGHS to 1e-6 on every test
case and project 15's dense solver on a three-day problem.

Two numerical problems came up. Near the end, tiny pivots in the Cholesky make the Schur complement lose
definiteness. Wright's fix (replace a pivot that falls below 1e-14 of the largest diagonal entry by 1e128,
which zeroes that direction) handles it.
Some degenerate months also let μ underflow while the primal residual is still slightly above 1e-8, and
further steps only make the iterate worse in that state. The solver now keeps its best iterate and accepts it
when every scaled residual is below 1e-6. That rescued April 2024 with a 27 kWh battery under net billing,
which now matches HiGHS to 1e-8.

## The money

Every combination of 0 to 12 kW of panels and 0, 13.5 or 27 kWh of battery was billed for each of the 24
weather years on each rate, against the house with no solar on RS-1. Prices are Florida 2026 installed costs:
$2.12 to $2.71 per watt for panels and $820 to $1,110 per kWh of battery (EnergySage and SolarReviews). The 30%
federal credit for home systems (section 25D) ended on 31 December 2025, so it isn't counted. The Monte Carlo
draws 2,000 combinations of price, yearly electricity price growth (1% to 4%) and a sequence of weather years,
with 0.5% a year panel ageing, $15 per kW a year upkeep, a battery replaced after 15 years at 60% of today's
price, and a 5% discount rate over 25 years.

| rate | system | saved a year | NPV, median (10th to 90th percentile) | payback | chance NPV > 0 |
|---|---|---|---|---|---|
| RS-1 | 6 kW | $1,147 | $4,082 ($1,348 to $6,838) | 12.1 yr | 99% |
| RS-1 | 8 kW | $1,496 | $4,716 ($1,249 to $8,348) | 12.4 yr | 97% |
| RS-1 | 10 kW | $1,784 | $4,438 ($261 to $8,944) | 13.0 yr | 92% |
| RS-1 | 8 kW + 13.5 kWh | $1,496 | −$11,858 | 22.9 yr | 0% |
| RTR-1 | 8 kW | $1,462 | $4,085 ($788 to $7,779) | 12.7 yr | 95% |
| RTR-1 | 8 kW + 13.5 kWh | $1,934 | −$4,407 (−$8,963 to $577) | 18.4 yr | 13% |
| RTR-1 | 13.5 kWh, no panels | $562 | −$6,950 | never | 0% |
| net billing | 4 kW | $749 | $2,350 ($667 to $4,261) | 12.4 yr | 97% |
| net billing | 8 kW | $1,200 | −$382 (−$3,142 to $2,666) | 15.2 yr | 44% |
| net billing | 8 kW + 13.5 kWh | $1,425 | −$13,226 | 24.0 yr | 0% |

Panels pay for themselves in about 12 years on either rate. A battery earns exactly nothing on RS-1: with
monthly net metering, a kWh exported at noon is worth the same as one bought back in the evening, so storing it
gains nothing and loses 10% to conversion. On RTR-1 the battery shifts energy into on-peak hours and earns
about $470 a year next to 8 kW of panels. It discharges almost entirely on-peak and runs about 250 cycles a year,
but $470 a year doesn't repay a $13,000 battery. If net metering gave way to 3¢ exports, the best array would
shrink to 4 kW, and a battery would recover only about $225 a year. On these numbers a battery is something
to buy for outages.

## Shade

`shading.py` describes the lot as boxes (buildings) and trees (a cylinder trunk and a spherical crown). For
each sun position on a grid, it casts rays from 9 points on each of the 20 panels. A ray that hits a box is
blocked. A ray through a crown is dimmed by Beer-Lambert attenuation, exp(−k × chord length), with k about 0.5
per metre for a leafy crown. The fraction of each panel lit gives two answers. With panel-level electronics
the array loses the average shade. On one string inverter, the string runs at the current of its worst
panel, so it loses the worst panel's shade. Diffuse light is scaled by the sky view: rays drawn with a cosine
weighting about the panel normal, counting how many reach open sky.

In the example scene (a 7 m building to the south-east and two trees to the west and south-west), an 8 kW array
loses 8.3% of a year's energy with panel-level electronics and 21% on a string inverter. The obstacles hide 12%
of the sky. Winter is worst, when the sun stays low in the south.

## Outages

During an outage the house drops to its essentials: refrigerator, freezer, lighting, fans and plug loads, which
come to 18.2 kWh a day in ResStock's breakdown. `outage.py` runs the house on panels and battery alone,
greedily, hour by hour. That's optimal when every kWh of essential load counts the same: serving load as soon as
possible and storing the rest can never leave less in the battery for later. Outages start at 6 p.m. on every
day from August to October across the 24 years (2,208 starts).

| battery (8 kW panels) | 3-day outage fully covered | 7 days | 14 days |
|---|---|---|---|
| none | 0% | 0% | 0% |
| 13.5 kWh | 87% | 68% | 43% |
| 20 kWh | 95% | 86% | 70% |
| 27 kWh | 98% | 93% | 84% |
| 40 kWh | 100% | 99% | 96% |

Without panels, no battery size tried covers even 3 days. In the week after Hurricane Irma in 2017, skies
cleared behind the storm and the panels made 33 to 38 kWh a day, so a single 13.5 kWh battery kept the
essentials on the whole week. Keeping air conditioning on is a different problem: the page's slider shows
coverage falling steeply with each extra 10% of the cooling load.

## Sources

The data and where it comes from are listed in [data/ATTRIBUTION.md](data/ATTRIBUTION.md). Rates come from FPL's
rate sheet (fpl.com/rates). Installed costs come from EnergySage's Florida solar and battery cost pages and
SolarReviews, as of late 2026.
