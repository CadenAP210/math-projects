# Portfolio optimizer and risk dashboard

Portfolio construction and risk measurement on 19 years of daily prices for 31 funds and stocks, written in
NumPy. The package covers:

- normality tests on log returns, and a Student t fitted by maximum likelihood;
- the minimum-variance frontier in closed form from Lagrange multipliers, and a dual active-set QP solver for
  the long-only frontier, both checked against two other solvers;
- sample covariance against three Ledoit-Wolf shrinkage targets, scored on out-of-sample variance;
- historical, normal, Student t, EWMA, filtered historical, Monte Carlo and Cornish-Fisher VaR and CVaR,
  backtested with Kupiec's and Christoffersen's tests and the Basel traffic-light zones;
- a walk-forward backtest with transaction costs, and Sharpe ratios with stationary-bootstrap intervals;
- the stretch goals: risk parity by Newton's method, Black-Litterman, and minimum CVaR as a linear program
  (Rockafellar and Uryasev) solved with project 15's interior-point solver.

Open the demo by serving the repository root (`python3 serve.py`) and going to
<http://127.0.0.1:8765/21-portfolio-optimizer/web/>. The page runs this package in the browser with Pyodide.
You can drag a portfolio along the frontier and see where it actually landed the next year, change the VaR
method and watch exceedances pile up, rerun the backtest with other costs and lookbacks, switch on a lookahead
bug, add Black-Litterman views and solve the CVaR LP.

This is a learning project about measurement. Nothing in it is investment advice.

```
folio/
  data.py            prices to log returns, T-bill rate, the Market container
  dist.py            normal and Student t CDFs and quantiles, incomplete beta and gamma, chi-square tails
  stats.py           moments, Jarque-Bera, tail counts, Student t MLE, QQ points
  covariance.py      sample, Ledoit-Wolf (identity, correlation, constant correlation), EWMA, Marchenko-Pastur
  qp.py              Goldfarb-Idnani dual active-set QP and the portfolio wrapper
  frontier.py        closed-form frontier, GMV, tangency, risk contributions
  risk.py            VaR and CVaR methods, rolling forecasts, Kupiec, Christoffersen, Basel zones
  sharpe.py          Sharpe ratio, Lo and Mertens standard errors, stationary bootstrap
  backtest.py        walk-forward engine, 13 strategies, the out-of-sample variance sweep
  riskparity.py      equal risk contribution (Spinu's convex form, Newton's method)
  blacklitterman.py  implied returns and the posterior with views
  cvar.py            the Rockafellar-Uryasev LP
scripts/fetch_data.py  downloads prices (Yahoo) and the T-bill rate (FRED)
scripts/analyze.py     every number in this README; writes results/ and the page's data/web/
web/                   the page: index.html, app.css, main.js, and bridge.py (the Python entry points)
tests/                 95 tests
```

`python3 -m pytest tests` runs the tests (about 3 seconds). `python3 scripts/analyze.py` reruns everything below
(about 3 minutes, most of it the 212 monthly CVaR LPs). SciPy, scikit-learn and HiGHS are used only as
references in the tests and in `analyze.py`.

## The data

Daily adjusted closes for 31 tickers from Yahoo Finance: SPY, QQQ, IWM, EFA and EEM for equity markets; TLT,
IEF, SHY, LQD and HYG for bonds; GLD, SLV and USO for commodities; VNQ for real estate; the nine sector funds;
and AAPL, MSFT, JNJ, XOM, JPM, PG, KO and WMT. Keeping only days on which all 31 traded leaves 4,939 log returns
from 12 April 2007 to 25 November 2026, so the sample starts before the 2008 crash. The risk-free rate is the
3-month T-bill (FRED series DTB3), using the previous day's quote so it is known at the start of each day.
Sources and terms are in `data/ATTRIBUTION.md`.

## Returns are not normal

Every one of the 31 assets fails Jarque-Bera with p below 10⁻¹⁰. SPY's excess kurtosis is 13.8. A normal curve
with SPY's mean and standard deviation expects 0.31 days more than 4 standard deviations from the mean over 19
years; there were 37. The worst, 16 March 2020, was a 10.94% fall, 9.4 standard deviations, which the normal
curve puts at once in about 10¹⁸ years. A Student t fitted by maximum likelihood (EM for location and scale, a
golden-section search over the degrees of freedom) gives ν = 2.44 for SPY and a median of 3.17 across the 31.
That matters for everything below, because the normal formulas for VaR and Sharpe-ratio error assume thin tails.

## The frontier

Minimising wᵀΣw subject to μᵀw = r and 1ᵀw = 1 has two Lagrange multipliers, and solving the stationarity
conditions gives the weights as a combination of Σ⁻¹1 and Σ⁻¹μ. With A = 1ᵀΣ⁻¹1, B = 1ᵀΣ⁻¹μ, C = μᵀΣ⁻¹μ and
D = AC − B², the frontier is the parabola σ²(r) = (A r² − 2B r + C) / D, and the multiplier on the target is how
fast variance rises with r. Without short sales there is no closed form, so `qp.py` implements the dual
active-set method of Goldfarb and Idnani: it starts from the unconstrained minimum and adds the most violated
constraint each step, keeping the Cholesky factor of a Schur complement up to date.

On the two years to 21 November 2024, at 20 target returns:

| Problem | Compared | Largest weight gap |
|---|---|---:|
| Short sales allowed | closed form vs active-set QP | 3.4 × 10⁻¹⁴ |
| Short sales allowed | closed form vs project 15's interior point | 1.6 × 10⁻⁸ |
| Short sales allowed | closed form vs SciPy SLSQP | 1.8 × 10⁻⁷ |
| Long only | active-set QP vs interior point | 3.2 × 10⁻⁶ |
| Long only | active-set QP vs SLSQP | 5.0 × 10⁻⁸ |

SLSQP never found a lower variance than the active-set answer by more than 2.8 × 10⁻⁹. The active-set solver
takes 1.4 ms per point and the interior point 9.3 ms. The best in-sample Sharpe ratio on that window is 3.18,
which no strategy below comes close to out of sample.

![Frontier](results/frontier.png)

## Shrinkage, out of sample

With 31 assets the covariance matrix has 496 entries, and two years of data gives 504 days. The eigenvalues of
the sample correlation matrix show what that does: the largest is 11.1 (36% of the trace) and 5 lie above the
Marchenko-Pastur edge of 1.56, the largest eigenvalue pure noise of that shape would produce. Shuffling each
column independently gives a top eigenvalue of 1.47. The smallest eigenvalues come out too small, and the
minimum-variance portfolio leans on exactly those directions.

The test: every month from May 2011, each estimator built the minimum-variance portfolio from the trailing
window and held it for 21 trading days. Each lookback is scored on the same 186 months. Annualised realised
volatility:

| Lookback (days) | Sample | LW toward identity | LW on correlations | LW toward constant correlation |
|---:|---:|---:|---:|---:|
| **All 31 assets** | | | | |
| 42 | 1.63% | 4.77% | 1.16% | 1.13% |
| 126 | 0.97% | 3.49% | 1.02% | 1.03% |
| 504 | 0.93% | 2.24% | 0.97% | 0.97% |
| 1008 | 0.92% | 2.03% | 0.95% | 0.96% |
| **23 equities** | | | | |
| 42 | 16.63% | 12.37% | 12.43% | 12.82% |
| 126 | 12.33% | 12.12% | 12.10% | 12.18% |
| 504 | 12.43% | 12.52% | 12.51% | 12.55% |
| 1008 | 12.78% | 12.79% | 12.79% | 12.79% |

The textbook Ledoit-Wolf target, a multiple of the identity, failed badly on all 31 assets. It assumes every
asset has the same variance, and over the last two years the largest variance is 1,218 times the smallest (SLV
against SHY), so
pulling toward it wrecks the portfolio at every lookback. Shrinking the correlations and keeping each asset's own
variance works: it beat the sample estimate at 42 and 63 days, and was within 0.05 points of it from 126 days
on, where the sample estimate wins by a hair. On the 23 equities, whose variances are similar, all three targets
cut volatility by a quarter at 42 days. The advantage shrinks with the window, since the sample covariance's
error falls like p/T, and from one year on the averages are within 0.1 points of each other.

The identity-target estimator matches scikit-learn's `LedoitWolf` and the constant-correlation one matches a port
of Ledoit and Wolf's own `covCor.m`, in the tests.

![Out-of-sample variance](results/oos_variance.png)

## VaR, backtested

Each method forecasts the next day's 99% one-day VaR from the previous 500 days only, then the forecast is
compared with the day's loss. Kupiec's test asks whether the number of exceedances matches 1%. Christoffersen's
asks whether they are independent of each other, so a forecast that is right on average but late after every
volatility jump fails it. For SPY, from April 2009 (44.4 exceedances expected):

| Method | Exceedances | Kupiec p | Independence p | Red-zone windows | Realised ÷ CVaR |
|---|---:|---:|---:|---:|---:|
| Historical | 56 | 0.092 | 4.6 × 10⁻⁶ | 260 | 1.07 |
| Normal | 101 | 2.5 × 10⁻¹³ | 3.3 × 10⁻⁷ | 1,133 | 1.33 |
| Student t | 70 | 0.00037 | 1.0 × 10⁻⁶ | 508 | 1.00 |
| EWMA normal | 105 | 7.7 × 10⁻¹⁵ | 0.015 | 361 | 1.19 |
| Filtered historical | 52 | 0.26 | 0.0031 | 0 | 0.99 |

The red-zone column counts trailing 250-day windows with 10 or more exceedances, the Basel threshold. The last
column is the average loss on exceedance days divided by the CVaR forecast for those days; above 1 means CVaR
understated the tail.

The normal VaR misses more than twice as often as it should. Historical VaR gets the count right, but its misses
come in bunches (2018, 2020 and 2022) because a 500-day window reacts slowly. EWMA reacts fast but assumes normal
shocks, so the count is wrong in the other way. Filtered historical simulation (scale each past return by the
EWMA volatility of its day, take the historical quantile, rescale by today's volatility) combines the two and is
the only method with no red-zone windows; it still fails the independence test at 1%. The 60/40 and 1/N
portfolios give the same ordering. At 95% most methods pass Kupiec, because the 95% quantile sits where the
normal and fat-tailed curves still agree.

Monte Carlo VaR with normal and t shocks is in `risk.py` and on the page for today's forecast. Cornish-Fisher
corrects the normal quantile for skewness and kurtosis, and with kurtosis this large the expansion overshoots:
for 1/N on the last day it gives 4.26% against 1.55% to 1.72% from every other method.

![VaR backtest](results/var_backtest.png)

## Walk-forward backtest

At the first trading day of each month, every strategy gets the previous 504 days of returns and nothing after,
picks weights, and pays 10 basis points on what it trades. Between rebalances the weights drift with prices.
The windows are passed as read-only NumPy views so a strategy can't write into the future either, and a test
perturbs every return after the decision date and checks the weights don't change. The first decision is on 13
April 2009. Sharpe ratios are on excess returns over T-bills, with 95% stationary-bootstrap intervals (mean block
21 days, so volatile spells stay together).

| Strategy | CAGR | Vol | Sharpe [95%] | Max drawdown | Turnover / yr | Sharpe − 1/N's [95%] |
|---|---:|---:|---|---:|---:|---|
| SPY | 14.8% | 17.2% | 0.81 [0.40, 1.26] | 34% | 0.06 | −0.06 [−0.21, 0.09] |
| 60/40 SPY/IEF | 9.9% | 9.9% | 0.86 [0.45, 1.32] | 21% | 0.26 | −0.01 [−0.20, 0.18] |
| 1/N | 12.3% | 12.7% | 0.87 [0.45, 1.35] | 29% | 0.43 | |
| Min-var, sample | 1.2% | 0.9% | −0.22 [−0.72, 0.24] | 5% | 0.99 | −1.09 [−1.75, −0.49] |
| Min-var, Ledoit-Wolf | 2.6% | 2.2% | 0.53 [0.03, 1.07] | 10% | 1.21 | −0.34 [−0.84, 0.16] |
| Min-var long-only, LW | 2.7% | 2.2% | 0.56 [0.08, 1.07] | 9% | 0.55 | −0.31 [−0.80, 0.17] |
| Max Sharpe long-only | 6.6% | 8.8% | 0.60 [0.18, 1.06] | 23% | 3.98 | −0.26 [−0.76, 0.18] |
| Inverse volatility | 7.7% | 7.2% | 0.86 [0.43, 1.35] | 17% | 0.42 | −0.00 [−0.12, 0.10] |
| Risk parity | 7.0% | 6.0% | 0.92 [0.47, 1.40] | 15% | 0.45 | +0.05 [−0.22, 0.31] |
| Min-CVaR 95% | 1.8% | 1.3% | 0.27 [−0.20, 0.73] | 6% | 0.25 | −0.60 [−1.17, −0.05] |

`results/metrics.json` has all 13 strategies; the other three minimum-variance variants are close to the sample
one.

Nothing beat 1/N by a margin the data can confirm. Risk parity has the highest Sharpe ratio, but the paired
bootstrap interval for its difference from 1/N runs from −0.22 to 0.31. Seventeen years is short for this: the
standard error of an annual Sharpe ratio is about 0.24 here, and telling a Sharpe ratio of 0.5 apart from zero
would take 15.4 years of data on its own.

The strategy that trusts its estimated returns most, long-only maximum Sharpe, turned over four times its value
a year and earned 0.60. Its Sharpe ratio by cost per trade:

| Cost (bp) | 0 | 10 | 25 | 50 | 100 |
|---|---:|---:|---:|---:|---:|
| Max Sharpe long-only | 0.65 | 0.60 | 0.54 | 0.42 | 0.19 |
| Risk parity | 0.93 | 0.92 | 0.91 | 0.89 | 0.85 |
| 1/N | 0.87 | 0.87 | 0.86 | 0.85 | 0.84 |

Minimum variance does what it says and still scores badly. Offered SHY, a 1 to 3 year Treasury fund, the
sample-covariance version holds mostly that and runs at 0.9% volatility, and a fund that is nearly T-bills
can't have a good Sharpe ratio measured against T-bills. On the 23 equities alone, minimum variance with
Ledoit-Wolf cut volatility from 1/N's 15.8% to 12.3%, with a Sharpe ratio of 0.67 against 0.86.

Lookahead check: with each window allowed to run 21 trading days past the decision date and nothing else
changed, the maximum Sharpe strategy jumps from 0.60 to 1.63, with a 16.0% CAGR. The page has a switch for it.

![Backtest](results/backtest.png)

### How good are the Sharpe intervals?

For SPY the Sharpe ratio is 0.81. Lo's IID standard error is 0.239 and Mertens's, which corrects for skewness
and kurtosis, is 0.241. The bootstrap standard error falls from 0.239 with single-day blocks to 0.181 with
126-day blocks. On 300 simulated GARCH series with t shocks and a true Sharpe ratio of 0.5, the nominal 95%
intervals covered the truth 92% of the time for all three methods.

## Stretch goals

**Risk parity.** Equal risk contribution means w_i (Σw)_i is the same for every asset. Spinu's formulation,
minimise ½ yᵀΣy − Σ ln(y_i)/n over y > 0 and then normalise, is strictly convex, so Newton's method with a
backtracking step converges from any start: 6 steps here, with the 31 risk contributions equal to 7.9 × 10⁻¹⁰.
For comparison, in equal weights SLV carries 7.4% of the variance and the smallest contributor 0.05%.

**Black-Litterman.** The prior is the expected return that would make a benchmark (here 1/N) optimal,
π = δΣw with δ = 2.5. Views are written as P μ = q with uncertainty Ω, taken proportional to the prior's own
variance of each view (He and Litterman) and scaled by a confidence setting on the page. The posterior mean is
π + τΣPᵀ(PτΣPᵀ + Ω)⁻¹(q − Pπ) with τ = 0.05. With no views, the long-only weights come out at exactly 1/31; the
tests check that, and that a view on XLK over XLU widens their spread.

**Minimum CVaR as an LP.** Rockafellar and Uryasev showed that CVaR_α is the minimum over v of
v + E[(loss − v)⁺] / (1 − α). With one scenario per day of the window and a variable u_s ≥ loss_s − v, u_s ≥ 0
for each, the problem is linear in (w, v, u). `cvar.py` builds it in standard form for project 15's
interior-point solver. Two details made the solver reliable: v is written as a fixed lower bound plus a
non-negative variable instead of the difference of two non-negative ones, and the returns are scaled by 100.
Against HiGHS:

| Window | Level | Iterations | Time | CVaR (own and HiGHS) | Largest weight gap |
|---:|---:|---:|---:|---:|---:|
| 252 | 95% | 18 | 91 ms | 0.1801% | 2.6 × 10⁻⁸ |
| 504 | 95% | 19 | 250 ms | 0.1738% | 2.4 × 10⁻⁸ |
| 504 | 99% | 19 | 249 ms | 0.2486% | 2.3 × 10⁻¹¹ |
| 1000 | 95% | 27 | 1,214 ms | 0.2320% | 4.1 × 10⁻¹¹ |

Across the 212 monthly solves in the backtest, 193 reported optimal and 19 stopped as stalled just short of the
tolerance (residual at most 3.3 × 10⁻⁶). Those 19 still agree with HiGHS to 3.6 × 10⁻⁵ relative in CVaR and
7.6 × 10⁻⁵ in weights, so the backtest keeps them. The LP is very degenerate: hundreds of the u_s are zero at
the optimum.

## The web page

The page is a share certificate: a guilloché border, and a rosette engraved from the portfolio chosen on the
frontier (one lobe per holding, deeper when holdings are concentrated). Seven coupons below it hold the
sections above. Pyodide loads the package, the price CSVs and project 15's `lp` package. The backtest table,
the exceedance table and the shrinkage sweep load from `data/web/` straight away; everything else is recomputed
in Python when you change a control. In the browser most calls take under 150 ms, a live backtest of five
strategies takes about 2.3 s, Student t VaR about 5 s (it refits the t every 20 days) and the 504-scenario CVaR
LP about 3.3 s.

## Not investment advice

Every number here describes one stretch of history. The intervals above show how little 17 years of daily data
can settle about which portfolio is better.
