# Derivatives pricing engine

An option pricer written from scratch in Python with NumPy and SciPy. It prices the same contract three independent
ways and shows that they agree:

- the Black–Scholes closed form;
- the Black–Scholes PDE, solved by Crank–Nicolson;
- Monte Carlo simulation.

It also prices American options two ways, by projected SOR on the PDE and by Longstaff–Schwartz regression.
It calibrates the Heston stochastic-volatility model to a real SPY option chain.
As a stretch goal, it computes Greeks by running the simulation through the reverse-mode autodiff engine from
project 01.

Every number below is produced by `scripts/analyze.py` or checked by a test. **This is a research and learning tool,
not trading advice.**

![The calibrated Heston smile against SPY quotes, six of 22 expiries](results/smile.png)

## Results

| Check | Result |
|---|---|
| European calls and puts, 18 contracts (strikes 80/100/120, 3 months to 2 years): PDE against the formula | largest error **6.3 × 10⁻⁵** |
| The same 18 contracts: Monte Carlo (10⁶ draws, antithetic + control variate) against the formula | every one within **2.9 standard errors**; most within 1 |
| Monte Carlo standard error against N, 2¹⁰ to 2²⁰ draws | fitted slopes **−0.49** for all four estimators (theory: −½) |
| Variance relative to plain Monte Carlo | antithetic **0.69**, control variate **0.24**, both **0.040** (25× fewer draws for the same error) |
| Crank–Nicolson error against grid size | slope **−2.02** with a cell-averaged payoff and a Rannacher start; error ratios 4.46, 4.00, 4.01, 4.00 per halving |
| Without those two fixes | error jumps around by up to 40× between neighbouring grids |
| American puts, 6 contracts: PSOR against a 4,000-step binomial tree | within **0.0011** |
| Early-exercise premium, at-the-money one-year put | PDE **0.309**, Longstaff–Schwartz **0.272 ± 0.012** (low, as expected for a learned exercise rule) |
| Heston fitted to 264 SPY quotes, 22 expiries from 16 days to 2.2 years | RMS error **0.58 vol points**; ρ = −0.72, ξ = 1.55, κ = 4.44, √θ = 23.6%, √v₀ = 22.4% |
| The same fit from three different starting points | same parameters to 5 significant figures |
| Pathwise autodiff Greeks against the formula, 10⁶ paths | delta, vega, rho, theta all within **2 standard errors** |
| Bump-and-reprice with fresh draws instead of the same draws | **16×** noisier delta; rho **2,500×** noisier |
| Pathwise gamma | **0, exactly**; the likelihood-ratio estimator recovers 0.01801 ± 0.00011 (formula 0.01829) |

![Monte Carlo error falling as 1/√N; Crank–Nicolson error falling as 1/N²](results/convergence.png)

### Three-way agreement, European options (S = 100, r = 4%, q = 1%, σ = 25%)

| | K | T | Formula | Crank–Nicolson | Monte Carlo ± 1 s.e. |
|---|---|---|---|---|---|
| call | 80 | 1 | 23.90692 | 23.90695 | 23.9072 ± 0.0011 |
| put | 80 | 1 | 1.76509 | 1.76513 | 1.7639 ± 0.0011 |
| call | 100 | 1 | 11.23556 | 11.23555 | 11.2354 ± 0.0036 |
| put | 100 | 1 | 8.30952 | 8.30951 | 8.3116 ± 0.0036 |
| call | 120 | 1 | 4.41889 | 4.41889 | 4.4193 ± 0.0014 |
| put | 120 | 1 | 20.70864 | 20.70864 | 20.7083 ± 0.0014 |

All 18 rows are in `results/metrics.json`.

### American puts (same market)

| K | T | European | Binomial tree | PDE + PSOR | Longstaff–Schwartz | Exercise below |
|---|---|---|---|---|---|---|
| 90 | 0.5 | 2.4387 | 2.4781 | 2.4777 | 2.465 ± 0.009 | 68.5 |
| 100 | 0.5 | 6.2402 | 6.3744 | 6.3738 | 6.354 ± 0.009 | 76.0 |
| 100 | 1.0 | 8.3095 | 8.6197 | 8.6189 | 8.589 ± 0.012 | 71.0 |
| 110 | 1.0 | 13.8654 | 14.5032 | 14.5023 | 14.469 ± 0.012 | 78.5 |

## How it works

1. **Black–Scholes** (`pricer/black_scholes.py`).
   - **The setting.** Under the risk-neutral measure the stock follows `dS = (r − q) S dt + σ S dW`.
   - **The PDE.** Itô's lemma on V(S, t), plus a portfolio that holds −∂V/∂S shares, removes the randomness. A riskless
     portfolio must earn r, which gives
     `V_t + (r − q) S V_S + ½ σ² S² V_SS − r V = 0`.
   - **The closed form.** Solving it with the payoff as the final condition gives
     `C = S e^{−qT} N(d₁) − K e^{−rT} N(d₂)`, and the Greeks are its derivatives.
   - **Tests.** They check Hull's textbook example and put–call parity. They check that the Greeks match finite
     differences, and that the Greeks satisfy the PDE.
   - **Implied volatility.** It inverts the formula by Newton's method, kept inside a bisection bracket.
2. **Monte Carlo** (`pricer/monte_carlo.py`).
   - **Simulation.** It draws `S_T = S e^{(r − q − σ²/2)T + σ√T Z}` exactly and averages the discounted payoff.
   - **Antithetic variates.** Each Z is paired with −Z. Because the payoff is monotone in Z, the pair's two payoffs
     are negatively correlated, and the variance falls.
   - **Control variate.** The discounted stock price has the known mean `S e^{−qT}`. Subtracting `b(X − E[X])`, with
     the best coefficient `b = cov/var`, removes the part of the payoff that moves with the stock.
   - **Tests.** One checks that the stated standard error is honest: across 400 independent runs, the spread of the
     estimates matches it.
3. **Crank–Nicolson** (`pricer/pde.py`).
   - **The grid.** It runs in time to expiry on an even S grid, with the spot on a node.
   - **The scheme.** Central differences make the operator L tridiagonal. Crank–Nicolson,
     `(I − ½Δt L) Vⁿ⁺¹ = (I + ½Δt L) Vⁿ`, is second order and unconditionally stable. Each step is one tridiagonal
     solve by the Thomas algorithm.
   - **Keeping it second order.** The payoff's kink spoils second-order convergence, so two fixes keep it:
     - each node's payoff is averaged exactly over its cell;
     - the first two steps are replaced by four implicit-Euler half-steps (Rannacher), which damps the high-frequency
       ringing that Crank–Nicolson leaves in gamma.
4. **American options.**
   - **The complementarity problem.** An American option has to stay at or above its payoff. At each step the PDE
     becomes `AV ≥ b, V ≥ g, (AV − b)·(V − g) = 0`.
   - **Projected SOR** solves it with Gauss–Seidel sweeps that are over-relaxed by ω and clipped to the payoff.
     ω = 1.6 was measured best: 2,751 sweeps against 7,357 at ω = 1.
   - **The binomial tree.** An independent check is a Cox–Ross–Rubinstein tree (`pricer/binomial.py`). Its price
     zigzags with the parity of the step count, so the averages of n and n+1 steps are used.
   - **Longstaff–Schwartz** (`pricer/lsm.py`) works backwards along simulated paths. On the paths that are in the
     money, it regresses the discounted future cash flow on 1, x, x², x³ (with x = S/K), and exercises where exercising
     beats that fitted continuation value. The rule is learned on one set of paths and priced on a fresh set, so
     regression overfitting can't bias the price upwards. What remains is a small low bias, because the learned rule
     is not quite optimal.
5. **Heston** (`pricer/heston.py`).
   - **The model.** Variance follows `dv = κ(θ − v)dt + ξ√v dW₂`, correlated ρ with the stock.
   - **The characteristic function.** It is written in Albrecher's "little trap" form, which never crosses the
     complex logarithm's branch cut.
   - **Pricing.** Lewis's formula gives a call as one real integral. That integral is done by 160-point Gauss–Legendre
     after mapping (0, ∞) to (0, 1), for every strike at once.
   - **Tests.** The integral matches SciPy's adaptive quadrature to 10⁻⁸. A full-truncation Euler simulation of the
     SDE matches the Fourier price. With ξ → 0 the model reduces to Black–Scholes.
6. **Market data** (`scripts/fetch_chain.py`, `pricer/market.py`).
   - **Sources.** Cboe's delayed SPY chain at the close of 18 Nov 2026, and the Treasury par yield curve for the same
     day, are saved in `data/`.
   - **Rates.** Each expiry's rate is the yield curve interpolated to that date.
   - **Forwards.** Each expiry's forward comes from put–call parity at the six strikes nearest the money, and the
     dividend yield follows from it (about 1.2% beyond three months, as SPY's actually is).
   - **Implied volatilities** come from out-of-the-money mids only, within a spread filter.
   - **Calibration.** `scipy.optimize.least_squares` fits the five parameters to implied volatilities rather than
     prices, so a far-out-of-the-money option counts as much as an expensive one near the money.
7. **Autodiff Greeks** (`pricer/ad_greeks.py`, the stretch goal).
   - **Building the graph.** Every path gets its own copies of S, σ, r and T as leaves of the project 01 autodiff
     graph.
   - **One backward pass** seeded with ones then returns each path's exact derivative of its discounted payoff. The
     averages are the pathwise Greeks, and their spread gives the standard errors.
   - **Gamma fails.** The payoff is linear on each side of the strike, so the second derivative autodiff returns is
     exactly zero. The real gamma lives at the kink, which no sample lands on.
   - **The fix** is the likelihood-ratio method: differentiate the density of S_T instead of the payoff.

## Bugs worth remembering

- **The deep-in-the-money put that never exercised.** Longstaff–Schwartz priced a put with S = 60, K = 100 at
  39.84 instead of its exercise value of 40, because exercise was only allowed on the simulated dates after today.
  Comparing the held value against exercising at t = 0 fixed it.
- **Discount factors above 1.** The first market loader fitted C − P against K for both the discount factor and the
  forward. The early-exercise premium of in-the-money American puts, plus bid–ask noise, bent that line until the
  implied rates came out at −20%. The fix took rates from the Treasury curve and used parity only for the forward,
  at the strikes nearest the money.
- **The after-hours spot.** Cboe's `current_price` was an evening print, 735.61, while the quotes were from the close
  at 730.20. Every implied volatility was off until the snapshot used the close.
- **An implied-volatility test that asked the impossible.** Deep in the money, the option's time value was below
  rounding error, so no volatility could be recovered. The test now checks that the price round-trips, and checks σ
  only where vega is large enough for it to be identifiable.
- **A slow PSOR.** Indexing NumPy arrays one element at a time inside Gauss–Seidel was 5× slower than plain Python
  lists. Switching to lists and tuning ω took an American price from 1.2 s to 0.16 s.

## Run it

```bash
pip install numpy scipy matplotlib pytest
python -m pytest                       # 49 tests, about 10 s
python scripts/analyze.py              # figures and results/metrics.json, about 1 minute
python scripts/fetch_chain.py          # optional: download a fresh SPY chain and yield curve into data/
```

The autodiff Greeks import the engine from `../01-autodiff-engine`; the tests add it to the path.

The web page runs the same code in the browser through Pyodide. Serve the repository root, then open
`09-derivatives-pricing/web/`:

```bash
python3 serve.py    # from the repository root; like http.server, but never serves stale files
```
