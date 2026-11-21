# Hamiltonian Monte Carlo

Three Markov chain Monte Carlo samplers, written in Python and NumPy:

- random-walk Metropolis, with its step tuned towards 23% acceptance and a per-coordinate scale learned in
  warmup;
- Hamiltonian Monte Carlo with a leapfrog integrator, a step size tuned by dual averaging and a diagonal
  mass matrix learned in Stan's warmup windows;
- the No-U-Turn sampler (NUTS) in the form Stan uses: multinomial sampling from the trajectory, the
  generalised U-turn check including the checks across subtrees, and divergence detection.

It also includes the diagnostics needed to know whether a chain worked: effective sample size (bulk, tail
and mean) and rank-normalised split R̂, as defined by Vehtari et al. (2021). They agree with ArviZ to machine
precision.

The samplers are run on two 2-D test shapes, a 100-dimensional Gaussian, Neal's funnel, and a real Bayesian
logistic regression on the German credit data (1,000 loans, 49 coefficients). That regression's gradient
comes from the reverse-mode autodiff engine in [project 01](../01-autodiff-engine).

![Effective samples against lag for each sampler](results/autocorrelation.png)

## Results

Each sampler ran four chains, timed by `scripts/analyze.py` on a laptop. HMC and NUTS drew 1,000 per chain
after 1,000 warmup. Random walk drew 10,000 per chain on the 2-D targets and 40,000 on the others, with as
many warmup.

| Target | Sampler | min ESS | ESS / s | ESS / 1000 gradients | R̂ max |
|---|---|---:|---:|---:|---:|
| Gaussian, ρ = 0.95 | random walk | 939 | 7,337 | 23 | 1.003 |
| | HMC, 20 steps | 14,408 | 53,311 | 180 | 1.018 |
| | NUTS | 735 | 1,544 | 20 | 1.008 |
| Banana | random walk | 2,191 | 17,006 | 55 | 1.002 |
| | HMC | 1,220 | 4,386 | 15 | 1.005 |
| | NUTS | 511 | 1,603 | 21 | 1.008 |
| 100-D Gaussian, sd 0.01 to 1 | random walk | 384 | 774 | 2.4 | 1.019 |
| | HMC | 711 | 2,946 | 8.9 | 1.010 |
| | NUTS | **4,253** | **8,340** | **111** | 1.006 |
| German credit, 49-D | random walk | 118 | 4 | 0.7 | **1.043** |
| | HMC | 1,652 | 106 | 21 | 1.011 |
| | NUTS | **2,699** | **120** | **26** | 1.004 |

- **When the dimension grows, gradients win.** NUTS gets 11 times as many effective samples per second as the
  random walk on the 100-D Gaussian and 32 times as many on the credit posterior. On the credit posterior the
  random walk still hasn't converged after 160,000 draws (R̂ 1.04).
- **In two dimensions they don't.** A random-walk step costs a few microseconds and wins the banana outright.
- **NUTS is slowest per second in 2-D**, because building its tree in Python costs more than the gradients do.
- **HMC's 14,408 effective samples from 4,000 draws is not a bug.** With 20 steps of the tuned size, a
  trajectory on the Gaussian ends near the far side of where it began. Neighbouring draws are then negatively
  correlated, and the effective sample size exceeds the number of draws. Change the step count and the figure
  falls, which is why fixed-length HMC needs hand tuning and NUTS exists.

| Check | Result |
|---|---|
| Leapfrog energy error, t ∈ [0, 4] | falls 4× each time ε halves (2.24 → 0.56 → 0.14 → 0.035 → 0.0088): second order |
| Euler, same runs | 80,000 at ε = 0.4, still 9.7 at ε = 0.025 |
| Leapfrog reversibility, 100 steps out and back on the banana | worst error **6.7 × 10⁻¹⁵** over 200 starts |
| Jacobian determinant of 20 steps, by finite differences | leapfrog **1.0000000** (to 2 × 10⁻¹⁰), Euler **1.24** |
| One transition from exact draws, HMC and NUTS on the banana | KS test can't tell the result from the target |
| Stan warmup windows for 1,000 iterations | ends at 100, 150, 250, 450, 950, as in Stan |
| Dual averaging, target 0.65 and 0.9 | measured acceptance within 0.06 of the target |
| ESS and R̂ against ArviZ 1.3 | equal to machine precision, bulk, tail and R̂ |
| Credit posterior, NUTS, four chains | 0 divergences, max R̂ **1.002**, min bulk ESS **2,320** of 4,000, 24 gradients a draw, 42 s |
| Credit posterior against a Laplace approximation (Newton's method) | means within 0.5 posterior sd, median 0.1; sds within 20% |
| Autodiff gradient against the hand-derived one | equal to 10⁻¹⁰ |

Tests: 63 pass.

![Worst energy error against step size](results/energy_error.png)

## Where it fails: Neal's funnel

v ~ N(0, 3²) and nine xᵢ ~ N(0, eᵛ). This is the shape of a hierarchical model's scale parameter and its
group effects when there is little data. The width of the funnel changes by a factor of 400 between v = 6 and
v = −6, so no single step size works everywhere.

| Four NUTS chains, 2,000 draws each | Divergences | 1% quantile of v | sd of v | R̂ for v |
|---|---:|---:|---:|---:|
| Truth | | −7.00 | 3.00 | |
| Centred (sample v and x) | 5 | **−2.60** | **2.24** | 1.032 |
| Non-centred (sample ṽ, z; set v = 3ṽ, x = e^{v/2} z) | 0 | −7.07 | 3.03 | 1.001 |

The centred chains never get below v ≈ −4. The posterior has 9% of its mass below that, so these estimates
are wrong. Every symptom is mild: five divergences in 8,000 draws, one chain with only one, and R̂ of 1.03.
A chain that diverges once is easy to dismiss, which is why Stan prints a warning for even a single
divergence. Rewriting the same model in non-centred form gives a round bowl to sample, and the funnel only
appears when the draws are mapped back.

![Draws from the centred and non-centred funnel, with divergences](results/funnel.png)

## How it works

**The idea.** To sample π(q) ∝ e^{−U(q)}, add a momentum p ~ N(0, M) and treat
H(q, p) = U(q) + ½pᵀM⁻¹p as the energy of a particle. Hamilton's equations, dq/dt = M⁻¹p and dp/dt = −∇U,
keep H fixed, so they carry the particle along a level set of the joint density e^{−H}. A trajectory
can cross the whole distribution, and the end point is still likely enough to be accepted.

**Leapfrog.** The equations can't be solved exactly, so each step is a half kick, a drift and a half kick:

    p ← p − (ε/2) ∇U(q)
    q ← q + ε M⁻¹ p
    p ← p − (ε/2) ∇U(q)

The energy error is O(ε²), and the Metropolis test min(1, e^{−ΔH}) corrects for it exactly. That test is only
valid if the proposal map is reversible and preserves volume.

**Proof that leapfrog preserves volume.** A kick changes p by an amount that depends only on q. Its
Jacobian with respect to (q, p) is

    [ I            0 ]
    [ −(ε/2)∇²U    I ]

which is block lower-triangular with identity blocks on the diagonal, so its determinant is 1. A drift
changes q by an amount that depends only on p, so its Jacobian is block upper-triangular with identity
diagonal blocks, and its determinant is 1. Leapfrog is a composition of three such maps, so its
determinant is the product of the three, which is 1. Euler's method updates q and p from the same old state:
(q, p) → (q + εM⁻¹p, p − ε∇U(q)). Its Jacobian has determinant det(I + ε²M⁻¹∇²U), which is not 1. For the
pendulum in the web page that is 1 + ε² cos q per step.

**Reversibility.** Each step is symmetric: kick, drift, kick. So running leapfrog from (q′, −p′) retraces
the path back to (q, −p). Negating the momentum at the end of the trajectory therefore makes the proposal
its own inverse, which is what detailed balance needs.

**NUTS.** Picking the number of steps by hand is the hard part of HMC: too few and the chain random-walks,
too many and the trajectory loops back and wastes gradients. NUTS doubles the trajectory, in a random
direction each time, until the two ends start moving towards each other: (q⁺ − q⁻)·p < 0 at either end. It
then picks a point from the whole trajectory with probability proportional to e^{−H}. Stan's version, used
here, adds two things. It checks the U-turn criterion across the join of every pair of subtrees, which
catches some loops the original misses. It also biases the choice towards the newer half, which moves the
chain further each iteration without breaking invariance.

**Warmup.** For the first 75 iterations only the step size adapts, by dual averaging towards 80% acceptance.
Then come windows of 25, 50, 100, 200 and 500 iterations. At the end of each window, the variance of each
coordinate's draws, shrunk slightly towards 10⁻³, becomes the inverse mass matrix. Learning it is what lets
one step size work on the 100-D Gaussian, whose scales differ by a factor of 100. The final 50 iterations
tune the step size for the final metric.

**Diagnostics.** Split each chain in half. R̂ compares the variance between halves with the variance within
them, after replacing draws by their normal scores. This makes it work for heavy tails and catches
differences in scale as well as location. ESS is N/τ, where τ = 1 + 2Σρ_t uses Geyer's initial monotone
sequence to decide where the autocorrelation sum stops.

## The web page

`web/` runs this Python in the browser through Pyodide. It has five parts:

- a contour map where you can drag to flick the puck, or watch random walk, HMC and NUTS draw 150 samples
  with every trajectory shown;
- a disc of pendulum states moved by leapfrog and by Euler, with its area;
- four chains on the credit posterior on worker threads, with R̂, ESS, trace plots and a forest plot;
- the speed comparison above;
- the funnel, centred and non-centred.

Run `python3 serve.py` from the repository root and open
<http://localhost:8765/07-hamiltonian-monte-carlo/web/>.

## Bugs worth remembering

- **NUTS looked wrong on a banana and was right.** On a more sharply curved banana, NUTS underestimated
  one variance by 25%. One-step invariance tests passed, both from exact draws and after 30 steps, so the
  transition kernel was correct. The fault was the target. Trajectories into the narrow tips diverge and get
  truncated, so the chain rarely reaches them in finite time. That makes the banana a funnel in miniature,
  so the tests use a gentler one (b = 0.25) and the funnel gets a section of its own.
- **Acceptance of 0.94 when the target was 0.8 was also right.** On a Gaussian, acceptance stays near 1
  until the step size reaches the stability limit, then collapses. Dual averaging only adjusts the step size
  through average acceptance, so it settles on the high side of that cliff.
- **Random walk failed from a cold start in 100 dimensions.** Robbins–Monro adaptation shrinks its gain as
  1/t^0.6, so when the windowed scale changed, the step size couldn't catch up. The gain now restarts at each
  window.
- **ArviZ 1.x needs `prob=(0.05, 0.95)` for tail ESS.** Without it the result doesn't match the 2021 paper's
  definition, which looked like a bug in this code at first.
- **The animation froze in a background tab.** `requestAnimationFrame` doesn't fire when a page is hidden,
  so the hero now applies every step at once when the tab isn't visible.

## Running it

```
pip install -e ".[dev]"
python3 -m pytest
python3 scripts/analyze.py     # about 4 minutes; writes results/ and data/results.json
```
