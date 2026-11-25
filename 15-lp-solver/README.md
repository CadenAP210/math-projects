# LP simplex and interior-point solver

Two solvers for linear programs, written from scratch: a tableau simplex method that can run in exact rational
arithmetic, and a primal–dual interior-point method with Mehrotra's predictor–corrector. A separate checker
verifies each answer's certificate (a dual solution, a Farkas vector, or an unbounded ray) before the answer is
reported. The interior-point method also handles quadratic programs, which is enough to train a support vector
machine.

Open the demo by serving the repository root (`python3 serve.py`) and going to
<http://127.0.0.1:8765/15-lp-solver/web/>. Everything on the page is computed by this package, running in the
browser with Pyodide.

```
lp/
  model.py      general form (≤ ≥ = rows, bounds, max/min) → standard form, and back
  certify.py    the checker: optimality (KKT), Farkas infeasibility, unbounded rays; exact or with tolerance
  simplex.py    two-phase tableau simplex; Bland, largest-coefficient and steepest-edge rules; cycle detection
  linalg.py     blocked Cholesky with tiny-pivot replacement, triangular solves
  ipm.py        Mehrotra predictor–corrector for  min ½xᵀQx + cᵀx  s.t. Ax = b, 0 ≤ x ≤ u
  solve.py      one entry point; settles infeasible/unbounded interior-point runs with two phase-I problems
  problems.py   Stigler's diet, Dantzig's transportation problem, Klee–Minty, Beale, random LPs
  transport.py  optimal transport as an LP with a matrix-free normal-equations operator
  svm.py        soft-margin SVM through the QP extension
  geometry.py   3-variable LPs as polytopes, the central path by a barrier method
  parse.py      reads "maximize 3x + 5y / subject to ..." with exact fractions
scripts/analyze.py   every number below; writes results/ and data/web/
tests/               105 tests; SciPy (HiGHS) and scikit-learn (libsvm) appear only here and in analyze.py
```

`python3 -m pytest -q tests` runs the tests. `python3 scripts/analyze.py` reproduces every table in a few
minutes. The project needs only NumPy. SciPy, scikit-learn and matplotlib are used only by the referee
scripts.

## The mathematics

### The dual from the Lagrangian

Standard form is

  minimize cᵀx  subject to  Ax = b, x ≥ 0      (A is m × n).

Attach a multiplier y ∈ ℝᵐ to Ax = b and s ∈ ℝⁿ, s ≥ 0, to x ≥ 0:

  L(x, y, s) = cᵀx − yᵀ(Ax − b) − sᵀx = bᵀy + (c − Aᵀy − s)ᵀx.

For any feasible x and any s ≥ 0, L ≤ cᵀx, because the term yᵀ(Ax − b) vanishes and sᵀx ≥ 0. Minimizing L
over all x ∈ ℝⁿ therefore gives a lower bound on the optimum. That minimum is −∞ unless the coefficient of x
vanishes, c − Aᵀy − s = 0, in which case it equals bᵀy. Asking for the best such bound gives the dual problem

  maximize bᵀy  subject to  Aᵀy + s = c, s ≥ 0,  that is,  Aᵀy ≤ c.

`StandardLP.dual()` returns it. `GeneralLP.to_standard()` handles ≤ and ≥ rows (slack and surplus columns),
finite and infinite bounds (shifts, reflections, free variables split as x⁺ − x⁻, extra rows for upper bounds)
and maximization. Its `Recovery` maps x, the objective and the row prices back to the original problem.

### Weak duality, and why a certificate is a proof

If x is primal feasible and y is dual feasible, then

  cᵀx − bᵀy = cᵀx − (Ax)ᵀy = xᵀ(c − Aᵀy) = xᵀs ≥ 0.

So every dual-feasible y bounds every primal-feasible x from below. A pair with cᵀx = bᵀy is optimal: no
feasible point can go below bᵀy, and x reaches it. Since xᵀs is a sum of non-negative terms, the gap is zero
exactly when xⱼsⱼ = 0 for every j (complementary slackness). Together these are the KKT conditions:

  Ax = b, x ≥ 0;   Aᵀy + s = c, s ≥ 0;   xⱼ sⱼ = 0 for all j.

`certify_optimal` checks all of them. With `Fraction` data it checks them with `==`, so an answer from the
exact simplex method comes with a proof that it is optimal. With floats each residual is scaled by the size of
the data, and the report lists the measured value of every check alongside its verdict.

### Strong duality

**Theorem.** If the primal has an optimal solution, so does the dual, and the optimal values are equal.

*Proof through the simplex method.* Run the simplex method with Bland's rule (proof that it terminates is
below). Phase I reaches a basic feasible solution or proves there is none. Phase II stops either with a column
that has rⱼ < 0 and no positive entry, which gives an unbounded ray, or with every reduced cost rⱼ ≥ 0.

In the second case let B be the final basis and y = B⁻ᵀc_B. The reduced costs are r = c − Aᵀy, so r ≥ 0 says
Aᵀy ≤ c, which means y is dual feasible. Its value is

  bᵀy = c_Bᵀ B⁻¹ b = c_Bᵀ x_B = cᵀx,

so the gap is zero and both are optimal. ∎

The code reads y straight off the final tableau. For each row i, the column that formed the starting identity
basis has reduced cost c_init(i) − yᵢ, so yᵢ = c_init(i) − r_init(i). Rows flipped to make b ≥ 0 flip their yᵢ
back.

*Termination of Bland's rule.* Suppose the method cycles. Every pivot in the cycle is degenerate, so x does
not move. Let t be the largest-index variable that enters and leaves during the cycle, leaving at some pivot
with entering variable e and entering again at a later pivot with tableau reduced costs r′. With the
reduced-cost row r at the earlier pivot, Bland's choice of e gives rₑ < 0 and rⱼ ≥ 0 for j < e. A short
computation with the column of e in the earlier tableau and the row r′ shows that some variable with index
below t would have been eligible to leave at the earlier pivot, contradicting the lowest-index tie rule (Bland
1977; Chvátal, *Linear Programming*, Thm 3.3). Beale's example in `problems.py` shows that the rule matters: the
largest-coefficient rule with lowest-index ties returns to its starting basis after 6 degenerate pivots, which
`simplex.solve` detects and reports as `cycling`. Bland's rule solves the same problem in 6 pivots, giving −5/4.

### Farkas' lemma, and certificates of failure

**Lemma.** Exactly one of these has a solution: (a) Ax = b, x ≥ 0; (b) Aᵀy ≤ 0, bᵀy > 0.

Both cannot hold, because then 0 ≥ (Aᵀy)ᵀx = yᵀb > 0. If (a) fails, phase I (minimize the sum of
artificials) ends with a positive optimum. By strong duality applied to that always-feasible problem, its dual
optimum w satisfies Aᵀw ≤ 0 and bᵀw = (phase-I optimum) > 0, so w solves (b). The simplex code returns exactly
this w for infeasible problems.

An unbounded problem is certified by a feasible x and a ray d ≥ 0 with Ad = 0 and cᵀd < 0. The simplex method
reads d off the column that could not be blocked. The interior-point method, which has no basis, settles both
failure cases by solving two auxiliary problems that are always feasible and bounded (`solve.py`):

- primal phase I: minimize Σ(p + q) s.t. Ax + p − q = b. If its optimum is positive, its multipliers are a
  Farkas vector.
- dual phase I: minimize Σt s.t. Aᵀy − t ≤ c. If its optimum is positive, the negated multipliers are a ray.

### The central path and the Newton step

Replace x ≥ 0 by a barrier: minimize cᵀx − μ Σ log xⱼ s.t. Ax = b. Its optimality conditions are

  Ax = b,   Aᵀy + s = c,   xⱼ sⱼ = μ   (x, s > 0),

which are the KKT conditions with complementarity relaxed to μ. For each μ > 0 there is one solution (the
barrier problem is strictly convex), and these solutions form the central path. Along it the gap is exactly
cᵀx − bᵀy = xᵀs = nμ, so following the path to μ → 0 drives the gap to zero. The hero figure computes the
path for a three-variable problem directly from the barrier (`geometry.central_path`) and draws it as the
dotted curve.

The primal–dual method takes Newton steps on the perturbed conditions. Linearizing at (x, y, s):

  A Δx = r_p,   Aᵀ Δy + Δs = r_d,   S Δx + X Δs = σμe − XSe − (corrector),

with r_p = b − Ax and r_d = c − Aᵀy − s. Eliminating Δs = r_d − AᵀΔy and then Δx leaves the normal equations

  (A D Aᵀ) Δy = r_p + A D (r_d − X⁻¹(σμe − XSe − …)),   D = X S⁻¹,

an m × m symmetric positive definite system, factored once per iteration by Cholesky. With upper bounds
x ≤ u and a quadratic term ½xᵀQx the same elimination goes through with D⁻¹ replaced by
H = Q + X⁻¹S + W⁻¹Z (W = u − x, Z its multipliers). When Q ≠ 0, H is itself factored by Cholesky first.

Mehrotra's predictor–corrector uses that one factorization twice. It first solves with σ = 0 (the affine
predictor) and measures how far a full step could reduce complementarity, μ_aff. It then sets
σ = (μ_aff/μ)³, little centring when the predictor did well and a lot when it stalled, and solves again with
the second-order term ΔX_aff ΔS_aff e added back. Step lengths are 0.9 to 0.9999 of the distance to the
boundary. The starting point is Mehrotra's (1992): least-norm x and least-squares y, shifted into the
positive orthant. Before solving, rows and columns are equilibrated (Ruiz scaling). On Stigler's diet this
cuts the iterations from 18 to 11.

### Near the boundary

The brief warns that the normal equations become ill-conditioned, and I ran into it. Near the optimum,
D = X S⁻¹ has entries around 10¹⁰ for basic variables and 10⁻¹⁰ for the rest, so the condition number of
A D Aᵀ explodes. `linalg.py` and `ipm.py` handle this in two ways.

A Cholesky pivot no larger than 10⁻¹⁴ times the largest diagonal entry is replaced by 10¹²⁸ (S. Wright, 1999).
That sets the matching component of Δy to essentially zero, where it would otherwise be noise.

The regularization is relative. My first version added a fixed 10⁻¹² × max(diag) to every diagonal entry of
A D Aᵀ. On the Klee–Minty problem with n ≥ 13 the diagonal spans more than twenty orders of magnitude, so that
"tiny" shift swamped the small entries and the method stalled at a relative gap of 10⁻⁷. Scaling each entry by
itself, Mᵢᵢ ← Mᵢᵢ(1 + 10⁻¹²), fixed it: Klee–Minty now solves to 10⁻¹⁰ in 12 iterations at every n up to 20.

The method also keeps the best iterate. If, once converged to about 10⁻⁶, a step makes the residuals a
hundred times worse (which can happen in the last ill-conditioned step of a QP), it returns the best point
instead.

### The Klee–Minty cube

  maximize Σⱼ 2ⁿ⁻ʲ xⱼ  s.t.  2 Σ_{j<i} 2^{i−j} xⱼ + xᵢ ≤ 5ⁱ  (i = 1..n),  x ≥ 0.

**Claim.** From the origin, the largest-coefficient rule (ties to the lowest index) takes exactly 2ⁿ − 1 pivots.

*Sketch.* By induction on n. The first n − 1 constraints and variables form the (n−1)-dimensional cube, and
the coefficient of xₙ is the smallest, so the rule first solves the (n−1)-cube completely, in 2ⁿ⁻¹ − 1
pivots, ending with sₙ₋₁ = 0. Only then does xₙ have the most negative reduced cost. It enters, and the
resulting tableau is the (n−1)-cube again with its objective reversed, so the rule walks back through all
2ⁿ⁻¹ vertices in reverse, another 2ⁿ⁻¹ − 1 pivots. That totals 2(2ⁿ⁻¹ − 1) + 1 = 2ⁿ − 1 (Chvátal, ch. 4).

The tests check the count exactly in rational arithmetic for n ≤ 8, and check that the 2ⁿ vertices visited are
distinct. `analyze.py` confirms it in floating point to n = 16 (65,535 pivots).

| n | 2ⁿ − 1 | largest coefficient | Bland | steepest edge | interior point (iterations) |
|---|---|---|---|---|---|
| 2 | 3 | 3 | 3 | 1 | 6 |
| 4 | 15 | 15 | 9 | 1 | 7 |
| 8 | 255 | 255 | 67 | 1 | 10 |
| 12 | 4,095 | 4,095 | 465 | 1 | 11 |
| 16 | 65,535 | 65,535 | 3,193 | 1 | 12 |

Bland's rule is also exponential here. Its counts 1, 3, 5, 9, 15, 25, 41, 67, … satisfy
aₙ = aₙ₋₁ + aₙ₋₂ + 1 (tested for n ≤ 8, and holding to n = 16 in the analysis). That is a Fibonacci-like
growth of about 1.62ⁿ, slower than 2ⁿ. I observed this pattern but have not proved it. Steepest edge finds
the optimum in one pivot because, measured by the actual geometry, the edge toward x_n is the steepest. The
interior-point count grows by about one iteration each time n increases by 3.

![Klee–Minty](results/klee_minty.png)

## Results

### Stigler's diet (1939 prices, 77 foods, 9 nutrients)

Solved in exact arithmetic. Every rule gives the same optimal diet, and the certificate holds with equality:

| | |
|---|---|
| cost | 14203683071757/130714018757558 dollars a day = $39.66 a year |
| buy | navy beans $22.28, wheat flour $10.77, cabbage $4.09, spinach $1.83, beef liver $0.69 a year |
| difference from HiGHS | 1.4 × 10⁻¹⁷ (HiGHS rounds; ours is exact) |
| pivots | largest coefficient 24, steepest edge 37, Bland 85 |
| interior point | 11 iterations (18 without scaling) |

The dual prices are the dollars a year that one more unit of each minimum would cost. Calories (thousands)
$3.20, calcium (g) $11.58, vitamin B2 (mg) $5.97, vitamin A (KIU) $0.146, vitamin C (mg) $0.053. Protein, iron,
B1 and niacin have price zero: this diet supplies more of them than required, and complementary slackness
says a constraint with slack must have a zero price.

The page lets you remove foods one at a time and re-solve; when no diet is left, it shows the Farkas certificate instead.

The interior-point method closes the gap like this (costs in dollars a year; residuals are for the
equilibrated problem):

| iteration | cᵀx | bᵀy | relative gap | primal residual | dual residual |
|---|---|---|---|---|---|
| 0 | 1647.78 | 198.28 | 0.72 | 4.4 | 0.29 |
| 2 | 180.10 | 44.39 | 0.25 | 1.7e−2 | 2.4e−2 |
| 4 | 51.16 | 49.05 | 5.1e−3 | 6.6e−5 | 3.2e−3 |
| 6 | 45.27 | 42.51 | 6.7e−3 | 1.5e−5 | 6.2e−4 |
| 8 | 39.752 | 39.654 | 2.4e−4 | 2.2e−7 | 2.7e−9 |
| 10 | 39.6617314 | 39.6617315 | 2.9e−10 | 9.6e−9 | 1.6e−16 |
| 11 | 39.66173154 | 39.66173155 | 2.2e−12 | 6.1e−11 | 1.1e−16 |

![Duality gap](results/duality_gap.png)

### Dantzig's transportation problem

Two plants (Seattle 350 cases, San Diego 600), three markets (New York 325, Chicago 300, Topeka 275), freight
$90 per case per thousand miles. This is the GAMS `trnsport` model. The exact optimum is 6147/40 = 153.675
thousand dollars, the published GAMS value. Seattle ships 50 to New York and 300 to Chicago; San Diego ships
275 each to New York and Topeka. The dual prices of the three demands are the delivered costs, $225, $153 and
$126 per thousand cases. Both supplies have price zero, because both plants have spare capacity.

### Random problems

m constraints, n = 2m variables, generated feasible and bounded (choose x⁰, y⁰, s⁰ with x⁰ᵀs⁰ = 0 and set
b = Ax⁰, c = Aᵀy⁰ + s⁰), 20 seeds per size. Each entry is the mean ± sd.

| m × n | Bland | largest coefficient | steepest edge | interior point | worst disagreement with HiGHS | IPM certified |
|---|---|---|---|---|---|---|
| 5 × 10 | 10.2 | 7.4 | 7.1 | 5.9 ± 0.6 | 8.5e−10 | 20/20 |
| 20 × 40 | 91.7 | 38.7 | 32.7 | 7.6 ± 0.7 | 5.8e−10 | 20/20 |
| 80 × 160 | 1,822 | 225.6 | 174.7 | 9.1 ± 0.9 | 8.7e−10 | 20/20 |
| 160 × 320 | 10,352 | 610.2 | 441.9 | 10.3 ± 0.9 | 8.4e−10 | 20/20 |
| 320 × 640 | (not run) | 1,591 | 1,087 | 11.2 ± 0.7 | 1.4e−9 | 20/20 |

The simplex pivot count grows roughly like m^1.3 for the good rules, and Bland's rule is far worse in
practice, even though it is the one with a termination guarantee. Interior-point iterations grow like log m:
over a 64-fold increase in size they go from 6 to 11. At 320 × 640 one IPM solve takes 0.08 s, against 0.77 s
for HiGHS called through SciPy (HiGHS presolves and runs a dual simplex) and 0.63 s for my dense tableau.

![Random LPs](results/random_lp.png)

### Optimal transport between handwritten digits

Each MNIST digit (from project 01's data) is treated as a distribution of ink. Moving a unit of ink from pixel
pᵢ to pixel qⱼ costs ‖pᵢ − qⱼ‖², and the optimum is the squared Wasserstein-2 distance. One variable per
pair of inked pixels gives around 40,000 variables. One row is redundant (both marginals sum to 1), so
`TransportOperator` drops it and supplies A D Aᵀ in closed form: diagonal blocks of row and column sums of D,
off-diagonal blocks D itself. The constraint matrix is never formed.

| digits | pixels | variables | iterations | time | vs HiGHS | certified |
|---|---|---|---|---|---|---|
| 3 → 8 | 210 × 183 | 38,430 | 18 | 0.44 s | 1.5e−10 | yes |
| 1 → 0 | 64 × 193 | 12,352 | 18 | 0.14 s | 5.9e−12 | yes |
| 7 → 5 | 116 × 174 | 20,184 | 17 | 0.21 s | 4.3e−10 | yes |
| 2 → 9 | 165 × 129 | 21,285 | 14 | 0.30 s | 3.1e−11 | yes |
| 4 → 6 | 120 × 172 | 20,640 | 16 | 0.20 s | 8.1e−10 | yes |

The certificate is the pair of dual potentials φ on the source and ψ on the target, with φᵢ + ψⱼ ≤ Cᵢⱼ for
every pair. The page draws them as images, and it animates the plan by displacement interpolation: each
parcel of ink moves in a straight line from pᵢ to qⱼ.

### Stretch goal: quadratic programs and a support vector machine

The soft-margin SVM dual is a QP:

  minimize ½αᵀQα − 1ᵀα  s.t.  yᵀα = 0,  0 ≤ α ≤ C,   Qᵢⱼ = yᵢyⱼK(xᵢ, xⱼ).

The box is handled by the upper-bound support in the IPM, and the single equality gives a 1 × 1 normal
equation. The offset of the classifier f(x) = Σ αⱼyⱼK(xⱼ, x) + β falls out of the solver. For a point
strictly inside the box, stationarity reads yᵢ(f(xᵢ) − β) − 1 − λyᵢ = 0, and with yᵢf(xᵢ) = 1 that gives
β = −λ, where λ is the multiplier of yᵀα = 0. So no averaging over support vectors is needed. A test checks
that every margin point has yᵢf(xᵢ) = 1 to 10⁻⁵.

On the Wisconsin breast-cancer data (398 training and 171 test patients, 30 standardized features), compared
with libsvm through scikit-learn's `SVC(tol=1e-10)`:

| kernel, C | iterations | dual objective | libsvm | max diff in f(x), test set | test accuracy (both) | support vectors (libsvm) |
|---|---|---|---|---|---|---|
| linear, 0.1 | 12 | 2.886045563 | 2.886045571 | 1.4e−5 | 95.9% | 45 (44) |
| linear, 1 | 12 | 14.197500868 | 14.197500868 | 6.5e−6 | 95.3% | 27 (27) |
| linear, 10 | 11 | 79.530619962 | 79.530619964 | 9.1e−5 | 95.3% | 25 (25) |
| Gaussian, 0.1 | 10 | 12.547432513 | 12.547432513 | 2.2e−8 | 91.8% | 183 (183) |
| Gaussian, 1 | 13 | 42.768068163 | 42.768068165 | 3.9e−7 | 95.3% | 97 (96) |
| Gaussian, 10 | 13 | 107.865835635 | 107.865835665 | 5.0e−5 | 94.7% | 75 (74) |

The dual objectives agree to 8 or more significant figures and the test predictions are identical. The
support-vector counts differ by one in three cases because one coefficient lies right at the 10⁻⁶·C cutoff.
libsvm is about 50 times faster (SMO is built for this problem; a dense IPM factors a 398 × 398 matrix every
iteration).

## Limitations

- The simplex method is a dense tableau, which suits teaching and exact certificates. It costs O(mn) per pivot,
  so it does not scale; a production code would use the revised method with an LU factorization of the basis.
- The IPM settles infeasibility and unboundedness with phase-I problems. Production solvers use a homogeneous
  self-dual embedding instead. Mine still returns a certificate, at the cost of up to two extra solves.
- On a degenerate problem the interior-point solution lies in the relative interior of the optimal face, away
  from the vertices. The digit transport plans use 704 routes where a vertex solution would use at most 392.
  Both are optimal; I did not implement crossover.
- In the hero figure the interior-point method starts at the analytic centre, so its iterates stay inside the
  solid. Everywhere else it uses Mehrotra's infeasible starting point.
- In-browser timings on the page are slower than these CPython figures, typically 3–5× under Pyodide.

## Bugs worth remembering

- The fixed 10⁻¹² × max(diag) regularization stalled the method on Klee–Minty problems with n ≥ 13, as
  described above. A shift that looks tiny next to the largest entry can dwarf the smallest.
- My first simplex took the first unit column it found as each row's starting basic variable. On Klee–Minty the
  column of xₙ is a unit vector, so the method started at the optimum and took 0 pivots. Scanning from the
  right, where the slack columns are, gives the textbook start at the origin.
- In Schibsted Grotesk, tabular figures also widen punctuation. Applied to the whole page, they put a space
  before every comma, so the page now applies them only to number columns.

## References

Boyd and Vandenberghe, *Convex Optimization* (2004), ch. 5 and 11 · Nocedal and Wright, *Numerical Optimization*
(2006), ch. 13–14 and 16 · Chvátal, *Linear Programming* (1983) · Mehrotra, "On the implementation of a
primal–dual interior point method", SIAM J. Optim. 2 (1992) · Wright, "Modified Cholesky factorizations in
interior-point algorithms for linear programming", SIAM J. Optim. 9 (1999) · Klee and Minty, "How good is the
simplex algorithm?" (1972) · Bland, "New finite pivoting rules for the simplex method" (1977) · Stigler, "The
cost of subsistence", J. Farm Econ. 27 (1945); data as transcribed in Google OR-tools (Apache-2.0) · Dantzig,
*Linear Programming and Extensions* (1963).
