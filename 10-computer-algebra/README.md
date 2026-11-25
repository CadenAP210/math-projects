# Computer algebra system

A computer algebra system written from scratch in pure Python, with exact rational arithmetic (`fractions.Fraction`)
and no dependencies. It simplifies, differentiates, factors over ℚ, integrates rational functions, solves polynomial
equations up to degree four in radicals, expands Taylor series and computes Gröbner bases, and it records the steps
of each. The stretch goal covers both options in the brief: the rational-function case of the Risch algorithm
(Hermite reduction and the Rothstein–Trager resultant) and Gröbner bases with Buchberger's algorithm. The web page
runs the same code in the browser through Pyodide.

SymPy appears only in the tests and the comparison script, as a referee. Across 9,700 random cases there are no
mismatches. Along the way the script found 6 integrals where SymPy 1.14 is the one that's wrong.

What's built:

- **Expression trees** (`cas/expr.py`): immutable nodes for numbers, symbols, the constants i and π, sums, products,
  powers and the functions sin, cos, tan, exp, log and atan. The canonicalizer comes with a measure that proves it
  terminates (below).
- **Printing** (`cas/printing.py`): plain text and LaTeX, highest degree first, with negative powers shown as
  fractions.
- **Parser** (`cas/parse.py`): precedence climbing with implicit multiplication, so `2x(x+1)^2` and `xy` work.
- **Differentiation** (`cas/diff.py`), which names the rule used at each step.
- **Polynomials over ℚ** (`cas/poly.py`): division, gcd and extended gcd, Yun's square-free decomposition, the
  resultant, and two complete factorization algorithms over ℚ: Berlekamp–Zassenhaus (`cas/zassenhaus.py`) and
  Kronecker.
- **Rational functions** (`cas/rational.py`), plus exact equality of expressions as rational functions over atoms
  (radicals included).
- **Partial fractions and integration** (`cas/integrate.py`).
- **Solving** (`cas/solve.py`): the quadratic formula, Cardano and Ferrari, applied to each irreducible factor.
- **Taylor series** (`cas/series.py`) by power-series arithmetic.
- **Gröbner bases** (`cas/groebner.py`) in lex, grlex and grevlex order, and solving polynomial systems with them.
- **Operations with steps** (`cas/ops.py`), which is what the web page calls.

## Running it

```
pip install pytest sympy matplotlib      # sympy and matplotlib only for tests and scripts
python -m pytest                         # 51 tests, about 4 s
python scripts/differential.py           # 9,700 random cases against SymPy (about 40 minutes; --quick for 1/10)
python scripts/analyze.py                # benchmarks, termination statistics, results/*.png
python serve.py                          # from the repo root, then open /10-computer-algebra/web/
```

## The canonicalizer, and why it stops

Every expression is rewritten bottom-up into a canonical form. Sums and products are flattened and their arguments
sorted by a fixed total order, so the rewriting works modulo associativity and commutativity. Within that form the
rules are:

- fold numbers, and drop the identities 0 + a and 1·a;
- combine like terms (2x + 3x → 5x) and equal bases (x²·x³ → x⁵, x·x⁻¹ → 1);
- distribute an integer power over a product, ((xy)² → x²y²);
- (xᵏ)ⁿ → xᵏⁿ when n is an integer, and any rational power of a positive number;
- iⁿ reduced mod 4, eᵃ·eᵇ → eᵃ⁺ᵇ, and known function values (sin 0, log 1, exp 0, …).

Two rules are deliberately left out because they break termination or correctness: (eᵃ)ⁿ → eⁿᵃ, which competes
with the product rule, and (xʸ)ⁿ → xʸⁿ for symbolic y, which is false for complex x. A lone i³ or i⁻¹ stays as
written; inside a product it becomes −i.

A rewrite system terminates if a measure into a well-founded order goes down at every step. Here
μ(e) = (W, F, M, E, N, X) is compared lexicographically. Lists of natural numbers in lexicographic order are
well-founded, so no infinite rewrite chain exists.

| | counts |
|---|---|
| W | 2 for every symbol, constant and function node (numbers weigh 0) |
| F | power nodes with a non-integer exponent |
| M | product nodes |
| E | product nodes inside the base of an integer power |
| N | all nodes |
| X | the size of the numbers, \|p\| + q for each p/q |

Each rule lowers μ, and it is always one of the earlier components that moves first. Combining like terms removes
a copy of the term, so W falls. Distributing (xy)² → x²y² adds nodes but empties the product out of the power's base,
so E falls before N can rise. Folding numbers keeps W through E fixed and lowers N. `canon(e, check_measure=True)`
asserts the decrease at every recorded rewrite, and the tests run it on random expressions. `scripts/analyze.py`
replays 3,000 random expressions: 10,064 rewrites, every one lowering μ, decided by W 3,126 times, F 80, M 1,262,
E 388 and N 5,208. X never decided a rewrite in that sample; it is there as the last tie-breaker, for a rewrite that
would change only the size of a number.

## Integration

`integrate` follows the rational case of the Risch algorithm:

1. **Divide.** f = S + A/D with deg A < deg D; S integrates term by term.
2. **Hermite reduction.** Split A/D over the square-free factorization D = Π Dᵢⁱ. For a block B/Vᵏ with k ≥ 2, write
   B = s·V + t·V′ (possible because gcd(V, V′) = 1), so
   ∫ B/Vᵏ = −t/((k−1)Vᵏ⁻¹) + ∫ (s + t′/(k−1))/Vᵏ⁻¹. Repeating this produces the whole rational part of the answer
   using only gcds.
3. **Rothstein–Trager.** What's left is ∫ A/D with D square-free. The coefficients of its logarithms are exactly the
   roots of R(t) = res_x(D, A − t·D′), and each root c contributes c·log gcd(A − c·D′, D). Rational roots give
   logarithms with rational coefficients, without factoring D. R is computed by evaluation at deg D + 1 points and
   interpolation.
4. **Irrational residues.** The remainder is split by partial fractions. Quadratic factors give arctan (complex
   roots) or a pair of logs with a square root (real roots). An irreducible factor p of degree three or more
   becomes Σ_{p(α)=0} c(α)/p′(α)·log(x − α), which is exact but not expressible in radicals in general.

Answers are checked by differentiating them. A root sum differentiates to c(x)/p(x), the partial-fraction expansion
of c/p over its simple roots, so even those answers are proved equal to the integrand exactly, not just at sample
points. 403 of the 1,000 random integrals needed a root sum.

## Factoring over ℚ

Kronecker's method was the first version: interpolate every candidate factor through divisors of f's values at
integer points. It is exact but exponential, taking 22.7 s at degree 8 and more than a minute at degree 10.
Berlekamp–Zassenhaus replaced it:

1. Make f square-free and primitive, and pick a prime p that keeps it square-free mod p.
2. Factor mod p: distinct-degree factorization, then Cantor–Zassenhaus equal-degree splitting.
3. Lift every factor at once with multifactor Hensel lifting, to a modulus beyond twice the Mignotte bound on the
   coefficients of any true factor.
4. Recombine: try products of lifted factors, smallest subsets first, keeping those that divide exactly.

Kronecker stays in the code as an independent check (the tests compare the two). Measured on products of two
random irreducible polynomials (best of three, CPython on a laptop):

| degree | Zassenhaus | Kronecker | SymPy |
|---|---|---|---|
| 4 | 0.4 ms | 6.1 ms | 0.6 ms |
| 8 | 1.2 ms | 22.7 s | 1.0 ms |
| 16 | 4.9 ms | over 60 s | 2.8 ms |
| 32 | 45 ms | | 8.0 ms |

![Factoring time against degree](results/factoring.png)

## Solving and series

`solve` factors over ℚ first, so rational roots come out exactly, and then applies the formula for each irreducible
factor: quadratic, Cardano for cubics (second cube root taken as −p/(3u) so that the pair matches), and Ferrari for
quartics with the resolvent cubic 8m³ + 8pm² + (2p² − 8r)m − q². An irreducible factor of degree five or more is
refused with a note on Abel–Ruffini. Every root is checked numerically.

`taylor` builds truncated power series by recurrence: Cauchy products, reciprocal, exp, sin/cos, log, atan, and
rational powers by Miller's formula.

## Gröbner bases

Buchberger's algorithm with the normal selection strategy, Buchberger's product criterion and the chain criterion,
finished by interreduction to the unique reduced basis. A lex basis is triangular, so `solve_system` solves the
one-variable polynomial at the bottom exactly and substitutes upward. On the standard small benchmarks every basis
is identical to SymPy's: circle ∩ line, cyclic-3, cyclic-4 (6 polynomials in lex, 2.2 ms), katsura-3 and the twisted
cubic.

## Checked against SymPy

`scripts/differential.py` generates random inputs for each operation and compares with SymPy. "Proved" means
SymPy simplifies the difference to zero, or this engine's exact equality test does. "At points" means the two agree
to 10⁻⁹ at random complex points where SymPy's simplifier gives up.

| operation | cases | proved | at points | mismatch | SymPy wrong | set aside | ours | SymPy |
|---|---|---|---|---|---|---|---|---|
| canonical form keeps the value | 1000 | 983 | 0 | 0 | 0 | 17 | 0.04 s | 1.3 s |
| expand polynomials | 1000 | 975 | 0 | 0 | 0 | 25 | 0.35 s | 0.64 s |
| differentiate | 1000 | 1000 | 0 | 0 | 0 | 0 | 0.08 s | 0.54 s |
| polynomial gcd | 1000 | 1000 | 0 | 0 | 0 | 0 | 0.06 s | 0.31 s |
| factor over ℚ | 1000 | 1000 | 0 | 0 | 0 | 0 | 1.3 s | 2.6 s |
| partial fractions | 1000 | 1000 | 0 | 0 | 0 | 0 | 3.2 s | 16.7 s |
| integrate (derivative = integrand) | 1000 | 1000 | 0 | 0 | 0 | 0 | 6.4 s | |
| integrate, same as sympy.integrate | 200 | 143 | 9 | 0 | 6 | 42 | 1.1 s | 155 s |
| solve, degree ≤ 4 | 1000 | 865 | 135 | 0 | 0 | 0 | 1.6 s | 0.86 s |
| Taylor series, order 4 | 1000 | 808 | 1 | 0 | 0 | 191 | 0.29 s | 3.1 s |
| Gröbner basis, lex | 250 | 249 | 0 | 0 | 0 | 1 | 1.5 s | 1.2 s |
| Gröbner basis, grevlex | 250 | 250 | 0 | 0 | 0 | 0 | 0.73 s | 0.30 s |

Cases set aside had nothing to compare: a division by zero, a pole at the expansion point, or, in the
sympy.integrate row, an integral SymPy didn't finish within 20 seconds. One Taylor case is set aside for a different
reason: √((x − 7/4)³) at x = 0 sits on the square root's branch cut. This engine follows the principal value along
the real line, which matches SymPy's own value of the function at 0; SymPy's series takes the other side of the cut.

![Comparison results](results/differential.png)

## Honest notes

- **SymPy 1.14 is wrong on 6 of the 200 integrals** in the sympy.integrate row. For example, for
  ∫ (6x³ − 4x² − x − 1)/(−4x³ − x² − 2x + 1) dx it returns −3x/2 plus a single log term at one root of the cubic,
  and differentiating that does not give back the integrand. `sympy.integrals.rationaltools.ratint` gives the same
  wrong answer. This engine's answers for all 6 differentiate back to the integrand exactly. The cases are listed in
  `results/differential.json`.
- **Casus irreducibilis.** A cubic with three real roots has no expression in real radicals, so Cardano's formula
  goes through complex cube roots even when every root is real.
- **Root sums are not radicals.** For an irreducible denominator factor of degree three or more the log part is
  left as a sum over its roots.
- **The integrator handles rational functions only.** Anything else is refused with a message rather than guessed.
- **Simplification is canonicalization, not "simplest form".** √8·√2 stays as written because no rule combines
  different numeric bases under one root.

## Bugs worth remembering

- **expand looped forever** on a power of a sum: the power became a product of copies, which canonicalized back into
  a power. Expansion now multiplies out directly instead of going through the canonicalizer.
- **x/(2x) did not cancel.** That needed the distribute rule, and the distribute rule needed a new measure: its
  output has more nodes, so the old (W, M, N, X) didn't go down. The E component was added for it.
- **x²/exp(x)² looped.** Exponential factors were being collected in two places, as power bases and as functions,
  and the two passes undid each other. Every factor is now collected by its base in one pass.
- **The resultant's sign.** R(t) = res(A − t·D′, D) carries a sign (−1)^(deg·deg) that flips at the values of t where
  A − t·D′ drops degree, which corrupted the interpolation. res(D, A − t·D′) with D monic is just the product of
  A − t·D′ over D's roots, with no sign. Separately, SymPy's `resultant` uses a different sign convention from the
  Sylvester determinant, so the tests check against the determinant itself.
- **Checking root sums numerically was fragile.** Comparing derivatives at sample points next to huge coefficients
  produced false alarms. Differentiating the root sum symbolically to c(x)/p(x) made the check exact.
