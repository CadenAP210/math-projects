# Wavelets and compressed sensing

Wavelet compression and compressed sensing, written from scratch in NumPy:

- Haar and Daubechies filters, derived from their defining conditions by spectral factorization;
- a periodic orthogonal wavelet transform in one and two dimensions;
- a compressor that keeps the largest coefficients;
- ISTA and FISTA for L1-regularized least squares, and the phase transition of L1 recovery against Donoho and
  Tanner's curve;
- the stretch goals: FISTA acceleration, and a simulated single-pixel camera that rebuilds a 128 × 128 picture
  from a quarter as many measurements as pixels.

Open the demo by serving the repository root (`python3 serve.py`) and going to
<http://127.0.0.1:8765/18-wavelets-compressed-sensing/web/>. Everything on the page is computed by this package,
running in the browser with Pyodide.

![The same patterns, rebuilt four ways](results/recovery.png)

*64 × 64 pictures from 25% as many measurements as pixels. The second column takes mostly coarse Hadamard
patterns and solves for the picture with the sparsest wavelet coefficients (L1); the third uses the same
measurements linearly. Gaussian measurements are the textbook case, and least squares on them is the naive
answer the project brief asks to compare against.*

```
sparsity/
  filters.py      Haar and Daubechies filters by spectral factorization; the quadrature-mirror high-pass
  dwt.py          periodic orthogonal DWT in 1D and 2D (Mallat's pyramid layout), as vectorized gathers
  compress.py     keep the k largest coefficients; PSNR; PSNR curves from one sort (Parseval)
  cs.py           Gaussian measurements with unit columns, soft thresholding, ISTA/FISTA, continuation,
                  debiasing, basis pursuit through project 15's LP solver, the Donoho–Tanner curve
  camera.py       the single-pixel camera: 2D Walsh–Hadamard patterns, three ways of choosing them
  experiments.py  the phase transition (batched over trials), RIP checks, image recovery
scripts/prepare_data.py   builds data/images.npz (sources in data/ATTRIBUTION.md)
scripts/analyze.py        every number below; writes results/ and data/web/metrics.json
tests/                    68 tests
web/                      the page and its Python bridge
```

`python3 -m pytest -q tests` runs the tests. `python3 scripts/analyze.py` reproduces every table in about four
minutes (`--quick` for a fast check of the script).

## Wavelets

### The filters

A low-pass filter h of length 2p gives an orthonormal wavelet basis when its shifts by even amounts are
orthonormal (Σₖ hₖ hₖ₊₂ⱼ = δⱼ) and its taps sum to √2. The high-pass partner is gₖ = (−1)ᵏ h₂ₚ₋₁₋ₖ. Daubechies
asked for the shortest such h whose high-pass filter is zero on every polynomial of degree below p (p vanishing
moments). That forces a zero of order p at ω = π:

    |H(ω)|² = 2 cos²ᵖ(ω/2) · P(sin²(ω/2)),    P(y) = Σₖ₍ₖ₌₀…ₚ₋₁₎ C(p − 1 + k, k) yᵏ.

P is the polynomial that makes |H(ω)|² + |H(ω + π)|² = 2, which is the orthonormality condition written in
frequency. Substituting y = (2 − z − 1/z)/4 turns P into a polynomial in z whose roots come in pairs r, 1/r.
`filters.daubechies` keeps the roots inside the unit circle, multiplies by (1 + z)ᵖ and normalizes. For p = 2
this gives Daubechies' D4,

    h = (1 + √3, 3 + √3, 3 − √3, 1 − √3) / 4√2,

matching the closed form to 3 × 10⁻¹⁶. The tests check orthonormality and the vanishing moments for p = 1 to 6.

### The transform

One level of the periodic transform is

    aₙ = Σₖ hₖ x₍₂ₙ₊ₖ₎ mod N,    dₙ = Σₖ gₖ x₍₂ₙ₊ₖ₎ mod N.

The 2-shifted copies of h and g, stacked as rows, form an orthogonal N × N matrix, so the inverse is the transpose.
The multilevel transform repeats the split on the averages, and the 2D transform does rows then columns of the
current low-pass block. Levels stop while each stage is still at least as long as the filter; past that the
wrap-around folds a filter onto itself and the matrix stops being orthogonal.

On a 256 × 256 image, for all four wavelets:

| | Haar | D4 | D6 | D8 |
|---|---:|---:|---:|---:|
| Levels | 8 | 7 | 6 | 6 |
| Largest reconstruction error | 3e-15 | 5e-15 | 4e-15 | 4e-14 |
| Time, forward 2D transform | 0.7 ms | 0.9 ms | 1.1 ms | 1.3 ms |

The explicit 64 × 64 matrices satisfy W Wᵀ = I to 4 × 10⁻¹⁴, and the coefficients' energy equals the pixels' energy
to 1 part in 10¹³.

### Sparsity

Because the transform is orthonormal, the squared error of a compressed image equals the energy of the coefficients
it drops (Parseval). Keeping the k largest is therefore the best k-term approximation in that basis, and the whole
PSNR curve comes from one sort.

| Share of energy in the largest 5% | Pagoda | Dahlia | Shapes |
|---|---:|---:|---:|
| D4 coefficients | 99.08% | 99.42% | 99.86% |
| Pixels, mean removed | 13.5% | 15.3% | 21.8% |

![Pixel values and wavelet details](results/sparsity.png)

The histograms show pixel values spread over the whole range while the wavelet details pile up at zero. In the
decay plots, sorted pixel magnitudes stay near their maximum until the last few percent, and the D4 coefficients
fall by three orders of magnitude within the first 10%. The shapes picture is piecewise constant, so its Haar
transform is exactly sparse: only 4.1% of the coefficients are nonzero, and keeping them rebuilds the picture
exactly.

PSNR at 256 × 256, by share of coefficients kept:

| Picture | Wavelet | 1% | 2% | 5% | 10% | 20% |
|---|---|---:|---:|---:|---:|---:|
| Pagoda | Haar | 20.9 | 22.2 | 24.7 | 27.7 | 32.8 |
| | D4 | 20.8 | 22.1 | 24.7 | 27.7 | 32.6 |
| | D8 | 20.7 | 22.1 | 24.7 | 27.7 | 32.4 |
| Dahlia | Haar | 23.2 | 25.2 | 29.1 | 33.5 | 39.9 |
| | D4 | 23.6 | 25.7 | 29.8 | 34.6 | 42.0 |
| | D8 | 23.7 | 25.8 | 29.8 | 34.5 | 41.5 |
| Shapes | Haar | 24.7 | 29.3 | exact | exact | exact |
| | D4 | 24.7 | 27.8 | 36.0 | 56.8 | exact |
| | D8 | 25.1 | 28.1 | 34.2 | 43.9 | 70.9 |

![PSNR against coefficients kept](results/psnr.png)

Smoother wavelets help on the dahlia, whose petals are smooth gradients. They make no difference on the pagoda,
which is mostly hard edges and texture, and they hurt on the shapes, where a longer filter means each edge touches
more coefficients.

## Compressed sensing

### The problem and the solver

Measure a vector x₀ ∈ ℝⁿ with k nonzeros as y = A x₀, where A is m × n and m < n. Least squares returns the
solution of smallest L2 norm, A⁺y, which spreads energy over every entry. Asking for the fewest nonzeros is
combinatorial. The L1 norm is the convex function closest to that count on the unit cube, so

    minimize  F(x) = ½‖Ax − y‖² + λ‖x‖₁

is a convex problem, and its solutions are sparse. With L ≥ ‖A‖², proximal gradient (ISTA) steps along the
gradient of the smooth part and then applies the proximal map of λ‖·‖₁, which is soft thresholding:

    x⁺ = S₍λ/L₎( x − Aᵀ(Ax − y)/L ),    S_t(v) = sign(v) · max(|v| − t, 0).

ISTA guarantees F(xₖ) − F* ≤ L‖x₀ − x*‖² / 2k. FISTA (Beck and Teboulle, 2009) evaluates the step at an
extrapolated point zₖ = xₖ + ((tₖ₋₁ − 1)/tₖ)(xₖ − xₖ₋₁) and improves this to 2L‖x₀ − x*‖² / (k + 1)². A test checks
the soft-thresholding formula against a brute-force minimization of ½(x − v)² + t|x|, and another checks that
the answer satisfies the optimality conditions: Aᵀ(Ax − y) = −λ sign(x) on the support and |Aᵀ(Ax − y)| ≤ λ off
it.

Every column of A is scaled to unit norm. Without that, the same λ penalizes some coefficients more than others,
and the step size is set by the longest column. This is the pitfall the project brief warns about. The camera's
patterns are scaled the same way.

On a problem with n = 400, m = 160, k = 30 and λ = 0.02 ‖Aᵀy‖∞:

| | ISTA | FISTA |
|---|---:|---:|
| Iterations to (F − F*)/F* < 10⁻⁶ | 199 | 86 |
| (F − F*)/F* after 100 iterations | 3.1e-2 | 1.6e-7 |
| Bound holds at every iteration | yes | yes |

![ISTA and FISTA against their bounds](results/ista_fista.png)

For exact recovery the solver follows λ down from ‖Aᵀy‖∞ (where x = 0 is optimal) to 10⁻⁴ of that in eight
warm-started stages, then refits by least squares on the support it found. The L1 penalty shrinks every kept entry
by about λ, and the refit removes that bias. On one problem with n = 250, m = 100 and k = 20, this recovers x₀ to
9 × 10⁻¹⁶. Basis pursuit (min ‖x‖₁ subject to Ax = y), written as a linear program and solved by
[project 15's interior-point method](../15-lp-solver), gives the same vector to 3 × 10⁻¹² with a valid optimality
certificate. Least squares is off by 81%.

### The phase transition

Whether L1 recovers x₀ depends almost entirely on δ = m/n and ρ = k/m. The grid below solves 30 random problems
with n = 200 at each of 380 points, Gaussian entries and Gaussian nonzeros, and counts relative error below 10⁻³ as
success. The batched solver runs all 30 trials of a cell as one stack of matrix products; the grid takes 3.5
minutes.

![Phase transition](results/phase_transition.png)

The red curve is the large-n limit. Donoho and Tanner found it by counting faces of random projections of the
cross-polytope. Amelunxen, Lotz, McCoy and Tropp (2014) later showed it equals the statistical dimension of the
L1 descent cone, which is a one-dimensional minimization:

    δ(ρ') = inf over τ ≥ 0 of  ρ'(1 + τ²) + 2(1 − ρ') ∫τ^∞ (u − τ)² φ(u) du,    ρ' = k/n.

`cs.transition_curve` minimizes that numerically and inverts it, giving ρ = 0.385 at δ = 0.5, which matches the
published value. At n = 200 the measured 50% boundary sits on average 0.015 from the curve and at most 0.045 away;
the boundary is sharper and closer for larger n.

### The restricted isometry property

The standard sufficient condition for recovery asks that every m × k submatrix of A be nearly an isometry: all
its squared singular values in [1 − δₖ, 1 + δₖ] with δₖ small. Sampling 200 random supports of a 200 × 400
Gaussian A:

| k | 5 | 10 | 20 | 40 | 80 |
|---|---:|---:|---:|---:|---:|
| Smallest σ² seen | 0.66 | 0.58 | 0.43 | 0.24 | 0.11 |
| Largest σ² seen | 1.39 | 1.53 | 1.90 | 2.20 | 2.78 |

At k = 20 the constant is already about 0.9, too large for any of the usual RIP theorems to promise anything, and
sampling only shows a lower bound on the true constant. Yet at δ = 0.5 the phase diagram shows L1 recovering
k = 20 and more every time. RIP bounds hold for every sparse vector at once and are very conservative at this
size. The phase-transition curve describes a typical sparse vector, which is what the experiments draw.

## The single-pixel camera

A single-pixel camera has one light sensor and a mirror array that shows a pattern. Each exposure records
⟨pattern, scene⟩. Here the patterns are 2D Walsh–Hadamard functions, outer products of Hadamard rows, so every
mirror is +1 or −1. In hardware that means two 0/1 exposures subtracted. Applying all N² patterns is an
orthogonal transform, done by a fast Walsh–Hadamard transform in O(N² log N). The question is which m patterns to
take:

- Fully random, after flipping the sign of each pixel at random. This is the case the theory covers. Without the
  random signs, Hadamard patterns line up with Haar wavelets (both are built from the same ±1 blocks), and each
  measurement would see a few whole wavelets and nothing of the rest.
- Mostly coarse, as practical single-pixel cameras do: half the budget on the lowest-sequency patterns (sequency,
  the number of sign changes, plays the part of frequency) and the rest at random with density falling as
  1/(1 + r)². This follows Adcock, Hansen, Poon and Roman (2017). Natural images keep most of their energy at
  coarse scales, so that is where to measure densely.
- Coarsest only, rebuilt linearly: the m lowest-sequency patterns, with everything unmeasured set to zero. This
  uses no sparsity at all, and it is the baseline the other methods have to beat.

The recovery solves the L1 problem in the wavelet domain: x = Wᵀc, A is the camera composed with the inverse D4
transform, the penalty skips the coarsest averages, and λ = 10⁻³ ‖Aᵀy‖∞. FISTA runs for 400 iterations.

### Results at 64 × 64

PSNR in dB:

| Picture | Measurements | Mostly coarse, L1 | Fully random, L1 | Gaussian, L1 | Gaussian, least squares | Coarsest only, linear |
|---|---:|---:|---:|---:|---:|---:|
| Pagoda | 10% | 20.2 | 16.2 | 15.3 | 4.9 | 22.0 |
| | 25% | 23.2 | 19.7 | 19.1 | 5.6 | 24.6 |
| | 50% | 27.5 | 23.8 | 24.3 | 7.3 | 28.0 |
| Dahlia | 10% | 20.7 | 16.5 | 16.0 | 7.9 | 21.5 |
| | 25% | 23.5 | 20.6 | 20.1 | 8.7 | 24.3 |
| | 50% | 28.1 | 25.3 | 25.0 | 10.5 | 27.2 |
| Shapes | 10% | 19.0 | 14.2 | 14.8 | 8.2 | 19.8 |
| | 25% | 24.1 | 19.0 | 19.3 | 9.0 | 23.3 |
| | 50% | 33.0 | 27.0 | 26.5 | 10.7 | 26.2 |
| Digit | 10% | 25.6 | 18.3 | 18.4 | 13.5 | 23.3 |
| | 25% | 33.7 | 29.2 | 29.0 | 14.3 | 27.7 |
| | 50% | 44.3 | 46.4 | 42.8 | 16.0 | 29.9 |

![PSNR against number of measurements](results/recovery_curves.png)

What the table shows:

- On the same Gaussian measurements, L1 beats least squares in every row, by 5 to 27 dB; the least-squares pictures are mostly noise.
- Taking mostly coarse patterns gains 3 to 4 dB over fully random ones on the photographs.
- The plain linear baseline is hard to beat on small photographs. It wins on the pagoda at every size, and on
  the dahlia up to a quarter of the pixels. L1 pulls ahead on the dahlia at half the pixels, on the sparser
  shapes and digit pictures, and at larger sizes. The 128 × 128 dahlia at 25% gives 26.4 dB against the linear
  24.8, in 0.7 s of CPython.
- On the digit at 50%, fully random patterns finally beat the coarse ones. The digit is sparse enough that the
  theory's case wins once there are enough measurements.

The gap to the best possible result is large. If an oracle kept the best m/3 D4 coefficients, the dahlia at 25%
would reach 25.9 dB and the digit 39.1 dB. The pictures are only approximately sparse, and at 64 × 64 there are
too few wavelet levels for the coefficients to decay far.

### Noise

Sensor noise is added to each measurement as a percentage of the RMS measurement. For the dahlia at 25%, mostly
coarse, with λ chosen from four values for each noise level:

| Noise | 0 | 1% | 3% | 10% |
|---|---:|---:|---:|---:|
| L1 | 23.7 | 23.7 | 23.6 | 22.4 |
| Same measurements, linear | 22.8 | 22.8 | 22.7 | 21.6 |

The recovery degrades smoothly. A larger λ is the right response to noise; the page raises it with the noise
slider.

## The web page

`web/` runs the package in the browser with Pyodide.

- The single-pixel camera at the top measures a 128 × 128 scene and shows the linear answer next to FISTA's
  picture as it develops, ten iterations at a time. It also shows a strip of the mirror patterns, a map of which
  patterns were taken, and PSNR against iteration. You can change the scene, the number of exposures, the noise,
  the pattern choice, and the solver (ISTA or FISTA, to watch the difference in speed).
- The compression explorer keeps a chosen share of coefficients for any picture and wavelet, and shows the
  pyramid with the kept coefficients lit. Clicking a coefficient shows its basis image.
- The filters section draws φ and ψ for the chosen wavelet by inverting a single coefficient.
- The phase diagram is the precomputed grid with the theoretical curve. Clicking a square solves 20 new problems
  there and shows the first one: the true vector, the L1 answer, least squares, and ISTA against FISTA with their
  bounds.

The page's design is a darkroom: prints with frame numbers, the mirror patterns as a film strip, safelight red for
the L1 answer and developer cyan for the linear one.

## Limitations

- The transform is periodic, so the left and right edges of a picture are treated as neighbours. Symmetric
  extension or boundary wavelets would remove the extra coefficients this creates at the borders.
- Total-variation minimization, the other stretch-goal option, isn't built. It would likely beat wavelet L1 on
  the shapes picture.
- The camera simulation has ideal ±1 mirrors and Gaussian noise. A real device has 0/1 mirrors, photon noise and
  calibration error.
- PyWavelets isn't installed here, so the filters are checked against Daubechies' closed form and their defining
  conditions instead of against a library.

## Bugs worth remembering

The first ±1 sensing operator was a 1D scrambled Hadamard transform. Image recovery stalled around 20 dB, and
the result barely moved as λ changed by a factor of 100. An image built to be exactly sparse in D4 came back to
90 dB, so the solver was right. The limit came from the pictures not being sparse enough for uniformly random
patterns. That led to the coarse-first sampling, which gained 3 to 4 dB on the photographs.

The page's φ and ψ plot showed a stray bump at the left edge: ψ was long enough to wrap around the periodic
signal. Each function is now cropped to its own support [0, 2p − 1] on a signal long enough for any of the four
wavelets.

## References

Daubechies, *Ten Lectures on Wavelets* (1992). Mallat, *A Wavelet Tour of Signal Processing*. Candès and Wakin,
"An Introduction to Compressive Sampling" (2008). Beck and Teboulle, "A Fast Iterative Shrinkage-Thresholding
Algorithm" (2009). Donoho and Tanner, "Counting faces of randomly projected polytopes" (2009). Amelunxen, Lotz,
McCoy and Tropp, "Living on the edge" (2014). Adcock, Hansen, Poon and Roman, "Breaking the coherence barrier"
(2017). Duarte et al., "Single-pixel imaging via compressive sampling" (2008).

Photographs: scikit-learn sample images, CC BY 2.0 (see `data/ATTRIBUTION.md`). Digit: MNIST.
