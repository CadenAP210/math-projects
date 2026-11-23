# Spectral methods and FFT lab

A fast Fourier transform written from scratch in Python and NumPy, and what it makes possible:

- spectral differentiation;
- the chaotic Kuramoto–Sivashinsky equation, solved with an integrating factor and with ETDRK4;
- aliasing and the 2/3 rule;
- the stretch goal, 2-D incompressible Navier–Stokes, with its energy spectrum;
- a live spectrogram and pitch tracker that runs on your microphone in the browser.

`numpy.fft` appears only in the tests and the benchmark, as the reference to beat. Everything else, including
the web page, uses the transform in `spectral/fft.py`.

![Spectral against finite-difference error, linear N axis](results/convergence.png)

The plot above is the reason spectral methods exist. With N on a linear axis, a straight line means
exponential convergence:

- **Spectral derivative of e^(sin x):** reaches rounding error (10⁻¹⁴) with 32 points.
- **Sixth-order finite differences:** at 32 points they are still near 10⁻⁵.
- **Finite differences of every order:** their error falls as N^(−p), a curve that bends away on these axes.
- **|sin x|³, whose third derivative jumps:** no method does better than N⁻².

## The mathematics

**The DFT is a unitary matrix.** X_k = Σ_n x_n e^(−2πikn/N), so X = F x with F_kn = ω^(kn) and ω = e^(−2πi/N).
The columns of F/√N are orthonormal, so F/√N is unitary. Its inverse is its conjugate transpose, and
Parseval's identity Σ|x|² = Σ|X|²/N follows. Applying it twice reverses the input, so (F/√N)⁴ = I and its
eigenvalues are ±1 and ±i. The tests check all of this.

**Cooley–Tukey.** Split the sum into even and odd n. With E and O the length-N/2 transforms of the even and
odd samples,

    X_k = E_k + ω^k O_k,     X_{k+N/2} = E_k − ω^k O_k,

because ω^(N/2) = −1. Each level costs O(N) multiplications, and halving reaches length 1 after log₂ N
levels, so the total is O(N log N).

- **The recursive version** (`fft_recursive`) is this formula written as code.
- **The iterative version** (`fft`) first permutes the input by bit reversal. Index 1 = 0001 moves to
  1000 = 8, so the recursion's leaves end up next to each other. It then runs log₂ N passes of butterflies.
  Each pass is a few whole-array NumPy operations over every butterfly and every row of a batch at once.
- **Other lengths** use Bluestein's algorithm. The identity kn = (k² + n² − (k − n)²)/2 turns the DFT into a
  convolution with a chirp, which is done with power-of-two FFTs.

**Convolution theorem.** DFT(a ⊛ b) = DFT(a) · DFT(b), so circular convolution costs O(N log N). The
autocorrelation in the pitch tracker uses it, padding with zeros first so the convolution doesn't wrap around.

**Spectral derivative.** The trigonometric interpolant of samples f_j is Σ f̂_k e^(ikx), and its derivative
is Σ ik f̂_k e^(ikx). So: FFT, multiply by ik, inverse FFT. The accuracy depends on how fast the f̂_k decay.

- **f analytic in the strip |Im x| < a:** the coefficients decay like e^(−a|k|), and the error is set by
  the modes near N/2. For 1/(2 + cos x), with poles at π ± i·arccosh 2, the theory gives a rate of
  −0.66 per grid point, and I measure −0.61.
- **e^(sin x):** it is entire, so the error falls faster than any exponential. The fitted rate is −1.40.

**The Nyquist pitfall.** For even N, e^(iNx/2) and e^(−iNx/2) are the same grid function, cos(Nx/2). The two
candidate multipliers ±iN/2 disagree, so an odd derivative of that mode is undefined on the grid and is set to
zero. Keeping it gives a real function a complex "derivative". The page shows the imaginary part this
produces, and `test_nyquist_mode_pitfall` checks it. Even derivatives keep the mode, since −(N/2)² is the same
whichever sign you pick.

**Aliasing.** On N points, frequency k and k − N are the same function. A quadratic term like u u_x makes
frequencies up to twice the largest one present. Anything above N/2 folds back onto a lower mode and puts
energy where the true product has none. The 2/3 rule keeps only |k| ≤ N/3: then every product of two kept
modes either stays below N/2 or folds into the discarded third, so the kept modes are computed exactly.
Padding to 3N/2 points before multiplying is the same idea.

## Results

**Runtime.** These are slopes of log time against log N for N ≥ 512, on CPython on a laptop:

| | slope | largest N timed | time there |
|---|---:|---:|---:|
| naive DFT (matrix–vector) | 2.06 | 4,096 | 261 ms |
| recursive FFT | 1.00 | 65,536 | 198 ms |
| iterative FFT | 1.03 | 1,048,576 | 92 ms |
| numpy.fft (C) | 1.16 | 1,048,576 | 20 ms |

Dividing the iterative FFT's time by N log₂ N gives a curve with slope −0.02 for N ≥ 1024: it is flat,
which is what O(N log N) means. At a million points my NumPy version is about five times slower than
numpy's C code. Extrapolated along its own slope, the naive DFT would need about seven hours at that size,
against the FFT's 92 ms.

![Runtime, log–log, and time divided by N log N](results/runtime.png)

**Differentiation.** Slopes are fitted for N ≥ 32. The rates are fitted on a linear N axis.

| function | spectral | 2nd order | 4th order | 6th order |
|---|---:|---:|---:|---:|
| e^(sin x) | rate −1.40 per point | N^−1.99 | N^−3.97 | N^−5.95 |
| 1/(2 + cos x) | rate −0.61 per point | N^−1.99 | N^−3.94 | N^−5.85 |
| \|sin x\|³ | N^−2.00 | N^−1.99 | N^−2.13 | N^−2.19 |

The last row is the honest one. When f has limited smoothness, spectral methods lose their advantage, and
every method converges at the rate the smoothness allows.

## Kuramoto–Sivashinsky

u_t = −u u_x − u_xx − u_xxxx on a periodic domain of length L. The −u_xx term pumps energy into long waves,
the −u_xxxx term damps short ones, and the nonlinear term moves energy between them. For L ≳ 20 the result
is spatiotemporal chaos.

In Fourier space û_t = (k² − k⁴) û − (ik/2) F[u²]. The linear part is diagonal and stiff: k⁴ reaches 256 at
N = 128, L = 32π, so explicit RK4 would need steps below 0.011. Two fourth-order schemes take it exactly
instead:

- **Integrating-factor RK4 (Lawson).** Substitute v = e^(−Lt) û. Then v has no stiff linear term, and
  classical RK4 applies. Written back in û, every factor is e^(+Lh) or e^(+Lh/2), so nothing overflows.
- **ETDRK4.** Cox and Matthews' scheme, with Kassam and Trefethen's contour-integral evaluation of the
  φ-functions, which avoids catastrophic cancellation near z = 0.

**Measured order.** Errors are measured against a solution with h = 1/2048, at t = 2. The orders are between
successive halvings of h from 0.2 to 0.025, and the accuracy ratio is at h = 0.025.

| problem | largest \|Lh\| (h = 0.2) | IF-RK4 observed order | ETDRK4 observed order | ETDRK4 more accurate by |
|---|---:|---:|---:|---:|
| 16 modes, L = 22 (mildly stiff) | 4 | 3.5 → 3.9 | 3.5 → 3.9 | 180× |
| 64 modes, L = 22 (stiff) | 1,379 | 2.3 → 2.8 | 2.9 → 3.3 | 550× |

On the mildly stiff problem both schemes approach order 4, so the implementations are right. On the stiff
one both show order reduction, which Hochbruck and Ostermann proved for Cox–Matthews ETDRK4. ETDRK4 stays
hundreds of times more accurate, because it integrates the linear part of the forcing exactly.

The space-time picture: L = 32π, N = 128, Kassam and Trefethen's initial condition, run to t = 300 in
0.3 seconds.

![Kuramoto–Sivashinsky space-time chaos](results/ks.png)

**Chaos, measured.** The largest Lyapunov exponent comes from following a twin trajectory 10⁻⁷ away and
renormalising the separation every 2 time units. For L = 22, run to t = 20,000, it is **0.0496**. Cvitanović,
Davidchack and Siminos report 0.048 for this domain. Two nearby states separate by a factor of e every
20 time units.

**A bug worth remembering.** My first long runs on L = 22 blew up to NaN after a few hundred time units, at
every resolution, step size and scheme. The cause was rounding error. A real u has coefficients with
û₋ₖ = conj(ûₖ), but the nonlinear term only ever sees the real part of the inverse FFT. Any imaginary part
that rounding creates therefore evolves under the linear operator alone, and for L = 22 the mode k = 2π/22
grows like e^(0.24t). It was invisible in u until it overflowed. The fix projects û back onto Hermitian
symmetry after every step, and `test_ks_long_run_does_not_blow_up` checks it.

## Stretch goal: 2-D Navier–Stokes

ω_t + u·∇ω = νΔω on [0, 2π)². Taking the curl removes the pressure. The velocity is u = (ψ_y, −ψ_x) with
Δψ = −ω, so in Fourier space ψ̂ = ω̂/|k|². That is one division per mode, and the flow is divergence-free by
construction. The product u·∇ω is dealiased with the 2/3 rule, and time stepping is integrating-factor RK4
with a CFL-limited step. Every step does 24 two-dimensional FFTs.

| check | result |
|---|---|
| Taylor–Green vortex ω = 2 sin x sin y: an exact solution decaying as e^(−2νt) | relative error 5 × 10⁻¹⁵ at t = 10 |
| divergence of the velocity | below 10⁻¹² |
| inviscid, dealiased: energy and enstrophy conserved | energy changes by 1.7 × 10⁻⁸ up to t = 0.5 |
| inviscid, **not** dealiased | energy grows 44% by t = 0.5 and blows up soon after |
| energy budget dE/dt = −2νZ | holds to 5 significant figures |

![Aliased and dealiased energy spectra](results/aliasing.png)

**Decaying turbulence on a 256² grid** (ν = 10⁻⁴, 135 s). Energy moves to large scales and enstrophy to
small ones. Kraichnan's theory predicts E(k) ∝ k⁻³ in the enstrophy-cascade range. Fitting over
15 ≤ k ≤ 60:

| t | 2 | 5 | 10 |
|---|---:|---:|---:|
| spectral slope | −3.19 | −3.51 | −4.07 |

Early on the slope is close to −3. It then steepens as the eddies merge into isolated coherent vortices,
visible in the right-hand picture. That is the known behaviour of decaying, as opposed to forced, 2-D
turbulence, so I report the measured slopes rather than claim a clean k⁻³.

![Vorticity at t = 2 and t = 10, and energy spectra](results/turbulence.png)

## Audio: spectrogram and pitch

- **Spectrogram.** Each frame of 2048 samples gets a Hann window, a real FFT, and becomes |X|² in decibels.
  The window removes the jump at the frame's edges, which would otherwise leak energy into every bin. It is
  calibrated so a full-scale sine peaks at 0 dB.
- **Pitch: YIN.** d(τ) = Σ(x_j − x_{j+τ})² = e₀ + e_τ − 2r(τ). The cross-correlation r for every lag comes
  from one zero-padded FFT, so the cost is O(N log N), not O(N²).
- **Picking the period.** The difference is normalised by its running mean. The period is the shortest lag
  that dips under a threshold, or that is nearly as deep as the deepest dip. A parabola through the raw
  d(τ) around the minimum gives sub-sample precision.

| test | result |
|---|---|
| clean harmonic tones, 65–990 Hz | within 0.1 cent |
| missing fundamental: harmonics of 200 Hz without the 200 Hz itself | 200.00 Hz |
| 120 pitches at noise σ = 0.15 (SNR about 8 dB) | worst 19 cents, no octave errors |
| white noise, silence | correctly reports no pitch |

**Two bugs found by sweeping noisy tones:**

1. **The parabola had a bias.** It was fitted on the normalised curve, which has a slope of its own (it is d
   times τ over a running sum), so estimates came out about 4% sharp in noise. Fitting the raw d removed the
   bias.
2. **Octave errors.** Noise raises every dip by about the same amount. The true period's dip could sit at
   0.125, just above the 0.12 threshold, while its double sat just below, so "first dip under the threshold"
   returned half the frequency. Taking the shortest lag that is nearly as deep as the best dip fixed it.

To try it from the command line, install `sounddevice`. On the web page, the microphone goes straight to Python
in the tab and nothing is recorded.

## The web page

`web/` runs everything in the browser with Pyodide:

- the Kuramoto–Sivashinsky waterfall as a live hero, with its twin and a running Lyapunov estimate;
- the 16-point butterfly diagram, stage by stage, and the benchmark, which you can re-time in your browser;
- spectral against finite differences, with the Nyquist pitfall as a checkbox;
- the aliasing fold;
- live 2-D turbulence, where you can turn dealiasing off and watch it blow up;
- the microphone spectrogram and pitch tracker, with a built-in test tune.

Run `python3 serve.py` from the repository root, then open <http://localhost:8765/03-spectral-fft-lab/web/>.

## Running it

```
pip install -e ".[dev]"
python3 -m pytest              # 51 tests, about 8 s
python3 scripts/analyze.py     # about 5 minutes; writes results/ and data/results.json
```
