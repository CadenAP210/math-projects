# Lattice cryptography: LWE and LLL

This project is learning-with-errors encryption built from scratch in Python and NumPy. It then breaks small instances with
exact LLL lattice reduction, to show where the security comes from. The stretch goal is ML-KEM (Kyber, FIPS 203).
It matches OpenSSL 3.6 byte for byte, and I recomputed its published failure rates and attack costs from first
principles. The web page runs all of it in the browser through Pyodide.

What's built:

- **ℤ_q arithmetic** (`lattice/zq.py`): modular inverse matrices and a discrete Gaussian sampler. The sampler
  inverts a cumulative table, so it is exact up to a tail cut at 12σ.
- **Regev encryption** (`lattice/regev.py`), plus three predictions of its failure rate: exact, Gaussian, and a
  guaranteed bound.
- **LLL** (`lattice/lll.py`) in three versions: textbook with `Fraction`s, Cohen's integer-only version, and
  floating-point Schnorr–Euchner. An exact checker certifies all three.
- **The attack** (`lattice/attack.py`): Kannan's embedding, and the core-SVP estimate of what real parameters would
  need.
- **Ring-LWE** (`lattice/ntt.py`) with a negacyclic number-theoretic transform.
- **ML-KEM-512/768/1024** (`lattice/kyber.py`), written from FIPS 203.
- **Exact decryption-failure probabilities for ML-KEM** (`lattice/failure.py`).

Educational code: nothing here is constant time, and none of it should protect real data.

## Running it

```
pip install numpy pytest matplotlib
python -m pytest                    # 96 tests, about 20 s
python scripts/analyze.py           # every number below, plus results/*.png (a few minutes)
python scripts/make_vectors.py      # regenerate the OpenSSL test vectors (needs OpenSSL 3.5 or later)
python serve.py                     # from the repo root, then open /11-lattice-crypto/web/
```

## Regev encryption and its error bound

The secret is s ∈ ℤ_q^n. The public key is A (uniform, m×n) and b = As + e mod q, where e is drawn from the
discrete Gaussian D_{ℤ,σ}. To encrypt a bit μ, pick r ∈ {0,1}^m at random and send u = rᵀA and v = rᵀb + μ⌊q/2⌋. To
decrypt, compute

  v − ⟨u, s⟩ = rᵀe + μ⌊q/2⌋ (mod q)

and read 1 when this lands in the half of the circle around q/2. Correctness depends only on x = rᵀe. For q = 3329,
x must lie in [−831, 832] (`window` finds the exact range for both bits by brute force).

I derived three bounds, from loosest to exact:

1. **Worst case.** If every |eᵢ| ≤ B, then |x| ≤ mB, so mB < q/4 guarantees decryption. With the sampler's cut at
   B = ⌈12σ⌉, this holds only for σ < 0.27 at m = 256. It is true but useless.
2. **A guaranteed tail bound.** A centred discrete Gaussian is σ-subgaussian: E[e^{tX}] ≤ e^{σ²t²/2}
   (Micciancio–Peikert 2012, Lemma 2.8). A sum of k of them is √k·σ-subgaussian, so P(|x| ≥ t) ≤ 2exp(−t²/2kσ²).
   Averaging over k ~ Binomial(m, ½) gives a bound that holds for every σ. At σ = 10 it already guarantees fewer
   than one failure in 10¹⁰.
3. **Exact.** Given |S| = k, x is the k-fold convolution of the error distribution. Convolving step by step and
   weighting by the binomial gives the exact failure probability over keys, messages and coins.

The measurements used n = 64, m = 256, q = 3329, with 100,000 bits under 400 different keys at each σ. Failures
cluster by key, because a key with large errors fails more often. So the standard error comes from the spread of
the per-key failure rates, not from a binomial count.

| σ | Exact | Measured | Guaranteed bound |
|---|---|---|---|
| 8 | 5.3·10⁻¹⁹ | no failures expected | 1.2·10⁻¹⁷ |
| 12 | 1.6·10⁻⁹ | no failures expected | 2.4·10⁻⁸ |
| 20 | 2.5·10⁻⁴ | (3.5 ± 1.6)·10⁻⁴ | 2.5·10⁻³ |
| 28 | 8.7·10⁻³ | (1.10 ± 0.21)·10⁻² | 6.4·10⁻² |
| 40 | 6.60·10⁻² | (5.92 ± 0.45)·10⁻² | 0.369 |
| 64 | 0.249 | 0.239 ± 0.008 | 0.994 |

![Failure rate against noise](results/failure_vs_noise.png)

Every measurement (σ = 16 to 64) is within 2.1 standard errors of the exact value, and every one sits under the
guaranteed bound. Treating x as Gaussian, N(0, kσ²), agrees with the exact value to within 0.1% from σ = 6 up. The page
uses that for σ > 10, because the exact convolution costs time proportional to σ².

## LLL

A basis b₁…b_d is LLL-reduced (with parameter δ) when it is

- **size-reduced:** |μᵢⱼ| ≤ ½ for all j < i;
- **Lovász:** ‖b*ₖ‖² ≥ (δ − μ²ₖ,ₖ₋₁)‖b*ₖ₋₁‖².

The algorithm size-reduces b_k against earlier vectors and swaps b_k with b_{k−1} whenever the Lovász condition
fails. Each swap multiplies the potential Π‖b*ᵢ‖^{2(d−i)} by less than δ, which proves termination, and the test
suite checks that factor at every swap.

- `lll_exact` keeps Gram–Schmidt in `Fraction`s. It is the readable reference.
- `lll_integer` is Cohen's integral LLL (Algorithm 2.6.7). It works with dᵢ = Π‖b*ⱼ‖² and λᵢⱼ = dⱼμᵢⱼ, which
  stay integers, so it is exact and fast: 1.6 ms against 1.05 s for the Fraction version at d = 20.
- `lll` keeps Gram–Schmidt in float64 but recomputes each row from the exact integer basis, so rounding never
  accumulates.

The tests check that:

- the three versions return identical bases;
- 200 random bases (dimension 2–15, entries up to 10⁴) are all certified reduced at δ = 0.99 by the exact checker,
  and match the integer version;
- each reduction is a change of basis, U = B·R⁻¹, with U integral and det U = ±1;
- in two dimensions, b₁ is a shortest vector, checked by brute force;
- ‖b₁‖² ≤ 2^{d−1}·λ₁².

The measured root Hermite factor on q-ary lattices rises from 1.012 at d = 20 to 1.019 at d = 80, approaching the
1.02 usually quoted for LLL in high dimension.

## The attack: Kannan's embedding

The vectors As mod q form the q-ary lattice Λ = {Az + qy}. Its determinant is q^{m−n}, and it has a basis in
Hermite normal form, [I_n | (A₂A₁⁻¹)ᵀ] over [0 | qI]. The point b is ‖e‖ away from the lattice point As.
Appending the row (b, 1) makes (e, 1) a lattice vector. When it is much shorter than every other vector, LLL puts
it in the reduced basis. Then s = A₁⁻¹(b₁ − e₁) mod q.

The experiment used q = 257, σ = 4, 12 fresh instances per length, and m chosen to maximise the gap λ₂/λ₁ against
LLL's 1.0219^d:

![Success rate against dimension](results/attack_success.png)

LLL recovers every secret up to n = 20 (dimension 61), and none from n = 30 (dimension 89). The Gaussian-heuristic
estimate (the attack works while λ₂/λ₁ > 0.4 · 1.0219^d) puts the edge at n ≈ 27, inside the measured fall from 92%
at n = 22 to 0% at n = 30. Each attack takes 0.9 s at n = 20 and 3 s at n = 36 in CPython.

### How big is big enough

BKZ with block size β reaches the root Hermite factor δ(β) = ((β/2πe)(πβ)^{1/β})^{1/2(β−1)}, at a cost of about
2^{0.292β}. The 2016 core-SVP criterion of Alkim, Ducas, Pöppelmann and Schwabe says the primal attack succeeds when
σ√β ≤ δ(β)^{2β−d} · Vol(L)^{1/d}. `attack.core_svp` searches the number of samples m and the block size β
under that criterion. For ML-KEM, the secret is short too, so the lattice has dimension m + n + 1 and volume q^m.

| Set | β found | Kyber's specification |
|---|---|---|
| ML-KEM-512 | 406 (2^118) | 406 (2^118) |
| ML-KEM-768 | 623 (2^181) | 623 (2^182) |
| ML-KEM-1024 | 873 (2^254) | 873 (2^255) |

The block sizes match exactly. The exponents differ by one only through rounding 0.292β.

## Ring-LWE and the number-theoretic transform

When q ≡ 1 (mod 2n), xⁿ + 1 splits into linear factors (x − ψ^{2i+1}), where ψ is a primitive 2n-th root of unity.
Evaluating at those roots is a ring isomorphism to ℤ_q^n, so a product costs O(n log n). The transform is the FFT's
butterfly network over ℤ_q.

`NTT` (Cooley–Tukey forward, layer-by-layer inverse) matches schoolbook negacyclic multiplication for every
(n, q) tested, from (8, 17) to (512, 12289). `RingLWE` is LPR encryption over ℤ₇₆₈₁[x]/(x²⁵⁶ + 1).

## ML-KEM (Kyber)

`lattice/kyber.py` follows FIPS 203, algorithm by algorithm. The pieces are:

- the NTT for q = 3329 with ζ = 17;
- `SampleNTT` and centred binomial sampling;
- compression and byte encoding;
- K-PKE;
- the Fujisaki–Okamoto wrapper with implicit rejection;
- the input checks.

q − 1 = 2⁸·13 has no 512th root of unity, so the NTT stops one layer early, and products of the 128 quadratic factors
are done pairwise.

**Checked against OpenSSL.** `scripts/make_vectors.py` uses OpenSSL 3.6. For four seeds per parameter set, it
derives key pairs from the 64-byte seed d‖z, encapsulates with a fixed message (`hexikme`), and decapsulates a
ciphertext with one flipped bit. For all 12 vectors, my implementation reproduces:

- the public key;
- the ciphertext;
- the shared secret;
- the implicit-rejection key J(z‖c).

**Failure probability.** Decryption sees w − m⌊q/2⌉ = eᵀy + e₂ + Δv − sᵀ(e₁ + Δu), where Δu and Δv are the
compression rounding errors. `failure.py` builds the exact distribution of one coefficient from these parts:

- the binomial distributions;
- the rounding errors, by enumerating all q inputs;
- products of independent variables;
- k·256-fold sums, by repeated squaring.

The tail beyond ±q/4, times 256, gives the failure rate. The standard deviation this model predicts is 79.0 for
ML-KEM-512. The spread measured from real decryptions is 79.1.

| Set | Public key | Ciphertext | Encapsulate (CPython) | Failure rate, computed | FIPS 203 |
|---|---|---|---|---|---|
| ML-KEM-512 | 800 B | 768 B | 0.5 ms | 2^−139.1 | 2^−138.8 |
| ML-KEM-768 | 1,184 B | 1,088 B | 0.9 ms | 2^−165.2 | 2^−164.8 |
| ML-KEM-1024 | 1,568 B | 1,568 B | 1.2 ms | 2^−175.2 | 2^−174.8 |

![ML-KEM noise against the window](results/mlkem_noise.png)

The computed rates are within 0.4 bits of the published ones. The remaining gap is in the same direction for all
three, which suggests a small difference in how the designers' script treats the rounding term.

## The page

- **Loom (hero).** A two-dimensional lattice is drawn as woven threads, one family of threads along each basis
  vector, with the lattice points at the crossings. Drag either arrow, scramble the basis (the same crossings with
  long, slanted threads), or reduce it with exact LLL step by step. The readouts show μ, the cell area, and both LLL
  conditions.
- **Hiding a bit in noise.** Encrypt a message and see each bit as a stitch on ℤ_q drawn as an embroidery hoop.
  Raising σ pushes stitches across the decision line, and the corrupted characters are marked.
- **Breaking small instances.** Run the attack at any n and see the Gram–Schmidt profile before and after, with the
  planted (e, 1) circled, and the recovered secret.
- **ML-KEM.** A key exchange at any security level, a one-bit forgery that triggers implicit rejection, and the
  decryption noise of each coefficient against its ±q/4 budget.

The colours are indigo-dyed cloth with ecru thread. Madder red marks noise and errors, and weld yellow marks keys
and secrets. The fonts are Zilla Slab, Libre Franklin, and IBM Plex Mono (for hex only).

## Bugs worth remembering

- **The simulated failure rate missed the prediction by 6 standard errors.** The error was in the standard error,
  not the prediction. Bits encrypted under one key share that key's e, so they aren't independent.
- **The worst-case bound was useless**, guaranteeing correctness only for σ < 0.27. Since the noise is subgaussian,
  a Chernoff bound replaced it and is tight to within about 10×.
- **My first extrapolation to Kyber used Kannan's uniform-secret lattice and overestimated β.** Kyber's secret is
  short, so the right lattice includes it (Bai–Galbraith). With the ADPS criterion, the block sizes come out exactly.
- **The loom drew lattice points in only a diagonal band.** I had transposed the inverse basis when working out
  which coefficients are visible.
