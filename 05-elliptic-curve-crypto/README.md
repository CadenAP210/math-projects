# Elliptic-curve cryptography from scratch

Elliptic-curve cryptography in plain Python, built up from modular arithmetic. Each layer builds on the one before:

- the prime field GF(p);
- the group of points on `y² = x³ + ax + b`;
- ECDSA, ECDH and BIP-340 Schnorr signatures on secp256k1 and P-256.

The project then breaks its own weak parameters to show why the sizes are what they are. No cryptography library
is used except in the tests, where OpenSSL (through `cryptography`) is an independent check.

**Educational only.** Python's big integers are not constant-time, so this code leaks keys through timing.
Homegrown cryptography should never protect real data. `SECURITY_NOTE.md` covers how real ECDSA deployments have
failed.

![Attack cost against group size: both attacks follow the square-root line](results/attack_scaling.png)

## Results

| Check | Result |
|---|---|
| RFC 6979 deterministic ECDSA, P-256 (SHA-1, -256, -384, -512) | nonce `k`, `r` and `s` all match the RFC |
| Wycheproof ECDSA verification, secp256k1 and P-256 | **all 960** cases agree, including malleable DER, out-of-range `r` and `s`, and edge-case points |
| Wycheproof ECDH, secp256k1 and P-256 | **all 1,364** cases agree, including invalid and off-curve public keys |
| BIP-340 Schnorr test vectors | **19 of 19**: every signature byte for byte, and every rejection |
| Cross-check against OpenSSL | its signatures verify here and ours verify there; keys and ECDH secrets agree |
| Group axioms on y² = x³ + 2x + 3 over GF(97) | closure, identity, inverses, commutativity and associativity, all 100³ triples |
| Point counting by baby-step giant-step (Shanks–Mestre) | matches brute force on random curves |
| Attacks on prime-order curves of 16 to 40 bits | work grows as n^**0.487** (Pollard rho) and n^**0.495** (baby-step giant-step); theory n^0.5 |
| Pollard rho against the birthday bound √(πn/2) | ratio **1.03** on average |
| 40-bit key | Pollard rho **1.6 s**, baby-step giant-step **3.2 s** (CPython, one core) |
| The same rho on secp256k1 at 940,000 steps a second | about **10²⁵ years** |
| Reused nonce on secp256k1 | private key recovered in **55 µs**, no search |

Tests: 92 pass.

## How it works

1. **The field** (`ecc/field.py`).
   - **Inverses.** The extended Euclidean algorithm finds `a·x + p·y = 1`, so `x` is the inverse of `a`.
   - **Batched inverses.** Montgomery's trick inverts a whole batch with one inversion and three multiplications
     per element.
   - **Square roots.** Tonelli–Shanks finds them, which decompressing a point needs. It is tested on P-224's prime,
     where p − 1 is divisible by 2⁹⁶, the hard case.
   - **Primality.** Miller–Rabin uses fixed witnesses that are proven correct below 3.3 × 10²⁴.
2. **The group law** (`ecc/curve.py`).
   - **Adding points.** The line through P and Q meets the curve once more, at −R. Reflecting that point gives
     P + Q. The slope is `(y₂ − y₁)/(x₂ − x₁)`, or `(3x² + a)/2y` for the tangent when P = Q.
   - **Brute-force checks.** A curve over GF(97) has 100 points, few enough to check every group axiom by brute
     force.
3. **Faster scalar multiplication.**
   - **Jacobian coordinates.** `(X, Y, Z)` stands for `(X/Z², Y/Z³)`. Additions then need no inversion until the
     end.
   - **The Montgomery ladder.** It keeps `R₁ − R₀ = P` and does one addition and one doubling for every bit, so
     its sequence of operations doesn't depend on the key.
   - **Agreement.** Three methods agree: affine double-and-add, Jacobian double-and-add and the ladder. They also
     reproduce the published multiples of secp256k1's generator and RFC 6979's P-256 public key.
4. **ECDSA and ECDH** (`ecc/ecdsa.py`, `ecc/der.py`).
   - **Signing.** `s = k⁻¹(z + r·d)` with `r = (kG).x`.
   - **Verifying.** It recomputes `u₁G + u₂Q = s⁻¹(z + r·d)G = kG`.
   - **Nonces.** They come from RFC 6979's HMAC-DRBG, so no random number generator is involved.
   - **Strict parsing.** The DER parser rejects every non-canonical encoding; accepting them makes signatures
     malleable. Public points are checked to be on the curve before use, which stops invalid-curve attacks on ECDH.
5. **Schnorr, the stretch goal** (`ecc/schnorr.py`).
   - **The scheme.** BIP-340 signs `s = k + e·d` with `e = H(R ‖ P ‖ m)`, and verification checks `sG = R + eP`.
   - **Encoding.** Keys and `R` are stored as x-coordinates alone, with the even-y point implied.
   - **Nonces.** They are hedged: fresh randomness is hashed together with the key and the message.
6. **Making toy curves** (`ecc/attacks.py`).
   - **Choosing a curve.** Pick a random prime p and random a and b. Count the points: Hasse's theorem puts the
     count within 2√p of p + 1, and baby-step giant-step over that window finds the multiple that kills random
     points.
   - **Prime order.** Keep the curve only if the count is prime, so Pohlig–Hellman can't split the problem.
   - **Avoiding special weaknesses.** Also reject anomalous curves (Smart's attack) and curves with a small
     embedding degree (MOV), so only the generic attacks remain.
7. **The attacks.**
   - **Baby-step giant-step.** It writes `k = i·m + j` with `m = ⌈√n⌉`. It stores the baby steps `jP`, keyed by x
     alone so that ±jP share an entry, then steps `Q − i·mP` until one lands in the table. That costs √n time and
     √n memory.
   - **Pollard rho.** It runs 16 parallel pseudo-random walks with distinguished points (van Oorschot–Wiener).
     - Each walker adds one of 32 fixed steps `cP + dQ`, chosen by bits of its x-coordinate.
     - The walkers keep track of `X = aP + bQ`.
     - Two walkers that ever meet follow the same path from then on, so the collision shows up at the next point
       whose low bits are zero.
     - Then `k = (a − a′)/(b′ − b)`.
     - All walkers step together, so one batched inversion serves all 16.
     - On the web page the walks are spread over a pool of Python workers, one per spare CPU core. Workers
       share only the step table's seed and report distinguished points to the page, which keeps the table
       and spots the collision. This is the structure used to solve the Certicom ECC challenges, and it runs
       about 2.5× faster than one worker on an 8-core laptop.
8. **Nonce reuse.** Two signatures with one `k` share `r`, and then `k = (z₁ − z₂)/(s₁ − s₂)` and
   `d = (s₁k − z₁)/r`.

## Bugs worth remembering

- **Restarting rho walkers was the bottleneck.** The first version sent each walker to a fresh random start after
  every distinguished point. Each restart costs two full scalar multiplications with an inversion per operation,
  and at 40 bits that happened every 128 steps. Letting walkers continue past distinguished points doubled the
  speed on CPython and more than doubled it in the browser. A walker now restarts only if it meets a distinguished
  point it has already stored, which means it is going round a cycle.
- **Extrapolating from small runs.** The page first estimated the time to break secp256k1 from whatever run had
  just finished. Small runs are mostly setup, so the estimate was 20× too pessimistic. It now uses only runs of
  2³⁴ or more.
- **Wall-clock slopes below ½ at small sizes.** Below about 2²⁴, fixed setup costs dominate, so the time fit starts
  at 24 bits. The operation counts follow √n everywhere.

## Run it

```bash
pip install pytest matplotlib cryptography   # the library itself needs nothing beyond Python 3.10
python -m pytest                              # 92 tests, about 6 s
python scripts/analyze.py                     # toy curves, attack timings, results/, about 1 minute
```

The web page runs the same code in the browser through Pyodide. On P-256 it also checks each signature with the
browser's own WebCrypto. Serve the repository root, then open `05-elliptic-curve-crypto/web/`:

```bash
python3 serve.py    # from the repository root; like http.server, but never serves stale files
```

Test vectors in `tests/vectors/`:

- Wycheproof, from C2SP/wycheproof;
- BIP-340, from bitcoin/bips;
- RFC 6979 appendix A.2.5, copied into `tests/test_ecdsa.py`.
