"""Low-density parity-check codes with belief-propagation decoding.

A binary code is the null space of a sparse parity-check matrix H: every check row says the bits it
touches add to zero mod 2. Drawn as a bipartite (Tanner) graph, bits on one side and checks on the
other, each bit sits in dv checks and each check watches dc bits; here dv = 3 and dc = 6, so the rate is
at least 1 − dv/dc = ½.

Over a noisy channel each bit arrives with a log-likelihood ratio L = log P(0)/P(1). For BPSK (0 → +1,
1 → −1) in Gaussian noise of variance σ², L = 2y/σ². Sum-product decoding passes messages along the
graph's edges:

  bit → check:  the channel LLR plus everything the bit heard from its other checks;
  check → bit:  2·atanh(∏ tanh(m/2)) over the check's other bits, the LLR that the parity works out.

After each round every bit totals its evidence and takes a hard decision; once all checks are satisfied
the decoder stops. On a graph without short cycles this is exact marginal inference, and good LDPC codes
get within a fraction of a decibel of the Shannon limit. Everything is vectorised over edges and over a
batch of frames at once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LDPC:
    H: np.ndarray  # m × n parity-check matrix over GF(2), uint8
    G: np.ndarray  # k × n generator matrix with G·Hᵀ = 0
    info: np.ndarray  # columns of a codeword that carry the message bits unchanged
    check_of_edge: np.ndarray
    bit_of_edge: np.ndarray

    @property
    def n(self) -> int:
        return self.H.shape[1]

    @property
    def k(self) -> int:
        return self.G.shape[0]

    @property
    def rate(self) -> float:
        return self.k / self.n


def gallager(n: int, dv: int = 3, dc: int = 6, seed: int = 0) -> np.ndarray:
    """A random (dv, dc)-regular parity-check matrix by Gallager's construction: dv bands, each a random
    column permutation of a band where every check covers dc consecutive bits. Two checks sharing two bits
    form a 4-cycle, which makes belief propagation double-count evidence, so those are removed by swapping
    columns within the offending band until none remain."""
    if n % dc:
        raise ValueError("n must be a multiple of dc")
    rng = np.random.default_rng(seed)
    rows = n // dc
    base = np.zeros((rows, n), np.uint8)
    for r in range(rows):
        base[r, r * dc:(r + 1) * dc] = 1
    perms = [np.arange(n)] + [rng.permutation(n) for _ in range(dv - 1)]

    def build():
        return np.vstack([base[:, p] for p in perms])

    for _ in range(20 * n):
        H = build().astype(np.float32)  # float so the product uses BLAS
        overlap = H @ H.T
        np.fill_diagonal(overlap, 0)
        bad = np.argwhere(overlap > 1)
        if not len(bad):
            return H.astype(np.uint8)
        r1, r2 = bad[rng.integers(len(bad))]
        band = max(r1, r2) // rows  # band 0 rows never share a bit, so at least one row is in a permuted band
        col = rng.choice(np.flatnonzero(H[r1] * H[r2]))
        # Column j of a band is column p[j] of the base band, so swapping p[col] with another entry moves
        # this bit to a different check of the band and keeps every row and column weight.
        p = perms[band]
        j = int(rng.integers(n))
        p[col], p[j] = p[j], p[col]
    raise RuntimeError("couldn't remove every 4-cycle; try another seed or a longer code")


def _gf2_systematic(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Generator matrix from H by Gaussian elimination over GF(2); also returns the information columns."""
    A = H.copy() % 2
    m, n = A.shape
    pivots, row = [], 0
    for col in range(n):
        if row == m:
            break
        hits = np.flatnonzero(A[row:, col]) + row
        if not len(hits):
            continue
        A[[row, hits[0]]] = A[[hits[0], row]]
        others = np.flatnonzero(A[:, col])
        others = others[others != row]
        A[others] ^= A[row]
        pivots.append(col)
        row += 1
    rank = row
    free = [c for c in range(n) if c not in set(pivots)]
    # Each free bit set alone, with pivot bits solving their rows, gives one generator row.
    G = np.zeros((len(free), n), np.uint8)
    G[np.arange(len(free)), free] = 1
    G[:, pivots[:rank]] = A[:rank][:, free].T
    return G, np.array(free)


def make(n: int = 1008, dv: int = 3, dc: int = 6, seed: int = 0) -> LDPC:
    H = gallager(n, dv, dc, seed)
    G, info = _gf2_systematic(H)
    checks, bits = np.nonzero(H)
    return LDPC(H, G, info, checks.astype(np.int64), bits.astype(np.int64))


def encode(code: LDPC, message: np.ndarray) -> np.ndarray:
    """message: (frames, k) bits → (frames, n) codewords."""
    return (message.astype(np.int64) @ code.G % 2).astype(np.uint8)


def decode(code: LDPC, llr: np.ndarray, iterations: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Sum-product decoding of a batch. llr: (frames, n). Returns (hard bits, iterations used per frame)."""
    llr = np.atleast_2d(llr).astype(np.float64)
    frames, n = llr.shape
    m = code.H.shape[0]
    ce, be = code.check_of_edge, code.bit_of_edge
    c2b = np.zeros((frames, len(ce)))
    used = np.full(frames, iterations)
    active = np.ones(frames, bool)
    hard = (llr < 0).astype(np.uint8)
    for it in range(iterations):
        total = llr + _scatter_sum(c2b, be, n)
        b2c = total[:, be] - c2b
        # Check update in the log-tanh domain: magnitudes add as -log tanh(|x|/2), signs multiply.
        mag = np.clip(np.abs(b2c), 1e-12, 40.0)
        phi = -np.log(np.tanh(mag / 2))
        sign = np.where(b2c < 0, 1, 0)
        phi_tot = _scatter_sum(phi, ce, m)
        sign_tot = _scatter_sum(sign.astype(np.float64), ce, m) % 2
        out_phi = np.clip(phi_tot[:, ce] - phi, 1e-12, 40.0)
        out_mag = -np.log(np.tanh(out_phi / 2))
        out_sign = (sign_tot[:, ce] - sign) % 2
        new = np.where(out_sign > 0.5, -out_mag, out_mag)
        c2b = np.where(active[:, None], new, c2b)
        posterior = llr + _scatter_sum(c2b, be, n)
        hard = np.where(active[:, None], (posterior < 0).astype(np.uint8), hard)
        syndrome_ok = ~((hard.astype(np.int64) @ code.H.T.astype(np.int64)) % 2).any(1)
        newly = active & syndrome_ok
        used[newly] = it + 1
        active &= ~syndrome_ok
        if not active.any():
            break
    return hard, used


def _scatter_sum(values: np.ndarray, index: np.ndarray, size: int) -> np.ndarray:
    """Sum (frames, E) edge values into (frames, size) buckets, one bincount per frame row at once."""
    frames = values.shape[0]
    flat = (np.arange(frames)[:, None] * size + index[None, :]).ravel()
    return np.bincount(flat, weights=values.ravel(), minlength=frames * size).reshape(frames, size)


def bpsk_awgn(bits: np.ndarray, ebn0_db: float, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Send bits as ±1 through Gaussian noise at the given Eb/N0; return channel LLRs."""
    sigma = np.sqrt(1 / (2 * rate * 10 ** (ebn0_db / 10)))
    y = 1 - 2 * bits.astype(np.float64) + rng.normal(0, sigma, bits.shape)
    return 2 * y / sigma**2
