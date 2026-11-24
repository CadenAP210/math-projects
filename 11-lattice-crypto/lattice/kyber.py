"""ML-KEM (Kyber), following FIPS 203 (August 2024) algorithm by algorithm.

Module-LWE: the ring is R_q = Z_q[x]/(x²⁵⁶ + 1) with q = 3329, and keys are k-vectors over R_q (k = 2, 3, 4).
q − 1 = 3328 = 2⁸·13 has 256th but no 512th roots of unity, so xⁿ + 1 splits only into 128 quadratics
x² − ζ^{2·BitRev7(i)+1}; the NTT stops one layer early and products are done pairwise ("base-case
multiplication"). Noise is centred binomial. Ciphertexts are compressed by rounding to d_u, d_v bits.

K-PKE is an IND-CPA encryption scheme; ML-KEM wraps it with the Fujisaki–Okamoto transform: decapsulation
re-encrypts and compares, and on mismatch returns a pseudorandom key derived from the secret z ("implicit
rejection"). Hashes are SHA3/SHAKE from Python's hashlib.

Educational code: not constant time.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import numpy as np

N = 256
Q = 3329
ZETA = 17


def bitrev7(i: int) -> int:
    return int(f"{i:07b}"[::-1], 2)


ZETAS = [pow(ZETA, bitrev7(i), Q) for i in range(128)]
GAMMAS = [pow(ZETA, 2 * bitrev7(i) + 1, Q) for i in range(128)]


@dataclass(frozen=True)
class Params:
    name: str
    k: int
    eta1: int
    eta2: int
    du: int
    dv: int

    @property
    def ek_bytes(self) -> int:
        return 384 * self.k + 32

    @property
    def dk_bytes(self) -> int:
        return 768 * self.k + 96

    @property
    def ct_bytes(self) -> int:
        return 32 * (self.du * self.k + self.dv)


ML_KEM_512 = Params("ML-KEM-512", 2, 3, 2, 10, 4)
ML_KEM_768 = Params("ML-KEM-768", 3, 2, 2, 10, 4)
ML_KEM_1024 = Params("ML-KEM-1024", 4, 2, 2, 11, 5)
PARAMS = {p.name: p for p in (ML_KEM_512, ML_KEM_768, ML_KEM_1024)}


# --- hashes (FIPS 203 §4.1) -----------------------------------------------------------------------------------

def H(s: bytes) -> bytes:
    return hashlib.sha3_256(s).digest()


def J(s: bytes) -> bytes:
    return hashlib.shake_256(s).digest(32)


def G(s: bytes) -> tuple[bytes, bytes]:
    h = hashlib.sha3_512(s).digest()
    return h[:32], h[32:]


def PRF(eta: int, s: bytes, b: int) -> bytes:
    return hashlib.shake_256(s + bytes([b])).digest(64 * eta)


# --- encoding (Algorithms 3–6) and compression (§4.2.1) ----------------------------------------------------------

def bytes_to_bits(b: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(b, dtype=np.uint8), bitorder="little")


def bits_to_bytes(bits) -> bytes:
    return np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="little").tobytes()


def byte_encode(F, d: int) -> bytes:
    F = np.asarray(F, dtype=np.int64)
    bits = (F[:, None] >> np.arange(d)) & 1
    return bits_to_bytes(bits.reshape(-1))


def byte_decode(B: bytes, d: int) -> np.ndarray:
    bits = bytes_to_bits(B).reshape(-1, d).astype(np.int64)
    F = (bits << np.arange(d)).sum(axis=1)
    return F % (Q if d == 12 else 1 << d)


def compress(x, d: int) -> np.ndarray:
    # round(2^d·x/q) mod 2^d, with round-half-up, in exact integer arithmetic
    x = np.asarray(x, dtype=np.int64)
    return ((x << (d + 1)) + Q) // (2 * Q) % (1 << d)


def decompress(y, d: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    return (y * Q * 2 + (1 << d)) >> (d + 1)


# --- sampling (Algorithms 7–8) -----------------------------------------------------------------------------------

def sample_ntt(seed: bytes) -> np.ndarray:
    """Rejection-sample a uniform polynomial already in NTT form from SHAKE128(ρ‖j‖i)."""
    xof = hashlib.shake_128(seed)
    out: list[int] = []
    want = 3 * 168 * 4
    while True:
        C = xof.digest(want)
        out.clear()
        for t in range(0, len(C) - 2, 3):
            d1 = C[t] + 256 * (C[t + 1] % 16)
            d2 = C[t + 1] // 16 + 16 * C[t + 2]
            if d1 < Q:
                out.append(d1)
            if d2 < Q and len(out) < N:
                out.append(d2)
            if len(out) == N:
                return np.array(out, dtype=np.int64)
        want *= 2  # extremely rare: read further into the same stream


def sample_cbd(B: bytes, eta: int) -> np.ndarray:
    b = bytes_to_bits(B).astype(np.int64).reshape(N, 2, eta)
    return (b[:, 0].sum(axis=1) - b[:, 1].sum(axis=1)) % Q


# --- NTT (Algorithms 9–12) ---------------------------------------------------------------------------------------

def ntt(f) -> np.ndarray:
    f = np.array(f, dtype=np.int64) % Q
    i = 1
    length = 128
    while length >= 2:
        blocks = N // (2 * length)
        z = np.array(ZETAS[i : i + blocks], dtype=np.int64)
        g = f.reshape(blocks, 2, length)
        t = z[:, None] * g[:, 1] % Q
        f = np.stack([(g[:, 0] + t) % Q, (g[:, 0] - t) % Q], axis=1).reshape(N)
        i += blocks
        length //= 2
    return f


def ntt_inv(f) -> np.ndarray:
    f = np.array(f, dtype=np.int64) % Q
    i = 127
    length = 2
    while length <= 128:
        blocks = N // (2 * length)
        # FIPS 203 walks i downward within a layer; blocks are visited in increasing start order
        z = np.array([ZETAS[i - b] for b in range(blocks)], dtype=np.int64)
        i -= blocks
        g = f.reshape(blocks, 2, length)
        a, b = g[:, 0], g[:, 1]
        f = np.stack([(a + b) % Q, z[:, None] * ((b - a) % Q) % Q], axis=1).reshape(N)
        length *= 2
    return f * 3303 % Q  # 3303 = 128⁻¹ mod q


def multiply_ntts(f, g) -> np.ndarray:
    f = np.asarray(f, dtype=np.int64).reshape(128, 2)
    g = np.asarray(g, dtype=np.int64).reshape(128, 2)
    gam = np.array(GAMMAS, dtype=np.int64)
    c0 = (f[:, 0] * g[:, 0] + f[:, 1] * g[:, 1] % Q * gam) % Q
    c1 = (f[:, 0] * g[:, 1] + f[:, 1] * g[:, 0]) % Q
    return np.stack([c0, c1], axis=1).reshape(N)


def _matrix(rho: bytes, k: int, transpose: bool = False):
    # Â[i][j] = SampleNTT(ρ‖j‖i)
    A = [[sample_ntt(rho + bytes([j, i])) for j in range(k)] for i in range(k)]
    if transpose:
        A = [[A[j][i] for j in range(k)] for i in range(k)]
    return A


def _matvec(A, v):
    return [sum((multiply_ntts(A[i][j], v[j]) for j in range(len(v))), np.zeros(N, dtype=np.int64)) % Q
            for i in range(len(A))]


def _dot(u, v):
    return sum((multiply_ntts(a, b) for a, b in zip(u, v)), np.zeros(N, dtype=np.int64)) % Q


# --- K-PKE (Algorithms 13–15) ------------------------------------------------------------------------------------

def kpke_keygen(p: Params, d: bytes):
    rho, sigma = G(d + bytes([p.k]))
    A = _matrix(rho, p.k)
    nonce = 0
    s = []
    for _ in range(p.k):
        s.append(sample_cbd(PRF(p.eta1, sigma, nonce), p.eta1))
        nonce += 1
    e = []
    for _ in range(p.k):
        e.append(sample_cbd(PRF(p.eta1, sigma, nonce), p.eta1))
        nonce += 1
    s_hat = [ntt(x) for x in s]
    e_hat = [ntt(x) for x in e]
    t_hat = [(x + y) % Q for x, y in zip(_matvec(A, s_hat), e_hat)]
    ek = b"".join(byte_encode(t, 12) for t in t_hat) + rho
    dk = b"".join(byte_encode(x, 12) for x in s_hat)
    return ek, dk


def kpke_encrypt(p: Params, ek: bytes, m: bytes, r: bytes, detail: dict | None = None) -> bytes:
    k = p.k
    t_hat = [byte_decode(ek[384 * i : 384 * (i + 1)], 12) for i in range(k)]
    rho = ek[384 * k :]
    AT = _matrix(rho, k, transpose=True)
    nonce = 0
    y = []
    for _ in range(k):
        y.append(sample_cbd(PRF(p.eta1, r, nonce), p.eta1))
        nonce += 1
    e1 = []
    for _ in range(k):
        e1.append(sample_cbd(PRF(p.eta2, r, nonce), p.eta2))
        nonce += 1
    e2 = sample_cbd(PRF(p.eta2, r, nonce), p.eta2)
    y_hat = [ntt(x) for x in y]
    u = [(ntt_inv(x) + e) % Q for x, e in zip(_matvec(AT, y_hat), e1)]
    mu = decompress(byte_decode(m, 1), 1)
    v = (ntt_inv(_dot(t_hat, y_hat)) + e2 + mu) % Q
    if detail is not None:
        detail.update(y=y, e1=e1, e2=e2, u=u, v=v, mu=mu)
    c1 = b"".join(byte_encode(compress(x, p.du), p.du) for x in u)
    c2 = byte_encode(compress(v, p.dv), p.dv)
    return c1 + c2


def kpke_decrypt(p: Params, dk: bytes, c: bytes, detail: dict | None = None) -> bytes:
    k = p.k
    split = 32 * p.du * k
    u = [decompress(byte_decode(c[32 * p.du * i : 32 * p.du * (i + 1)], p.du), p.du) for i in range(k)]
    v = decompress(byte_decode(c[split:], p.dv), p.dv)
    s_hat = [byte_decode(dk[384 * i : 384 * (i + 1)], 12) for i in range(k)]
    w = (v - ntt_inv(_dot(s_hat, [ntt(x) for x in u]))) % Q
    if detail is not None:
        detail.update(w=w)
    return byte_encode(compress(w, 1), 1)


# --- ML-KEM (Algorithms 16–21) -----------------------------------------------------------------------------------

def keygen_internal(p: Params, d: bytes, z: bytes) -> tuple[bytes, bytes]:
    ek, dk_pke = kpke_keygen(p, d)
    return ek, dk_pke + ek + H(ek) + z


def encaps_internal(p: Params, ek: bytes, m: bytes) -> tuple[bytes, bytes]:
    K, r = G(m + H(ek))
    return K, kpke_encrypt(p, ek, m, r)


def decaps_internal(p: Params, dk: bytes, c: bytes) -> bytes:
    k = p.k
    dk_pke = dk[: 384 * k]
    ek = dk[384 * k : 768 * k + 32]
    h = dk[768 * k + 32 : 768 * k + 64]
    z = dk[768 * k + 64 :]
    m2 = kpke_decrypt(p, dk_pke, c)
    K2, r2 = G(m2 + h)
    K_bar = J(z + c)
    c2 = kpke_encrypt(p, ek, m2, r2)
    return K2 if c == c2 else K_bar


def check_ek(p: Params, ek: bytes) -> bool:
    """Encapsulation-key check (§7.2): length, and every coefficient already reduced mod q."""
    if len(ek) != p.ek_bytes:
        return False
    raw = ek[: 384 * p.k]
    return byte_encode(byte_decode(raw, 12), 12) == raw


def check_dk(p: Params, dk: bytes) -> bool:
    if len(dk) != p.dk_bytes:
        return False
    return H(dk[384 * p.k : 768 * p.k + 32]) == dk[768 * p.k + 32 : 768 * p.k + 64]


def keygen(p: Params, seed: bytes | None = None) -> tuple[bytes, bytes]:
    seed = seed if seed is not None else os.urandom(64)
    return keygen_internal(p, seed[:32], seed[32:64])


def encaps(p: Params, ek: bytes, m: bytes | None = None) -> tuple[bytes, bytes]:
    if not check_ek(p, ek):
        raise ValueError("encapsulation key failed the FIPS 203 input check")
    return encaps_internal(p, ek, m if m is not None else os.urandom(32))


def decaps(p: Params, dk: bytes, c: bytes) -> bytes:
    if len(c) != p.ct_bytes or not check_dk(p, dk):
        raise ValueError("ciphertext or decapsulation key failed the FIPS 203 input check")
    return decaps_internal(p, dk, c)
