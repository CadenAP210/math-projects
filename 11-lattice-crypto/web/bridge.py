"""Endpoints the page calls inside Pyodide. Every result is JSON."""

from __future__ import annotations

import json
import math
import time
from fractions import Fraction

import numpy as np

from lattice import attack as AT
from lattice import kyber as K
from lattice import regev as R
from lattice.lll import gram_schmidt, lll, lll_exact

_KEM: dict = {}


def warm() -> dict:
    K.keygen(K.ML_KEM_512, bytes(64))
    return {"ok": True}


# --- the loom: LLL in two dimensions ----------------------------------------------------------------------------

def _state(B, delta) -> dict:
    mu, norms = gram_schmidt(B)
    m = mu[1][0]
    return {"basis": [[int(x) for x in r] for r in B], "mu": float(m), "n1": float(norms[0]), "n2": float(norms[1]),
            "lovasz": bool(norms[1] >= (delta - m * m) * norms[0]), "size": bool(abs(m) <= Fraction(1, 2)),
            "det": abs(int(B[0][0]) * int(B[1][1]) - int(B[0][1]) * int(B[1][0]))}


def reduce2d(basis: list, delta: float = 0.99) -> dict:
    d = Fraction(delta).limit_denominator(1000)
    B = [[int(x) for x in r] for r in basis]
    if B[0][0] * B[1][1] - B[0][1] * B[1][0] == 0:
        return {"error": "These two vectors lie on one line, so they don't span a lattice."}
    trace: list = []
    lll_exact(B, d, trace=trace)
    steps = [{"kind": "start", **_state(B, d)}]
    for kind, k, basis in trace:
        steps.append({"kind": kind, **_state(basis, d)})
    return {"steps": steps}


def scramble(basis: list, seed: int = 0, size: int = 4) -> dict:
    """Same lattice, worse basis: multiply by a random unimodular matrix (a product of shears)."""
    rng = np.random.default_rng(seed)
    B = np.array(basis, dtype=np.int64)
    for _ in range(size):
        k = int(rng.integers(1, 4)) * int(rng.choice([-1, 1]))
        i = int(rng.integers(0, 2))
        B[i] += k * B[1 - i]
    if np.abs(B).max() > 60:
        B = np.array(basis, dtype=np.int64)
        B[0] += 2 * B[1]
        B[1] += B[0]
    return {"basis": B.tolist(), **_state(B.tolist(), Fraction(99, 100))}


# --- Regev encryption --------------------------------------------------------------------------------------------

def regev(text: str, sigma: float, seed: int = 1, n: int = 64, m: int = 256, q: int = 3329) -> dict:
    rng = np.random.default_rng(seed)
    p = R.Params(n, m, q, float(sigma))
    t0 = time.perf_counter()
    pk, sk = R.keygen(p, rng)
    bits = R.text_to_bits(text) if text else np.zeros(0, dtype=np.int64)
    U, v, Rm = R.encrypt_bits(pk, bits, rng)
    out = R.decrypt_bits(sk, U, v)
    secs = time.perf_counter() - t0
    phase = R.phase(sk, U, v)
    err = R.errors_of(sk, U, v, bits)
    lo, hi = R.window(q)
    return {
        "bits": bits.tolist(), "decrypted": out.tolist(), "phase": phase.tolist(), "error": err.tolist(),
        "text": R.bits_to_text(out) if len(out) else "", "wrong": int((out != bits).sum()),
        "q": q, "n": n, "m": m, "window": [lo, hi], "seconds": secs,
        # the exact convolution costs ∝ σ²; above σ = 10 the Gaussian form agrees with it to 0.1% (README)
        "rate": R.failure_rate(p) if sigma <= 10 else R.failure_rate_normal(p),
        "bound": R.tail_bound(p),
        "rate_kind": "exact" if sigma <= 10 else "Gaussian approximation",
        "guaranteed_sigma": R.max_sigma_guaranteed(m, q),
        "sample": {"u": U[0, :8].tolist() if len(bits) else [], "v": int(v[0]) if len(bits) else None},
        "key_numbers": m * n + m, "cipher_numbers": int(len(bits) * (n + 1)),
        "e_max": int(np.abs(sk.e).max()),
    }


# --- the attack --------------------------------------------------------------------------------------------------

def _profile(B) -> list:
    Bf = np.asarray(B, dtype=float)
    Q_, Rr = np.linalg.qr(Bf.T)
    return np.log2(np.abs(np.diag(Rr)) + 1e-300).round(3).tolist()


def attack(n: int, seed: int = 0, q: int = 257, sigma: float = 4.0) -> dict:
    rng = np.random.default_rng(seed)
    m = AT.best_m(n, q, sigma, 3 * n)
    A, b, s, e = AT.instance(n, m, q, sigma, rng)
    E = AT.embedding_basis(A, b, q, 1)
    t0 = time.perf_counter()
    Rb = lll(E, 0.99)
    secs = time.perf_counter() - t0
    found, idx = None, None
    A1inv = None
    from lattice.zq import centered, mat_inv_mod

    A1inv = mat_inv_mod(A[:n], q)
    for i, row in enumerate(Rb):
        if abs(int(row[-1])) == 1:
            ee = row[:-1] * int(np.sign(row[-1]))
            ss = (A1inv @ ((b[:n] - ee[:n]) % q)) % q
            if np.array_equal(centered(b - A @ ss, q), ee):
                found, idx = ss, i
                break
    planted = float(np.sqrt((e.astype(float) ** 2).sum() + 1))
    return {
        "n": n, "m": m, "q": q, "sigma": sigma, "dimension": m + 1, "seconds": secs,
        "secret": s.tolist(), "recovered": None if found is None else found.tolist(),
        "success": found is not None and bool(np.array_equal(found, s)), "row": idx,
        "before": _profile(E), "after": _profile(Rb),
        "norms_after": np.linalg.norm(Rb.astype(float), axis=1).round(2).tolist(),
        "planted": planted, "error": e.tolist(),
        "predicted": AT.predicted_success(n, m, q, sigma),
    }


# --- ML-KEM ------------------------------------------------------------------------------------------------------

def _preview(b: bytes, k: int = 24) -> str:
    return b[:k].hex()


def kem_keygen(set_name: str) -> dict:
    p = K.PARAMS[set_name]
    t0 = time.perf_counter()
    ek, dk = K.keygen(p)
    secs = time.perf_counter() - t0
    _KEM.clear()
    _KEM.update(p=p, ek=ek, dk=dk)
    return {"ek": _preview(ek), "ek_bytes": len(ek), "dk_bytes": len(dk), "ms": secs * 1e3,
            "k": p.k, "eta1": p.eta1, "eta2": p.eta2, "du": p.du, "dv": p.dv}


def kem_encaps() -> dict:
    p, ek = _KEM["p"], _KEM["ek"]
    t0 = time.perf_counter()
    key, c = K.encaps(p, ek)
    secs = time.perf_counter() - t0
    _KEM.update(c=c, key=key)
    return {"ct": _preview(c), "ct_bytes": len(c), "key": key.hex(), "ms": secs * 1e3}


def kem_decaps(flip: int | None = None) -> dict:
    p, dk, c = _KEM["p"], _KEM["dk"], _KEM["c"]
    if flip is not None:
        b = bytearray(c)
        b[flip // 8 % len(b)] ^= 1 << (flip % 8)
        c = bytes(b)
    t0 = time.perf_counter()
    key = K.decaps(p, dk, c)
    secs = time.perf_counter() - t0
    # the noise the inner decryption saw: w − Decompress₁(m), coefficient by coefficient
    detail: dict = {}
    m = K.kpke_decrypt(p, dk[: 384 * p.k], c, detail)
    mu = K.decompress(K.byte_decode(m, 1), 1)
    noise = (detail["w"] - mu) % K.Q
    noise = np.where(noise > K.Q // 2, noise - K.Q, noise)
    return {"key": key.hex(), "match": key == _KEM["key"], "ms": secs * 1e3, "noise": noise.tolist(),
            "tampered": flip is not None, "q": K.Q}


ENDPOINTS = {f.__name__: f for f in (warm, reduce2d, scramble, regev, attack, kem_keygen, kem_encaps, kem_decaps)}


def dispatch(fn: str, args_json: str) -> str:
    return json.dumps(ENDPOINTS[fn](**json.loads(args_json)))
