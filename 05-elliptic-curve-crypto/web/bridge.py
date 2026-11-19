"""JSON endpoints the web page calls through the shared Pyodide worker."""

from __future__ import annotations

import hashlib
import json
import random
import secrets
import time
from pathlib import Path

from ecc import der, ecdsa, schnorr
from ecc.attacks import RhoWalk, bsgs, pollard_rho, recover_from_reused_nonce, solve_collision
from ecc.curve import CURVES, Curve, decode_point, encode_point, mul

DATA = Path(__file__).resolve().parents[1] / "data"
RNG = random.Random(secrets.randbits(64))
_toys: dict[int, Curve] | None = None


def _hex(v: int, size: int = 32) -> str:
    return v.to_bytes(size, "big").hex()


def toys() -> dict[int, Curve]:
    global _toys
    if _toys is None:
        rows = json.loads((DATA / "toy_curves.json").read_text())
        _toys = {r["bits"]: Curve(f"toy-{r['bits']}", r["p"], r["a"], r["b"], tuple(r["G"]), r["n"]) for r in rows}
    return _toys


def info() -> dict:
    return {"toys": [{"bits": b, "p": str(C.p), "a": str(C.a), "b": str(C.b), "n": str(C.n)}
                     for b, C in sorted(toys().items())]}


def keygen(curve: str) -> dict:
    C = CURVES[curve]
    d, Q = ecdsa.keypair(C)
    return {"d": _hex(d), "Q": encode_point(C, Q, compressed=False).hex()}


def _private(C: Curve, d_hex: str) -> int:
    d = int(d_hex, 16)
    if not 0 < d < C.n:
        raise ValueError("The private key must be between 1 and n − 1.")
    return d


def sign(curve: str, d: str, message: str, scheme: str = "ecdsa") -> dict:
    C = CURVES[curve]
    key = _private(C, d)
    msg = message.encode()
    t0 = time.perf_counter()
    if scheme == "schnorr":
        sk = _hex(key)
        sig = schnorr.sign(bytes.fromhex(sk), msg, secrets.token_bytes(32))
        pub = schnorr.public_key(bytes.fromhex(sk))
        ms = (time.perf_counter() - t0) * 1000
        return {"scheme": "schnorr", "pub": pub.hex(), "R": sig[:32].hex(), "s": sig[32:].hex(), "sig": sig.hex(),
                "ms": ms, "valid": schnorr.verify(pub, msg, sig)}
    digest = hashlib.sha256(msg).digest()
    k = ecdsa.rfc6979_nonce(C, key, digest)
    r, s = ecdsa.sign(C, key, digest)
    ms = (time.perf_counter() - t0) * 1000
    Q = mul(C, key, C.G)
    return {"scheme": "ecdsa", "pub": encode_point(C, Q, compressed=False).hex(), "z": digest.hex(), "k": _hex(k),
            "r": _hex(r), "s": _hex(s), "der": der.encode_signature(r, s).hex(), "ms": ms,
            "valid": ecdsa.verify(C, Q, digest, (r, s))}


def verify(curve: str, pub: str, message: str, scheme: str, sig: str) -> dict:
    C = CURVES[curve]
    msg = message.encode()
    t0 = time.perf_counter()
    if scheme == "schnorr":
        ok = schnorr.verify(bytes.fromhex(pub), msg, bytes.fromhex(sig))
    else:
        ok = ecdsa.verify_der(C, decode_point(C, bytes.fromhex(pub)), msg, bytes.fromhex(sig))
    return {"valid": ok, "ms": (time.perf_counter() - t0) * 1000}


def attack(bits: int, method: str) -> dict:
    C = toys()[bits]
    k = RNG.randrange(1, C.n)
    Q = mul(C, k, C.G)
    result = bsgs(C, C.G, Q) if method == "bsgs" else pollard_rho(C, C.G, Q, RNG)
    return {"bits": bits, "method": method, "n": str(C.n), "k": str(k), "found": str(result.k),
            "Q": [str(Q[0]), str(Q[1])], "ops": result.ops, "ms": result.seconds * 1000, "memory": result.memory,
            "ok": result.k == k}


# ---------- Pollard rho shared across a pool of workers ----------
# The page keeps the table of distinguished points; each worker only walks. See ecc.attacks.RhoWalk.

WALKS: dict[str, RhoWalk] = {}


def rho_problem(bits: int) -> dict:
    C = toys()[bits]
    k = RNG.randrange(1, C.n)
    Q = mul(C, k, C.G)
    return {"bits": bits, "n": str(C.n), "k": str(k), "Q": [str(Q[0]), str(Q[1])],
            "step_seed": str(RNG.getrandbits(64))}


def rho_start(job: str, bits: int, Q: list[str], step_seed: str, start_seed: int) -> dict:
    C = toys()[bits]
    WALKS.clear()  # one search at a time per worker
    WALKS[job] = RhoWalk(C, C.G, (int(Q[0]), int(Q[1])), int(step_seed), start_seed)
    return {"ok": True}


def rho_run(job: str, ops: int) -> dict:
    walk = WALKS.get(job)
    if walk is None:
        return {"dps": [], "ops": 0, "stopped": True}
    t0 = time.perf_counter()
    dps = walk.run(ops)
    return {"dps": [[str(v) for v in dp] for dp in dps], "ops": walk.ops, "ms": (time.perf_counter() - t0) * 1000}


def rho_solve(bits: int, Q: list[str], a0: str, b0: str, a1: str, b1: str) -> dict:
    C = toys()[bits]
    k = solve_collision(C.n, int(a0), int(b0), int(a1), int(b1))
    ok = k is not None and mul(C, k, C.G) == (int(Q[0]), int(Q[1]))
    return {"k": str(k) if ok else None}


def rho_stop(job: str) -> dict:
    WALKS.pop(job, None)
    return {"ok": True}


def nonce_reuse(curve: str, d: str, first: str, second: str, reuse: bool) -> dict:
    C = CURVES[curve]
    key = _private(C, d)
    z1, z2 = hashlib.sha256(first.encode()).digest(), hashlib.sha256(second.encode()).digest()
    if reuse:
        k = secrets.randbelow(C.n - 1) + 1
        k1 = k2 = k
    else:
        k1, k2 = ecdsa.rfc6979_nonce(C, key, z1), ecdsa.rfc6979_nonce(C, key, z2)
    sig1, sig2 = ecdsa.sign(C, key, z1, k=k1), ecdsa.sign(C, key, z2, k=k2)
    out = {"sigs": [{"z": z1.hex(), "r": _hex(sig1[0]), "s": _hex(sig1[1])},
                    {"z": z2.hex(), "r": _hex(sig2[0]), "s": _hex(sig2[1])}],
           "same_r": sig1[0] == sig2[0]}
    if out["same_r"] and z1 != z2:
        t0 = time.perf_counter()
        found, k = recover_from_reused_nonce(C.n, ecdsa.hash_to_int(z1, C.n), sig1, ecdsa.hash_to_int(z2, C.n), sig2)
        out["recovered"] = {"d": _hex(found), "k": _hex(k), "us": (time.perf_counter() - t0) * 1e6,
                            "matches": found == key}
    return out


ENDPOINTS = {"info": info, "keygen": keygen, "sign": sign, "verify": verify, "attack": attack,
             "nonce_reuse": nonce_reuse, "rho_problem": rho_problem, "rho_start": rho_start, "rho_run": rho_run,
             "rho_solve": rho_solve, "rho_stop": rho_stop}


def dispatch(fn: str, args_json: str) -> str:
    return json.dumps(ENDPOINTS[fn](**json.loads(args_json)))
