"""BIP-340 Schnorr signatures on secp256k1 (the stretch goal).

Sign:   R = kG, e = H(R ‖ P ‖ m), s = k + e·d.      Verify: sG = R + eP.
The equation is linear in the secrets, which is what makes Schnorr simpler to prove secure than ECDSA
and lets several signers add their keys and signatures together. Keys and R are x-only: each point is
stored as its x-coordinate, with the even-y point of the two implied.
"""

from __future__ import annotations

import hashlib

from .curve import SECP256K1 as C
from .curve import add, mul, neg
from .field import sqrt_mod


def tagged_hash(tag: str, msg: bytes) -> bytes:
    t = hashlib.sha256(tag.encode()).digest()
    return hashlib.sha256(t + t + msg).digest()


def _bytes(x: int) -> bytes:
    return x.to_bytes(32, "big")


def lift_x(x: int):
    """The curve point with this x and an even y, or None."""
    if x >= C.p:
        return None
    y = sqrt_mod(x * x * x + 7, C.p)
    if y is None:
        return None
    return x, y if y % 2 == 0 else C.p - y


def public_key(secret: bytes) -> bytes:
    d = int.from_bytes(secret, "big")
    if not 0 < d < C.n:
        raise ValueError("secret key out of range")
    return _bytes(mul(C, d, C.G)[0])


def sign(secret: bytes, msg: bytes, aux: bytes) -> bytes:
    d0 = int.from_bytes(secret, "big")
    if not 0 < d0 < C.n:
        raise ValueError("secret key out of range")
    P = mul(C, d0, C.G)
    d = d0 if P[1] % 2 == 0 else C.n - d0
    # Mixing fresh randomness into a hash of the key and message: a bad RNG can't repeat k across messages.
    t = bytes(a ^ b for a, b in zip(_bytes(d), tagged_hash("BIP0340/aux", aux)))
    k0 = int.from_bytes(tagged_hash("BIP0340/nonce", t + _bytes(P[0]) + msg), "big") % C.n
    if k0 == 0:
        raise ValueError("nonce is zero; try different aux data")
    R = mul(C, k0, C.G)
    k = k0 if R[1] % 2 == 0 else C.n - k0
    e = int.from_bytes(tagged_hash("BIP0340/challenge", _bytes(R[0]) + _bytes(P[0]) + msg), "big") % C.n
    sig = _bytes(R[0]) + _bytes((k + e * d) % C.n)
    if not verify(_bytes(P[0]), msg, sig):
        raise RuntimeError("produced a signature that doesn't verify")
    return sig


def verify(pubkey: bytes, msg: bytes, sig: bytes) -> bool:
    if len(pubkey) != 32 or len(sig) != 64:
        return False
    P = lift_x(int.from_bytes(pubkey, "big"))
    r, s = int.from_bytes(sig[:32], "big"), int.from_bytes(sig[32:], "big")
    if P is None or r >= C.p or s >= C.n:
        return False
    e = int.from_bytes(tagged_hash("BIP0340/challenge", sig[:32] + pubkey + msg), "big") % C.n
    R = add(C, mul(C, s, C.G), neg(C, mul(C, e, P)))
    return R is not None and R[1] % 2 == 0 and R[0] == r
