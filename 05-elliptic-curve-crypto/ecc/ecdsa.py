"""ECDSA and ECDH over any curve in curve.py.

Sign:   k random (or derived per RFC 6979), R = kG, r = R.x mod n, s = k⁻¹(z + r·d) mod n.
Verify: u₁ = z·s⁻¹, u₂ = r·s⁻¹, accept iff (u₁G + u₂Q).x ≡ r (mod n).
It works because u₁G + u₂Q = s⁻¹(z + r·d)G = kG = R.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

from . import der
from .curve import INF, Curve, InvalidPoint, Point, add, decode_point, mul, validate
from .field import inv


def hash_to_int(digest: bytes, n: int) -> int:
    """The leftmost n.bit_length() bits of the digest, as FIPS 186 specifies."""
    z = int.from_bytes(digest, "big")
    excess = 8 * len(digest) - n.bit_length()
    return z >> excess if excess > 0 else z


def keypair(C: Curve, d: int | None = None) -> tuple[int, Point]:
    d = d if d is not None else secrets.randbelow(C.n - 1) + 1
    return d, mul(C, d, C.G)


def rfc6979_nonce(C: Curve, d: int, digest: bytes, hashfn=hashlib.sha256) -> int:
    """Deterministic k from HMAC-DRBG keyed by the private key and the message hash (RFC 6979 §3.2).

    The same message always gets the same k; different messages get unrelated ones. No random number
    generator is involved, so a broken one can't leak the key.
    """
    n, qlen = C.n, C.n.bit_length()
    rlen = (qlen + 7) // 8

    def bits2int(b: bytes) -> int:
        v = int.from_bytes(b, "big")
        return v >> (8 * len(b) - qlen) if 8 * len(b) > qlen else v

    x = d.to_bytes(rlen, "big")
    h1 = (bits2int(digest) % n).to_bytes(rlen, "big")
    hlen = hashfn().digest_size
    V, K = b"\x01" * hlen, b"\x00" * hlen

    def mac(key: bytes, msg: bytes) -> bytes:
        return hmac.new(key, msg, hashfn).digest()

    K = mac(K, V + b"\x00" + x + h1)
    V = mac(K, V)
    K = mac(K, V + b"\x01" + x + h1)
    V = mac(K, V)
    while True:
        T = b""
        while len(T) < rlen:
            V = mac(K, V)
            T += V
        k = bits2int(T[:rlen])
        if 1 <= k < n:
            return k
        K = mac(K, V + b"\x00")
        V = mac(K, V)


def sign(C: Curve, d: int, digest: bytes, k: int | None = None, low_s: bool = False) -> tuple[int, int]:
    """Sign a message digest. Pass k only to demonstrate what goes wrong when it repeats."""
    n, z = C.n, hash_to_int(digest, C.n)
    while True:
        kk = k if k is not None else rfc6979_nonce(C, d, digest)
        R = mul(C, kk, C.G)
        r = R[0] % n
        s = inv(kk, n) * (z + r * d) % n
        if r and s:
            break
        if k is not None:
            raise ValueError("this nonce gives r = 0 or s = 0; choose another")
    if low_s and s > n // 2:
        s = n - s  # (r, s) and (r, n − s) both verify; Bitcoin insists on the smaller
    return r, s


def verify(C: Curve, Q: Point, digest: bytes, signature: tuple[int, int]) -> bool:
    r, s = signature
    n = C.n
    # Without these range checks, r = s = 0 verifies for every message (Java's CVE-2022-21449).
    if not (0 < r < n and 0 < s < n):
        return False
    try:
        validate(C, Q)
    except InvalidPoint:
        return False
    w = inv(s, n)
    u1, u2 = hash_to_int(digest, n) * w % n, r * w % n
    X = add(C, mul(C, u1, C.G), mul(C, u2, Q))
    return X is not INF and X[0] % n == r


def verify_der(C: Curve, Q: Point, message: bytes, signature: bytes, hashfn=hashlib.sha256) -> bool:
    try:
        rs = der.decode_signature(signature)
    except der.DerError:
        return False
    return verify(C, Q, hashfn(message).digest(), rs)


def ecdh(C: Curve, d: int, peer: Point) -> bytes:
    """The shared secret: the x-coordinate of d·Q, after checking Q really is a point of our group."""
    validate(C, peer)
    S = mul(C, d, peer)
    if S is INF:
        raise InvalidPoint("shared point is the identity")
    return S[0].to_bytes(C.size, "big")


def ecdh_from_spki(C: Curve, d: int, spki: bytes) -> bytes:
    return ecdh(C, d, decode_point(C, der.decode_public_key_info(spki, C.name)))
