"""The group of points on y² = x³ + ax + b over GF(p).

Points are affine tuples (x, y); the point at infinity, the group's identity, is None.
Scalar multiplication runs in Jacobian coordinates, where (X, Y, Z) stands for (X/Z², Y/Z³), so that
additions need no field inversion until the very end.

Educational code. Python big-integer arithmetic is not constant-time, so nothing here resists timing or
power side channels. Never protect real data with it.
"""

from __future__ import annotations

from dataclasses import dataclass

from .field import inv, sqrt_mod

Point = tuple[int, int] | None
INF: Point = None


@dataclass(frozen=True)
class Curve:
    name: str
    p: int
    a: int
    b: int
    G: tuple[int, int]
    n: int  # order of G
    h: int = 1  # cofactor: #E = h·n

    @property
    def size(self) -> int:
        """Bytes in one field element or scalar."""
        return (self.p.bit_length() + 7) // 8

    def __repr__(self) -> str:
        return f"Curve({self.name}: y² = x³ + {self.a}x + {self.b} over GF({self.p}))"


SECP256K1 = Curve(
    "secp256k1",
    p=2**256 - 2**32 - 977,
    a=0,
    b=7,
    G=(0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
       0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8),
    n=0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141,
)

P256 = Curve(
    "P-256",
    p=2**256 - 2**224 + 2**192 + 2**96 - 1,
    a=-3 % (2**256 - 2**224 + 2**192 + 2**96 - 1),
    b=0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B,
    G=(0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
       0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5),
    n=0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551,
)

CURVES = {"secp256k1": SECP256K1, "P-256": P256}


# ---------- affine group law ----------

def on_curve(C: Curve, P: Point) -> bool:
    if P is None:
        return True
    x, y = P
    return 0 <= x < C.p and 0 <= y < C.p and (y * y - (x * x * x + C.a * x + C.b)) % C.p == 0


def neg(C: Curve, P: Point) -> Point:
    return None if P is None else (P[0], -P[1] % C.p)


def add(C: Curve, P: Point, Q: Point) -> Point:
    """Chord-and-tangent: the line through P and Q meets the curve a third time at −(P + Q)."""
    if P is None:
        return Q
    if Q is None:
        return P
    (x1, y1), (x2, y2) = P, Q
    p = C.p
    if x1 == x2:
        if (y1 + y2) % p == 0:  # P = −Q, including a doubled point of order 2
            return None
        lam = (3 * x1 * x1 + C.a) * inv(2 * y1, p) % p  # tangent slope, by implicit differentiation
    else:
        lam = (y2 - y1) * inv(x2 - x1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    return x3, (lam * (x1 - x3) - y1) % p


def mul_affine(C: Curve, k: int, P: Point) -> Point:
    """Right-to-left double-and-add in affine coordinates: one inversion per operation."""
    if k < 0:
        k, P = -k, neg(C, P)
    R: Point = None
    while k:
        if k & 1:
            R = add(C, R, P)
        P = add(C, P, P)
        k >>= 1
    return R


def points(C: Curve) -> list[Point]:
    """Every point of a tiny curve by brute force, the identity first."""
    p = C.p
    roots: dict[int, list[int]] = {}
    for y in range(p):
        roots.setdefault(y * y % p, []).append(y)
    out: list[Point] = [None]
    for x in range(p):
        out.extend((x, y) for y in roots.get((x * x * x + C.a * x + C.b) % p, []))
    return out


# ---------- Jacobian coordinates ----------

Jac = tuple[int, int, int] | None


def to_jac(P: Point) -> Jac:
    return None if P is None else (P[0], P[1], 1)


def from_jac(C: Curve, J: Jac) -> Point:
    if J is None:
        return None
    X, Y, Z = J
    zi = inv(Z, C.p)
    zi2 = zi * zi % C.p
    return X * zi2 % C.p, Y * zi2 * zi % C.p


def jdouble(C: Curve, J: Jac) -> Jac:
    if J is None:
        return None
    X, Y, Z = J
    p = C.p
    if Y == 0:
        return None
    YY = Y * Y % p
    S = 4 * X * YY % p
    ZZ = Z * Z % p
    M = (3 * X * X + C.a * ZZ * ZZ) % p
    X3 = (M * M - 2 * S) % p
    return X3, (M * (S - X3) - 8 * YY * YY) % p, 2 * Y * Z % p


def jadd(C: Curve, J1: Jac, J2: Jac) -> Jac:
    if J1 is None:
        return J2
    if J2 is None:
        return J1
    X1, Y1, Z1 = J1
    X2, Y2, Z2 = J2
    p = C.p
    Z1Z1, Z2Z2 = Z1 * Z1 % p, Z2 * Z2 % p
    U1, U2 = X1 * Z2Z2 % p, X2 * Z1Z1 % p
    S1, S2 = Y1 * Z2 * Z2Z2 % p, Y2 * Z1 * Z1Z1 % p
    H, R = (U2 - U1) % p, (S2 - S1) % p
    if H == 0:
        return jdouble(C, J1) if R == 0 else None
    HH = H * H % p
    HHH = H * HH % p
    V = U1 * HH % p
    X3 = (R * R - HHH - 2 * V) % p
    return X3, (R * (V - X3) - S1 * HHH) % p, Z1 * Z2 * H % p


def mul(C: Curve, k: int, P: Point) -> Point:
    """Left-to-right double-and-add in Jacobian coordinates: a single inversion at the end."""
    if k < 0:
        k, P = -k, neg(C, P)
    J, R = to_jac(P), None
    for bit in bin(k)[2:] if k else "":
        R = jdouble(C, R)
        if bit == "1":
            R = jadd(C, R, J)
    return from_jac(C, R)


def ladder(C: Curve, k: int, P: Point, bits: int | None = None) -> Point:
    """Montgomery ladder: the same double-and-add for every bit, keeping R1 − R0 = P throughout.

    The sequence of group operations doesn't depend on the key's bits, which is the point of a ladder;
    Python's arithmetic still leaks timing, so this shows the structure rather than providing the guarantee.
    """
    k %= C.n * C.h
    bits = bits or (C.n * C.h).bit_length()
    R0, R1 = None, to_jac(P)
    for i in range(bits - 1, -1, -1):
        if (k >> i) & 1:
            R0, R1 = jadd(C, R0, R1), jdouble(C, R1)
        else:
            R0, R1 = jdouble(C, R0), jadd(C, R0, R1)
    return from_jac(C, R0)


# ---------- SEC 1 point encoding ----------

class InvalidPoint(ValueError):
    pass


def encode_point(C: Curve, P: Point, compressed: bool = True) -> bytes:
    if P is None:
        return b"\x00"
    x, y = P
    if compressed:
        return bytes([2 + (y & 1)]) + x.to_bytes(C.size, "big")
    return b"\x04" + x.to_bytes(C.size, "big") + y.to_bytes(C.size, "big")


def decode_point(C: Curve, data: bytes) -> tuple[int, int]:
    """Parse a SEC 1 public point and check it is a valid, non-identity point in the prime-order group."""
    size = C.size
    if len(data) == 1 + size and data[0] in (2, 3):
        x = int.from_bytes(data[1:], "big")
        if x >= C.p:
            raise InvalidPoint("x is not a field element")
        y = sqrt_mod(x * x * x + C.a * x + C.b, C.p)
        if y is None:
            raise InvalidPoint("x is not the abscissa of a curve point")
        if y & 1 != data[0] & 1:
            y = C.p - y
        P = (x, y)
    elif len(data) == 1 + 2 * size and data[0] == 4:
        P = (int.from_bytes(data[1:1 + size], "big"), int.from_bytes(data[1 + size:], "big"))
    else:
        raise InvalidPoint("unrecognised point encoding")
    validate(C, P)
    return P


def validate(C: Curve, P: Point) -> None:
    """Reject anything an invalid-curve or small-subgroup attack could use."""
    if P is None:
        raise InvalidPoint("the point at infinity is not a public key")
    if not on_curve(C, P):
        raise InvalidPoint("point is not on the curve")
    if C.h != 1 and mul(C, C.n, P) is not None:
        raise InvalidPoint("point is not in the prime-order subgroup")
