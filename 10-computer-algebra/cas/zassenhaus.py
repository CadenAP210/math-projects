"""Factoring square-free integer polynomials by the Berlekamp–Zassenhaus method.

1. Pick a small prime p that doesn't divide the leading coefficient and keeps f square-free mod p.
2. Factor f mod p: distinct-degree factorization (gcd with x^(p^d) − x collects the factors of degree d), then
   Cantor–Zassenhaus equal-degree splitting (gcd with a random g^((p^d − 1)/2) − 1 splits off about half).
3. Hensel-lift the factorization to modulus p^k > 2·B, where B is the Mignotte bound on the coefficients of any
   factor of f. Lifting is done pairwise down a binary tree, with linear lifting steps.
4. Recombine: every true factor over ℤ is lc·(product of some lifted factors) reduced to symmetric residues, so try
   subsets in order of size and divide out each one that works.

Polynomials here are lists of ints, constant term first.
"""

from __future__ import annotations

import random
from itertools import combinations
from math import comb, gcd, isqrt

# ----------------------------------------------------------------------------------------- arithmetic mod m


def trim(a):
    while a and a[-1] == 0:
        a.pop()
    return a


def mod(a, m):
    return trim([v % m for v in a])


def add(a, b, m):
    n = max(len(a), len(b))
    return trim([((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % m for i in range(n)])


def sub(a, b, m):
    n = max(len(a), len(b))
    return trim([((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % m for i in range(n)])


def mul(a, b, m):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return trim([v % m for v in out])


def divmod_p(a, b, p):
    """Division in (ℤ/p)[x], p prime."""
    a = list(a)
    inv = pow(b[-1], -1, p)
    q = [0] * max(0, len(a) - len(b) + 1)
    for k in range(len(a) - len(b), -1, -1):
        c = a[k + len(b) - 1] * inv % p
        q[k] = c
        if c:
            for j, y in enumerate(b):
                a[k + j] = (a[k + j] - c * y) % p
    return trim(q), trim(a[: len(b) - 1])


def divmod_monic(a, b, m):
    """Division by a monic b in (ℤ/m)[x], m any modulus."""
    a = [v % m for v in a]
    q = [0] * max(0, len(a) - len(b) + 1)
    for k in range(len(a) - len(b), -1, -1):
        c = a[k + len(b) - 1] % m
        q[k] = c
        if c:
            for j, y in enumerate(b):
                a[k + j] = (a[k + j] - c * y) % m
    return trim(q), trim(a[: len(b) - 1])


def gcd_p(a, b, p):
    a, b = mod(a, p), mod(b, p)
    while b:
        a, b = b, divmod_p(a, b, p)[1]
    if not a:
        return a
    inv = pow(a[-1], -1, p)
    return [v * inv % p for v in a]


def monic_p(a, p):
    inv = pow(a[-1], -1, p)
    return [v * inv % p for v in a]


def ext_gcd_p(a, b, p):
    """(g, s, t) with s·a + t·b = g monic, in (ℤ/p)[x]."""
    r0, r1, s0, s1, t0, t1 = mod(a, p), mod(b, p), [1], [], [], [1]
    while r1:
        q, r = divmod_p(r0, r1, p)
        r0, r1 = r1, r
        s0, s1 = s1, sub(s0, mul(q, s1, p), p)
        t0, t1 = t1, sub(t0, mul(q, t1, p), p)
    inv = pow(r0[-1], -1, p)
    return [v * inv % p for v in r0], [v * inv % p for v in s0], [v * inv % p for v in t0]


def powmod(base, e, f, p):
    """base^e mod f in (ℤ/p)[x]."""
    out, b = [1], divmod_p(base, f, p)[1]
    while e:
        if e & 1:
            out = divmod_p(mul(out, b, p), f, p)[1]
        b = divmod_p(mul(b, b, p), f, p)[1]
        e >>= 1
    return out


def deriv(a):
    return trim([i * v for i, v in enumerate(a)][1:])


# ---------------------------------------------------------------------------------------- factoring mod p

def distinct_degree(f, p):
    """[(g_d, d)]: g_d is the product of the irreducible factors of degree d of the monic square-free f."""
    out = []
    h = [0, 1]
    d = 0
    f = list(f)
    while len(f) - 1 >= 2 * (d + 1):
        d += 1
        h = powmod(h, p, f, p)
        g = gcd_p(f, sub(h, [0, 1], p), p)
        if len(g) > 1:
            out.append((g, d))
            f = divmod_p(f, g, p)[0]
            h = divmod_p(h, f, p)[1]
    if len(f) > 1:
        out.append((monic_p(f, p), len(f) - 1))
    return out


def equal_degree(g, d, p, rng):
    """Split g (a product of distinct irreducibles of degree d) completely, by Cantor–Zassenhaus (p odd)."""
    n = len(g) - 1
    if n == d:
        return [g]
    while True:
        a = trim([rng.randrange(p) for _ in range(n)])
        if len(a) < 2:
            continue
        b = sub(powmod(a, (p**d - 1) // 2, g, p), [1], p)
        h = gcd_p(g, b, p)
        if 1 < len(h) < len(g):
            return equal_degree(h, d, p, rng) + equal_degree(divmod_p(g, h, p)[0], d, p, rng)


def factor_mod_p(f, p, rng):
    f = monic_p(mod(f, p), p)
    out = []
    for g, d in distinct_degree(f, p):
        out += equal_degree(g, d, p, rng)
    return out


# ------------------------------------------------------------------------------------------- Hensel lifting

def hensel_step(f, g, h, s, t, m):
    """f ≡ g·h (mod m), s·g + t·h ≡ 1 (mod m), h monic → the same relations mod m²."""
    M = m * m
    e = sub(f, mul(g, h, M), M)
    q, r = divmod_monic(mul(s, e, M), h, M)
    g2 = add(add(g, mul(t, e, M), M), mul(q, g, M), M)
    h2 = add(h, r, M)
    b = sub(add(mul(s, g2, M), mul(t, h2, M), M), [1], M)
    c, d = divmod_monic(mul(s, b, M), h2, M)
    s2 = sub(s, d, M)
    t2 = sub(sub(t, mul(t, b, M), M), mul(c, g2, M), M)
    return g2, h2, s2, t2


def multifactor_lift(f, factors, p, k):
    """Lift f ≡ lc·Π factors (mod p), factors monic, to the same with modulus p^(2^k)... returned mod p^e ≥ p^k."""
    if len(factors) == 1:
        lc = f[-1]
        m = p
        while m < p**k:
            m *= m
        inv = pow(lc, -1, m)
        return [mod([v * inv for v in f], m)], m
    half = len(factors) // 2
    left, right = factors[:half], factors[half:]
    lc = f[-1]
    g = [lc % p]
    for a in left:
        g = mul(g, a, p)
    h = [1]
    for a in right:
        h = mul(h, a, p)
    _, s, t = ext_gcd_p(g, h, p)
    m = p
    while m < p**k:
        g, h, s, t = hensel_step(f, g, h, s, t, m)
        m *= m
    L, _ = multifactor_lift(g, left, p, k) if len(left) > 1 else ([_make_monic(g, m)], m)
    R, _ = multifactor_lift(h, right, p, k) if len(right) > 1 else ([_make_monic(h, m)], m)
    return L + R, m


def _make_monic(a, m):
    inv = pow(a[-1], -1, m)
    return mod([v * inv for v in a], m)


# ------------------------------------------------------------------------------------------ recombination

def mignotte(f):
    """A bound on the absolute values of the coefficients of any factor of f."""
    n = len(f) - 1
    norm = isqrt(sum(v * v for v in f)) + 1
    return comb(n, n // 2) * norm * abs(f[-1])


def symmetric(a, m):
    return trim([v - m if v > m // 2 else v for v in (x % m for x in a)])


def divides_exactly(f, g):
    """f / g over ℤ if g divides f exactly, else None."""
    f = list(f)
    if len(g) > len(f) or f[-1] % g[-1]:
        return None
    q = [0] * (len(f) - len(g) + 1)
    for k in range(len(f) - len(g), -1, -1):
        c, r = divmod(f[k + len(g) - 1], g[-1])
        if r:
            return None
        q[k] = c
        for j, y in enumerate(g):
            f[k + j] -= c * y
    return trim(q) if not any(f[: len(g) - 1]) else None


def content(a):
    g = 0
    for v in a:
        g = gcd(g, v)
    return g


def primitive(a):
    c = content(a)
    if a[-1] < 0:
        c = -c
    return [v // c for v in a]


def zassenhaus(f, seed: int = 1, info: dict | None = None):
    """Irreducible factors over ℤ of a primitive square-free integer polynomial f (positive leading coefficient)."""
    n = len(f) - 1
    if n <= 1:
        return [f]
    rng = random.Random(seed)
    lc = f[-1]
    # a prime with f square-free mod p and p ∤ lc; prefer few modular factors among a handful of primes
    best = None
    p = 3
    tried = 0
    while tried < 5:
        if all(p % q for q in range(2, isqrt(p) + 1)) and lc % p:
            fp = mod(f, p)
            if len(gcd_p(fp, deriv(fp), p)) == 1:
                fac = factor_mod_p(f, p, rng)
                if best is None or len(fac) < len(best[1]):
                    best = (p, fac)
                tried += 1
                if len(fac) == 1:
                    if info is not None:
                        info.update(p=p, modular=1, k=0, subsets=0)
                    return [f]
        p += 2
    p, fac = best
    B = 2 * mignotte(f) + 1
    k = 1
    while p**k <= B:
        k += 1
    lifted, m = multifactor_lift(f, fac, p, k)
    if info is not None:
        info.update(p=p, modular=len(fac), k=k, subsets=0)
    out = []
    remaining = list(lifted)
    F = list(f)
    size = 1
    while 2 * size <= len(remaining):
        found = False
        for S in combinations(range(len(remaining)), size):
            if info is not None:
                info["subsets"] += 1
            g = [F[-1] % m]
            for i in S:
                g = mul(g, remaining[i], m)
            g = primitive(symmetric(g, m))
            q = divides_exactly(F, g)
            if q is not None:
                out.append(g)
                F = q
                remaining = [r for i, r in enumerate(remaining) if i not in S]
                found = True
                break
        if not found:
            size += 1
    out.append(primitive(F))
    return out
