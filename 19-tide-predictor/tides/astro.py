"""Tidal constituents and their astronomical arguments.

Each constituent is a cosine whose argument is an integer combination of five
slowly turning angles (Schureman's convention, which NOAA uses):

    T   hour angle of the mean sun, 180° at 0h UT, 15°/h
    s   mean longitude of the moon            0.5490165°/h
    h   mean longitude of the sun             0.0410686°/h
    p   longitude of the lunar perigee        0.0046418°/h
    p1  longitude of the solar perigee        0.0000020°/h

    V = cT·T + cs·s + ch·h + cp·p + cp1·p1 + offset

The speed of a constituent is the time derivative of V, so it follows from the
same integer coefficients. The moon's orbit is tilted 5.1° to the ecliptic, and
that tilt precesses with an 18.61-year period (the node N). Lunar constituents
therefore have a slowly varying amplitude factor f and phase shift u.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from tides.timeutil import EPOCH, HOURS_PER_CENTURY, julian_centuries, to_datetime64

# Mean longitudes as linear polynomials in Julian centuries since J2000 (Meeus).
# Their rates, divided into hours, give the speeds listed above.
_LONGITUDES = {
    "s": (218.3164477, 481267.88123421),
    "h": (280.46646, 36000.76983),
    "p": (83.3532465, 4069.0137287),
    "N": (125.04452, -1934.136261),
    "p1": (282.93735, 1.71946),
}
_RATE = {k: rate / HOURS_PER_CENTURY for k, (_, rate) in _LONGITUDES.items()}
_RATE["T"] = 15.0


@dataclass(frozen=True)
class Constituent:
    name: str
    coefficients: tuple[int, int, int, int, int]  # multiples of T, s, h, p, p1
    offset: float  # degrees
    nodal: tuple[tuple[str, float], ...]  # product of base nodal factors, as (base, power)
    description: str

    @property
    def speed(self) -> float:
        """Angular speed in degrees per hour."""
        return sum(c * _RATE[k] for c, k in zip(self.coefficients, ("T", "s", "h", "p", "p1")))


def _c(name, coefficients, offset, nodal, description):
    return Constituent(name, coefficients, offset, tuple(nodal), description)


M2N = (("M2", 1),)
O1N = (("O1", 1),)

# Order is rough importance, which is also the priority order for the Rayleigh criterion.
CONSTITUENTS: dict[str, Constituent] = {
    c.name: c
    for c in [
        _c("M2", (2, -2, 2, 0, 0), 0, M2N, "Principal lunar semidiurnal"),
        _c("S2", (2, 0, 0, 0, 0), 0, (), "Principal solar semidiurnal"),
        _c("N2", (2, -3, 2, 1, 0), 0, M2N, "Larger lunar elliptic semidiurnal"),
        _c("K1", (1, 0, 1, 0, 0), -90, (("K1", 1),), "Lunisolar diurnal"),
        _c("O1", (1, -2, 1, 0, 0), 90, O1N, "Lunar diurnal"),
        _c("K2", (2, 0, 2, 0, 0), 0, (("K2", 1),), "Lunisolar semidiurnal"),
        _c("P1", (1, 0, -1, 0, 0), 90, (), "Solar diurnal"),
        _c("Q1", (1, -3, 1, 1, 0), 90, O1N, "Larger lunar elliptic diurnal"),
        _c("SA", (0, 0, 1, 0, 0), 0, (), "Solar annual"),
        _c("SSA", (0, 0, 2, 0, 0), 0, (), "Solar semiannual"),
        _c("NU2", (2, -3, 4, -1, 0), 0, M2N, "Larger lunar evectional"),
        _c("MU2", (2, -4, 4, 0, 0), 0, M2N, "Variational"),
        _c("2N2", (2, -4, 2, 2, 0), 0, M2N, "Lunar elliptic semidiurnal second-order"),
        _c("L2", (2, -1, 2, -1, 0), 180, (("L2", 1),), "Smaller lunar elliptic semidiurnal"),
        _c("T2", (2, 0, -1, 0, 1), 0, (), "Larger solar elliptic"),
        _c("R2", (2, 0, 1, 0, -1), 180, (), "Smaller solar elliptic"),
        _c("LAM2", (2, -1, 0, 1, 0), 180, M2N, "Smaller lunar evectional"),
        _c("J1", (1, 1, 1, -1, 0), -90, (("J1", 1),), "Smaller lunar elliptic diurnal"),
        _c("OO1", (1, 2, 1, 0, 0), -90, (("OO1", 1),), "Lunar diurnal, second-order"),
        _c("RHO", (1, -3, 3, -1, 0), 90, O1N, "Larger lunar evectional diurnal"),
        _c("2Q1", (1, -4, 1, 2, 0), 90, O1N, "Larger elliptic diurnal"),
        _c("S1", (1, 0, 0, 0, 0), 0, (), "Solar diurnal (radiational)"),
        _c("MF", (0, 2, 0, 0, 0), 0, (("MF", 1),), "Lunisolar fortnightly"),
        _c("MM", (0, 1, 0, -1, 0), 0, (("MM", 1),), "Lunar monthly"),
        _c("MSF", (0, 2, -2, 0, 0), 0, (("M2", -1),), "Lunisolar synodic fortnightly"),
        _c("M4", (4, -4, 4, 0, 0), 0, (("M2", 2),), "Shallow water overtide of M2"),
        _c("MS4", (4, -2, 2, 0, 0), 0, M2N, "Shallow water quarter diurnal"),
        _c("MN4", (4, -5, 4, 1, 0), 0, (("M2", 2),), "Shallow water quarter diurnal"),
        _c("M6", (6, -6, 6, 0, 0), 0, (("M2", 3),), "Shallow water overtide of M2"),
        _c("M8", (8, -8, 8, 0, 0), 0, (("M2", 4),), "Shallow water eighth diurnal"),
        _c("S4", (4, 0, 0, 0, 0), 0, (), "Shallow water overtide of S2"),
        _c("S6", (6, 0, 0, 0, 0), 0, (), "Shallow water overtide of S2"),
        _c("M3", (3, -3, 3, 0, 0), 0, (("M2", 1.5),), "Lunar terdiurnal"),
        _c("MK3", (3, -2, 3, 0, 0), -90, (("M2", 1), ("K1", 1)), "Shallow water terdiurnal"),
        _c("2MK3", (3, -4, 3, 0, 0), 90, (("M2", 2), ("K1", -1)), "Shallow water terdiurnal"),
        _c("M1", (1, -1, 1, 1, 0), -90, (("M1", 1),), "Smaller lunar elliptic diurnal"),
        _c("2SM2", (2, 2, -2, 0, 0), 0, (("M2", -1),), "Shallow water semidiurnal"),
    ]
}


# Obliquity of the ecliptic and inclination of the moon's orbit to it.
OBLIQUITY = np.radians(23.452)
LUNAR_INCLINATION = np.radians(5.145)


def _node_geometry(n: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    """Schureman's angles (radians) for lunar node N and lunar perigee p, both in radians.

    I   inclination of the moon's orbit to the equator, 18.3° to 28.6°
    ν   right ascension of the lunar intersection
    ξ   longitude in the moon's orbit of the lunar intersection
    ν′, 2ν″   the lunisolar combinations used by K1 and K2
    P   p − ξ, lunar perigee measured from the lunar intersection
    """
    w, i = OBLIQUITY, LUNAR_INCLINATION
    big_i = np.arccos(np.cos(w) * np.cos(i) - np.sin(w) * np.sin(i) * np.cos(n))
    # Napier's analogies on the spherical triangle formed by ecliptic, equator and lunar orbit.
    half = 0.5 * n
    e1 = np.arctan(np.cos(0.5 * (w - i)) / np.cos(0.5 * (w + i)) * np.tan(half)) - half
    e2 = np.arctan(np.sin(0.5 * (w - i)) / np.sin(0.5 * (w + i)) * np.tan(half)) - half
    # tan(½N) blows up at N = 180°; arctan's branch keeps both terms continuous only
    # after wrapping them into (−90°, 90°].
    e1 = (e1 + np.pi / 2) % np.pi - np.pi / 2
    e2 = (e2 + np.pi / 2) % np.pi - np.pi / 2
    xi = -(e1 + e2)
    nu = e1 - e2
    s2i = np.sin(2 * big_i)
    nup = np.arctan2(s2i * np.sin(nu), s2i * np.cos(nu) + 0.3347)
    sii = np.sin(big_i) ** 2
    nupp2 = np.arctan2(sii * np.sin(2 * nu), sii * np.cos(2 * nu) + 0.0727)
    return {"I": big_i, "nu": nu, "xi": xi, "nup": nup, "nupp2": nupp2, "P": p - xi}


def _base_nodal(base: str, g: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Node factor f and phase correction u (degrees) of a base constituent.

    Schureman (1958), Manual of Harmonic Analysis and Prediction of Tides, Table 2:
    each f is the constituent's equilibrium coefficient at the current I divided by
    its 18.6-year mean, which is where the constants 0.9154, 0.3800, ... come from.
    """
    big_i, nu, xi = g["I"], g["nu"], g["xi"]
    si, ci2 = np.sin(big_i), np.cos(big_i / 2) ** 2
    s2i = np.sin(2 * big_i)
    if base == "M2":
        f, u = ci2**2 / 0.9154, 2 * xi - 2 * nu
    elif base == "O1":
        f, u = si * ci2 / 0.3800, 2 * xi - nu
    elif base == "K1":
        f, u = np.sqrt(0.8965 * s2i**2 + 0.6001 * s2i * np.cos(nu) + 0.1006), -g["nup"]
    elif base == "K2":
        f = np.sqrt(19.0444 * si**4 + 2.7702 * si**2 * np.cos(2 * nu) + 0.0981)
        u = -g["nupp2"]
    elif base == "J1":
        f, u = s2i / 0.7214, -nu
    elif base == "OO1":
        f, u = si * np.sin(big_i / 2) ** 2 / 0.01640, -2 * xi - nu
    elif base == "MF":
        f, u = si**2 / 0.1578, -2 * xi
    elif base == "MM":
        f, u = (2.0 / 3.0 - si**2) / 0.5021, np.zeros_like(big_i)
    elif base == "M1":
        # NOAA's M1 folds in Schureman's perigee-dependent factor 1/Qa (eq. 197).
        ci, ch2 = np.cos(big_i), np.cos(big_i / 2) ** 2
        two_p = 2 * g["P"]
        inv_qa = np.sqrt(0.25 + 1.5 * ci * np.cos(two_p) / ch2 + 2.25 * ci**2 / ch2**2)
        f, u = si * ci2 / 0.3800 * inv_qa, 2 * xi - nu
    elif base == "L2":
        # L2 also depends on where the perigee sits relative to the node (Schureman eq. 214-215).
        t2 = np.tan(big_i / 2) ** 2
        two_p = 2 * g["P"]
        inv_ra = np.sqrt(1 - 12 * t2 * np.cos(two_p) + 36 * t2**2)
        r = np.arctan2(np.sin(two_p), 1 / (6 * t2) - np.cos(two_p))
        f, u = ci2**2 / 0.9154 * inv_ra, 2 * xi - 2 * nu - r
    else:
        raise KeyError(base)
    return f, np.degrees(u)


def longitudes(hours: np.ndarray) -> dict[str, np.ndarray]:
    """The angles T, s, h, p, p1 and N in degrees at each time."""
    hours = np.asarray(hours, dtype=np.float64)
    centuries = julian_centuries(hours)
    out = {k: (a + rate * centuries) % 360.0 for k, (a, rate) in _LONGITUDES.items()}
    out["T"] = (180.0 + 15.0 * hours) % 360.0
    return out


def mid_year(hours: np.ndarray) -> np.ndarray:
    """The UTC midpoint of the calendar year containing each time."""
    moments = to_datetime64(hours)
    start = moments.astype("datetime64[Y]")
    a = (start.astype("datetime64[s]") - EPOCH).astype(np.float64) / 3600.0
    b = ((start + 1).astype("datetime64[s]") - EPOCH).astype(np.float64) / 3600.0
    return 0.5 * (a + b)


def equilibrium(names: Sequence[str], hours, nodal: str = "yearly") -> tuple[np.ndarray, np.ndarray]:
    """Return (V + u in degrees, f), each shaped (len(hours), len(names)).

    ``nodal="yearly"`` holds f and u at their mid-year values for each calendar year,
    which is how NOAA's official predictions are made. ``"continuous"`` evaluates them
    at every instant. The two differ by a few millimetres.
    """
    hours = np.atleast_1d(np.asarray(hours, dtype=np.float64))
    angles = longitudes(hours)
    if nodal == "yearly":
        mids, index = np.unique(mid_year(hours), return_inverse=True)
        at_mid = longitudes(mids)
        node_n, node_p = np.radians(at_mid["N"])[index], np.radians(at_mid["p"])[index]
    elif nodal == "continuous":
        node_n, node_p = np.radians(angles["N"]), np.radians(angles["p"])
    else:
        raise ValueError(f"nodal must be 'yearly' or 'continuous', not {nodal!r}")
    geometry = _node_geometry(node_n, node_p)
    base_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    vu = np.empty((len(hours), len(names)))
    f = np.ones((len(hours), len(names)))
    for j, name in enumerate(names):
        c = CONSTITUENTS[name]
        v = c.offset + sum(k * angles[a] for k, a in zip(c.coefficients, ("T", "s", "h", "p", "p1")))
        u = np.zeros_like(hours)
        for base, power in c.nodal:
            if base not in base_cache:
                base_cache[base] = _base_nodal(base, geometry)
            bf, bu = base_cache[base]
            f[:, j] *= bf ** abs(power)
            u = u + power * bu
        vu[:, j] = (v + u) % 360.0
    return vu, f
