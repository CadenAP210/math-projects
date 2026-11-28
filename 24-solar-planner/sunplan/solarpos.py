"""Where the sun is, from the date, the UTC time, the latitude and the longitude.

The model is Meeus's low-precision solar theory (Astronomical Algorithms, chapters 25 and 28), the same one
NOAA's solar calculator uses. Its error against the full VSOP87 theory is about 0.01° in position and a few
seconds in the equation of time, far below anything that matters for a solar panel.

The steps:

    Julian century T                      time since noon 1 January 2000 (J2000.0) in units of 36,525 days
    mean longitude L₀, mean anomaly M     where the sun would be on a circular orbit, and how far along the
                                          real elliptical orbit it is from perihelion
    equation of centre C                  the correction from the circle to the ellipse (series in sin kM)
    apparent longitude λ                  true longitude, less aberration (0.00569°) and nutation (0.00478° sin Ω)
    obliquity ε                           tilt of Earth's axis to the ecliptic, about 23.44°
    declination δ = asin(sin ε sin λ)     the sun's latitude on the sky: +23.4° in June, −23.4° in December
    equation of time E                    how far the real sun runs ahead of a sun that moves uniformly: up to
                                          +16 minutes in early November and −14 in mid February. Two causes
                                          add up: the orbit is an ellipse (the e sin M terms) and the axis is
                                          tilted (the y sin 2L₀ terms)

Clock time is not solar time. True solar time is UTC + E + 4 min per degree of east longitude, and the hour
angle is 15° per hour away from true solar noon. Miami sits at 80.3° W, 5.3° west of the 75° W meridian that
Eastern Standard Time is built on, so its solar noon is 21 minutes after noon EST before E is added, and an hour
later again in daylight time. With E added, it falls between about 12:05 and 13:32 on the clock through the year.
"""

from __future__ import annotations

import numpy as np

D2R = np.pi / 180.0
UNIX_JD = 2440587.5  # Julian day at 1970-01-01 00:00 UTC
J2000 = 2451545.0


def julian_day(unix_seconds):
    return np.asarray(unix_seconds, dtype=float) / 86400.0 + UNIX_JD


def julian_day_from_date(year: int, month: int, day: float) -> float:
    """Meeus (7.1), Gregorian calendar."""
    if month <= 2:
        year -= 1
        month += 12
    a = year // 100
    b = 2 - a + a // 4
    return int(365.25 * (year + 4716)) + int(30.6001 * (month + 1)) + day + b - 1524.5


def sun_terms(jd):
    """Declination (°), equation of time (minutes), Earth–sun distance (AU), apparent longitude (°) and
    right ascension (°) for an array of Julian days."""
    T = (np.asarray(jd, dtype=float) - J2000) / 36525.0
    L0 = np.mod(280.46646 + T * (36000.76983 + 0.0003032 * T), 360.0)
    M = 357.52911 + T * (35999.05029 - 0.0001537 * T)
    e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)
    Mr = M * D2R
    C = (np.sin(Mr) * (1.914602 - T * (0.004817 + 0.000014 * T))
         + np.sin(2 * Mr) * (0.019993 - 0.000101 * T)
         + np.sin(3 * Mr) * 0.000289)
    true_long = L0 + C
    v = (M + C) * D2R
    R = 1.000001018 * (1 - e * e) / (1 + e * np.cos(v))
    omega = (125.04 - 1934.136 * T) * D2R
    lam = true_long - 0.00569 - 0.00478 * np.sin(omega)
    eps0 = 23.0 + (26.0 + (21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60.0) / 60.0
    eps = (eps0 + 0.00256 * np.cos(omega)) * D2R
    lr = lam * D2R
    dec = np.arcsin(np.sin(eps) * np.sin(lr)) / D2R
    ra = np.mod(np.arctan2(np.cos(eps) * np.sin(lr), np.cos(lr)) / D2R, 360.0)
    y = np.tan(eps / 2) ** 2
    L0r = L0 * D2R
    E = (y * np.sin(2 * L0r) - 2 * e * np.sin(Mr) + 4 * e * y * np.sin(Mr) * np.cos(2 * L0r)
         - 0.5 * y * y * np.sin(4 * L0r) - 1.25 * e * e * np.sin(2 * Mr))
    return {"declination": dec, "eot": 4.0 * E / D2R, "distance": R, "longitude": lam, "ra": ra}


def refraction(elevation):
    """How much the atmosphere lifts the sun's image (°), the piecewise fit NOAA uses (after Bennett and the
    Explanatory Supplement): 0.57° at the horizon, half a degree at 1°, about 1′ at 45°, none above 85°."""
    h = np.asarray(elevation, dtype=float)
    te = np.tan(np.clip(h, -89.9, 89.9) * D2R)
    te = np.where(np.abs(te) < 1e-9, 1e-9, te)  # the branches that would divide by it aren't used there
    c = np.where(
        h > 85.0, 0.0,
        np.where(h > 5.0, 58.1 / te - 0.07 / te**3 + 0.000086 / te**5,
                 np.where(h > -0.575, 1735.0 + h * (-518.2 + h * (103.4 + h * (-12.79 + h * 0.711))),
                          -20.774 / te)))
    return c / 3600.0


def position(unix_seconds, lat: float, lon: float, refract: bool = True) -> dict[str, np.ndarray]:
    """Sun position for UTC instants (seconds since 1970). Longitude is east-positive (Miami is −80.3).

    Returns declination, equation of time (min), true solar time (min), hour angle (°, negative before
    noon), zenith and elevation (°, with refraction unless refract=False) and azimuth (° clockwise from
    north: 90 east, 180 south)."""
    t = np.asarray(unix_seconds, dtype=float)
    s = sun_terms(julian_day(t))
    utc_min = np.mod(t, 86400.0) / 60.0
    tst = np.mod(utc_min + s["eot"] + 4.0 * lon, 1440.0)
    H = tst / 4.0 - 180.0
    phi, dec, Hr = lat * D2R, s["declination"] * D2R, H * D2R
    cosz = np.clip(np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(Hr), -1.0, 1.0)
    zen = np.arccos(cosz) / D2R
    # atan2 form of the spherical-triangle azimuth: well behaved at the zenith and on the meridian.
    az = np.mod(np.arctan2(np.sin(Hr), np.cos(Hr) * np.sin(phi) - np.tan(dec) * np.cos(phi)) / D2R + 180.0, 360.0)
    elev = 90.0 - zen
    if refract:
        elev = elev + refraction(elev)
    return {
        "declination": s["declination"], "eot": s["eot"], "distance": s["distance"], "solar_time": tst,
        "hour_angle": H, "zenith": 90.0 - elev, "elevation": elev, "azimuth": az,
    }


def _event_utc(jd0: float, lat: float, lon: float, kind: str) -> float:
    """UTC minutes after 0h of the day starting at Julian day jd0 for solar noon, sunrise or sunset.
    Two passes: the first uses the sun at 0h UTC, the second the sun at the first answer."""
    t = 720.0
    for _ in range(3):
        s = sun_terms(jd0 + t / 1440.0)
        noon = 720.0 - 4.0 * lon - float(s["eot"])
        if kind == "noon":
            t = noon
            continue
        phi, dec = lat * D2R, float(s["declination"]) * D2R
        # Sunrise is when the sun's upper limb touches the refracted horizon: centre at −0.833°
        # (−0.567° refraction, −0.267° semidiameter).
        cosH = np.cos(90.833 * D2R) / (np.cos(phi) * np.cos(dec)) - np.tan(phi) * np.tan(dec)
        if abs(cosH) > 1:
            return float("nan")
        H = np.arccos(cosH) / D2R
        t = noon - 4.0 * H if kind == "sunrise" else noon + 4.0 * H
    return t


def day_events(year: int, month: int, day: int, lat: float, lon: float) -> dict[str, float]:
    """Sunrise, solar noon and sunset in UTC minutes after midnight UTC of that date."""
    jd0 = julian_day_from_date(year, month, day)
    return {k: _event_utc(jd0, lat, lon, k) for k in ("sunrise", "noon", "sunset")}
