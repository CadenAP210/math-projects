"""Sunlight on a tilted, rotated panel.

Three components reach a panel:

    beam      straight from the sun's disc.   DNI · cos θ, where θ is the angle between the sun and the panel's
              normal. cos θ = cos Z cos β + sin Z sin β cos(γ_sun − γ_panel), for sun zenith Z, panel tilt β,
              and azimuths γ measured clockwise from north.
    sky       scattered light from the rest of the sky (DHI on the horizontal). How much a tilted panel sees
              depends on a sky model, below.
    ground    sunlight reflected off the ground: GHI · ρ · (1 − cos β)/2, for albedo ρ.

Sky models, from crudest to best:

    isotropic   the sky is equally bright everywhere; a panel tilted β sees the fraction (1 + cos β)/2 of it.
    Hay–Davies  part of the sky light comes from around the sun (circumsolar) and behaves like beam. The share
                is the anisotropy index A = DNI / DNI_extraterrestrial: clear skies are mostly circumsolar,
                overcast ones isotropic.
    Reindl      Hay–Davies plus horizon brightening, (1 + √(beam_h/GHI) sin³(β/2)), which matters for steep tilts.

Hourly data need one more step. An hour is an average, and near sunrise and sunset the sun's position at the
middle of the hour can be below the horizon while light was still falling. The ratio of beam on the tilted
surface to beam on the horizontal, R_b = cos θ / cos Z, is therefore averaged over the sunlit part of each hour
(Duffie and Beckman 1.8 do it in closed form for a south-facing surface; here it is sampled every 5 minutes so
any azimuth works).
"""

from __future__ import annotations

import numpy as np

from . import solarpos

D2R = np.pi / 180.0
SOLAR_CONSTANT = 1361.0  # W/m², the TSIS measurement adopted by the IAU in 2015


def extraterrestrial(distance_au):
    """Normal irradiance at the top of the atmosphere: the solar constant scaled by (1 AU / r)²."""
    return SOLAR_CONSTANT / np.asarray(distance_au, dtype=float) ** 2


def air_mass(zenith_deg):
    """Relative optical air mass, Kasten and Young (1989): 1 at the zenith, 5.6 at 80°, 38 at the horizon."""
    z = np.minimum(np.asarray(zenith_deg, dtype=float), 90.0)
    return 1.0 / (np.cos(z * D2R) + 0.50572 * (96.07995 - z) ** -1.6364)


def bird_clear_sky(zenith_deg, distance_au, pressure_hpa=1013.25, ozone_cm=0.28, water_cm=3.5,
                   aod380=0.15, aod500=0.10, albedo=0.2, ba=0.84):
    """Bird and Hulstrom's (1981) broadband clear-sky model: direct normal, diffuse and global irradiance.

    Each atmospheric constituent multiplies the beam by a transmittance, every one a fitted function of the
    path length through it:

        T_R   Rayleigh scattering by air molecules (pressure-corrected air mass)
        T_O   ozone absorption,      T_UM  uniformly mixed gases (CO₂, O₂),   T_W  water vapour absorption
        T_A   aerosol extinction, from the broadband optical depth 0.2758 τ₃₈₀ + 0.35 τ₅₀₀

    The scattered part of what is removed (half of Rayleigh, and the forward share B_a of aerosol scattering)
    becomes diffuse light; multiple reflections between ground and sky raise the global total by 1/(1 − ρ_g ρ_s).
    Defaults are for humid, coastal South Florida: 3.5 cm of precipitable water.
    """
    z = np.asarray(zenith_deg, dtype=float)
    up = z < 90.0
    cz = np.cos(np.minimum(z, 89.999) * D2R)
    i0 = extraterrestrial(distance_au)
    am = np.where(up, 1.0 / (cz + 0.15 * (93.885 - np.minimum(z, 93.0)) ** -1.25), 1.0)
    amp = am * pressure_hpa / 1013.0
    t_r = np.exp(-0.0903 * amp**0.84 * (1.0 + amp - amp**1.01))
    u3 = ozone_cm * am
    t_o = 1.0 - 0.1611 * u3 * (1.0 + 139.48 * u3) ** -0.3035 - 0.002715 * u3 / (1.0 + 0.044 * u3 + 0.0003 * u3**2)
    t_um = np.exp(-0.0127 * amp**0.26)
    uw = water_cm * am
    t_w = 1.0 - 2.4959 * uw / ((1.0 + 79.034 * uw) ** 0.6828 + 6.385 * uw)
    tau = 0.2758 * aod380 + 0.35 * aod500
    t_a = np.exp(-(tau**0.873) * (1.0 + tau - tau**0.7088) * am**0.9108)
    t_aa = 1.0 - 0.1 * (1.0 - am + am**1.06) * (1.0 - t_a)
    dni = 0.9662 * i0 * t_r * t_o * t_um * t_w * t_a
    das = (0.79 * i0 * cz * t_o * t_um * t_w * t_aa
           * (0.5 * (1.0 - t_r) + ba * (1.0 - t_a / t_aa)) / (1.0 - am + am**1.02))
    rs = 0.0685 + (1.0 - ba) * (1.0 - t_a / t_aa)
    ghi = (dni * cz + das) / (1.0 - albedo * rs)
    dni, ghi = np.where(up, dni, 0.0), np.where(up, ghi, 0.0)
    return {"dni": dni, "dhi": np.maximum(ghi - dni * cz, 0.0) * up, "ghi": ghi}


def erbs(ghi, zenith_deg, distance_au):
    """Diffuse fraction from the clearness index k_t = GHI / (I₀ cos Z), Erbs, Klein and Duffie (1982). Used to
    check that the diffuse/direct split in the weather data is plausible."""
    cz = np.cos(np.asarray(zenith_deg) * D2R)
    i0h = extraterrestrial(distance_au) * np.maximum(cz, 0.065)
    kt = np.clip(np.asarray(ghi, dtype=float) / i0h, 0.0, 1.0)
    fd = np.where(kt <= 0.22, 1.0 - 0.09 * kt,
                  np.where(kt <= 0.80, 0.9511 - 0.1604 * kt + 4.388 * kt**2 - 16.638 * kt**3 + 12.336 * kt**4,
                           0.165))
    return fd * ghi


def cos_incidence(zenith_deg, sun_az_deg, tilt_deg, panel_az_deg):
    z, a = np.asarray(zenith_deg) * D2R, np.asarray(sun_az_deg) * D2R
    b, g = np.asarray(tilt_deg) * D2R, np.asarray(panel_az_deg) * D2R
    return np.cos(z) * np.cos(b) + np.sin(z) * np.sin(b) * np.cos(a - g)


def hourly_geometry(hour_starts_unix, lat: float, lon: float, tilt, azimuth, substeps: int = 12):
    """Sun geometry for hour-long averaging periods that start at the given UTC instants.

    Returns per hour: cos Z averaged over the whole hour (counting the dark part as zero), the effective
    R_b = ⟨max(cos θ, 0)⟩ / ⟨max(cos Z, 0)⟩ over the sunlit sub-steps, the sunlit fraction of the hour, the
    zenith and azimuth at the sunlit centre (for the incidence-angle modifier), and the Earth–sun distance.
    tilt and azimuth may be arrays (one panel orientation per column) for orientation sweeps."""
    t0 = np.asarray(hour_starts_unix, dtype=float)
    offs = (np.arange(substeps) + 0.5) * 3600.0 / substeps
    tt = t0[:, None] + offs[None, :]
    p = solarpos.position(tt.ravel(), lat, lon)
    zen = p["zenith"].reshape(tt.shape)
    az = p["azimuth"].reshape(tt.shape)
    cz = np.maximum(np.cos(zen * D2R), 0.0)
    lit = zen < 90.0
    tilt = np.atleast_1d(np.asarray(tilt, dtype=float))
    azim = np.atleast_1d(np.asarray(azimuth, dtype=float))
    ct = cos_incidence(zen[:, :, None], az[:, :, None], tilt[None, None, :], azim[None, None, :])
    ct = np.where(lit[:, :, None], np.maximum(ct, 0.0), 0.0)
    sum_cz = cz.sum(1)
    rb = np.where(sum_cz[:, None] > 1e-6, ct.sum(1) / np.maximum(sum_cz, 1e-12)[:, None], 0.0)
    # Representative angles: cos Z–weighted mean of the sunlit sub-steps' incidence and zenith.
    w = cz / np.maximum(sum_cz, 1e-12)[:, None]
    theta = np.where(sum_cz[:, None] > 1e-6, np.einsum("ij,ijk->ik", w, np.arccos(np.clip(ct, -1, 1)) / D2R), 90.0)
    zen_c = np.where(sum_cz > 1e-6, (w * zen).sum(1), 90.0)
    az_c = np.where(sum_cz > 1e-6, np.mod(np.arctan2((w * np.sin(az * D2R)).sum(1), (w * np.cos(az * D2R)).sum(1)) / D2R, 360), 0.0)
    dist = p["distance"].reshape(tt.shape).mean(1)
    return {"cosz": cz.mean(1), "rb": rb, "theta": theta, "zenith": zen_c, "azimuth": az_c,
            "lit": lit.mean(1), "distance": dist}


def poa(ghi, dni, dhi, geom, tilt, model: str = "haydavies", albedo: float = 0.2):
    """Plane-of-array irradiance components (W/m²) from hourly GHI, DNI and DHI and hourly_geometry().

    The beam on the horizontal is taken as GHI − DHI (consistent with the hourly totals however DNI was
    averaged), so beam on the panel is (GHI − DHI) · R_b."""
    ghi = np.asarray(ghi, dtype=float)[:, None]
    dhi = np.asarray(dhi, dtype=float)[:, None]
    dni = np.asarray(dni, dtype=float)[:, None]
    tilt = np.atleast_1d(np.asarray(tilt, dtype=float))[None, :]
    beam_h = np.maximum(ghi - dhi, 0.0)
    rb = geom["rb"]
    beam = beam_h * rb
    iso = (1.0 + np.cos(tilt * D2R)) / 2.0
    if model == "isotropic":
        sky = dhi * iso
        circ = np.zeros_like(sky)
    else:
        a = np.clip(dni / extraterrestrial(geom["distance"])[:, None], 0.0, 1.0)
        circ = dhi * a * rb
        sky = dhi * (1.0 - a) * iso
        if model == "reindl":
            f = np.sqrt(np.where(ghi > 0, beam_h / np.maximum(ghi, 1e-9), 0.0))
            sky = sky * (1.0 + f * np.sin(tilt * D2R / 2.0) ** 3)
        elif model != "haydavies":
            raise ValueError(model)
    ground = ghi * albedo * (1.0 - np.cos(tilt * D2R)) / 2.0
    return {"beam": beam, "circumsolar": circ, "sky": sky, "ground": ground,
            "total": beam + circ + sky + ground}


def iam_martin_ruiz(theta_deg, a_r: float = 0.16):
    """Incidence-angle modifier for reflection off the module glass, Martin and Ruiz (2001):
    (1 − exp(−cos θ / a_r)) / (1 − exp(−1 / a_r)). 1 at normal incidence, 0.96 at 60°, 0.76 at 75°."""
    c = np.cos(np.clip(np.asarray(theta_deg, dtype=float), 0.0, 90.0) * D2R)
    return (1.0 - np.exp(-c / a_r)) / (1.0 - np.exp(-1.0 / a_r))


def iam_diffuse(tilt_deg: float, a_r: float = 0.16, n: int = 181) -> tuple[float, float]:
    """Effective modifier for isotropic sky and ground light on a panel tilted β: the beam modifier averaged
    over the visible part of the sky (or ground) dome, weighted by cos θ. Computed by numerical integration
    over the panel's own hemisphere, split by whether each direction is above or below the horizon."""
    b = tilt_deg * D2R
    th = np.linspace(0, np.pi / 2, n)[:, None]  # angle from the panel normal
    ph = np.linspace(-np.pi, np.pi, 2 * n)[None, :]  # around the normal; 0 = up the slope
    dth, dph = th[1, 0] - th[0, 0], ph[0, 1] - ph[0, 0]
    # Direction's elevation above the horizon: normal is tilted β from vertical toward the downslope.
    sin_el = np.cos(th) * np.cos(b) + np.sin(th) * np.cos(ph) * np.sin(b)
    w = np.cos(th) * np.sin(th) * dth * dph
    m = iam_martin_ruiz(th / D2R, a_r)
    sky, grd = sin_el >= 0, sin_el < 0
    f_sky = float((w * m * sky).sum() / max((w * sky).sum(), 1e-12))
    f_grd = float((w * m * grd).sum() / max((w * grd).sum(), 1e-12)) if (w * grd).sum() > 1e-9 else 1.0
    return f_sky, f_grd
