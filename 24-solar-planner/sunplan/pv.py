"""From sunlight on the panel to AC power at the meter.

    1. optical    beam light is multiplied by the incidence-angle modifier (more of it reflects off the glass at
                  grazing angles); sky and ground light by its average over the dome they come from.
    2. thermal    the cell runs hotter than the air. Sandia's model (King et al. 2004): the back of the module
                  sits at T_a + E · exp(a + b·v) for wind speed v, the cell ΔT·E/1000 above that.
    3. electric   DC power scales with irradiance and loses a fixed fraction per °C above 25 °C (PVWatts:
                  P_dc = P_dc0 · E/1000 · (1 + γ (T_cell − 25))).
    4. losses     soiling, wiring, mismatch, light-induced degradation, nameplate rating and downtime, as one
                  factor (PVWatts uses 14%).
    5. inverter   PVWatts' part-load efficiency curve, and clipping at the inverter's AC rating.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import irradiance as irr

# Sandia (SAPM) thermal parameters (a, b, ΔT) from King et al. (2004), table 1.
MOUNTS = {
    "open_rack": (-3.56, -0.075, 3.0),          # glass/cell/polymer sheet, open rack
    "close_roof": (-2.98, -0.0471, 1.0),        # glass/cell/glass, close roof mount
    "insulated_back": (-2.81, -0.0455, 0.0),    # glass/cell/polymer sheet, insulated back
}


@dataclass
class System:
    dc_kw: float = 8.0
    ac_kw: float = 7.6
    tilt: float = 20.0
    azimuth: float = 180.0
    gamma: float = -0.0037          # per °C (modern mono-Si; 2010s modules were nearer −0.0041)
    losses: float = 0.14            # PVWatts default
    mount: str = "close_roof"
    inv_eff: float = 0.96
    albedo: float = 0.2
    sky: str = "haydavies"
    a_r: float = 0.16
    extra: dict = field(default_factory=dict)


def cell_temperature(poa_wm2, t_air, wind, mount: str = "close_roof"):
    a, b, dt = MOUNTS[mount]
    e = np.asarray(poa_wm2, dtype=float)
    t_back = e * np.exp(a + b * np.asarray(wind, dtype=float)) + t_air
    return t_back + e / 1000.0 * dt


def inverter(pdc_kw, ac_kw: float, eff_nom: float = 0.96, clip: bool = True):
    """PVWatts version 5 inverter: efficiency η(ζ) = η_nom/η_ref · (−0.0162 ζ − 0.0059/ζ + 0.9858), ζ the
    DC input as a fraction of the DC rating (P_ac0/η_nom), then clipping at P_ac0."""
    pdc0 = ac_kw / eff_nom
    z = np.maximum(np.asarray(pdc_kw, dtype=float) / pdc0, 1e-9)
    eta = eff_nom / 0.9637 * (-0.0162 * z - 0.0059 / z + 0.9858)
    pac = np.maximum(eta * pdc_kw, 0.0)
    return np.minimum(pac, ac_kw) if clip else pac


def simulate(weather: dict, geom: dict, sys: System, shade_beam=None, shade_sky=None) -> dict:
    """Hourly AC energy (kWh) for one orientation. weather has ghi, dni, dhi (W/m²), t2m (°C), ws10m (m/s);
    geom is irradiance.hourly_geometry() for (sys.tilt, sys.azimuth). shade_beam is the unshaded fraction of
    the beam each hour and shade_sky the unshaded fraction of the sky dome (see shading.py)."""
    comp = irr.poa(weather["ghi"], weather["dni"], weather["dhi"], geom, sys.tilt, sys.sky, sys.albedo)
    beam = comp["beam"][:, 0] + comp["circumsolar"][:, 0]
    sky, ground = comp["sky"][:, 0], comp["ground"][:, 0]
    if shade_beam is not None:
        beam = beam * shade_beam
    if shade_sky is not None:
        sky = sky * shade_sky
    f_sky, f_grd = irr.iam_diffuse(sys.tilt, sys.a_r)
    eff = beam * irr.iam_martin_ruiz(geom["theta"][:, 0], sys.a_r) + sky * f_sky + ground * f_grd
    total = beam + sky + ground
    # Irradiance in the hour is an average over 60 minutes, which is what energy needs: E [W/m²] for one hour
    # is E Wh/m². The cell temperature uses the sunlit-period average (the hour's mean diluted by dark minutes
    # would run the cell too cool), weighted back by the sunlit fraction.
    lit = np.maximum(geom["lit"], 1e-6)
    e_lit = eff / lit
    tc = cell_temperature(total / lit, weather["t2m"], weather["ws10m"], sys.mount)
    pdc_lit = sys.dc_kw * e_lit / 1000.0 * (1.0 + sys.gamma * (tc - 25.0)) * (1.0 - sys.losses)
    pac_lit = inverter(np.maximum(pdc_lit, 0.0), sys.ac_kw, sys.inv_eff)
    ac = np.where(eff > 0, pac_lit * lit, 0.0)
    dc = np.where(eff > 0, np.maximum(pdc_lit, 0) * lit, 0.0)
    return {"ac_kwh": ac, "dc_kwh": dc, "poa": total, "poa_eff": eff, "t_cell": tc,
            "clipped_kwh": np.where(eff > 0, (inverter(np.maximum(pdc_lit, 0), sys.ac_kw, sys.inv_eff, clip=False)
                                              - pac_lit) * lit, 0.0)}
