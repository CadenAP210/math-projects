"""Browser endpoints for the tide predictor. Called through dispatch(name, json_args).

The page fetches station data (bundled for Key West, live from NOAA otherwise),
hands it to load(), then asks for fits, curves and hindcasts. One model is
"current": the page's record-length control refits it, and every view uses it.
"""

from __future__ import annotations

import json

import numpy as np

from tides.astro import CONSTITUENTS
from tides.extrema import find_extrema
from tides.flood import FloodLevels, classify, daily_persistence, score_alerts
from tides.harmonic import TideModel, fit_auto, rayleigh_select
from tides.surge import surge_events
from tides.timeutil import parse_noaa_times
from tides.weather import SurgeModel

ANOMALY_WINDOW = 24.0  # hours of recent unexplained water level carried into the forecast

STATE: dict = {}
MAX_CURVE_POINTS = 2000


def _series(block: dict, key: str = "mm", scale: float = 1000.0) -> tuple[np.ndarray, np.ndarray]:
    start = parse_noaa_times([block["start"]])[0]
    values = np.array([np.nan if v is None else v / scale for v in block[key]], dtype=np.float64)
    return start + np.arange(len(values), dtype=np.float64), values


def _weather(block: dict) -> dict | None:
    if not block.get("wind_dms"):
        return None
    wx = {
        "speed": _series(block, "wind_dms", 10.0)[1],
        "direction": _series(block, "wind_dir", 1.0)[1],
        "pressure": _series(block, "pressure_dhpa", 10.0)[1],
    }
    usable = np.isfinite(wx["speed"]) & np.isfinite(wx["pressure"])
    return wx if usable.sum() > 24 * 60 else None


def _clean(x: float | None, digits: int = 4):
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), digits)


def _rms(x) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return _clean(float(np.sqrt(np.mean(x**2))) if len(x) else None)


def load(bundle: dict) -> dict:
    t_train, h_train = _series(bundle["train"])
    t_test, h_test = _series(bundle["test"])
    _, h_noaa = _series(bundle["test"], "noaa_mm")
    datums = bundle["datums"]
    STATE.clear()
    flood = bundle.get("flood") or {}
    levels = None
    if all(flood.get(k) is not None for k in ("nws_minor", "nws_moderate", "nws_major")) and {"MLLW", "STND"} <= set(datums):
        levels = FloodLevels.from_noaa(flood, datums)
    wx_train, wx_test = _weather(bundle["train"]), _weather(bundle["test"])
    if wx_train is not None:
        # The filters are the slow part; compute them once per station.
        wx_train["x"] = SurgeModel(coefficients=None).features(wx_train["speed"], wx_train["direction"], wx_train["pressure"])
    if wx_test is not None:
        wx_test["x"] = SurgeModel(coefficients=None).features(wx_test["speed"], wx_test["direction"], wx_test["pressure"])
    STATE.update(
        levels=levels,
        wx_train=wx_train,
        wx_test=wx_test,
        station=bundle["station"],
        harcon={k: tuple(v) for k, v in bundle["harcon"].items()},
        msl=datums.get("MSL", np.nan) - datums.get("MLLW", 0.0),
        t_train=t_train,
        h_train=h_train,
        t_test=t_test,
        h_test=h_test,
        h_noaa=h_noaa,
    )
    span_days = (t_train[-1] - t_train[0] + 1) / 24
    result = fit(days=span_days)
    result["train_days"] = round(span_days)
    result["missing"] = _clean(float(np.isnan(h_train).mean()))
    return result


def fit(days: float) -> dict:
    """Fit on the last ``days`` of the training record and make that the current model."""
    t, h = STATE["t_train"], STATE["h_train"]
    keep = t >= t[-1] - days * 24 + 1
    model = fit_auto(t[keep], h[keep])
    STATE["model"] = model
    STATE["surge"] = None
    if STATE["wx_train"] is not None:
        # The surge model always learns from the full training record's residual under the current tide model.
        residual = h - model.predict(t)
        STATE["surge"] = SurgeModel.fit(residual, features=STATE["wx_train"]["x"])

    harcon = STATE["harcon"]
    rows = []
    for name in model.names:
        published = harcon.get(name)
        rows.append(
            {
                "name": name,
                "description": CONSTITUENTS[name].description,
                "speed": round(CONSTITUENTS[name].speed, 7),
                "period_h": round(360.0 / CONSTITUENTS[name].speed, 3),
                "amplitude": _clean(model.amplitude[name]),
                "phase": _clean(model.phase[name], 1),
                "noaa_amplitude": published[0] if published else None,
                "noaa_phase": published[1] if published else None,
            }
        )
    rows.sort(key=lambda r: -(r["noaa_amplitude"] if r["noaa_amplitude"] is not None else r["amplitude"]))

    dropped = []
    for name, clash in model.dropped:
        speed = CONSTITUENTS[name].speed
        gap = speed if clash == "Z0" else abs(speed - CONSTITUENTS[clash].speed)
        dropped.append({"name": name, "clash": clash, "days_needed": round(360.0 / gap / 24, 1)})

    test = hindcast_summary()
    return {
        "days": round(days, 1),
        "n_obs": model.n_obs,
        "n_constituents": len(model.names),
        "fit_rms": _clean(model.rms),
        "z0": _clean(model.z0),
        "msl_epoch": _clean(STATE["msl"]),
        "rows": rows,
        "dropped": dropped,
        "test": test,
    }


def hindcast_summary() -> dict:
    model = STATE["model"]
    ours = model.predict(STATE["t_test"])
    STATE["ours"] = ours
    obs, noaa = STATE["h_test"], STATE["h_noaa"]
    diff = ours - noaa
    return {
        "rms_vs_observed": _rms(obs - ours),
        "rms_noaa_vs_observed": _rms(obs - noaa),
        "rms_vs_noaa": _rms(diff),
        "rms_vs_noaa_shape": _rms(diff - np.nanmean(diff)) if np.isfinite(diff).any() else None,
    }


def curve(start: float, hours: float, components: int = 8) -> dict:
    """Prediction over [start, start + hours] (hours since 1970 UTC), with extrema and the largest terms."""
    model = STATE["model"]
    step = max(hours / MAX_CURVE_POINTS, 0.1)
    t = np.arange(start, start + hours + step / 2, step)
    parts = model.components(t)
    order = sorted(range(len(model.names)), key=lambda j: -model.amplitude[model.names[j]])[:components]
    events = find_extrema(model, start, start + hours)
    return {
        "start": start,
        "step": step,
        "z0": _clean(model.z0),
        "height": [_clean(v) for v in model.z0 + parts.sum(axis=1)],
        "components": [
            {
                "name": model.names[j],
                "description": CONSTITUENTS[model.names[j]].description,
                "amplitude": _clean(model.amplitude[model.names[j]]),
                "period_h": round(360.0 / CONSTITUENTS[model.names[j]].speed, 2),
                "values": [_clean(v) for v in parts[:, j]],
            }
            for j in order
        ],
        "extrema": [{"t": round(et, 4), "h": _clean(eh), "type": kind} for et, eh, kind in events],
    }


def hindcast(stride: int = 1) -> dict:
    """The held-out year: observed, ours, NOAA, and the surge events in the residual."""
    t, obs, noaa, ours = STATE["t_test"], STATE["h_test"], STATE["h_noaa"], STATE["ours"]
    resid = obs - ours
    centered = resid - np.nanmedian(resid) if np.isfinite(resid).any() else resid
    events = surge_events(t, centered, threshold=0.15, min_separation=72)
    sl = slice(None, None, stride)
    return {
        "start": float(t[0]),
        "step": float(stride),
        "observed": [_clean(v) for v in obs[sl]],
        "ours": [_clean(v) for v in ours[sl]],
        "noaa": [_clean(v) for v in noaa[sl]],
        "surges": [{k: _clean(v) if isinstance(v, float) else v for k, v in e.items()} for e in events[:6]],
        **hindcast_summary(),
    }


def rayleigh(days: float) -> dict:
    kept, dropped = rayleigh_select(list(CONSTITUENTS), days * 24)
    return {"kept": kept, "dropped": [list(d) for d in dropped]}


def surge_info() -> dict:
    """The surge model's physics and how flood alerts would have scored on the held-out year."""
    surge, levels = STATE["surge"], STATE["levels"]
    out = {
        "available": surge is not None,
        "flood_levels": levels.to_dict() if levels else None,
    }
    t, obs = STATE["t_test"], STATE["h_test"]
    tide = STATE["ours"]
    resid = obs - tide
    s_test = np.zeros(len(t))
    if surge is not None and STATE["wx_test"] is not None:
        raw = STATE["wx_test"]["x"] @ surge.coefficients
        ok = np.isfinite(raw) & np.isfinite(resid)
        before = resid[ok] - resid[ok].mean()
        after = resid[ok] - raw[ok]
        after = after - after.mean()
        s_test = np.where(np.isfinite(raw), raw, 0.0)
        out.update(
            inverse_barometer_cm_per_hpa=_clean(
                (surge.coefficient("pressure") + surge.coefficient("pressure 24 h")) * 100, 3
            ),
            train_explained=_clean(surge.explained, 3),
            test_explained=_clean(1 - np.mean(after**2) / np.mean(before**2), 3),
            test_rms_before=_rms(before),
            test_rms_after=_rms(after),
            surge=[_clean(v) if np.isfinite(r) else None for v, r in zip(s_test, raw)],
            coefficients=dict(zip(surge.feature_names(), [float(c) for c in surge.coefficients])),
            max_training_wind=_clean(float(np.nanmax(STATE["wx_train"]["speed"])), 1),
        )
    if levels is not None:
        schemes = {
            "tide": tide,
            "anomaly": tide + daily_persistence(t, resid, ANOMALY_WINDOW),
        }
        if surge is not None:
            schemes["weather"] = tide + s_test
            schemes["anomaly_weather"] = tide + daily_persistence(t, resid - s_test, ANOMALY_WINDOW) + s_test
        out["scores"] = {k: score_alerts(t, obs, v, levels.minor) for k, v in schemes.items()}
        out["flood_days"] = len({int(h // 24) for h, o in zip(t, obs) if np.isfinite(o) and o >= levels.minor})
    return out


def _surge_ahead(start: float, hours: int, speed: float, direction: float, pressure: float) -> np.ndarray:
    """Hourly surge from ``start``, with conditions held constant from then on.

    If nowcast() has stored the last few days of measured weather, the filters start
    from that state; otherwise they start from calm and the sea builds up as the wind blows.
    """
    surge = STATE.get("surge")
    if surge is None:
        return np.zeros(hours + 1)
    history = STATE.get("recent_weather")
    n = hours + 1
    sp, di, pr = np.full(n, float(speed)), np.full(n, float(direction)), np.full(n, float(pressure))
    if history is not None:
        sp = np.r_[history["speed"], sp]
        di = np.r_[history["direction"], di]
        pr = np.r_[history["pressure"], pr]
    values = surge.predict(sp, di, pr)[-n:]
    return np.nan_to_num(values - surge.coefficients[0])  # the intercept is the training mean, already in Z0


def outlook(start: float, hours: float, speed: float, direction: float, pressure: float, anomaly: float,
            use_recent: bool = False) -> dict:
    """Total water level ahead: tide + recent anomaly + wind-and-pressure surge, against flood levels."""
    if not use_recent:
        STATE.pop("recent_weather", None)
    model, levels = STATE["model"], STATE["levels"]
    n = int(np.ceil(hours))
    surge_hourly = _surge_ahead(start, n, speed, direction, pressure)
    step = max(hours / MAX_CURVE_POINTS, 0.1)
    t = np.arange(start, start + hours + step / 2, step)
    surge_t = np.interp(t, start + np.arange(n + 1), surge_hourly)
    tide = model.predict(t)
    total = tide + anomaly + surge_t
    highs = []
    for et, eh, kind in find_extrema(model, start, start + hours):
        if kind != "H":
            continue
        s = float(np.interp(et, start + np.arange(n + 1), surge_hourly))
        height = eh + anomaly + s
        highs.append({
            "t": round(et, 4), "tide": _clean(eh), "surge": _clean(s), "anomaly": _clean(anomaly),
            "height": _clean(height), "level": classify(height, levels) if levels else "unknown",
        })
    return {
        "start": start,
        "step": step,
        "tide": [_clean(v) for v in tide],
        "total": [_clean(v) for v in total],
        "highs": highs,
        "levels": levels.to_dict() if levels else None,
        "surge_available": STATE.get("surge") is not None,
    }


def nowcast(hours: list, heights: list, wind: dict | None = None) -> dict:
    """The recent anomaly: measured level minus tide (minus modelled surge, when weather is known).

    ``wind`` holds the last few days of hourly weather: {"hours", "speed", "direction", "pressure"}.
    """
    t = np.asarray(hours, dtype=np.float64)
    h = np.asarray([np.nan if v is None else v for v in heights], dtype=np.float64)
    resid = h - STATE["model"].predict(t)
    surge = STATE.get("surge")
    now = {}
    if wind is not None and surge is not None:
        wt = np.asarray(wind["hours"], dtype=np.float64)
        wx = {k: np.asarray([np.nan if v is None else v for v in wind[k]], dtype=np.float64)
              for k in ("speed", "direction", "pressure")}
        STATE["recent_weather"] = wx
        modelled = surge.predict(wx["speed"], wx["direction"], wx["pressure"]) - surge.coefficients[0]
        resid = resid - np.interp(t, wt, np.nan_to_num(modelled))
        last = int(np.nonzero(np.isfinite(wx["speed"]) & np.isfinite(wx["pressure"]))[0][-1])
        now = {"speed": float(wx["speed"][last]), "direction": float(wx["direction"][last]),
               "pressure": float(wx["pressure"][last]), "surge": _clean(float(np.nan_to_num(modelled[last])))}
    recent = t >= t.max() - ANOMALY_WINDOW
    ok = recent & np.isfinite(resid)
    return {"anomaly": _clean(float(resid[ok].mean())) if ok.any() else 0.0,
            "latest": {"t": float(t[np.isfinite(h)][-1]), "h": _clean(float(h[np.isfinite(h)][-1]))}, **now}


API = {f.__name__: f for f in (load, fit, curve, hindcast, rayleigh, surge_info, outlook, nowcast)}


def dispatch(name: str, args_json: str) -> str:
    return json.dumps(API[name](**json.loads(args_json)))
