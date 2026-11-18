"""Fit Key West's tide, compare with NOAA, hindcast a held-out year and find surges.

    python scripts/analyze.py            # station 8724580, train 2021-2023, test 2024

Writes results/ (constants, comparison table, metrics, figures) and the compact
bundle the web page loads, web/data/<station>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tides import noaa  # noqa: E402
from tides.astro import CONSTITUENTS  # noqa: E402
from tides.extrema import find_extrema  # noqa: E402
from tides.harmonic import TideModel, fit_auto  # noqa: E402
from tides.flood import FloodLevels, daily_persistence, score_alerts  # noqa: E402
from tides.surge import surge_events  # noqa: E402
from tides.weather import SurgeModel  # noqa: E402
from tides.timeutil import to_datetime64  # noqa: E402

DATA = ROOT / "data"
RESULTS = ROOT / "results"
TABLE_ORDER = ["M2", "K1", "O1", "S2", "N2", "P1", "Q1", "K2", "SA", "SSA", "M4", "MF"]


def stamp(hours: float) -> str:
    return str(to_datetime64(hours))[:16].replace("T", " ")


def rms(x) -> float:
    x = np.asarray(x)
    return float(np.sqrt(np.nanmean(x**2)))


def phase_gap(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def load_years(station: str, years: list[int]):
    parts = [noaa.hourly_heights(station, y, DATA) for y in years]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--station", default="8724580")
    parser.add_argument("--train", default="2021-2023")
    parser.add_argument("--test", type=int, default=2024)
    args = parser.parse_args()
    first, last = (int(y) for y in args.train.split("-"))
    train_years = list(range(first, last + 1))

    info = noaa.station_info(args.station, DATA)
    published = noaa.harmonic_constants(args.station, DATA)
    datum = noaa.datums(args.station, DATA)
    t_train, h_train = load_years(args.station, train_years)
    t_test, h_test = noaa.hourly_heights(args.station, args.test, DATA)
    _, h_noaa = noaa.predictions(args.station, args.test, DATA)
    print(f"{info['name']}: {np.isfinite(h_train).sum()} training hours "
          f"({np.isnan(h_train).mean():.2%} missing), {np.isfinite(h_test).sum()} test hours")

    # 1. Fit everything the record length can resolve.
    model = fit_auto(t_train, h_train)
    print(f"fit {len(model.names)} constituents, residual RMS {model.rms * 100:.1f} cm, dropped {model.dropped}")

    # 2. Compare with NOAA's published constants.
    rows = []
    for name in model.names:
        if name not in published:
            continue
        h_pub, k_pub = published[name]
        rows.append({
            "name": name,
            "description": CONSTITUENTS[name].description,
            "speed": CONSTITUENTS[name].speed,
            "amplitude": model.amplitude[name],
            "phase": model.phase[name],
            "noaa_amplitude": h_pub,
            "noaa_phase": k_pub,
        })
    rows.sort(key=lambda r: -r["noaa_amplitude"])

    # 3. Hindcast the held-out year against observations and NOAA's own predictions.
    ours = model.predict(t_test)
    resid = h_test - ours
    official_vs_obs = h_test - h_noaa
    month = t_test < t_test[0] + 31 * 24  # January of the test year
    datum_offset = model.z0 - (datum["MSL"] - datum["MLLW"])
    metrics = {
        "station": info,
        "train_years": train_years,
        "test_year": args.test,
        "n_train": int(np.isfinite(h_train).sum()),
        "missing_train": float(np.isnan(h_train).mean()),
        "n_constituents": len(model.names),
        "dropped": model.dropped,
        "fit_rms_cm": model.rms * 100,
        "z0_m": model.z0,
        "msl_epoch_m": datum["MSL"] - datum["MLLW"],
        "mean_level_rise_cm": datum_offset * 100,
        "test": {
            "rms_vs_observed_cm": rms(resid) * 100,
            "rms_noaa_vs_observed_cm": rms(official_vs_obs) * 100,
            "rms_vs_noaa_cm": rms(ours - h_noaa) * 100,
            "rms_vs_noaa_mean_removed_cm": rms(ours - h_noaa - np.nanmean(ours - h_noaa)) * 100,
            "january_rms_vs_observed_cm": rms(resid[month]) * 100,
            "january_rms_vs_noaa_cm": rms((ours - h_noaa)[month]) * 100,
        },
    }

    # 4. Storm surge: the residual minus its slow seasonal mean is the weather.
    events = surge_events(t_test, resid - np.nanmedian(resid), threshold=0.15, min_separation=72)
    metrics["surges"] = [{**e, "time_utc": stamp(e["time"])} for e in events[:8]]

    # 5. High and low tides for the first test day, against NOAA's table.
    day = find_extrema(model, t_test[0], t_test[0] + 24)
    metrics["first_day_extrema"] = [{"time_utc": stamp(t), "height_m": h, "type": k} for t, h, k in day]

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (RESULTS / "key_west_constants.json").write_text(json.dumps({
        "station": info,
        "z0": model.z0,
        "datum": "MLLW",
        "fitted_on": f"{train_years[0]}-{train_years[-1]} hourly heights",
        "constituents": [{"name": n, "amplitude": model.amplitude[n], "phase": model.phase[n]} for n in model.names],
    }, indent=1))
    write_table(rows, metrics)
    wx_train = [noaa.weather(args.station, y, DATA) for y in train_years]
    wx_train = {k: np.concatenate([w[k] for w in wx_train]) for k in ("speed", "direction", "pressure")}
    wx_test = noaa.weather(args.station, args.test, DATA)
    flood_raw = noaa.flood_levels(args.station, DATA)
    surge_and_flood(model, t_train, h_train, t_test, h_test, wx_train, wx_test, FloodLevels.from_noaa(flood_raw, datum))
    write_bundle(args.station, info, published, datum, model, t_train, h_train, t_test, h_test, h_noaa,
                 wx_train, wx_test, flood_raw)
    plot(t_test, h_test, ours, h_noaa, resid, events, metrics)

    t = metrics["test"]
    print(f"held-out {args.test}: RMS vs observed {t['rms_vs_observed_cm']:.1f} cm "
          f"(NOAA's own: {t['rms_noaa_vs_observed_cm']:.1f} cm), vs NOAA predictions {t['rms_vs_noaa_cm']:.2f} cm "
          f"({t['rms_vs_noaa_mean_removed_cm']:.2f} cm with mean removed)")
    print("largest surges:", [(e["time_utc"], round(e["peak"] * 100)) for e in metrics["surges"][:5]])


def write_table(rows, metrics) -> None:
    lines = [
        f"# {metrics['station']['name']} harmonic constants: this fit vs NOAA",
        "",
        f"Fit on {metrics['train_years'][0]}–{metrics['train_years'][-1]} hourly heights "
        f"({metrics['n_train']:,} hours, {metrics['n_constituents']} constituents). "
        "Phases are Greenwich phase lags κ (NOAA's `phase_GMT`). Sorted by NOAA amplitude.",
        "",
        "| Constituent | Speed (°/h) | Amplitude (cm) | NOAA (cm) | Δ (mm) | Phase (°) | NOAA (°) | Δ (°) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["noaa_amplitude"] < 0.002:
            continue
        lines.append(
            f"| {r['name']} | {r['speed']:.7f} | {r['amplitude'] * 100:.1f} | {r['noaa_amplitude'] * 100:.1f} | "
            f"{(r['amplitude'] - r['noaa_amplitude']) * 1000:+.1f} | {r['phase']:.1f} | {r['noaa_phase']:.1f} | "
            f"{phase_gap(r['phase'], r['noaa_phase']):+.1f} |"
        )
    lines += ["", "Constituents NOAA lists below 2 mm are left out of the table."]
    (RESULTS / "comparison.md").write_text("\n".join(lines) + "\n")


WINDOWS = (24, 72, 168)  # hours of recent anomaly carried forward; 24 h is the one reported, chosen in advance


def surge_and_flood(tide, t_train, h_train, t_test, h_test, wx_train, wx_test, levels) -> None:
    """Stretch goal: a wind-and-pressure surge model and a flood alert, scored on the held-out year."""
    r_train = h_train - tide.predict(t_train)
    r_test = h_test - tide.predict(t_test)
    surge = SurgeModel.fit(r_train, wx_train["speed"], wx_train["direction"], wx_train["pressure"])
    s_test = surge.predict(wx_test["speed"], wx_test["direction"], wx_test["pressure"])
    ok = np.isfinite(s_test) & np.isfinite(r_test)
    before = r_test[ok] - r_test[ok].mean()
    after = r_test[ok] - s_test[ok]
    after = after - after.mean()
    s_filled = np.where(np.isfinite(s_test), s_test, 0.0)

    tide_test = tide.predict(t_test)
    schemes = {"Tide only": tide_test, "Tide + weather surge": tide_test + s_filled}
    for w in WINDOWS:
        schemes[f"Tide + last {w} h anomaly"] = tide_test + daily_persistence(t_test, r_test, w)
        schemes[f"Tide + last {w} h anomaly + weather surge"] = (
            tide_test + daily_persistence(t_test, r_test - s_filled, w) + s_filled
        )
    scores = {name: score_alerts(t_test, h_test, pred, levels.minor) for name, pred in schemes.items()}

    peaks = {}
    for label, when in (("Helene", "2024-09-26T20"), ("Milton", "2024-10-09T21"), ("5 Feb front", "2024-02-05T13")):
        i = int((np.datetime64(when, "h") - np.datetime64(f"{int(stamp(t_test[0])[:4])}-01-01T00", "h")).astype(int))
        if 0 <= i < len(t_test):
            peaks[label] = {"observed": float(r_test[i]), "model": float(s_test[i])}

    ib = surge.coefficient("pressure") + surge.coefficient("pressure 24 h")
    summary = {
        "model": surge.to_dict(),
        "inverse_barometer_cm_per_hpa": ib * 100,
        "test_rms_before_cm": float(np.sqrt(np.mean(before**2)) * 100),
        "test_rms_after_cm": float(np.sqrt(np.mean(after**2)) * 100),
        "test_explained": float(1 - np.mean(after**2) / np.mean(before**2)),
        "peaks": peaks,
        "flood_levels": levels.to_dict(),
        "observed_flood_hours": int(np.nansum(h_test >= levels.minor)),
        "scores": scores,
    }
    (RESULTS / "surge.json").write_text(json.dumps(summary, indent=2))

    lines = [
        "# Flood alerts on the held-out year",
        "",
        f"A day counts as a flood day when the gauge reaches NWS minor flood stage ({levels.minor * 100:.1f} cm above "
        "MLLW) at any hour. Each scheme predicts every hour of the year; a predicted flood day is one where the "
        "prediction crosses the same line. The anomaly is the mean residual over the window before the day starts "
        "(UTC), so no scheme sees the day it is forecasting. The weather surge uses the wind and pressure that were "
        "actually measured, which stands in for a perfect weather forecast.",
        "",
        "| Scheme | Flood days caught | Missed | False alarms | Detection rate | False-alarm ratio |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, sc in scores.items():
        lines.append(f"| {name} | {sc['hits']} | {sc['misses']} | {sc['false_alarms']} | "
                     f"{sc['probability_of_detection']:.0%} | {sc['false_alarm_ratio']:.0%} |")
    (RESULTS / "flood.md").write_text("\n".join(lines) + "\n")

    print(f"surge model: inverse barometer {ib * 100:.2f} cm/hPa, explains {summary['test_explained']:.0%} "
          f"of held-out residual variance ({summary['test_rms_before_cm']:.1f} -> {summary['test_rms_after_cm']:.1f} cm)")
    for name in ("Tide only", "Tide + weather surge", "Tide + last 24 h anomaly", "Tide + last 24 h anomaly + weather surge"):
        sc = scores[name]
        print(f"  {name:42s} caught {sc['hits']:2d}  missed {sc['misses']:2d}  false alarms {sc['false_alarms']:2d}")
    plot_surge(t_test, r_test, s_test, summary)


def plot_surge(t, resid, surge, summary) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    when = to_datetime64(t).astype("datetime64[m]").astype(object)
    start = int((np.datetime64("2024-09-18T00", "h") - np.datetime64("2024-01-01T00", "h")).astype(int))
    window = slice(start, start + 28 * 24)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(when[window], resid[window] * 100, color="#555", lw=2.2, alpha=0.5, label="Observed minus tide")
    ax.plot(when[window], surge[window] * 100, color="#b0006e", lw=1.4, label="Surge model (wind + pressure)")
    ax.axhline(0, color="#999", lw=0.6)
    ax.set_title(f"Hurricanes Helene and Milton at Key West (held-out year)\nSurge model explains "
                 f"{summary['test_explained']:.0%} of 2024's residual variance; fitted inverse barometer "
                 f"{summary['inverse_barometer_cm_per_hpa']:.2f} cm/hPa, theory −0.99", fontsize=10)
    ax.set_ylabel("cm")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "surge.png", dpi=150)
    plt.close(fig)


def write_bundle(station, info, published, datum, model, t_train, h_train, t_test, h_test, h_noaa,
                 wx_train, wx_test, flood_raw) -> None:
    """Hourly grids as integers: heights in mm, wind in dm/s, direction in degrees, pressure in 0.1 hPa."""
    def mm(x):
        return [None if not np.isfinite(v) else int(round(v * 1000)) for v in x]

    def ints(x, scale):
        return [None if not np.isfinite(v) else int(round(v * scale)) for v in x]

    def weather(wx):
        return {"wind_dms": ints(wx["speed"], 10), "wind_dir": ints(wx["direction"], 1),
                "pressure_dhpa": ints(wx["pressure"], 10)}

    bundle = {
        "station": info,
        "datums": datum,
        "harcon": {k: list(v) for k, v in published.items()},
        "flood": {k: flood_raw.get(k) for k in ("nws_minor", "nws_moderate", "nws_major")},
        "train": {"start": stamp(t_train[0]), "mm": mm(h_train), **weather(wx_train)},
        "test": {"start": stamp(t_test[0]), "mm": mm(h_test), "noaa_mm": mm(h_noaa), **weather(wx_test)},
    }
    out = ROOT / "web" / "data" / f"{station}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle, separators=(",", ":")))
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e3:.0f} kB)")


def plot(t, obs, ours, official, resid, events, metrics) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    when = to_datetime64(t).astype("datetime64[m]").astype(object)
    fig, ax = plt.subplots(figsize=(11, 4))
    jan = slice(0, 7 * 24)
    ax.plot(when[jan], obs[jan] * 100, color="#555", lw=2.4, alpha=0.5, label="Observed")
    ax.plot(when[jan], ours[jan] * 100, color="#1f5fbf", lw=1.4, label="This fit (2021–2023 data)")
    ax.plot(when[jan], official[jan] * 100, color="#c47a00", lw=1, ls="--", label="NOAA prediction")
    tm = metrics["test"]
    ax.set_title(f"Key West, first week of {metrics['test_year']} (held out). RMS vs observed "
                 f"{tm['january_rms_vs_observed_cm']:.1f} cm in January, vs NOAA {tm['january_rms_vs_noaa_cm']:.1f} cm")
    ax.set_ylabel("Height above MLLW (cm)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(loc="upper right", frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(RESULTS / "hindcast.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(when, resid * 100, color="#c47a00", lw=0.7)
    ax.axhline(0, color="#999", lw=0.6)
    named = {"09-26": "Helene", "10-09": "Milton"}
    for e in events[:4]:
        w = to_datetime64(e["time"]).astype("datetime64[m]").astype(object)
        day = str(to_datetime64(e["time"]))[5:10]
        label = f"{named[day]} " if day in named else ""
        ax.annotate(f"{label}{e['peak'] * 100:+.0f} cm", (w, e["peak"] * 100), textcoords="offset points",
                    xytext=(6, 2 if e["peak"] > 0 else -10), fontsize=8, color="#333")
    span = np.nanmax(np.abs(resid)) * 100
    ax.set_ylim(-span * 1.2, span * 1.25)
    ax.set_title(f"Observed minus predicted, {metrics['test_year']}: weather, not astronomy")
    ax.set_ylabel("Residual (cm)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.tight_layout()
    fig.savefig(RESULTS / "residuals.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
