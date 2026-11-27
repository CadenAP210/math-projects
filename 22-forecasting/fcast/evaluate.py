"""Score walk-forward forecasts: accuracy, interval coverage with honest error bars, and interval scores."""

from __future__ import annotations

import numpy as np

from . import metrics as MT


def load(path) -> dict[str, dict[str, np.ndarray]]:
    z = np.load(path, allow_pickle=False)
    out: dict[str, dict] = {}
    for k in z.files:
        model, field = k.split("/", 1)
        out.setdefault(model, {})[field] = z[k]
    return out


def score(run: dict, actual: np.ndarray, scale: float, mask: np.ndarray | None = None) -> dict:
    """Metrics for one model's run. `mask` selects a subset of the forecast hours (e.g. one month)."""
    tg = run["target"]
    a = actual[tg]
    m = np.ones(len(tg), bool) if mask is None else mask
    mean = run["mean"]
    ok = m & np.isfinite(mean)
    res = {
        "n": int(ok.sum()),
        "mase": MT.mase(a[ok], mean[ok], scale),
        "rmse": MT.rmse(a[ok], mean[ok]),
        "mape": MT.mape(a[ok], mean[ok]),
        "bias": float(np.mean(mean[ok] - a[ok])),
    }
    for tag, level in (("80", 0.80), ("95", 0.95)):
        lo, hi = run["lo" + tag], run["hi" + tag]
        okk = ok & np.isfinite(lo) & np.isfinite(hi)
        if not okk.any():
            res["cov" + tag] = res["cov" + tag + "_lo"] = res["cov" + tag + "_hi"] = res["is" + tag] = res["width" + tag] = None
            continue
        hit = (a >= lo) & (a <= hi)
        # error bar: hits within one forecast day are strongly dependent, so the unit is the issue day
        T = run["T"][okk]
        days, inv = np.unique(T, return_inverse=True)
        per_day = np.bincount(inv, weights=hit[okk]) / np.bincount(inv)
        p = float(hit[okk].mean())
        se = float(per_day.std(ddof=1) / np.sqrt(len(days))) if len(days) > 1 else float("nan")
        res["cov" + tag] = p
        res["cov" + tag + "_lo"], res["cov" + tag + "_hi"] = p - 1.96 * se, p + 1.96 * se
        res["below" + tag] = float(np.mean(a[okk] < lo[okk]))
        res["above" + tag] = float(np.mean(a[okk] > hi[okk]))
        res["is" + tag] = MT.interval_score(a[okk], lo[okk], hi[okk], level) / scale
        res["width" + tag] = float(np.mean(hi[okk] - lo[okk]))
    return res


def recalibrate(run: dict, actual: np.ndarray, window_days: int = 56, min_days: int = 14) -> dict:
    """Replace a model's ranges with ones built from its own recent mistakes (rolling split conformal).

    For each issue day, take the relative errors actual/mean − 1 of that model's forecasts from the previous
    `window_days` issue days whose target day is already over at the issue time. A forecast issued at T covers
    up to T+39, so the day before yesterday's issue is the latest one complete. The new 80% range runs from
    the 10th to the 90th percentile of those errors around today's forecast, and the 95% range from the 2.5th
    to the 97.5th. Until `min_days` past days exist the model keeps its own ranges.
    """
    T, tg, mean = run["T"], run["target"], run["mean"]
    days, inv = np.unique(T, return_inverse=True)
    rel = actual[tg] / mean - 1
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in run.items()}
    for f in ("lo80", "hi80", "lo95", "hi95"):
        if f not in out or not np.isfinite(out[f]).any():
            out[f] = np.full(len(tg), np.nan)
    rows = [np.nonzero(inv == i)[0] for i in range(len(days))]
    for i, r in enumerate(rows):
        done = [j for j in range(max(0, i - window_days - 2), i) if tg[rows[j]].max() < days[i]]
        if len(done) < min_days:
            continue
        e = rel[np.concatenate([rows[j] for j in done])]
        e = e[np.isfinite(e)]
        q = np.quantile(e, [0.025, 0.10, 0.90, 0.975])
        out["lo95"][r], out["lo80"][r], out["hi80"][r], out["hi95"][r] = (mean[r] * (1 + v) for v in q)
    return out
