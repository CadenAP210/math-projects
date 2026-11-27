"""Walk-forward test: every model forecasts every day of the test year, as it would have on the day.

Each morning at 09:00 local time (data up to 08:59), each model forecasts all 24 hours of the next day, so the
horizon runs from 16 to 39 hours. Models re-estimate on their own schedule using only past data. One process
per model; each model's results are saved as it finishes (results/walkforward/, a finished model is not rerun)
and then gathered into results/walkforward.npz.

    python3 scripts/walkforward.py            # the full year
    python3 scripts/walkforward.py --every 7  # every 7th day, for a quick look
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fcast import arima as M  # noqa: E402
from fcast import data  # noqa: E402
from fcast import models as MD  # noqa: E402

TEST_START = dt.date(2025, 11, 25)  # issue days; the targets run 26 Nov 2025 to 25 Nov 2026
TEST_END = dt.date(2026, 11, 24)
KEYS = ["snaive24", "snaive168", "hw_add24", "hw_add168", "hw_mul168", "hw_add168_da", "hw_mul168_da", "sarima", "dhr",
        "gbm", "fpl"]


def build(key: str, s, gbm_days: int | None = None):
    if key == "snaive24":
        return MD.SeasonalNaive(24)
    if key == "snaive168":
        return MD.SeasonalNaive(168)
    if key == "hw_add24":
        return MD.HoltWinters(24, "add", 4)
    if key == "hw_add168":
        return MD.HoltWinters(168, "add", 8)
    if key == "hw_mul168":
        return MD.HoltWinters(168, "mul", 8)
    if key == "hw_add168_da":
        return MD.HoltWinters(168, "add", 8, day_ahead=True)
    if key == "hw_mul168_da":
        return MD.HoltWinters(168, "mul", 8, day_ahead=True)
    if key == "sarima":
        return MD.SARIMA(M.Order(2, 0, 1, 0, 1, 1, 24))
    if key == "dhr":
        return MD.HarmonicRegression()
    if key == "gbm":
        first = s.date[0] + 14

        def past(T):
            lo = first if gbm_days is None else max(first, s.date[T] - gbm_days)
            return MD.issue_points(s, lo, s.date[T] - 2)  # targets of issue day D − 2 end before D's 09:00

        return MD.Boosted(past)
    if key == "fpl":
        return MD.UtilityForecast()
    raise KeyError(key)


def run(job):
    key, every, gbm_days = job
    s = data.load()
    model = build(key, s, gbm_days)
    pts = MD.issue_points(s, TEST_START.toordinal(), TEST_END.toordinal())[::every]
    t0 = time.perf_counter()
    rows = {k: [] for k in ("T", "target", "mean", "lo80", "hi80", "lo95", "hi95")}
    for T, tg in pts:
        f = model.forecast(s, T, tg)
        rows["T"].append(np.full(len(tg), T))
        rows["target"].append(tg)
        rows["mean"].append(f["mean"])
        for a, tag in ((0.80, "80"), (0.95, "95")):
            rows["lo" + tag].append(f["lo"][a])
            rows["hi" + tag].append(f["hi"][a])
    out = {k: np.concatenate(v) for k, v in rows.items()}
    return key, gbm_days, out, time.perf_counter() - t0, model.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--models", default=",".join(KEYS))
    ap.add_argument("--gbm-history", default="", help="comma-separated training lengths in days, for the learning curve")
    ap.add_argument("--out", default=str(ROOT / "results" / "walkforward.npz"))
    a = ap.parse_args()
    jobs = [(k, a.every, None) for k in a.models.split(",") if k]
    jobs += [("gbm", a.every, int(d)) for d in a.gbm_history.split(",") if d]
    parts = Path(a.out).with_suffix("")
    parts.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (parts / f"{tag_of(j)}_every{j[1]}.npz").exists()]
    with ProcessPoolExecutor(max_workers=max(1, min(len(todo), 8))) as ex:
        futures = [ex.submit(run, j) for j in todo]
        for fut in as_completed(futures):
            key, days, out, secs, name = fut.result()
            tag = key if days is None else f"gbm_last{days}"
            print(f"{tag:14s} {secs:7.1f} s  {name}", flush=True)
            np.savez_compressed(parts / f"{tag}_every{a.every}.npz", **out, name=np.array(name), seconds=np.array(secs))
    store = {}
    for j in jobs:
        z = np.load(parts / f"{tag_of(j)}_every{j[1]}.npz")
        for k in z.files:
            store[f"{tag_of(j)}/{k}"] = z[k]
    np.savez_compressed(a.out, **store)
    print("wrote", a.out)


def tag_of(job):
    key, _, days = job
    return key if days is None else f"gbm_last{days}"


if __name__ == "__main__":
    main()
