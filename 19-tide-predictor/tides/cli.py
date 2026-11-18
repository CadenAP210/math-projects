"""Print high and low tides for a date.

    python -m tides.cli 2025-12-25
    python -m tides.cli 2025-12-25 --days 3 --constants results/key_west_constants.json

Times are found as roots of dh/dt and printed in UTC and in the station's standard time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tides.extrema import find_extrema
from tides.harmonic import TideModel
from tides.timeutil import parse_noaa_times, to_datetime64

DEFAULT = Path(__file__).resolve().parent.parent / "results" / "key_west_constants.json"


def load_model(path: Path) -> tuple[TideModel, dict]:
    saved = json.loads(path.read_text())
    model = TideModel.from_constants(
        z0=saved["z0"], constants={c["name"]: (c["amplitude"], c["phase"]) for c in saved["constituents"]}
    )
    return model, saved["station"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("date", help="first day, YYYY-MM-DD (station standard time)")
    parser.add_argument("--days", type=int, default=1)
    parser.add_argument("--constants", type=Path, default=DEFAULT)
    args = parser.parse_args(argv)

    model, station = load_model(args.constants)
    offset = float(station.get("utc_offset") or 0)
    start = parse_noaa_times([f"{args.date} 00:00"])[0] - offset
    events = find_extrema(model, start, start + 24.0 * args.days)

    print(f"{station['name']}, {station.get('state', '')}  (station {station['id']}, heights above MLLW)")
    print(f"{'':6}{'UTC':<18}{f'UTC{offset:+g} standard':<22}height")
    for t, h, kind in events:
        utc = str(to_datetime64(t))[:16].replace("T", " ")
        local = str(to_datetime64(t + offset))[:16].replace("T", " ")
        print(f"{'High' if kind == 'H' else 'Low':<6}{utc:<18}{local:<22}{h * 100:6.1f} cm")


if __name__ == "__main__":
    main()
