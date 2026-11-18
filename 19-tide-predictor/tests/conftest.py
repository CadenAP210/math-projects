import json
from pathlib import Path

import numpy as np
import pytest

from tides.timeutil import parse_noaa_times

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name):
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture(scope="session")
def noaa_constants():
    """Key West's published harmonic constants: {name: (amplitude m, phase_GMT deg, speed deg/h)}."""
    return {
        c["name"]: (c["amplitude"], c["phase_GMT"], c["speed"])
        for c in _load("key_west_harcon.json")["HarmonicConstituents"]
    }


@pytest.fixture(scope="session")
def msl_above_mllw():
    datums = {d["name"]: d["value"] for d in _load("key_west_datums.json")["datums"]}
    return datums["MSL"] - datums["MLLW"]


@pytest.fixture(scope="session")
def noaa_hourly():
    rows = _load("key_west_predictions_2024-01.json")["predictions"]
    return parse_noaa_times([r["t"] for r in rows]), np.array([float(r["v"]) for r in rows])


@pytest.fixture(scope="session")
def noaa_hilo():
    rows = _load("key_west_hilo_2024-01.json")["predictions"]
    return (
        parse_noaa_times([r["t"] for r in rows]),
        np.array([float(r["v"]) for r in rows]),
        [r["type"] for r in rows],
    )
