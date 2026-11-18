import json
from pathlib import Path

import pytest

from web import bridge

BUNDLE = Path(__file__).parent.parent / "web" / "data" / "8724580.json"
pytestmark = pytest.mark.skipif(not BUNDLE.exists(), reason="run scripts/analyze.py to build the bundle")


def call(name, **kwargs):
    return json.loads(bridge.dispatch(name, json.dumps(kwargs)))


@pytest.fixture(scope="module")
def loaded():
    return call("load", bundle=json.loads(BUNDLE.read_text()))


def test_load_fits_the_full_record_and_matches_noaa_on_m2(loaded):
    assert loaded["n_constituents"] == 37 and loaded["dropped"] == []
    m2 = next(r for r in loaded["rows"] if r["name"] == "M2")
    assert abs(m2["amplitude"] - m2["noaa_amplitude"]) < 0.003
    assert loaded["test"]["rms_vs_observed"] < loaded["test"]["rms_noaa_vs_observed"]


def test_a_month_of_data_drops_what_it_cannot_resolve(loaded):
    month = call("fit", days=30)
    dropped = {d["name"]: d for d in month["dropped"]}
    assert dropped["K2"]["clash"] == "S2" and dropped["K2"]["days_needed"] == pytest.approx(182.6, abs=0.2)
    assert "SA" in dropped
    assert month["test"]["rms_vs_observed"] > loaded["test"]["rms_vs_observed"]
    call("fit", days=loaded["train_days"])


def test_curve_returns_extrema_and_components_that_sum_to_the_height(loaded):
    start = 473352.0  # 2024-01-01 00:00 UTC
    out = call("curve", start=start, hours=48, components=40)
    assert [e["type"] for e in out["extrema"]][:3] == ["H", "L", "H"]
    total = out["z0"] + sum(c["values"][10] for c in out["components"])
    assert total == pytest.approx(out["height"][10], abs=1e-3)


def test_hindcast_flags_hurricane_helene(loaded):
    out = call("hindcast", stride=1)
    assert len(out["observed"]) == 8784
    top = out["surges"][0]
    hours_into_2024 = top["time"] - 473352.0
    assert top["peak"] > 0.25 and 6450 < hours_into_2024 < 6500  # 2024-09-26 20:00 UTC is hour 6476


def test_surge_info_reports_the_physics_and_the_alert_scorecard(loaded):
    info = call("surge_info")
    assert -1.2 < info["inverse_barometer_cm_per_hpa"] < -0.7
    assert info["flood_levels"]["minor"] == pytest.approx(0.886, abs=1e-3)
    best = info["scores"]["anomaly_weather"]
    assert best["hits"] > info["scores"]["tide"]["hits"]
    assert len(info["surge"]) == 8784


def test_a_sustained_easterly_and_low_pressure_raise_the_outlook(loaded):
    # The Keys run east-west. A wind blowing toward the west drives Ekman transport to its
    # right (north), onto the island chain, so Key West's setup builds under easterlies.
    start = 482136.0  # 2025-01-01 00:00 UTC
    calm = call("outlook", start=start, hours=72, speed=0, direction=0, pressure=1013.25, anomaly=0)
    storm = call("outlook", start=start, hours=72, speed=12, direction=90, pressure=995, anomaly=0.1)
    assert len(calm["highs"]) >= 5
    assert all(s["height"] > c["height"] for s, c in zip(storm["highs"], calm["highs"]))
    assert storm["highs"][-1]["surge"] > storm["highs"][0]["surge"]  # the sea keeps rising while it blows
    assert {h["level"] for h in storm["highs"]} - {"none", "near"}


def test_nowcast_measures_the_recent_anomaly(loaded):
    start = 473352.0 + 24 * 200
    t = [start + i for i in range(24)]
    tide = call("curve", start=start, hours=23, components=1)
    step = tide["step"]
    heights = [tide["height"][round(i / step)] + 0.12 for i in range(24)]
    out = call("nowcast", hours=t, heights=heights, wind=None)
    assert out["anomaly"] == pytest.approx(0.12, abs=0.01)
