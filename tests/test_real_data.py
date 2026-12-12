"""Checks on the real Kaggle file. Skipped when the CSV is not present.

The slow test fits random forests on 140k rows; skip it with:  pytest -m "not slow"
"""

from pathlib import Path

import pytest

from powerpredict.data import SENSOR_FEATURES, load_fleet
from powerpredict.evaluation import evaluate, leakage_probe, original_models
from powerpredict.tracker import compare_trackers

CSV = Path(__file__).resolve().parents[1] / "merged_users_120k.csv"
pytestmark = pytest.mark.skipif(not CSV.exists(), reason="merged_users_120k.csv not found")


@pytest.fixture(scope="module")
def real():
    return load_fleet(CSV)


def test_file_is_four_vehicles_of_five_years_hourly(real):
    assert len(real) == 175_200
    assert real.groupby("vehicle").size().tolist() == [43_800] * 4
    # charging voltage never changes within a vehicle: it is a vehicle-ID proxy
    assert (real.groupby("vehicle")["Charging_Voltage"].nunique() == 1).all()


def test_tracker_beats_persistence_and_catches_every_drop(real):
    accuracy, detection = compare_trackers(real, intervals_days=(30,))
    mae = accuracy.set_index("method")["mae_gradual_hours"]
    assert mae["usage_model"] < mae["constant_rate"] < mae["persistence"]
    row = detection.iloc[0]
    assert row["missed"] == 0 and row["false_flags"] == 0


@pytest.mark.slow
def test_random_split_leaks_and_honest_splits_expose_it(real):
    probe = leakage_probe(real)
    assert probe["r2"] > 0.99  # no sensors, yet "near perfect"
    rf = original_models()["Random forest"]
    assert evaluate(real, rf, SENSOR_FEATURES, "random")["r2"] > 0.99
    assert evaluate(real, rf, SENSOR_FEATURES, "chronological")["r2"] < 0.5
