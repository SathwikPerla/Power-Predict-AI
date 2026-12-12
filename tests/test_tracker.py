import numpy as np
import pytest

from conftest import DROP, REPLACEMENT, VEHICLES
from powerpredict.tracker import run_tracker, track_soh
from powerpredict.wear import WearModel

WEEK = 24 * 7


@pytest.fixture(scope="module")
def model(fleet):
    return WearModel().fit(fleet)


def _vehicle(fleet, v):
    return fleet[fleet["vehicle"] == v]


def test_usage_tracker_is_exact_on_clean_data_with_the_true_base(fleet, model):
    v = _vehicle(fleet, 0)
    out = track_soh(v, model.relative_wear(v), VEHICLES[0][1], WEEK)
    assert out["abs_error"].max() < 1e-6
    assert not out["flagged_drop"].any()


def test_calibration_fixes_a_wrong_prior_after_one_measurement(fleet, model):
    v = _vehicle(fleet, 0)
    out = track_soh(v, model.relative_wear(v), VEHICLES[0][1] * 2, WEEK)
    assert out["scale"].iloc[-1] == pytest.approx(VEHICLES[0][1], rel=1e-3)
    later = out[out["hour"] > WEEK]
    assert later["abs_error"].max() < 1e-4


def test_replacement_restarts_tracking_at_100(fleet, model):
    v = _vehicle(fleet, REPLACEMENT["vehicle"])
    out = run_tracker(v, model, "usage_model", WEEK)
    at = out[out["hour"] == REPLACEMENT["hour"]]
    assert at["estimate"].iloc[0] == 100.0


def test_sudden_drop_is_flagged_at_the_next_measurement_only(fleet, model):
    v = _vehicle(fleet, DROP["vehicle"])
    out = run_tracker(v, model, "usage_model", WEEK)
    flagged = out[out["flagged_drop"]]["hour"].tolist()
    next_measurement = (DROP["hour"] // WEEK + 1) * WEEK
    assert flagged == [next_measurement]
    assert out.loc[out["hour"] == next_measurement, "interval_had_drop"].iloc[0]
    # hours between the drop and the next measurement carry the drop as error
    between = out[(out["hour"] >= DROP["hour"]) & (out["hour"] < next_measurement)]
    assert between["drop_since_anchor"].all()
    assert between["abs_error"].min() > DROP["size"] * 0.9


def test_estimates_never_use_future_measurements(fleet, model):
    v = _vehicle(fleet, 0).copy()
    cut = 1000
    before = run_tracker(v, model, "usage_model", WEEK)
    v.loc[v["hour"] > cut, "SOH"] -= 10.0  # change the future only
    after = run_tracker(v, model, "usage_model", WEEK)
    np.testing.assert_array_equal(
        before.loc[before["hour"] <= cut, "estimate"], after.loc[after["hour"] <= cut, "estimate"]
    )


def test_persistence_holds_the_last_measured_value(fleet, model):
    v = _vehicle(fleet, 0)
    out = run_tracker(v, model, "persistence", WEEK)
    row = out[out["hour"] == WEEK + 10]
    measured = out.loc[out["hour"] == WEEK, "soh"].iloc[0]
    assert row["estimate"].iloc[0] == measured


def test_unknown_method_raises(fleet, model):
    with pytest.raises(ValueError):
        run_tracker(_vehicle(fleet, 0), model, "crystal-ball", WEEK)
