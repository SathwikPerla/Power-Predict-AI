import pytest

from conftest import DRIVE_MULT, FAST_MULT, HOME_MULT, VEHICLES
from powerpredict.wear import WearModel, idle_base_rates


def test_recovers_the_true_multipliers(fleet):
    m = WearModel().fit(fleet).multipliers()
    assert m["Driving (motor running)"] == pytest.approx(DRIVE_MULT, rel=1e-3)
    assert m["Charge event at 240 V (home)"] == pytest.approx(HOME_MULT, rel=1e-3)
    assert m["Charge event at 400 V (fast)"] == pytest.approx(FAST_MULT, rel=1e-3)
    # temperature and state of charge do nothing in the synthetic fleet
    assert m["Battery temperature, per +10 °C"] == pytest.approx(1.0, abs=1e-3)
    assert m["State of charge, per +10 %"] == pytest.approx(1.0, abs=1e-3)


def test_idle_base_rates_match_each_vehicle(fleet):
    base = idle_base_rates(fleet)
    for vehicle, (_, true_base) in VEHICLES.items():
        assert base[vehicle] == pytest.approx(true_base, rel=1e-6)


def test_fit_only_learns_from_the_rows_it_is_given(fleet):
    model = WearModel().fit(fleet[fleet["vehicle"].isin([0, 1])])
    assert sorted(model.vehicle_base_rates_.index) == [0, 1]


def test_predicted_wear_matches_truth_with_the_right_base(fleet):
    model = WearModel().fit(fleet)
    v = fleet[(fleet["vehicle"] == 0) & fleet["gradual_hour"]]
    predicted = model.predict_wear(v, base_rate=VEHICLES[0][1])
    assert predicted == pytest.approx(v["wear"].to_numpy(), rel=1e-3)
