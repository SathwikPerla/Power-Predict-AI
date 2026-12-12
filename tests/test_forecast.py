import pytest

from powerpredict.forecast import HOURS_PER_YEAR, scenario_wear, years_to_threshold
from powerpredict.wear import WearModel


def test_years_to_threshold_math():
    # losing 2 points a year from 90% reaches 80% in 5 years
    assert years_to_threshold(90.0, 2.0 / HOURS_PER_YEAR) == pytest.approx(5.0)
    assert years_to_threshold(79.0, 0.001) == 0.0
    with pytest.raises(ValueError):
        years_to_threshold(90.0, 0.0)


def test_fast_charging_scenario_wears_more_than_home(fleet):
    model = WearModel().fit(fleet)
    rows = fleet[fleet["vehicle"] == 0].tail(24 * 30)
    home = scenario_wear(model, rows, 0.00025, "home")
    fast = scenario_wear(model, rows, 0.00025, "fast")
    assert fast > home > 0
    with pytest.raises(ValueError):
        scenario_wear(model, rows, 0.00025, "solar")
