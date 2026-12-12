import pytest

from conftest import COUNTER_GLITCH, DROP, HOURS, REPLACEMENT, VEHICLES, is_charging
from powerpredict.data import prepare_fleet


def test_vehicles_found_from_time_going_backwards(fleet):
    assert sorted(fleet["vehicle"].unique()) == list(VEHICLES)
    for _, g in fleet.groupby("vehicle"):
        assert g["hour"].tolist() == list(range(HOURS))


def test_replacement_detected_and_starts_new_battery_life(fleet):
    replaced = fleet[fleet["battery_replaced"]]
    assert list(zip(replaced["vehicle"], replaced["hour"])) == [(REPLACEMENT["vehicle"], REPLACEMENT["hour"])]
    v = fleet[fleet["vehicle"] == REPLACEMENT["vehicle"]]
    assert (v.loc[v["hour"] < REPLACEMENT["hour"], "battery_life"] == 0).all()
    assert (v.loc[v["hour"] >= REPLACEMENT["hour"], "battery_life"] == 1).all()


def test_sudden_drop_detected_and_excluded_from_gradual_hours(fleet):
    drops = fleet[fleet["sudden_drop"]]
    assert list(zip(drops["vehicle"], drops["hour"])) == [(DROP["vehicle"], DROP["hour"])]
    assert not drops["gradual_hour"].any()
    assert not fleet.loc[fleet["battery_replaced"], "gradual_hour"].any()
    assert not fleet.loc[fleet["hour"] == 0, "gradual_hour"].any()


def test_charge_events_survive_a_cycle_counter_reset(fleet):
    v = fleet[fleet["vehicle"] == COUNTER_GLITCH["vehicle"]]
    resets = v[v["counter_reset"]]
    assert resets["hour"].tolist() == [COUNTER_GLITCH["hour"]]
    assert not resets["battery_replaced"].any()  # counter reset is not a new battery
    expected = is_charging(v["hour"].to_numpy())
    expected[0] = False  # the first row has no previous hour to compare with
    assert (v["charge_event"].to_numpy() == expected).all()


def test_input_is_not_modified_and_missing_columns_raise(raw):
    before = raw.copy()
    prepare_fleet(raw)
    assert raw.equals(before)
    with pytest.raises(ValueError, match="missing columns"):
        prepare_fleet(raw.drop(columns=["SOH"]))
