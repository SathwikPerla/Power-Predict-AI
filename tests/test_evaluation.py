import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from powerpredict.evaluation import (
    chronological_split,
    evaluate,
    leave_one_vehicle_out,
    random_split,
    regression_metrics,
)


def test_metrics_on_known_values():
    perfect = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert perfect == {"mae": 0.0, "rmse": 0.0, "r2": 1.0}
    off_by_one = regression_metrics([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
    assert off_by_one["mae"] == pytest.approx(1.0)
    assert off_by_one["rmse"] == pytest.approx(1.0)


def test_leave_one_vehicle_out_never_shares_a_vehicle(fleet):
    folds = list(leave_one_vehicle_out(fleet))
    assert [v for v, _, _ in folds] == sorted(fleet["vehicle"].unique())
    for vehicle, train, test in folds:
        assert set(fleet.loc[test, "vehicle"]) == {vehicle}
        assert vehicle not in set(fleet.loc[train, "vehicle"])
        assert len(train) + len(test) == len(fleet)


def test_chronological_split_tests_only_on_later_hours(fleet):
    train, test = chronological_split(fleet, test_fraction=0.2)
    assert len(np.intersect1d(train, test)) == 0
    for vehicle in fleet["vehicle"].unique():
        tr = fleet.loc[train].query("vehicle == @vehicle")["hour"]
        te = fleet.loc[test].query("vehicle == @vehicle")["hour"]
        assert tr.max() < te.min()
        assert len(te) / (len(tr) + len(te)) == pytest.approx(0.2, abs=0.01)


def test_random_split_is_reproducible(fleet):
    a_train, a_test = random_split(fleet)
    b_train, b_test = random_split(fleet)
    assert (a_train == b_train).all() and (a_test == b_test).all()
    assert len(a_test) == pytest.approx(0.2 * len(fleet), abs=1)


class _RecordingModel(BaseEstimator, RegressorMixin):
    """Predicts the training mean and remembers which vehicles it was trained on."""

    seen: list = []

    def fit(self, X, y):
        _RecordingModel.seen.append(set(X["vehicle"]))
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def test_leave_one_vehicle_out_predicts_every_row_without_its_vehicle(fleet):
    _RecordingModel.seen = []
    result = evaluate(fleet, _RecordingModel, ["vehicle", "SOC"], "leave_one_vehicle")
    n = fleet["vehicle"].nunique()
    assert len(_RecordingModel.seen) == n
    for vehicle, seen in zip(sorted(fleet["vehicle"].unique()), _RecordingModel.seen):
        assert vehicle not in seen and len(seen) == n - 1
    assert np.isfinite(result["mae"])


def test_unknown_scheme_raises(fleet):
    with pytest.raises(ValueError):
        evaluate(fleet, _RecordingModel, ["SOC"], "shuffle-everything")
