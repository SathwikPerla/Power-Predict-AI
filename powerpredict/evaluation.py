"""Train/test splits, metrics, and the benchmark of the original seven models.

Three ways to split the same rows:
  random            what the original notebook did: shuffle all rows, 80/20
  chronological     train on the first 80% of every vehicle's timeline, test on the last 20%
  leave_one_vehicle train on all vehicles but one, test on the one left out (repeated per vehicle)

With hourly data, a random split puts the hour before and the hour after almost
every test row in the training set. Any model that can look up its nearest
neighbour in time then scores close to perfect without learning anything.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from powerpredict.data import TARGET

Split = tuple[np.ndarray, np.ndarray]


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE and RMSE are in SOH percentage points; R² is unitless."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def random_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> Split:
    """The original notebook's split: rows shuffled with no regard to time or vehicle."""
    train, test = train_test_split(df.index.to_numpy(), test_size=test_size, random_state=seed)
    return train, test


def chronological_split(df: pd.DataFrame, test_fraction: float = 0.2) -> Split:
    """Per vehicle, the earliest (1 - test_fraction) of hours train and the rest test."""
    cutoff = df.groupby("vehicle")["hour"].transform("max") * (1 - test_fraction)
    is_test = df["hour"] > cutoff
    return df.index[~is_test].to_numpy(), df.index[is_test].to_numpy()


def leave_one_vehicle_out(df: pd.DataFrame) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (held-out vehicle, train rows, test rows) once per vehicle."""
    for vehicle in sorted(df["vehicle"].unique()):
        is_test = df["vehicle"] == vehicle
        yield int(vehicle), df.index[~is_test].to_numpy(), df.index[is_test].to_numpy()


def original_models() -> dict[str, Callable[[], RegressorMixin]]:
    """The seven model families from the original notebook, with its settings.

    Every model scales its inputs first, as the notebook did. Scaling sits inside the
    pipeline, so it is fitted on training rows only.
    """

    def scaled(model) -> Callable[[], Pipeline]:
        return lambda: make_pipeline(StandardScaler(), model)

    return {
        "Linear regression": scaled(LinearRegression()),
        "Ridge (alpha=0.1)": scaled(Ridge(alpha=0.1)),
        "Lasso (alpha=0.1)": scaled(Lasso(alpha=0.1)),
        "Polynomial (degree 3)": lambda: make_pipeline(
            StandardScaler(), PolynomialFeatures(degree=3), LinearRegression()
        ),
        "KNN (k=5)": scaled(KNeighborsRegressor(n_neighbors=5)),
        "Decision tree (tuned)": scaled(
            DecisionTreeRegressor(
                max_depth=30, min_samples_leaf=2, min_samples_split=10, random_state=42
            )
        ),
        "Random forest": scaled(RandomForestRegressor(random_state=42, n_jobs=-1)),
    }


def evaluate(
    df: pd.DataFrame,
    make_model: Callable[[], RegressorMixin],
    features: list[str],
    scheme: str,
    target: str = TARGET,
) -> dict[str, float]:
    """Fit and score one model under one split scheme.

    For leave_one_vehicle the out-of-fold predictions of all vehicles are pooled and
    scored together, so every row is predicted by a model that never saw its vehicle.
    """
    X, y = df[features], df[target]
    if scheme == "leave_one_vehicle":
        pred = pd.Series(np.nan, index=df.index)
        for _, train, test in leave_one_vehicle_out(df):
            model = make_model().fit(X.loc[train], y.loc[train])
            pred.loc[test] = model.predict(X.loc[test])
        return regression_metrics(y, pred)
    if scheme == "random":
        train, test = random_split(df)
    elif scheme == "chronological":
        train, test = chronological_split(df)
    else:
        raise ValueError(f"unknown scheme: {scheme}")
    model = make_model().fit(X.loc[train], y.loc[train])
    return regression_metrics(y.loc[test], model.predict(X.loc[test]))


def benchmark(
    df: pd.DataFrame,
    models: dict[str, Callable[[], RegressorMixin]],
    features: list[str],
    schemes: tuple[str, ...] = ("random", "chronological", "leave_one_vehicle"),
) -> pd.DataFrame:
    """One row per (model, scheme) with MAE, RMSE and R²."""
    rows = []
    for name, make_model in models.items():
        for scheme in schemes:
            rows.append({"model": name, "scheme": scheme, **evaluate(df, make_model, features, scheme)})
    return pd.DataFrame(rows)


def leakage_probe(df: pd.DataFrame) -> dict[str, float]:
    """Random forest that sees only the hour number and the vehicle number, no sensors.

    If this scores near-perfectly under the random split, the split itself is giving
    the answer away: the model is just finding the neighbouring hours.
    """
    make_model = lambda: RandomForestRegressor(random_state=42, n_jobs=-1)  # noqa: E731
    return evaluate(df, make_model, ["hour", "vehicle"], "random")
