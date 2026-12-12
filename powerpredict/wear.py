"""Model how fast SOH falls each hour, instead of the SOH level itself.

SOH is a running total: today's SOH is the starting 100% minus all the wear since
the battery was new. A single hour's sensor reading cannot know that history, but it
can tell how much wear is happening *this hour*.

The model is multiplicative:

    wear per hour = vehicle base rate x exp(b1*driving + b2*home charging + ...)

The base rate is the wear of a parked, not-charging hour and differs from vehicle to
vehicle. The exp(...) part is shared by the whole fleet and is fitted with ordinary
linear regression on log(wear / base rate). Each exp(b) reads directly as
"this condition multiplies wear by X".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from powerpredict.evaluation import leave_one_vehicle_out

WEAR_FEATURES = ["driving", "home_charging", "fast_charging", "battery_temp_per_10c", "soc_per_10pct"]

READABLE = {
    "driving": "Driving (motor running)",
    "home_charging": "Charge event at 240 V (home)",
    "fast_charging": "Charge event at 400 V (fast)",
    "battery_temp_per_10c": "Battery temperature, per +10 °C",
    "soc_per_10pct": "State of charge, per +10 %",
}


def wear_features(df: pd.DataFrame) -> pd.DataFrame:
    """The inputs of the wear model, one row per hour."""
    return pd.DataFrame(
        {
            "driving": df["driving"].astype(float),
            "home_charging": (df["charge_event"] & ~df["fast_charger"]).astype(float),
            "fast_charging": (df["charge_event"] & df["fast_charger"]).astype(float),
            "battery_temp_per_10c": (df["Battery_Temp"] - 30.0) / 10.0,
            "soc_per_10pct": (df["SOC"] - 50.0) / 10.0,
        },
        index=df.index,
    )


def _usable(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["gradual_hour"] & (df["wear"] > 0)]


def idle_base_rates(df: pd.DataFrame) -> pd.Series:
    """Median wear per vehicle over parked, not-charging gradual hours."""
    d = _usable(df)
    idle = d[~d["driving"] & ~d["charge_event"]]
    return idle.groupby("vehicle")["wear"].median()


class WearModel:
    """Fleet-level multipliers on top of a per-vehicle base wear rate."""

    def fit(self, df: pd.DataFrame) -> WearModel:
        d = _usable(df)
        base = idle_base_rates(df)
        target = np.log(d["wear"] / d["vehicle"].map(base))
        self.regression_ = LinearRegression().fit(wear_features(d), target)
        self.vehicle_base_rates_ = base
        self.fleet_base_rate_ = float(base.mean())
        self.fleet_mean_wear_ = float(d["wear"].mean())
        return self

    def relative_wear(self, df: pd.DataFrame) -> np.ndarray:
        """Wear of each hour as a multiple of that vehicle's parked base rate."""
        return np.exp(self.regression_.predict(wear_features(df)))

    def predict_wear(self, df: pd.DataFrame, base_rate: float | None = None) -> np.ndarray:
        """Wear per hour in SOH points; uses the fleet's average base rate if none is given."""
        base = self.fleet_base_rate_ if base_rate is None else base_rate
        return base * self.relative_wear(df)

    def multipliers(self) -> pd.Series:
        coef = pd.Series(self.regression_.coef_, index=WEAR_FEATURES)
        return np.exp(coef).rename(index=READABLE).rename("multiplier")


def _windows(d: pd.DataFrame, window_hours: int) -> pd.Series:
    return d["hour"] // window_hours


def _mape(true: pd.Series, pred: pd.Series) -> float:
    return float((np.abs(true - pred) / true).mean() * 100)


def evaluate_wear_model(
    df: pd.DataFrame, window_hours: int = 720, calibration_hours: int = 2160
) -> pd.DataFrame:
    """Leave-one-vehicle-out test of the wear model against a constant-rate baseline.

    For every held-out vehicle, the model is fitted on the other vehicles only. The
    target is the gradual wear in each 30-day window (sudden drops removed, they are
    a separate event type). Two settings:

      cold start   a brand-new vehicle with no SOH history: the usage model uses the
                   fleet's base rate; the baseline uses the fleet's mean hourly wear.
      calibrated   one number per vehicle is fitted from its first 90 days (the ratio of
                   real to predicted wear), then both are scored on the remaining windows.

    The hourly R² shows how much of the hour-to-hour variation in wear the calibrated
    usage model explains; a constant rate explains none of it by definition.
    """
    rows = []
    for vehicle, train, test in leave_one_vehicle_out(df):
        model = WearModel().fit(df.loc[train])
        d = _usable(df.loc[test]).copy()
        d["usage"] = model.predict_wear(d)
        d["constant"] = model.fleet_mean_wear_
        w = d.groupby(_windows(d, window_hours))[["wear", "usage", "constant"]].sum()

        first = d["hour"] < calibration_hours
        k_usage = d.loc[first, "wear"].sum() / d.loc[first, "usage"].sum()
        k_const = d.loc[first, "wear"].sum() / d.loc[first, "constant"].sum()
        later = w.index >= calibration_hours // window_hours
        wl = w[later]
        rows.append(
            {
                "vehicle": vehicle,
                "true_wear_per_30d": round(float(w["wear"].mean()), 3),
                "cold_constant_mape": _mape(w["wear"], w["constant"]),
                "cold_usage_mape": _mape(w["wear"], w["usage"]),
                "calibrated_constant_mape": _mape(wl["wear"], wl["constant"] * k_const),
                "calibrated_usage_mape": _mape(wl["wear"], wl["usage"] * k_usage),
                "hourly_r2_calibrated_usage": float(
                    r2_score(d.loc[~first, "wear"], d.loc[~first, "usage"] * k_usage)
                ),
            }
        )
    return pd.DataFrame(rows).set_index("vehicle")
