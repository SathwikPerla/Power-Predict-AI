"""Track a vehicle's SOH between real measurements, and flag sudden capacity losses.

In practice SOH is not read every hour. A proper capacity measurement (a full
charge/discharge test or a service-centre reading) happens now and then, while the
sensors log every hour. The tracker therefore:

  1. starts from the last measured SOH (the "anchor"),
  2. subtracts the wear it expects for every hour since then,
  3. at the next measurement, compares what was expected with what happened:
       - much more loss than expected  -> flag a sudden capacity loss
       - otherwise                     -> use the interval to calibrate this vehicle's
                                          wear rate (one number, refined over time)
  4. restarts from the new measured value.

A battery replacement is treated as a known service event: tracking restarts at 100%.
Every estimate at hour i uses only data up to hour i.

Three trackers share this loop and differ only in how much wear they expect per hour:
  persistence     none: SOH is assumed unchanged since the last measurement
  constant_rate   the same amount every hour
  usage_model     the WearModel's prediction from that hour's sensors
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from powerpredict.data import TARGET
from powerpredict.evaluation import leave_one_vehicle_out
from powerpredict.wear import WearModel

METHODS = ("persistence", "constant_rate", "usage_model")


def track_soh(
    vehicle_df: pd.DataFrame,
    expected_units: np.ndarray,
    prior_scale: float,
    measure_every_hours: int,
    drop_margin: float = 0.5,
) -> pd.DataFrame:
    """Run the tracker over one vehicle's rows (sorted by hour).

    expected_units  wear expected in each hour, in arbitrary units
    prior_scale     SOH points per unit before this vehicle has been calibrated
    drop_margin     an interval is flagged when the measured loss exceeds the expected
                    loss by more than max(drop_margin, 50% of expected) SOH points

    The columns drop_since_anchor and interval_had_drop come from the true SOH and
    are for scoring only; the estimate never reads them.
    """
    soh = vehicle_df[TARGET].to_numpy(float)
    hour = vehicle_df["hour"].to_numpy()
    replaced = vehicle_df["battery_replaced"].to_numpy()
    sudden = vehicle_df["sudden_drop"].to_numpy()
    units_per_hour = np.asarray(expected_units, float)
    n = len(soh)

    estimate = np.empty(n)
    scale_used = np.empty(n)
    measured = np.zeros(n, bool)
    flagged = np.zeros(n, bool)
    had_drop = np.zeros(n, bool)
    dirty = np.zeros(n, bool)

    anchor, units, scale = soh[0], 0.0, prior_scale
    accepted_loss, accepted_units = 0.0, 0.0
    drop_open = False
    measured[0] = True

    for i in range(1, n):
        if replaced[i]:
            anchor, units, drop_open = 100.0, 0.0, False
        else:
            units += units_per_hour[i]
            drop_open = drop_open or bool(sudden[i])
            if hour[i] % measure_every_hours == 0:
                loss = anchor - soh[i]
                expected = scale * units
                had_drop[i] = drop_open
                if loss - expected > max(drop_margin, 0.5 * expected):
                    flagged[i] = True
                elif units > 0:
                    accepted_loss += loss
                    accepted_units += units
                    if accepted_loss > 0:
                        scale = accepted_loss / accepted_units
                anchor, units, drop_open = soh[i], 0.0, False
                measured[i] = True
        estimate[i] = anchor - scale * units
        scale_used[i] = scale
        dirty[i] = drop_open
    estimate[0], scale_used[0] = soh[0], prior_scale

    return pd.DataFrame(
        {
            "hour": hour,
            "soh": soh,
            "estimate": estimate,
            "abs_error": np.abs(estimate - soh),
            "measured": measured,
            "flagged_drop": flagged,
            "interval_had_drop": had_drop,
            "drop_since_anchor": dirty,
            "scale": scale_used,
        },
        index=vehicle_df.index,
    )


def run_tracker(
    vehicle_df: pd.DataFrame, model: WearModel, method: str, measure_every_hours: int
) -> pd.DataFrame:
    """Track one vehicle with a WearModel fitted on other vehicles."""
    n = len(vehicle_df)
    if method == "persistence":
        units, prior = np.zeros(n), 0.0
    elif method == "constant_rate":
        units, prior = np.ones(n), model.fleet_mean_wear_
    elif method == "usage_model":
        units, prior = model.relative_wear(vehicle_df), model.fleet_base_rate_
    else:
        raise ValueError(f"unknown method: {method}")
    return track_soh(vehicle_df, units, prior, measure_every_hours)


def compare_trackers(df: pd.DataFrame, intervals_days=(30, 90, 180)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave-one-vehicle-out comparison of the three trackers.

    Returns (accuracy, detection):
      accuracy   per interval and method: MAE over all hours, MAE over hours with no
                 sudden drop since the last measurement ("gradual"), and the share of
                 hours that sit after an undetected drop
      detection  per interval, usage_model only: how many measurement intervals that
                 contained a sudden drop were flagged, and how many flags were false
    """
    folds = [(v, df.loc[test], WearModel().fit(df.loc[train])) for v, train, test in leave_one_vehicle_out(df)]
    acc_rows, det_rows = [], []
    for days in intervals_days:
        every = days * 24
        for method in METHODS:
            out = pd.concat([run_tracker(vdf, model, method, every) for _, vdf, model in folds])
            gradual = ~out["drop_since_anchor"]
            acc_rows.append(
                {
                    "measure_every_days": days,
                    "method": method,
                    "mae_all_hours": float(out["abs_error"].mean()),
                    "mae_gradual_hours": float(out.loc[gradual, "abs_error"].mean()),
                    "share_hours_after_drop": float((~gradual).mean()),
                }
            )
            if method == "usage_model":
                m = out[out["measured"]]
                true_pos = int((m["flagged_drop"] & m["interval_had_drop"]).sum())
                det_rows.append(
                    {
                        "measure_every_days": days,
                        "intervals_with_drop": int(m["interval_had_drop"].sum()),
                        "flagged": int(m["flagged_drop"].sum()),
                        "correct_flags": true_pos,
                        "false_flags": int((m["flagged_drop"] & ~m["interval_had_drop"]).sum()),
                        "missed": int((~m["flagged_drop"] & m["interval_had_drop"]).sum()),
                    }
                )
    return pd.DataFrame(acc_rows), pd.DataFrame(det_rows)
