"""What-if projections: how long until a battery reaches 80% SOH under a usage pattern.

80% is a common end-of-life threshold for EV batteries. These projections cover gradual
wear only. Sudden capacity losses (1-5 points at random times in this data) come on
top, so the real time to 80% will usually be shorter.
"""

from __future__ import annotations

import pandas as pd

from powerpredict.wear import WearModel

HOURS_PER_YEAR = 24 * 365


def years_to_threshold(current_soh: float, hourly_wear: float, threshold: float = 80.0) -> float:
    """Years of gradual wear left before SOH falls to the threshold."""
    if hourly_wear <= 0:
        raise ValueError("hourly_wear must be positive")
    return max(current_soh - threshold, 0.0) / hourly_wear / HOURS_PER_YEAR


def scenario_wear(
    model: WearModel, recent_rows: pd.DataFrame, base_rate: float, charger: str | None = None
) -> float:
    """Average hourly wear if the recent usage pattern continues.

    charger=None keeps the vehicle's real charger; "home" or "fast" replays the same
    hours as if every charge had used that charger.
    """
    rows = recent_rows.copy()
    if charger == "fast":
        rows["fast_charger"] = True
    elif charger == "home":
        rows["fast_charger"] = False
    elif charger is not None:
        raise ValueError("charger must be None, 'home' or 'fast'")
    return float(model.predict_wear(rows, base_rate).mean())


def charging_what_if(
    model: WearModel, df: pd.DataFrame, base_rates: pd.Series, recent_hours: int = 24 * 90
) -> pd.DataFrame:
    """Per vehicle: wear per year and years to 80% from 100%, with home vs fast charging.

    base_rates holds each vehicle's calibrated parked wear rate (SOH points per hour).
    """
    rows = []
    for vehicle, g in df.groupby("vehicle"):
        recent = g.tail(recent_hours)
        base = float(base_rates.loc[vehicle])
        home = scenario_wear(model, recent, base, "home")
        fast = scenario_wear(model, recent, base, "fast")
        rows.append(
            {
                "vehicle": vehicle,
                "actual_charger": "fast (400 V)" if bool(g["fast_charger"].iloc[0]) else "home (240 V)",
                "soh_loss_per_year_home": home * HOURS_PER_YEAR,
                "soh_loss_per_year_fast": fast * HOURS_PER_YEAR,
                "years_to_80_home": years_to_threshold(100.0, home),
                "years_to_80_fast": years_to_threshold(100.0, fast),
            }
        )
    return pd.DataFrame(rows).set_index("vehicle")
