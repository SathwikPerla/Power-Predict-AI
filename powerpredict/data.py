"""Load the EV sensor CSV and add the columns every later step relies on.

The raw file stacks several vehicles one after another. Each vehicle has the same
hourly timeline, so a vehicle boundary is the row where the timestamp jumps back
in time. Nothing in the file names the vehicle or marks a battery replacement;
both are inferred here and the rules are kept in one place so they are easy to
question.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# The 9 sensor columns the original notebook used as model inputs.
SENSOR_FEATURES = [
    "SOC",
    "Charging_Cycles",
    "Battery_Temp",
    "Motor_RPM",
    "Motor_Torque",
    "Motor_Temp",
    "Brake_Pad_Wear",
    "Charging_Voltage",
    "Tire_Pressure",
]

# Charging_Voltage never changes within a vehicle (240 V or 400 V), so a model can
# use it to tell vehicles apart instead of learning anything about batteries.
VEHICLE_ID_PROXIES = ["Charging_Voltage"]

TARGET = "SOH"

# SOH rising by more than this in one hour can only be a new battery.
REPLACEMENT_JUMP = 5.0
# Normal hourly wear is about 0.0002-0.0015 SOH points; anything that falls by
# more than this in one hour is a sudden capacity loss, not gradual wear.
SUDDEN_DROP = 0.05
# 400 V charging is treated as fast (DC) charging, 240 V as home (AC) charging.
FAST_CHARGE_VOLTAGE = 350

_REQUIRED = ["Unnamed: 0", TARGET, *SENSOR_FEATURES, "DTC"]


def load_fleet(path: str | Path) -> pd.DataFrame:
    """Read the CSV and return it with vehicle, battery and event columns added."""
    return prepare_fleet(pd.read_csv(path))


def prepare_fleet(raw: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns to the raw sensor table (the input is not modified).

    Added columns:
      timestamp         parsed from the unnamed first column
      vehicle           0, 1, 2, ... (a new vehicle starts when time goes backwards)
      hour              hours since that vehicle's first row
      soh_change        SOH minus the previous hour's SOH (0 on each vehicle's first row)
      battery_replaced  SOH jumped up by more than REPLACEMENT_JUMP this hour
      battery_life      0 for the first battery, +1 after each replacement
      sudden_drop       SOH fell by more than SUDDEN_DROP this hour
      gradual_hour      an ordinary hour: not the first row, no replacement, no sudden drop
      wear              -soh_change, the SOH lost this hour
      charge_event      the cycle counter went up by exactly 1 this hour
      counter_reset     the cycle counter went down (it also resets without a new battery)
      driving           Motor_RPM above 0
      fast_charger      the vehicle charges at FAST_CHARGE_VOLTAGE or more
    """
    missing = [c for c in _REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")

    df = raw.rename(columns={"Unnamed: 0": "timestamp"}).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["DTC"] = df["DTC"].astype(str)

    went_back = df["timestamp"].diff() < pd.Timedelta(0)
    df["vehicle"] = went_back.cumsum().astype(int)
    by_vehicle = df.groupby("vehicle")
    df["hour"] = by_vehicle.cumcount()

    df["soh_change"] = by_vehicle[TARGET].diff().fillna(0.0)
    df["battery_replaced"] = df["soh_change"] > REPLACEMENT_JUMP
    df["battery_life"] = df.groupby("vehicle")["battery_replaced"].cumsum().astype(int)
    df["sudden_drop"] = df["soh_change"] < -SUDDEN_DROP
    df["gradual_hour"] = (df["hour"] > 0) & ~df["battery_replaced"] & ~df["sudden_drop"]
    df["wear"] = -df["soh_change"]

    cycle_step = by_vehicle["Charging_Cycles"].diff()
    df["charge_event"] = cycle_step == 1
    df["counter_reset"] = cycle_step < 0
    df["driving"] = df["Motor_RPM"] > 0
    df["fast_charger"] = df["Charging_Voltage"] >= FAST_CHARGE_VOLTAGE
    return df


def describe_events(df: pd.DataFrame) -> pd.DataFrame:
    """One row per vehicle: size, replacements, sudden drops and counter resets."""
    rows = []
    for vehicle, g in df.groupby("vehicle"):
        drops = g.loc[g["sudden_drop"], "soh_change"]
        rows.append(
            {
                "vehicle": vehicle,
                "hours": len(g),
                "charging_voltage": int(g["Charging_Voltage"].iloc[0]),
                "battery_replacements": int(g["battery_replaced"].sum()),
                "sudden_drops": int(g["sudden_drop"].sum()),
                "largest_drop": round(float(-drops.min()), 2) if len(drops) else 0.0,
                "cycle_counter_resets": int(g["counter_reset"].sum()),
                "driving_share": round(float(g["driving"].mean()), 3),
                "charge_events": int(g["charge_event"].sum()),
                "final_soh": round(float(g[TARGET].iloc[-1]), 2),
            }
        )
    return pd.DataFrame(rows).set_index("vehicle")
