"""A small synthetic fleet whose true wear rules, drops and replacements are known."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

HOURS = 3000
DRIVE_MULT, HOME_MULT, FAST_MULT = 2.0, 1.5, 3.0

# vehicle -> (charging voltage, parked wear rate per hour)
VEHICLES = {0: (240, 0.00025), 1: (400, 0.00020), 2: (240, 0.00300), 3: (400, 0.00022)}  # vehicle 2 wears fast enough that its replacement is a >5 point jump
DROP = {"vehicle": 1, "hour": 1000, "size": 3.0}
REPLACEMENT = {"vehicle": 2, "hour": 1800}
COUNTER_GLITCH = {"vehicle": 3, "hour": 1205}  # cycle counter resets, battery unchanged


def is_driving(hour: np.ndarray) -> np.ndarray:
    return hour % 5 == 0


def is_charging(hour: np.ndarray) -> np.ndarray:
    return hour % 24 == 7


def make_raw(vehicles: dict = VEHICLES, hours: int = HOURS) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frames = []
    for v, (voltage, base) in vehicles.items():
        h = np.arange(hours)
        drive, charge = is_driving(h), is_charging(h)
        mult = np.where(drive, DRIVE_MULT, 1.0) * np.where(
            charge, FAST_MULT if voltage >= 350 else HOME_MULT, 1.0
        )
        wear = base * mult
        soh = np.empty(hours)
        cycles = np.empty(hours, int)
        level, count = 100.0, 0
        for i in range(hours):
            if v == REPLACEMENT["vehicle"] and i == REPLACEMENT["hour"]:
                level, count = 100.0, 0
            else:
                level -= wear[i]
                if v == DROP["vehicle"] and i == DROP["hour"]:
                    level -= DROP["size"]
                if v == COUNTER_GLITCH["vehicle"] and i == COUNTER_GLITCH["hour"]:
                    count = 0
                elif charge[i]:
                    count += 1
            soh[i], cycles[i] = level, count
        frames.append(
            pd.DataFrame(
                {
                    "Unnamed: 0": pd.date_range("2020-01-01", periods=hours, freq="h").astype(str),
                    "SOC": rng.uniform(20, 100, hours),
                    "SOH": soh,
                    "Charging_Cycles": cycles,
                    "Battery_Temp": rng.uniform(25, 40, hours),
                    "Motor_RPM": np.where(drive, 1500.0, 0.0),
                    "Motor_Torque": np.where(drive, 200.0, 0.0),
                    "Motor_Temp": rng.uniform(60, 75, hours),
                    "Brake_Pad_Wear": np.linspace(100, 50, hours),
                    "Charging_Voltage": voltage,
                    "Tire_Pressure": rng.uniform(26, 35, hours),
                    "DTC": "0",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="session")
def fleet(raw):
    from powerpredict.data import prepare_fleet

    return prepare_fleet(raw)
