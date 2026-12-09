"""Calendar helpers shared by the generator, the snapshot builder, and the scorers.

Days are integers counted from EPOCH (a Monday). A decision time is 09:00 New York time on a
Monday, stored as a UTC timestamp. ADR-001: decision dates are sampled on the calendar
(every Monday an opportunity is open), never counted back from the close date.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

EASTERN = "America/New_York"
EPOCH = dt.date(2023, 1, 2)  # a Monday
DECISION_HOUR = 9  # 09:00 ET

# The SYNTHETIC ledger: opportunities are created from SIM_START, the simulation stops at
# HORIZON (the last day covered by the committed 8-K data).
SIM_START = dt.date(2024, 1, 1)  # a Monday
CREATED_TO = dt.date(2025, 6, 30)
HORIZON = dt.date(2025, 12, 31)


def day_index(d: dt.date | pd.Timestamp | str) -> int:
    return (pd.Timestamp(d).date() - EPOCH).days


def day_date(day: int) -> dt.date:
    return EPOCH + dt.timedelta(days=int(day))


def eastern_day(ts: pd.Series | pd.Timestamp) -> np.ndarray | int:
    """Day index of the New York calendar date of UTC timestamps."""
    if isinstance(ts, pd.Timestamp):
        return day_index(ts.tz_convert(EASTERN).date())
    local = pd.to_datetime(ts, utc=True).dt.tz_convert(EASTERN).dt.tz_localize(None).dt.normalize()
    return ((local - pd.Timestamp(EPOCH)).dt.days).to_numpy()


def local_times_to_utc(days: np.ndarray, seconds: np.ndarray) -> pd.DatetimeIndex:
    """UTC instants for New York wall-clock times given as (day index, seconds after midnight)."""
    base = pd.Timestamp(EPOCH)
    naive = base + pd.to_timedelta(np.asarray(days, dtype="int64"), unit="D")
    naive = naive + pd.to_timedelta(np.asarray(seconds, dtype="int64"), unit="s")
    return pd.DatetimeIndex(naive).tz_localize(EASTERN).tz_convert("UTC").as_unit("us")


def decision_time(day: int) -> pd.Timestamp:
    """09:00 New York time on the given day, as UTC."""
    return local_times_to_utc(np.array([day]), np.array([DECISION_HOUR * 3600]))[0]


def simulation_mondays(start: dt.date = SIM_START, horizon: dt.date = HORIZON) -> np.ndarray:
    """Day indices of every Monday from start through the horizon."""
    first = day_index(start)
    if day_date(first).weekday() != 0:
        raise ValueError("start must be a Monday")
    last = day_index(horizon)
    return np.arange(first, last + 1, 7, dtype=np.int64)


def iso(ts: pd.Timestamp) -> str:
    """Stable ISO 8601 text for a UTC timestamp, for example 2024-06-03T13:00:00Z."""
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
