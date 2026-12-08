from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from asofkit.timeutil import (
    NaiveDatetimeError,
    end_of_day_eastern,
    parse_acceptance_datetime,
    public_availability,
    to_utc,
)


def test_acceptance_datetime_is_utc() -> None:
    ts = parse_acceptance_datetime("2026-01-23T02:51:22.000Z")
    assert ts == pd.Timestamp("2026-01-23 02:51:22", tz="UTC")
    assert str(ts.tz) == "UTC"


def test_acceptance_without_zone_is_refused() -> None:
    with pytest.raises(ValueError):
        parse_acceptance_datetime("2026-01-23T02:51:22")
    with pytest.raises(ValueError):
        parse_acceptance_datetime("")


def test_to_utc_refuses_naive_and_dates() -> None:
    with pytest.raises(NaiveDatetimeError):
        to_utc(dt.datetime(2024, 1, 1, 12))
    with pytest.raises(NaiveDatetimeError):
        to_utc(dt.date(2024, 1, 1))
    with pytest.raises(NaiveDatetimeError):
        to_utc("2024-01-01T12:00:00")
    assert to_utc("2024-01-01T07:00:00-05:00") == pd.Timestamp("2024-01-01 12:00", tz="UTC")


def test_public_availability_in_business_hours_is_acceptance() -> None:
    accepted = pd.Timestamp("2026-10-22T11:02:49Z")
    assert public_availability(accepted, "2026-10-22") == accepted


def test_public_availability_after_cutoff_moves_to_6am_eastern() -> None:
    # Accepted 21:51 ET on Jan 22 (EST, UTC-5); EDGAR dated it Jan 23 and held it until then.
    accepted = pd.Timestamp("2026-01-23T02:51:22Z")
    assert public_availability(accepted, "2026-01-23") == pd.Timestamp("2026-01-23T11:00:00Z")


def test_public_availability_in_daylight_time() -> None:
    # Accepted 18:10 ET on Feb 8 2023 is EST; use a July case for EDT (UTC-4).
    accepted = pd.Timestamp("2025-07-16T21:57:33Z")  # 17:57 EDT
    assert public_availability(accepted, "2025-07-17") == pd.Timestamp("2025-07-17T10:00:00Z")


def test_public_availability_over_a_weekend() -> None:
    accepted = pd.Timestamp("2024-03-01T23:30:00Z")  # Friday 18:30 EST
    assert public_availability(accepted, "2024-03-04") == pd.Timestamp("2024-03-04T11:00:00Z")


def test_public_availability_never_earlier_than_acceptance() -> None:
    accepted = pd.Timestamp("2024-03-04T20:00:00Z")
    assert public_availability(accepted, "2024-03-04") >= accepted


def test_end_of_day_eastern() -> None:
    assert end_of_day_eastern("2023-04-21") == pd.Timestamp("2023-04-22T03:59:59.999999Z")
    assert end_of_day_eastern(dt.date(2023, 1, 5)) == pd.Timestamp("2023-01-06T04:59:59.999999Z")
