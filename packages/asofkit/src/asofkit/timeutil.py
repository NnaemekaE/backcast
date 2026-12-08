"""Time helpers. Every known_at in asofkit is a timezone-aware UTC timestamp."""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import pandas as pd

UTC = dt.UTC
EASTERN = ZoneInfo("America/New_York")


class NaiveDatetimeError(ValueError):
    """Raised when a datetime without a timezone is used as an as-of time."""


def to_utc(t: object) -> pd.Timestamp:
    """Convert a datetime, pandas Timestamp, or ISO string with an offset to a UTC Timestamp.

    Naive values are refused. An as-of time without a zone is the most common way a
    backtest silently shifts by four or five hours, so asofkit never guesses.
    """
    if isinstance(t, dt.date) and not isinstance(t, dt.datetime):
        raise NaiveDatetimeError(
            f"{t!r} is a date, not an instant. Pass a timezone-aware datetime."
        )
    ts = pd.Timestamp(t)
    if ts is pd.NaT:
        raise ValueError("as-of time is NaT")
    if ts.tzinfo is None:
        raise NaiveDatetimeError(
            f"{t!r} has no timezone. Pass an aware datetime, for example with tz=UTC."
        )
    return ts.tz_convert("UTC")


def parse_acceptance_datetime(raw: str) -> pd.Timestamp:
    """Parse an EDGAR submissions `acceptanceDateTime` such as '2026-10-29T22:50:31.000Z'.

    The trailing Z is honest: the value is UTC. docs/VERIFICATION.md records how this was
    checked against the 5:30 p.m. Eastern filing-date cutoff. Acceptance is not always public
    availability; see public_availability().
    """
    if not raw:
        raise ValueError("empty acceptanceDateTime")
    ts = pd.Timestamp(raw)
    if ts.tzinfo is None:
        raise ValueError(f"acceptanceDateTime without a zone: {raw!r}")
    return ts.tz_convert("UTC")


EDGAR_DISSEMINATION_START = dt.time(6, 0)


def public_availability(accepted_at: pd.Timestamp, filing_date: dt.date | str) -> pd.Timestamp:
    """When the public could first read a filing on EDGAR, as UTC.

    The SEC states that most live submissions that begin transmission after 5:30 p.m. ET get
    a filing date of 6:00 a.m. ET on the next business day and are not disseminated until
    then (Forms 3, 4, 5, 144 and a few registration forms keep a same-day 10:00 p.m. cutoff).
    So known_at is max(acceptance time, 6:00 a.m. ET on the SEC filing date). For a filing
    accepted during the business day this is the acceptance time itself. It is never earlier
    than the acceptance time.
    """
    accepted = to_utc(accepted_at)
    d = pd.Timestamp(filing_date).date()
    floor = dt.datetime.combine(d, EDGAR_DISSEMINATION_START, tzinfo=EASTERN)
    return max(accepted, pd.Timestamp(floor).tz_convert("UTC"))


def end_of_day_eastern(day: dt.date | str) -> pd.Timestamp:
    """Last microsecond of a calendar day in New York, as UTC.

    Used only as a conservative fallback for known_at when a filing's acceptance time is
    missing: EDGAR assigns a filing date on or after the acceptance date, so the end of the
    filing date is an upper bound on when the filing became public.
    """
    d = pd.Timestamp(day).date()
    local = dt.datetime(d.year, d.month, d.day, 23, 59, 59, 999999, tzinfo=EASTERN)
    return pd.Timestamp(local).tz_convert("UTC")


def eastern_date(ts: pd.Timestamp) -> dt.date:
    """Calendar date in New York for a UTC timestamp."""
    return to_utc(ts).tz_convert(EASTERN).date()


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")
