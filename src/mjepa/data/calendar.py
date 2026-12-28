"""Exchange calendar/session utilities pinned to XNYS via exchange_calendars."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from typing import Any


def _calendar() -> Any:
    from exchange_calendars import get_calendar

    return get_calendar("XNYS")


def _to_utc_datetime(value: Any) -> datetime:
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if not isinstance(value, datetime):
        raise ValueError(f"unexpected calendar timestamp type: {type(value)!r}")
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


@lru_cache(maxsize=32)
def session_bounds_open_close(session_date: str) -> tuple[datetime, datetime]:
    """Return UTC open/close instants for a validated XNYS session date."""

    calendar = _calendar()
    if not calendar.is_session(session_date):
        raise ValueError(f"not an XNYS trading session: {session_date}")
    return (
        _to_utc_datetime(calendar.session_open(session_date)),
        _to_utc_datetime(calendar.session_close(session_date)),
    )


def is_trading_session(session_date: str | date) -> bool:
    text = session_date.isoformat() if isinstance(session_date, date) else str(session_date)
    return bool(_calendar().is_session(text))


def trading_sessions(start: str | date, end: str | date) -> list[date]:
    """Inclusive list of XNYS sessions between start and end dates."""

    start_text = start.isoformat() if isinstance(start, date) else str(start)
    end_text = end.isoformat() if isinstance(end, date) else str(end)
    if start_text > end_text:
        return []
    index = _calendar().sessions_in_range(start_text, end_text)
    return [item.date() for item in index]


def decision_times(
    session_date: str | date,
    *,
    interval_minutes: int = 5,
) -> list[datetime]:
    """Regular-session bar-close decision timestamps in UTC (early close aware)."""

    if interval_minutes <= 0:
        raise ValueError("interval_minutes must be positive")
    text = session_date.isoformat() if isinstance(session_date, date) else str(session_date)
    open_ts, close_ts = session_bounds_open_close(text)
    step = timedelta(minutes=interval_minutes)
    count = int((close_ts - open_ts).total_seconds() // step.total_seconds())
    return [open_ts + step * (index + 1) for index in range(count)]


def session_interval_count(session_date: str | date, *, interval_minutes: int = 5) -> int:
    return len(decision_times(session_date, interval_minutes=interval_minutes))


def local_session_date(instant: datetime) -> date:
    """Return America/New_York local calendar date for an aware instant."""

    from zoneinfo import ZoneInfo

    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=UTC)
    return instant.astimezone(ZoneInfo("America/New_York")).date()


def decision_grid_stats(session_date: str | date, *, interval_minutes: int = 5) -> dict[str, Any]:
    times = decision_times(session_date, interval_minutes=interval_minutes)
    open_ts, close_ts = session_bounds_open_close(
        session_date.isoformat() if isinstance(session_date, date) else str(session_date)
    )
    return {
        "session_date": (
            session_date.isoformat() if isinstance(session_date, date) else str(session_date)
        ),
        "open_ts": open_ts.isoformat(),
        "close_ts": close_ts.isoformat(),
        "interval_minutes": interval_minutes,
        "bar_count": len(times),
        "first_decision_ts": times[0].isoformat() if times else None,
        "last_decision_ts": times[-1].isoformat() if times else None,
        "is_early_close": (close_ts - open_ts).total_seconds() < 6.5 * 3600,
    }
