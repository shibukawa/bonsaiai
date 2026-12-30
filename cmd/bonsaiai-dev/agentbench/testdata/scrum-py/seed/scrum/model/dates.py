"""Calendar days and instants, as the service writes and reads them.

A day is a :class:`datetime.date`, counted in UTC; ``None`` stands for "no date". An instant
is an aware :class:`datetime.datetime` in UTC, written as RFC 3339 (``2025-03-03T09:00:00Z``).
"""

from collections.abc import Iterator
from datetime import UTC, date, datetime, time, timedelta

DATE_LAYOUT = "YYYY-MM-DD"


def parse_date(text: str) -> date:
    """Reads a date written as YYYY-MM-DD; raises ValueError for anything else."""
    try:
        if len(text) != 10:
            raise ValueError(text)
        return date.fromisoformat(text)
    except ValueError:
        raise ValueError(f"invalid date {text!r}, want {DATE_LAYOUT}") from None


def format_date(d: date | None) -> str:
    """Returns ``d`` as YYYY-MM-DD, or "" for no date."""
    return "" if d is None else d.isoformat()


def today_of(t: datetime) -> date:
    """Returns the day (in UTC) that ``t`` falls on."""
    return t.astimezone(UTC).date()


def day_start(d: date) -> datetime:
    """Returns the first instant of ``d``."""
    return datetime.combine(d, time(), tzinfo=UTC)


def day_end(d: date) -> datetime:
    """Returns the first instant after ``d``: the day ends just before it."""
    return day_start(d) + timedelta(days=1)


def sprint_days(start: date | None, end: date | None) -> Iterator[date]:
    """Yields every day from ``start`` to ``end``, both included."""
    if start is None or end is None:
        return
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def format_time(t: datetime) -> str:
    """Returns an instant as RFC 3339 in UTC, with the fraction of a second only if it has one."""
    t = t.astimezone(UTC)
    text = t.strftime("%Y-%m-%dT%H:%M:%S")
    if t.microsecond:
        text += f".{t.microsecond:06d}".rstrip("0")
    return text + "Z"


def parse_time(text: str) -> datetime:
    """Reads an instant written by format_time (or any ISO 8601 instant with an offset)."""
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=UTC)
    return t.astimezone(UTC)
