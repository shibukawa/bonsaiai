"""The service's idea of the time, which tests can set."""

import threading
from datetime import UTC, datetime, timedelta
from typing import Protocol


class Clock(Protocol):
    """Something that tells the time."""

    def now(self) -> datetime:
        """Returns the current time, aware, in UTC."""
        ...


class SystemClock:
    """The clock of the machine."""

    def now(self) -> datetime:
        return datetime.now(UTC)


class FakeClock:
    """A clock that stands still until it is set or advanced. It is safe to share between
    threads."""

    def __init__(self, t: datetime) -> None:
        self._lock = threading.Lock()
        self._now = t.astimezone(UTC)

    def now(self) -> datetime:
        with self._lock:
            return self._now

    def set(self, t: datetime) -> None:
        """Moves the clock to ``t``."""
        with self._lock:
            self._now = t.astimezone(UTC)

    def advance(self, d: timedelta) -> None:
        """Moves the clock forward by ``d``."""
        with self._lock:
            self._now += d
