"""Sessions: the tokens of logged-in users, and how a request sends its token."""

import secrets
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta

from scrum.clock import Clock

DEFAULT_TTL = timedelta(hours=12)
"""How long a session lasts after it is last used."""


def bearer_token(header: str | None) -> str:
    """Returns the token of an Authorization header "Bearer TOKEN", or ""."""
    scheme, sep, token = (header or "").strip().partition(" ")
    if not sep or scheme.lower() != "bearer":
        return ""
    return token.strip()


@dataclass
class _Session:
    user_id: int
    expires: datetime


class Sessions:
    """The tokens of logged-in users, in memory: a restart logs everyone out.

    It is safe to share between threads.
    """

    def __init__(self, clock: Clock, ttl: timedelta | None = None) -> None:
        self._clock = clock
        self._ttl = ttl if ttl and ttl > timedelta(0) else DEFAULT_TTL
        self._lock = threading.Lock()
        self._by_token: dict[str, _Session] = {}

    def create(self, user_id: int) -> str:
        """Starts a session for the user and returns its token."""
        token = secrets.token_hex(24)
        with self._lock:
            self._by_token[token] = _Session(user_id, self._clock.now() + self._ttl)
        return token

    def lookup(self, token: str) -> int | None:
        """Returns the user of a token and extends its session; None for a token it does not
        know or whose session has expired."""
        with self._lock:
            session = self._by_token.get(token)
            if session is None:
                return None
            now = self._clock.now()
            if now >= session.expires:
                del self._by_token[token]
                return None
            session.expires = now + self._ttl
            return session.user_id

    def revoke(self, token: str) -> None:
        """Ends the session of a token."""
        with self._lock:
            self._by_token.pop(token, None)

    def __len__(self) -> int:
        """The number of sessions, expired ones included until they are looked up."""
        with self._lock:
            return len(self._by_token)
