"""What every part of the service shares: its store, its clock, its lock, its errors."""

import threading
from datetime import UTC, date, datetime

from scrum.auth import Action, require
from scrum.clock import Clock
from scrum.model import User, today_of
from scrum.store import Store


class ConflictError(Exception):
    """A request the rules of the backlog do not allow in the present state of things: a move
    the workflow forbids, a sprint over its capacity, a second active sprint."""


class UnknownUserError(Exception):
    """No user has the email address someone logs in with."""

    def __init__(self) -> None:
        super().__init__("no user has this email address")


class ServiceBase:
    """The state of a Service, which its parts (the mixins of Service) use.

    The parts call one another's helpers through ``self``: ``_ranked`` (ranking),
    ``_set_status`` (status), ``_items_of`` (planning) and ``_active_sprint`` (sprints).
    """

    def __init__(self, store: Store, clock: Clock) -> None:
        self.store = store
        self.clock = clock
        # Serialises the changes: most of them read several records and then write them, and
        # ranking touches every item of a product.
        self._lock = threading.RLock()

    def now(self) -> datetime:
        """Returns the service's time, in UTC."""
        return self.clock.now().astimezone(UTC)

    def today(self) -> date:
        """Returns the day it is, by the service's clock."""
        return today_of(self.now())


def allow(actor: User, action: Action) -> None:
    """Raises ForbiddenError unless ``actor`` may do the action."""
    require(actor, action)
