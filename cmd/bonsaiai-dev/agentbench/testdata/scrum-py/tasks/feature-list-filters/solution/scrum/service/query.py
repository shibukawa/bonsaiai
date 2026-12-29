"""Listing a backlog: filters and pages."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from scrum.auth import Action
from scrum.model import Item, Kind, Status, User, invalid
from scrum.service.base import ServiceBase, allow

DEFAULT_LIMIT = 50
MAX_LIMIT = 200


@dataclass
class ItemQuery:
    """Picks the items of a backlog to list. Its default lists the first page of the backlog,
    in rank order."""

    status: str = ""
    """Keeps the items in that status. Removed items are listed only when asked for, in the
    order they were created."""
    label: str = ""
    """Keeps the items that carry it."""
    q: str = ""
    """Keeps the items whose title or description holds it, regardless of case."""
    assignee_id: int = 0
    """Keeps the items assigned to the user with the ID (0: any)."""
    kind: str = ""
    """Keeps the items of that kind."""
    limit: int = 0
    """The most items of the page (DEFAULT_LIMIT if 0)."""
    offset: int = 0
    """How many of the items picked come before the page."""

    def normalize(self) -> None:
        """Checks the query and fills in its defaults."""
        if self.status and Status.parse(self.status) is None:
            raise invalid("status", f"unknown status {self.status!r}")
        if self.kind and Kind.parse(self.kind) is None:
            raise invalid("kind", "must be one of story, bug, chore")
        if self.assignee_id < 0:
            raise invalid("assignee", "must not be negative")
        if self.limit == 0:
            self.limit = DEFAULT_LIMIT
        if not 1 <= self.limit <= MAX_LIMIT:
            raise invalid("limit", f"must be between 1 and {MAX_LIMIT}")
        if self.offset < 0:
            raise invalid("offset", "must not be negative")
        self.label = self.label.strip().lower()
        self.q = self.q.strip().lower()

    def matches(self, it: Item) -> bool:
        """Whether the query picks the item."""
        if self.status and it.status != self.status:
            return False
        if not self.status and it.status == Status.REMOVED:
            return False
        if self.label and not it.has_label(self.label):
            return False
        if self.q and self.q not in it.title.lower() and self.q not in it.description.lower():
            return False
        if self.assignee_id and it.assignee_id != self.assignee_id:
            return False
        if self.kind and it.kind != self.kind:
            return False
        return True


@dataclass
class ItemPage:
    """A page of a backlog."""

    items: list[Item] = field(default_factory=list)
    total: int = 0
    """The items picked, on every page."""
    limit: int = DEFAULT_LIMIT
    offset: int = 0


class QueryMixin(ServiceBase):
    """The methods of a Service for listing a backlog."""

    def list_items(self, actor: User, product_id: int, query: ItemQuery | None = None) -> ItemPage:
        """Returns a page of a product's backlog."""
        allow(actor, Action.READ)
        query = query or ItemQuery()
        query.normalize()
        self.store.product(product_id)
        if query.status == Status.REMOVED:
            items = self.store.items(product_id)  # in ID order
        else:
            items = self._ranked(product_id)
        picked = [it for it in items if query.matches(it)]
        return ItemPage(
            items=page(picked, query.offset, query.limit),
            total=len(picked),
            limit=query.limit,
            offset=query.offset,
        )


def page[T](xs: Sequence[T], offset: int, limit: int) -> list[T]:
    """Returns the elements of ``xs`` from ``offset``, at most ``limit`` of them. Past the end,
    it returns an empty list."""
    start = min(offset, len(xs))
    return list(xs[start : start + limit])
