"""The ranking of a product's backlog.

Every item but those removed has a rank, from 1 at the top to n at the bottom, without gaps.
"""

from collections.abc import Callable

from scrum.auth import Action
from scrum.model import Item, User, invalid
from scrum.service.base import ConflictError, ServiceBase, allow


def by_rank(it: Item) -> tuple[int, int]:
    """The sort key of backlog order."""
    return it.rank, it.id


class RankingMixin(ServiceBase):
    """The methods of a Service for ranking a backlog."""

    def _ranked(self, product_id: int) -> list[Item]:
        """Returns a product's ranked items, the top first."""
        return sorted((it for it in self.store.items(product_id) if it.ranked), key=by_rank)

    def move_item(self, actor: User, id_: int, rank: int) -> Item:
        """Puts an item at a rank of its backlog. The items between its old place and the new
        one move by one place to make room."""
        allow(actor, Action.RANK_ITEMS)
        with self._lock:
            it = self.store.item(id_)
            if not it.ranked:
                raise ConflictError(f"item {id_} is removed and has no rank")
            items = self._ranked(it.product_id)
            if not 1 <= rank <= len(items):
                raise invalid("rank", f"must be between 1 and {len(items)}")
            if rank == it.rank:
                return it
            changed = shift(items, it.rank, rank)
            now = self.now()
            for c in changed:
                if c.id == id_:
                    c.updated_at = now
                    it = c
            self.store.update_items(changed)
            return it


def shift(items: list[Item], from_: int, to: int) -> list[Item]:
    """Moves the item at rank ``from_`` to rank ``to``, in items ranked 1..n, and moves those
    between by one place toward the place it left.

    It changes the items in place and returns those whose rank changed.
    """
    changed: list[Item] = []
    for it in items:
        if it.rank == from_:
            it.rank = to
        elif to < from_ and to <= it.rank < from_:  # moving up: those passed go down
            it.rank += 1
        elif to > from_ and from_ < it.rank <= to:  # moving down: those passed go up
            it.rank -= 1
        else:
            continue
        changed.append(it)
    return changed


def close_gap(items: list[Item], rank: int) -> list[Item]:
    """Moves up by one place the items ranked below ``rank``, the place of an item that leaves
    the ranking. It changes the items in place and returns those it moved."""
    changed: list[Item] = []
    for it in items:
        if it.rank > rank:
            it.rank -= 1
            changed.append(it)
    return changed


def lift_to_top(items: list[Item], lift: Callable[[Item], bool]) -> list[Item]:
    """Returns ``items``, which are in rank order, with those that ``lift`` picks first (in the
    order they were) and the others after them, ranked again from 1."""
    order: list[Item] = []
    for it in items:
        if lift(it):
            order.insert(0, it)
    order.extend(it for it in items if not lift(it))
    for rank, it in enumerate(order, start=1):
        it.rank = rank
    return order
