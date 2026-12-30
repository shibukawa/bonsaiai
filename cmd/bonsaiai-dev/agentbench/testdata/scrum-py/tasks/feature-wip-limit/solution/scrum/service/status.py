"""The workflow of an item's status."""

from scrum.auth import Action
from scrum.model import Change, Item, Kind, SprintState, Status, User, can_transition, invalid
from scrum.service.base import ConflictError, ServiceBase, allow
from scrum.service.ranking import close_gap


class StatusMixin(ServiceBase):
    """The methods of a Service for an item's workflow."""

    def change_status(self, actor: User, id_: int, to: str) -> Item:
        """Moves an item along its workflow and records the move in its history:

        - new to ready, for a story once it is estimated;
        - ready to in_progress, or done back to in_progress, while it is in the active sprint;
        - in_progress to done;
        - anything to removed, by the product owner alone: the item leaves the ranking and
          its sprint.

        Any other move is a conflict.
        """
        allow(actor, Action.REMOVE_ITEMS if to == Status.REMOVED else Action.CHANGE_STATUS)
        if Status.parse(to) is None:
            raise invalid("status", f"unknown status {to!r}")
        with self._lock:
            it = self.store.item(id_)
            self._check_transition(it, to)
            if to == Status.REMOVED:
                return self._remove(it)
            change = self._set_status(it, to)
            self.store.update_item(it)
            self.store.add_change(change)
            return it

    def _check_transition(self, it: Item, to: str) -> None:
        """Raises ConflictError if the item may not go to the status."""
        if it.status == to:
            raise ConflictError(f"item {it.id} is already {to}")
        if not can_transition(it.status, to):
            raise ConflictError(f"item {it.id} cannot go from {it.status} to {to}")
        if to == Status.READY and it.kind == Kind.STORY and not it.estimated:
            raise ConflictError(f"story {it.id} must be estimated before it is ready")
        if to == Status.IN_PROGRESS:
            if not it.sprint_id:
                raise ConflictError(f"item {it.id} is in no sprint: plan it into the active sprint first")
            sp = self.store.sprint(it.sprint_id)
            if sp.state != SprintState.ACTIVE:
                raise ConflictError(f"item {it.id} is in sprint {sp.name!r}, which is {sp.state}, not active")
            self._check_wip_limit(it.product_id)

    def _check_wip_limit(self, product_id: int) -> None:
        """Raises ConflictError if one more item of the product may not be in progress."""
        p = self.store.product(product_id)
        if p.wip_limit == 0:
            return
        n = sum(1 for it in self.store.items(product_id) if it.status == Status.IN_PROGRESS)
        if n >= p.wip_limit:
            raise ConflictError(f"product {p.name!r} already has {n} items in progress, its WIP limit")

    def _set_status(self, it: Item, to: str) -> Change:
        """Changes an item's status and returns the change to record."""
        change = Change(item_id=it.id, from_=it.status, to=to, at=self.now())
        it.status = to
        it.updated_at = change.at
        return change

    def _remove(self, it: Item) -> Item:
        """Takes an item out of its backlog: it becomes removed, loses its rank (the items
        below move up) and leaves its sprint."""
        others = [o for o in self._ranked(it.product_id) if o.id != it.id]
        changed = close_gap(others, it.rank)
        change = self._set_status(it, Status.REMOVED)
        it.rank = 0
        it.sprint_id = 0
        self.store.update_items([*changed, it])
        self.store.add_change(change)
        return it
