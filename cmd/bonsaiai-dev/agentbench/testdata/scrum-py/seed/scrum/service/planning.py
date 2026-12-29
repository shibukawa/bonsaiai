"""Planning items into sprints."""

from scrum.auth import Action
from scrum.model import Item, Sprint, Status, User
from scrum.report import committed_points
from scrum.service.base import ConflictError, ServiceBase, allow
from scrum.service.ranking import by_rank


class PlanningMixin(ServiceBase):
    """The methods of a Service for planning items into sprints."""

    def add_to_sprint(self, actor: User, sprint_id: int, item_id: int) -> Item:
        """Plans an item into a sprint.

        The item must be of the sprint's product, ready (or in progress) and in no sprint;
        the sprint must be planned or active and stay within its capacity.
        """
        allow(actor, Action.MANAGE_SPRINTS)
        with self._lock:
            sp = self.store.sprint(sprint_id)
            it = self.store.item(item_id)
            self._check_planning(sp, it)
            it.sprint_id = sp.id
            it.updated_at = self.now()
            self.store.update_item(it)
            return it

    def _check_planning(self, sp: Sprint, it: Item) -> None:
        """Raises ConflictError if the item may not go into the sprint."""
        if it.product_id != sp.product_id:
            raise ConflictError(f"item {it.id} is of another product than sprint {sp.name!r}")
        if not sp.open:
            raise ConflictError(f"sprint {sp.name!r} is closed")
        if it.sprint_id == sp.id:
            raise ConflictError(f"item {it.id} is already in sprint {sp.name!r}")
        if it.sprint_id:
            raise ConflictError(f"item {it.id} is already in sprint {it.sprint_id}")
        if it.status not in (Status.READY, Status.IN_PROGRESS):
            raise ConflictError(f"item {it.id} is {it.status}: only a ready item can be planned")
        committed = committed_points(self.store.items(sp.product_id), sp.id) + it.points
        if committed > sp.capacity:
            raise ConflictError(f"sprint {sp.name!r} would have {committed} points, over its capacity of {sp.capacity}")

    def remove_from_sprint(self, actor: User, sprint_id: int, item_id: int) -> Item:
        """Takes an item out of a sprint that is not closed, back to the backlog alone. Only an
        item not yet started may leave: one in progress or done stays."""
        allow(actor, Action.MANAGE_SPRINTS)
        with self._lock:
            sp = self.store.sprint(sprint_id)
            it = self.store.item(item_id)
            if it.sprint_id != sp.id:
                raise ConflictError(f"item {it.id} is not in sprint {sp.name!r}")
            if not sp.open:
                raise ConflictError(f"sprint {sp.name!r} is closed")
            if it.status != Status.READY:
                raise ConflictError(f"item {it.id} is {it.status} and stays in its sprint")
            it.sprint_id = 0
            it.updated_at = self.now()
            self.store.update_item(it)
            return it

    def sprint_items(self, actor: User, sprint_id: int) -> list[Item]:
        """Returns the items planned into a sprint, in backlog order."""
        allow(actor, Action.READ)
        return self._items_of(self.store.sprint(sprint_id))

    def _items_of(self, sp: Sprint) -> list[Item]:
        """Returns the items of a sprint, in backlog order."""
        items = [it for it in self.store.items(sp.product_id) if it.sprint_id == sp.id and it.status != Status.REMOVED]
        return sorted(items, key=by_rank)
